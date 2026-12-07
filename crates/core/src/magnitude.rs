//! Magnitude (github.com/magnitudedev/magnitude, Apache 2.0): a third-party
//! inference engine that runs as one per-user service on a fixed port and
//! manages its own models. We install its released CLI, start `magnitude
//! serve` when it is not already serving, and talk to its HTTP API. Nothing
//! of Magnitude's code is copied here.
//!
//! About the download check: the archive and its SHA-256 both come from the
//! same GitHub release (`magnitude-release.json`), so the check proves the
//! download arrived intact and is the file the release lists. It does not
//! prove who published it; trust rests on that repository. We never run
//! Magnitude's install script, never change PATH and never write to its
//! `~/.magnitude` folder.

use crate::config::Settings;
use crate::download::{download_all, DownloadItem};
use crate::engine::{exe_name, extract_archive, find_binary, Asset};
use crate::ProgressFn;
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::{Component, Path, PathBuf};
use std::time::Duration;
use tokio_util::sync::CancellationToken;

pub const REPO: &str = "magnitudedev/magnitude";
/// The service's fixed port; `GET /health` answers 200 when ready.
pub const PORT: u16 = 10100;

/// Only tags of this family are CLI releases; the repository also carries
/// other tag families (desktop QA builds and the like).
const TAG_PREFIX: &str = "@magnitudedev/cli@";
/// The release asset that lists every artifact with its size and SHA-256.
const RELEASE_FILE: &str = "magnitude-release.json";
/// Name of the manifest written next to an installed version.
const MANIFEST: &str = "magnitude.json";

/// One downloadable CLI archive, as the release file describes it.
#[derive(Debug, Clone, PartialEq)]
pub struct Artifact {
    pub version: String,
    pub tag: String,
    /// File name of the archive among the release's assets.
    pub file: String,
    /// Lower-case hex SHA-256 from the release file.
    pub sha256: String,
    /// Size in bytes; 0 when the release file does not say.
    pub size: u64,
}

/// A Magnitude CLI this app can start.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MagnitudeInstall {
    /// Known only for installs made by this app; other copies are not run to ask.
    pub version: Option<String>,
    pub bin: PathBuf,
    /// Installed by this app under the engines folder (so it may update and remove it).
    pub managed: bool,
}

/// Magnitude's name for the CPU/OS of a machine, or None where it ships no build.
fn host_for(os: &str, arch: &str) -> Option<&'static str> {
    match (os, arch) {
        ("windows", "x86_64") => Some("windows-x64-msvc"),
        ("linux", "x86_64") => Some("linux-x64-gnu"),
        ("linux", "aarch64") => Some("linux-arm64-gnu"),
        ("macos", "aarch64") => Some("darwin-arm64"),
        ("macos", "x86_64") => Some("darwin-x64"),
        _ => None,
    }
}

/// Magnitude's name for this machine, or None where it ships no build.
pub fn host_id() -> Option<&'static str> {
    host_for(std::env::consts::OS, std::env::consts::ARCH)
}

/// Whether a release tag belongs to the CLI family (`@magnitudedev/cli@0.3.19`).
fn is_cli_tag(tag: &str) -> bool {
    tag.strip_prefix(TAG_PREFIX).is_some_and(|v| !v.is_empty())
}

/// A version or file name that is safe to use as one path component.
fn safe_component(s: &str) -> bool {
    !s.is_empty() && s.len() <= 128 && s != "." && s != ".." && s.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '+' | '_'))
}

/// The CLI-only archive for `host` from the text of `magnitude-release.json`.
/// Artifacts are matched by `id` (`cli-only-<host>`); the release file labels
/// these `"kind": "desktop"`, so the kind is not relied on. Unknown fields are
/// ignored. None when the host has no such archive or the text is not usable.
pub fn parse_release(json: &str, host: &str) -> Option<Artifact> {
    let v: serde_json::Value = serde_json::from_str(json).ok()?;
    let id = format!("cli-only-{host}");
    let a = v.get("artifacts")?.as_array()?.iter().find(|a| {
        let s = |k: &str| a.get(k).and_then(|x| x.as_str());
        let host_ok = s("host").is_none_or(|h| h == host);
        host_ok && (s("id") == Some(id.as_str()) || (s("kind") == Some("cli-only") && s("host") == Some(host)))
    })?;
    let s = |k: &str| a.get(k).and_then(|x| x.as_str());
    let sha256 = s("sha256")?.trim().to_lowercase();
    if sha256.len() != 64 || !sha256.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    let file = s("filename").map(str::to_string).unwrap_or_else(|| format!("magnitude-cli-only-{host}.tar.gz"));
    let tag = v.get("tag").and_then(|x| x.as_str()).map(str::to_string);
    let version = v.get("version").and_then(|x| x.as_str()).map(str::to_string).or_else(|| tag.as_deref().and_then(|t| t.strip_prefix(TAG_PREFIX)).map(str::to_string))?;
    let tag = tag.unwrap_or_else(|| format!("{TAG_PREFIX}{version}"));
    // Both become path components on this machine.
    if !safe_component(&version) || !safe_component(&file) {
        return None;
    }
    Some(Artifact { version, tag, file, sha256, size: a.get("bytes").and_then(|x| x.as_u64()).unwrap_or(0) })
}

/// The parts of a GitHub release this module looks at. Unlike
/// `engine::Release` it keeps `prerelease`, which decides what "newest" means.
#[derive(Debug, Clone, Deserialize)]
struct GhRelease {
    tag_name: String,
    #[serde(default)]
    draft: bool,
    #[serde(default)]
    prerelease: bool,
    #[serde(default)]
    assets: Vec<Asset>,
}

impl GhRelease {
    /// A published, stable CLI release.
    fn usable(&self) -> bool {
        !self.draft && !self.prerelease && is_cli_tag(&self.tag_name)
    }
}

/// Recent releases, newest first. The repository mixes tag families, so look
/// at more than `engine::recent_releases` does (its list also drops the
/// `prerelease` flag).
async fn recent(http: &reqwest::Client, s: &Settings) -> Result<Vec<GhRelease>> {
    let url = format!("{}/repos/{}/releases?per_page=30", s.github_api.trim_end_matches('/'), REPO);
    let r = http.get(&url).header("Accept", "application/vnd.github+json").send().await?;
    if r.status().as_u16() == 403 {
        bail!("GitHub API rate limit reached; try again later");
    }
    if !r.status().is_success() {
        bail!("GitHub release lookup for {REPO} failed: HTTP {}", r.status());
    }
    Ok(r.json().await?)
}

/// The newest stable release that has a CLI-only archive for this machine,
/// with the URL to download it from.
async fn find_latest(http: &reqwest::Client, s: &Settings) -> Result<(Artifact, String)> {
    let host = host_id().context("Magnitude has no build for this system")?;
    for rel in recent(http, s).await?.iter().filter(|r| r.usable()).take(5) {
        let Some(meta) = rel.assets.iter().find(|a| a.name == RELEASE_FILE) else { continue };
        let text = http.get(s.github_download_url(&meta.url)).send().await?.error_for_status()?.text().await?;
        let Some(art) = parse_release(&text, host) else { continue };
        if let Some(asset) = rel.assets.iter().find(|a| a.name == art.file) {
            let url = s.github_download_url(&asset.url);
            return Ok((art, url));
        }
    }
    bail!("no recent Magnitude release has a CLI package for {host}")
}

/// The newest stable Magnitude release for this machine. Honours the GitHub
/// API base and download mirror in `s`.
pub async fn latest(http: &reqwest::Client, s: &Settings) -> Result<Artifact> {
    Ok(find_latest(http, s).await?.0)
}

fn root(s: &Settings) -> PathBuf {
    s.engines_dir.join("magnitude")
}

fn home_dir() -> Option<PathBuf> {
    directories::BaseDirs::new().map(|d| d.home_dir().to_path_buf())
}

/// This app's own copy: the newest `<engines>/magnitude/<version>/magnitude.json`
/// whose executable is still there.
fn managed_install(s: &Settings) -> Option<MagnitudeInstall> {
    let mut all: Vec<(std::time::SystemTime, MagnitudeInstall)> = std::fs::read_dir(root(s))
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let m = e.path().join(MANIFEST);
            let t = std::fs::metadata(&m).and_then(|x| x.modified()).ok()?;
            let mut i: MagnitudeInstall = serde_json::from_slice(&std::fs::read(&m).ok()?).ok()?;
            if !i.bin.is_file() {
                // The engines folder may have moved since the manifest was written.
                i.bin = find_binary(&e.path(), "magnitude")?;
            }
            i.managed = true;
            Some((t, i))
        })
        .collect();
    all.sort_by_key(|e| std::cmp::Reverse(e.0));
    all.into_iter().next().map(|(_, i)| i)
}

/// Choose a Magnitude CLI from what was found, in order: this app's copy, the
/// one on PATH, `<home>/.magnitude/bin`, and on Windows the per-user program
/// folder. Nothing is run; `exists` says whether a path is a file.
fn pick_installed(managed: Option<MagnitudeInstall>, on_path: Option<PathBuf>, home: Option<&Path>, local_app_data: Option<&Path>, windows: bool, exists: &dyn Fn(&Path) -> bool) -> Option<MagnitudeInstall> {
    if managed.is_some() {
        return managed;
    }
    let exe = if windows { "magnitude.exe" } else { "magnitude" };
    let mut cands: Vec<PathBuf> = Vec::new();
    cands.extend(on_path);
    if let Some(h) = home {
        cands.push(h.join(".magnitude").join("bin").join(exe));
    }
    if windows {
        if let Some(l) = local_app_data {
            cands.push(l.join("Programs").join("Magnitude CLI").join(exe));
        }
    }
    cands.into_iter().find(|p| exists(p)).map(|bin| MagnitudeInstall { version: None, bin, managed: false })
}

/// The Magnitude CLI this app can use, if any (see [`pick_installed`] for the order).
pub fn installed(s: &Settings) -> Option<MagnitudeInstall> {
    let managed = managed_install(s);
    if managed.is_some() {
        return managed;
    }
    let local = std::env::var_os("LOCALAPPDATA").map(PathBuf::from);
    pick_installed(None, which::which("magnitude").ok(), home_dir().as_deref(), local.as_deref(), cfg!(windows), &|p| p.is_file())
}

/// Delete this app's own copy. Copies Magnitude or the user installed elsewhere are left alone.
pub fn remove(s: &Settings) -> Result<()> {
    let r = root(s);
    if r.exists() {
        std::fs::remove_dir_all(&r).with_context(|| format!("remove {}; stop Magnitude first", r.display()))?;
    }
    Ok(())
}

fn sha256_file(p: &Path) -> Result<String> {
    let mut f = std::fs::File::open(p)?;
    let mut h = Sha256::new();
    std::io::copy(&mut f, &mut h)?;
    Ok(format!("{:x}", h.finalize()))
}

/// Check a downloaded archive against the release's size and SHA-256. A file
/// that does not match is deleted.
fn verify_file(p: &Path, a: &Artifact) -> Result<()> {
    let size = std::fs::metadata(p)?.len();
    if a.size > 0 && size != a.size {
        let _ = std::fs::remove_file(p);
        bail!("{} is {size} bytes but the release lists {}", a.file, a.size);
    }
    let got = sha256_file(p)?;
    if got != a.sha256.to_lowercase() {
        let _ = std::fs::remove_file(p);
        bail!("{} does not match the release checksum (got {got}, wanted {})", a.file, a.sha256);
    }
    Ok(())
}

/// Depth left after following `target` from `depth` folders below the
/// extraction root; None when it climbs out of the root or is absolute.
fn lexical_depth(mut depth: usize, target: &Path) -> Option<usize> {
    for c in target.components() {
        match c {
            Component::Normal(_) => depth += 1,
            Component::CurDir => {}
            Component::ParentDir => depth = depth.checked_sub(1)?,
            Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    Some(depth)
}

/// Refuse a .tar.gz that tries to leave the extraction folder: entry paths
/// that are absolute or contain `..`, links pointing outside, and device nodes.
fn check_tar_gz(archive: &Path) -> Result<()> {
    let f = std::fs::File::open(archive).with_context(|| format!("open {}", archive.display()))?;
    let mut t = tar::Archive::new(flate2::read::GzDecoder::new(f));
    for e in t.entries()? {
        let e = e?;
        let path = e.path()?.into_owned();
        if path.components().any(|c| matches!(c, Component::ParentDir | Component::RootDir | Component::Prefix(_))) {
            bail!("unsafe path in archive: {}", path.display());
        }
        use tar::EntryType as T;
        let kind = e.header().entry_type();
        match kind {
            T::Symlink | T::Link => {
                let target = e.link_name()?.map(|l| l.into_owned()).unwrap_or_default();
                // A symlink is resolved from its own folder, a hard link from the root.
                let base = if kind == T::Symlink { path.components().filter(|c| matches!(c, Component::Normal(_))).count().saturating_sub(1) } else { 0 };
                if lexical_depth(base, &target).is_none() {
                    bail!("link in archive points outside it: {} -> {}", path.display(), target.display());
                }
            }
            T::Char | T::Block | T::Fifo => bail!("special file in archive: {}", path.display()),
            _ => {}
        }
    }
    Ok(())
}

/// Unpack a .tar.gz into `dest` after [`check_tar_gz`]; the crate's
/// `extract_archive` then refuses anything that would land outside `dest`.
fn unpack(archive: &Path, dest: &Path) -> Result<()> {
    check_tar_gz(archive)?;
    extract_archive(archive, dest)
}

/// Download the newest CLI package, check its size and SHA-256 against the
/// release file, unpack it under `<engines>/magnitude/<version>/` and drop
/// older copies this app installed. The checksum comes from the same release
/// as the archive (see the module notes).
pub async fn install(s: &Settings, cancel: &CancellationToken, job_id: &str, progress: &ProgressFn) -> Result<MagnitudeInstall> {
    let http = crate::http_client();
    let (art, url) = find_latest(&http, s).await?;

    let dl = s.engines_dir.join("_downloads").join(&art.file);
    let items = [DownloadItem { url, dest: dl.clone(), size: Some(art.size).filter(|n| *n > 0) }];
    download_all(&http, &items, &[], cancel, job_id, progress).await?;
    {
        let (dl, art) = (dl.clone(), art.clone());
        tokio::task::spawn_blocking(move || verify_file(&dl, &art)).await??;
    }
    if cancel.is_cancelled() {
        return Err(crate::download::Cancelled.into());
    }

    let base = root(s);
    let dir = base.join(&art.version);
    let incoming = base.join(format!("{}.incoming", art.version));
    let bin_in = {
        let (dl, incoming) = (dl.clone(), incoming.clone());
        tokio::task::spawn_blocking(move || -> Result<PathBuf> {
            if incoming.exists() {
                std::fs::remove_dir_all(&incoming)?;
            }
            let r = unpack(&dl, &incoming).and_then(|_| find_binary(&incoming, "magnitude").with_context(|| format!("the archive has no {}", exe_name("magnitude"))));
            if r.is_err() {
                let _ = std::fs::remove_dir_all(&incoming);
            }
            r
        })
        .await??
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&bin_in, std::fs::Permissions::from_mode(0o755))?;
    }
    let _ = bin_in;

    if dir.exists() {
        std::fs::remove_dir_all(&dir).context("an older copy of this version is in use; stop Magnitude first")?;
    }
    std::fs::rename(&incoming, &dir)?;
    let bin = find_binary(&dir, "magnitude").context("the executable vanished after unpacking")?;
    let i = MagnitudeInstall { version: Some(art.version.clone()), bin, managed: true };
    std::fs::write(dir.join(MANIFEST), serde_json::to_vec_pretty(&i)?)?;
    let _ = std::fs::remove_file(&dl);

    // Older copies of ours (and leftovers of an interrupted unpack); best effort,
    // since one may still be running.
    for e in std::fs::read_dir(&base).into_iter().flatten().flatten() {
        let p = e.path();
        let stale = p.join(MANIFEST).is_file() || p.extension().is_some_and(|x| x == "incoming");
        if p != dir && p.is_dir() && stale {
            let _ = std::fs::remove_dir_all(&p);
        }
    }
    Ok(i)
}

/// `http://127.0.0.1:10100`
pub fn base_url() -> String {
    format!("http://127.0.0.1:{PORT}")
}

async fn healthy_at(http: &reqwest::Client, base: &str) -> bool {
    match http.get(format!("{base}/health")).timeout(Duration::from_millis(1500)).send().await {
        Ok(r) => r.status().as_u16() == 200,
        Err(_) => false,
    }
}

/// Whether the service answers `GET /health` with 200. Never errors.
pub async fn healthy(http: &reqwest::Client) -> bool {
    healthy_at(http, &base_url()).await
}

/// Model ids from an OpenAI-style `{ "data": [ { "id": ... } ] }` list; empty for anything else.
pub fn parse_models(json: &str) -> Vec<String> {
    let Ok(v) = serde_json::from_str::<serde_json::Value>(json) else { return vec![] };
    v.get("data").and_then(|d| d.as_array()).map(|a| a.iter().filter_map(|m| m.get("id").and_then(|i| i.as_str()).map(str::to_string)).collect()).unwrap_or_default()
}

async fn models_at(http: &reqwest::Client, base: &str) -> Result<Vec<String>> {
    let text = http.get(format!("{base}/inference/v1/models")).timeout(Duration::from_secs(10)).send().await?.error_for_status()?.text().await?;
    Ok(parse_models(&text))
}

/// Models the service offers (`GET /inference/v1/models`).
pub async fn models(http: &reqwest::Client) -> Result<Vec<String>> {
    models_at(http, &base_url()).await
}

fn command(bin: &Path, args: &[&str]) -> tokio::process::Command {
    let mut cmd = tokio::process::Command::new(bin);
    cmd.args(args).stdin(std::process::Stdio::null());
    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    cmd
}

/// `magnitude serve`: runs in the foreground until stopped; the caller owns the child.
pub fn serve_command(bin: &Path) -> tokio::process::Command {
    command(bin, &["serve"])
}

/// `magnitude models stop`: stops the model that is loaded.
pub fn stop_models_command(bin: &Path) -> tokio::process::Command {
    command(bin, &["models", "stop"])
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    const SHA_A: &str = "AA0B2D65B1F5CD2DD98DDB4697DB4775CE079011055FBE223B40BE1CF22D73F0";
    const SHA_B: &str = "e7e9892fdc3bda3150cc05e39f5024843901474b604939201d57c270d4451ebc";

    /// The shape of the real `magnitude-release.json` (cli-only is labelled "desktop").
    fn sample() -> String {
        format!(
            r#"{{ "schemaVersion": 2, "version": "0.3.19", "tag": "@magnitudedev/cli@0.3.19", "acnRevision": 90, "plugins": [],
  "artifacts": [
    {{ "id": "cli-windows-x64-msvc", "kind": "cli", "host": "windows-x64-msvc", "filename": "magnitude-cli-windows-x64-msvc.tar.gz", "bytes": 41598878, "sha256": "{SHA_B}" }},
    {{ "id": "cli-only-darwin-arm64", "kind": "desktop", "host": "darwin-arm64", "filename": "magnitude-cli-only-darwin-arm64.tar.gz", "bytes": 66892754, "sha256": "{SHA_B}" }},
    {{ "id": "cli-only-windows-x64-msvc", "kind": "desktop", "host": "windows-x64-msvc", "filename": "magnitude-cli-only-windows-x64-msvc.tar.gz", "bytes": 95456890, "sha256": "{SHA_A}", "extra": [1, 2] }},
    {{ "id": "icn-base-windows-x64-msvc", "kind": "icn-base", "host": "windows-x64-msvc", "filename": "magnitude-icn-base-windows-x64-msvc.tar.gz", "bytes": 168023820, "sha256": "{SHA_B}", "backend": "cpu" }}
  ] }}"#
        )
    }

    #[test]
    fn host_names() {
        assert_eq!(host_for("windows", "x86_64"), Some("windows-x64-msvc"));
        assert_eq!(host_for("linux", "aarch64"), Some("linux-arm64-gnu"));
        assert_eq!(host_for("macos", "x86_64"), Some("darwin-x64"));
        assert_eq!(host_for("windows", "aarch64"), None);
        assert_eq!(host_for("freebsd", "x86_64"), None);
        let known = ["windows-x64-msvc", "linux-x64-gnu", "linux-arm64-gnu", "darwin-arm64", "darwin-x64"];
        assert!(known.contains(&host_id().expect("a supported development machine")));
    }

    #[test]
    fn release_file_picks_cli_only_for_host() {
        let a = parse_release(&sample(), "windows-x64-msvc").unwrap();
        assert_eq!(
            a,
            Artifact {
                version: "0.3.19".into(),
                tag: "@magnitudedev/cli@0.3.19".into(),
                file: "magnitude-cli-only-windows-x64-msvc.tar.gz".into(),
                sha256: SHA_A.to_lowercase(),
                size: 95456890
            }
        );
        assert_eq!(parse_release(&sample(), "darwin-arm64").unwrap().file, "magnitude-cli-only-darwin-arm64.tar.gz");
        // Present in the file, but not as a cli-only archive.
        assert!(parse_release(&sample(), "linux-x64-gnu").is_none());
    }

    #[test]
    fn release_file_is_read_leniently() {
        // `kind`/`host` missing: the id is enough; version comes from the tag; name is derived.
        let j = format!(r#"{{"tag":"@magnitudedev/cli@1.2.3","artifacts":[{{"id":"cli-only-linux-x64-gnu","sha256":"{SHA_B}"}}]}}"#);
        let a = parse_release(&j, "linux-x64-gnu").unwrap();
        assert_eq!((a.version.as_str(), a.file.as_str(), a.size), ("1.2.3", "magnitude-cli-only-linux-x64-gnu.tar.gz", 0));
        // `kind` and `host` alone, with another id.
        let j = format!(r#"{{"version":"1.2.3","artifacts":[{{"id":"x","kind":"cli-only","host":"darwin-x64","filename":"a.tar.gz","sha256":"{SHA_B}"}}]}}"#);
        assert_eq!(parse_release(&j, "darwin-x64").unwrap().tag, "@magnitudedev/cli@1.2.3");
        // A different host field wins over the id.
        let j = format!(r#"{{"version":"1.2.3","artifacts":[{{"id":"cli-only-darwin-x64","host":"darwin-arm64","sha256":"{SHA_B}"}}]}}"#);
        assert!(parse_release(&j, "darwin-x64").is_none());
    }

    #[test]
    fn release_file_rejects_bad_input() {
        for bad in ["", "not json", "[]", "{}", r#"{"artifacts":"x"}"#, r#"{"version":"1","artifacts":[]}"#] {
            assert!(parse_release(bad, "windows-x64-msvc").is_none(), "{bad}");
        }
        let with = |ver: &str, file: &str, sha: &str| format!(r#"{{"version":"{ver}","artifacts":[{{"id":"cli-only-darwin-x64","filename":"{file}","sha256":"{sha}"}}]}}"#);
        assert!(parse_release(&with("1.0.0", "a.tar.gz", SHA_B), "darwin-x64").is_some());
        assert!(parse_release(&with("1.0.0", "a.tar.gz", "abc"), "darwin-x64").is_none(), "short checksum");
        assert!(parse_release(&with("1.0.0", "a.tar.gz", &"z".repeat(64)), "darwin-x64").is_none(), "non-hex checksum");
        assert!(parse_release(&with("..", "a.tar.gz", SHA_B), "darwin-x64").is_none(), "version as a path");
        assert!(parse_release(&with("1.0.0", "../a.tar.gz", SHA_B), "darwin-x64").is_none(), "file name as a path");
        assert!(parse_release(&with("1.0.0", "a\\\\b.tar.gz", SHA_B), "darwin-x64").is_none());
    }

    #[test]
    fn release_tags_and_usable_releases() {
        assert!(is_cli_tag("@magnitudedev/cli@0.3.19"));
        assert!(is_cli_tag("@magnitudedev/cli@0.3.0-alpha.2"));
        assert!(!is_cli_tag("@magnitudedev/cli@"));
        assert!(!is_cli_tag("cliqa-r3-r0-0.2.17"));
        assert!(!is_cli_tag("@magnitudedev/desktop@1.0.0"));
        assert!(!is_cli_tag("v1.0.0"));
        let rel = |tag: &str, draft: bool, prerelease: bool| GhRelease { tag_name: tag.into(), draft, prerelease, assets: vec![] };
        assert!(rel("@magnitudedev/cli@0.3.19", false, false).usable());
        assert!(!rel("@magnitudedev/cli@0.3.19", true, false).usable());
        assert!(!rel("@magnitudedev/cli@0.3.0-alpha.2", false, true).usable());
        assert!(!rel("cliqa-r3-r0-0.2.17", false, false).usable());
        // GitHub's JSON parses, with unknown fields ignored and missing flags false.
        let r: GhRelease = serde_json::from_str(r#"{"tag_name":"@magnitudedev/cli@0.3.19","name":"x","assets":[{"name":"magnitude-release.json","browser_download_url":"https://e/x","size":5,"id":1}]}"#).unwrap();
        assert!(r.usable() && r.assets[0].name == RELEASE_FILE);
    }

    #[test]
    fn model_list() {
        assert_eq!(parse_models(r#"{"object":"list","data":[{"id":"qwen3","object":"model"},{"id":"gemma"},{"nope":1},{"id":7}]}"#), ["qwen3", "gemma"]);
        assert!(parse_models(r#"{"data":[]}"#).is_empty());
        for bad in ["", "garbage", "[]", "null", r#"{"data":"x"}"#, r#"{"models":[{"id":"a"}]}"#] {
            assert!(parse_models(bad).is_empty(), "{bad}");
        }
    }

    fn found(managed: bool, path: bool) -> (Option<MagnitudeInstall>, Option<PathBuf>) {
        (managed.then(|| MagnitudeInstall { version: Some("0.3.19".into()), bin: "/app/magnitude".into(), managed: true }), path.then(|| PathBuf::from("/usr/bin/magnitude")))
    }

    #[test]
    fn candidate_order() {
        let home = Path::new("/home/u");
        let lad = Path::new("C:/Users/u/AppData/Local");
        let all = |_: &Path| true;
        let none = |_: &Path| false;
        // The app's own copy beats everything.
        let (m, p) = found(true, true);
        let i = pick_installed(m, p, Some(home), Some(lad), false, &all).unwrap();
        assert!(i.managed && i.version.as_deref() == Some("0.3.19"));
        // Then PATH; version is not known and the copy is not ours.
        let (m, p) = found(false, true);
        let i = pick_installed(m, p, Some(home), Some(lad), false, &all).unwrap();
        assert_eq!((i.bin, i.managed, i.version), (PathBuf::from("/usr/bin/magnitude"), false, None));
        // Then the home folder.
        let i = pick_installed(None, None, Some(home), Some(lad), false, &all).unwrap();
        assert_eq!(i.bin, home.join(".magnitude").join("bin").join("magnitude"));
        // Windows: .exe, and the per-user program folder after home.
        let only_lad = |p: &Path| p.starts_with(lad);
        let i = pick_installed(None, None, Some(home), Some(lad), true, &only_lad).unwrap();
        assert_eq!(i.bin, lad.join("Programs").join("Magnitude CLI").join("magnitude.exe"));
        let i = pick_installed(None, None, Some(home), Some(lad), true, &all).unwrap();
        assert_eq!(i.bin, home.join(".magnitude").join("bin").join("magnitude.exe"));
        // LOCALAPPDATA means nothing off Windows; missing files and missing env give None.
        assert!(pick_installed(None, None, None, Some(lad), false, &all).is_none());
        assert!(pick_installed(None, None, Some(home), Some(lad), true, &none).is_none());
        // A PATH hit that is not there is skipped in favour of the next place.
        let only_home = |p: &Path| p.starts_with(home);
        let (m, p) = found(false, true);
        assert!(pick_installed(m, p, Some(home), None, false, &only_home).unwrap().bin.starts_with(home));
    }

    fn artifact(file: &str, data: &[u8], size: u64) -> Artifact {
        Artifact { version: "1.0.0".into(), tag: "t".into(), file: file.into(), sha256: format!("{:x}", Sha256::digest(data)), size }
    }

    #[test]
    fn checksum_and_size_are_checked() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("m.tar.gz");
        std::fs::write(&p, b"payload").unwrap();
        verify_file(&p, &artifact("m.tar.gz", b"payload", 7)).unwrap();
        verify_file(&p, &artifact("m.tar.gz", b"payload", 0)).unwrap();
        assert!(p.exists());
        // Wrong checksum: error, and the file is deleted.
        let e = verify_file(&p, &artifact("m.tar.gz", b"other", 7)).unwrap_err().to_string();
        assert!(e.contains("checksum"), "{e}");
        assert!(!p.exists());
        // Wrong size.
        std::fs::write(&p, b"payload").unwrap();
        assert!(verify_file(&p, &artifact("m.tar.gz", b"payload", 99)).unwrap_err().to_string().contains("bytes"));
        assert!(!p.exists());
    }

    /// A .tar.gz with entries written raw, so names `Builder` would refuse (`../x`) can be made.
    /// Each entry: (name, type byte, data or link target).
    fn raw_tar_gz(entries: &[(&str, u8, &str)]) -> Vec<u8> {
        let mut b = tar::Builder::new(Vec::new());
        for (name, kind, body) in entries {
            let mut h = tar::Header::new_gnu();
            let is_link = matches!(*kind, b'1' | b'2');
            {
                let old = h.as_old_mut();
                old.name[..name.len()].copy_from_slice(name.as_bytes());
                if is_link {
                    old.linkname[..body.len()].copy_from_slice(body.as_bytes());
                }
            }
            h.set_entry_type(tar::EntryType::new(*kind));
            h.set_mode(0o755);
            h.set_size(if is_link { 0 } else { body.len() as u64 });
            h.set_cksum();
            b.append(&h, if is_link { "".as_bytes() } else { body.as_bytes() }).unwrap();
        }
        let mut z = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        z.write_all(&b.into_inner().unwrap()).unwrap();
        z.finish().unwrap()
    }

    fn try_unpack(entries: &[(&str, u8, &str)]) -> (tempfile::TempDir, Result<()>) {
        let d = tempfile::tempdir().unwrap();
        let a = d.path().join("a.tar.gz");
        std::fs::write(&a, raw_tar_gz(entries)).unwrap();
        let r = unpack(&a, &d.path().join("out").join("inner"));
        (d, r)
    }

    #[test]
    fn unpack_finds_the_executable_wherever_it_is() {
        let (d, r) = try_unpack(&[("pkg/", b'5', ""), ("pkg/bin/", b'5', ""), (&format!("pkg/bin/{}", exe_name("magnitude")), b'0', "x"), ("pkg/readme.txt", b'0', "hi")]);
        r.unwrap();
        let bin = find_binary(&d.path().join("out").join("inner"), "magnitude").unwrap();
        assert_eq!(std::fs::read_to_string(bin).unwrap(), "x");
    }

    #[test]
    fn unpack_refuses_entries_that_leave_the_folder() {
        let (d, r) = try_unpack(&[("../evil.txt", b'0', "boom")]);
        assert!(r.unwrap_err().to_string().contains("unsafe path"));
        assert!(!d.path().join("out").join("evil.txt").exists() && !d.path().join("evil.txt").exists());
        let (d, r) = try_unpack(&[("ok.txt", b'0', "a"), ("a/../../evil.txt", b'0', "boom")]);
        assert!(r.is_err());
        assert!(!d.path().join("out").join("evil.txt").exists());
        let (_d, r) = try_unpack(&[("/tmp/evil.txt", b'0', "boom")]);
        assert!(r.is_err());
        // Links may not point outside either (symlink from its own folder, hard link from the root).
        assert!(try_unpack(&[("link", b'2', "../../etc/passwd")]).1.unwrap_err().to_string().contains("outside"));
        assert!(try_unpack(&[("d/link", b'2', "../../x")]).1.is_err());
        assert!(try_unpack(&[("link", b'2', "/etc/passwd")]).1.is_err());
        assert!(try_unpack(&[("hard", b'1', "../x")]).1.is_err());
        // Special files are refused.
        assert!(try_unpack(&[("dev", b'3', "")]).1.is_err());
    }

    #[test]
    fn unpack_allows_links_that_stay_inside() {
        // Creating links needs privileges on some systems, so only the safety scan is run.
        let d = tempfile::tempdir().unwrap();
        let a = d.path().join("a.tar.gz");
        std::fs::write(&a, raw_tar_gz(&[("a/real.txt", b'0', "x"), ("b/link", b'2', "../a/real.txt"), ("hard", b'1', "a/real.txt")])).unwrap();
        check_tar_gz(&a).unwrap();
    }

    #[test]
    fn manifest_roundtrip_and_remove() {
        let d = tempfile::tempdir().unwrap();
        let s = Settings { engines_dir: d.path().join("engines"), ..Settings::default() };
        let v = root(&s).join("0.3.19");
        std::fs::create_dir_all(v.join("bin")).unwrap();
        let bin = v.join("bin").join(exe_name("magnitude"));
        std::fs::write(&bin, "").unwrap();
        let m = MagnitudeInstall { version: Some("0.3.19".into()), bin: bin.clone(), managed: true };
        std::fs::write(v.join(MANIFEST), serde_json::to_vec(&m).unwrap()).unwrap();
        assert_eq!(installed(&s), Some(m.clone()));
        // The manifest points at an old engines folder: the executable is found again in place.
        let moved = MagnitudeInstall { bin: PathBuf::from("/gone/magnitude"), ..m.clone() };
        std::fs::write(v.join(MANIFEST), serde_json::to_vec(&moved).unwrap()).unwrap();
        assert_eq!(installed(&s), Some(m));
        remove(&s).unwrap();
        assert!(!root(&s).exists());
        remove(&s).unwrap();
    }

    #[test]
    fn commands() {
        let strs = |c: &tokio::process::Command| c.as_std().get_args().map(|a| a.to_string_lossy().into_owned()).collect::<Vec<_>>();
        let bin = Path::new("/x/magnitude");
        let c = serve_command(bin);
        assert_eq!(c.as_std().get_program(), bin.as_os_str());
        assert_eq!(strs(&c), ["serve"]);
        assert_eq!(strs(&stop_models_command(bin)), ["models", "stop"]);
        assert_eq!(base_url(), "http://127.0.0.1:10100");
    }

    /// Answers every request on a free local port with `status` and `body`.
    async fn serve_once(status: &'static str, body: &'static str) -> String {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        tokio::spawn(async move {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            while let Ok((mut c, _)) = l.accept().await {
                let mut buf = [0u8; 2048];
                let _ = c.read(&mut buf).await;
                let r = format!("HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
                let _ = c.write_all(r.as_bytes()).await;
            }
        });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn health_and_models_over_http() {
        let http = reqwest::Client::builder().no_proxy().build().unwrap();
        let ok = serve_once("200 OK", r#"{"data":[{"id":"m1"},{"id":"m2"}]}"#).await;
        assert!(healthy_at(&http, &ok).await);
        assert_eq!(models_at(&http, &ok).await.unwrap(), ["m1", "m2"]);
        let bad = serve_once("503 Service Unavailable", "{}").await;
        assert!(!healthy_at(&http, &bad).await);
        assert!(models_at(&http, &bad).await.is_err());
        // Nothing listening: false, not an error.
        let free = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = free.local_addr().unwrap();
        drop(free);
        assert!(!healthy_at(&http, &format!("http://{addr}")).await);
    }

    /// Asks GitHub for the newest release (metadata only, no download):
    /// `cargo test -p openmodel-core magnitude::tests::live_latest -- --ignored --nocapture`.
    #[tokio::test]
    #[ignore]
    async fn live_latest() {
        let a = latest(&crate::http_client(), &Settings::default()).await.unwrap();
        println!("{a:#?}");
        assert!(is_cli_tag(&a.tag) && a.sha256.len() == 64 && a.size > 0);
        assert!(a.file.contains(host_id().unwrap()));
    }
}
