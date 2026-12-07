//! Magnitude (github.com/magnitudedev/magnitude, Apache 2.0): a third-party
//! inference engine that runs as one per-user service on a fixed port and
//! manages its own models. We install its released CLI-only package into
//! Magnitude's own layout (`~/.magnitude/cli/<version>`, `current`, and the
//! `magnitude` command), the same place its official install script uses,
//! start `magnitude serve` when it is not already serving, and talk to its HTTP
//! API. Nothing of Magnitude's code is copied here.
//!
//! About the download check: the archive and its SHA-256 both come from the
//! same GitHub release (`magnitude-release.json`), so the check proves the
//! download arrived intact and is the file the release lists. It does not
//! prove who published it; trust rests on that repository. On Windows the
//! signed files must also carry a valid Authenticode signature from Magnitude.
//! We never run Magnitude's install script and never change PATH, the registry
//! or shell startup files. Only the `cli` folder and the command are ours to
//! write or remove; models, settings and logs in `.magnitude` are left alone.

use crate::config::Settings;
use crate::download::{download_all, DownloadItem};
use crate::engine::{extract_archive, Asset};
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
/// Marker in `<engines>/magnitude` that says this app made the install.
const MARKER: &str = "managed.json";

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
    /// What Magnitude's `current` names; None for a copy found on PATH or when `current` is unreadable.
    pub version: Option<String>,
    /// The `magnitude` command this app runs (Windows: the launcher).
    pub bin: PathBuf,
    /// Installed by this app into Magnitude's CLI folder (so it may update and remove it).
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

/// Where Magnitude's official CLI-only install keeps things on this machine,
/// plus this app's own marker. Built from the environment in one place
/// ([`Layout::from_env`]) so everything below can be tried against a temp dir.
#[derive(Debug, Clone, PartialEq)]
struct Layout {
    /// `<home>/.magnitude/cli`: one folder per version, and `current`.
    cli_root: PathBuf,
    /// What gets run: the launcher in `%LOCALAPPDATA%\Programs\Magnitude CLI`
    /// on Windows, the `<home>/.magnitude/bin/magnitude` link elsewhere.
    command: PathBuf,
    /// The Magnitude desktop app's executable (Windows); it already ships the command.
    desktop_app: Option<PathBuf>,
    /// `<engines>/magnitude/managed.json`: this app made the install.
    marker: PathBuf,
    /// Windows file set and launcher rules instead of the Unix ones.
    windows: bool,
}

impl Layout {
    /// None on Windows without a `local_app_data`, which the command lives under.
    fn new(home: &Path, local_app_data: Option<&Path>, marker_dir: &Path, windows: bool) -> Option<Layout> {
        let magnitude = home.join(".magnitude");
        let (command, desktop_app) = if windows {
            let programs = local_app_data?.join("Programs");
            (programs.join("Magnitude CLI").join("magnitude.exe"), Some(programs.join("Magnitude").join("Magnitude.exe")))
        } else {
            (magnitude.join("bin").join("magnitude"), None)
        };
        Some(Layout { cli_root: magnitude.join("cli"), command, desktop_app, marker: marker_dir.join(MARKER), windows })
    }

    /// The real home folder and `LOCALAPPDATA`; None when they cannot be found.
    fn from_env(s: &Settings) -> Option<Layout> {
        let local = std::env::var_os("LOCALAPPDATA").map(PathBuf::from);
        Layout::new(&home_dir()?, local.as_deref(), &root(s), cfg!(windows))
    }

    fn desktop_present(&self) -> bool {
        self.desktop_app.as_ref().is_some_and(|p| p.is_file())
    }

    /// This app installed it, the command is still there, and the desktop app
    /// has not taken over the command since.
    fn managed(&self) -> bool {
        self.marker.is_file() && self.command.is_file() && !self.desktop_present()
    }
}

/// `<engines>/magnitude`: holds only the marker now. Copies of the previous
/// design (a folder per version) are cleaned up when found.
fn root(s: &Settings) -> PathBuf {
    s.engines_dir.join("magnitude")
}

fn home_dir() -> Option<PathBuf> {
    directories::BaseDirs::new().map(|d| d.home_dir().to_path_buf())
}

fn random_id() -> String {
    uuid::Uuid::new_v4().simple().to_string()
}

/// The refusal for a machine that has the Magnitude desktop app.
fn ensure_no_desktop(l: &Layout) -> Result<()> {
    if l.desktop_present() {
        bail!("the Magnitude desktop app is installed and already provides the magnitude command; this app does not install a second copy");
    }
    Ok(())
}

/// The version `current` names; None when it is missing or unusable.
fn read_current(l: &Layout) -> Option<String> {
    let current = l.cli_root.join("current");
    let v = if l.windows {
        std::fs::read_to_string(&current).ok()?.trim().to_string()
    } else {
        std::fs::read_link(&current).ok()?.to_str()?.to_string()
    };
    safe_component(&v).then_some(v)
}

#[cfg(unix)]
fn symlink(target: &Path, link: &Path) -> std::io::Result<()> {
    std::os::unix::fs::symlink(target, link)
}

#[cfg(not(unix))]
fn symlink(_target: &Path, _link: &Path) -> std::io::Result<()> {
    Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "symbolic links are not used on this system"))
}

/// Point `link` at `target`, replacing what is there in one step: a new link
/// beside it is renamed over it.
fn replace_symlink(target: &Path, link: &Path) -> Result<()> {
    let name = link.file_name().and_then(|n| n.to_str()).context("link path has no file name")?;
    let tmp = link.with_file_name(format!("{name}.new-{}", std::process::id()));
    let _ = std::fs::remove_file(&tmp);
    symlink(target, &tmp).with_context(|| format!("create {}", tmp.display()))?;
    std::fs::rename(&tmp, link).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        anyhow::Error::new(e).context(format!("replace {}", link.display()))
    })
}

/// Make `current` name `version`: a text file on Windows, a link elsewhere.
fn write_current(l: &Layout, version: &str) -> Result<()> {
    let current = l.cli_root.join("current");
    if !l.windows {
        return replace_symlink(Path::new(version), &current);
    }
    let tmp = l.cli_root.join(format!(".current-{}", random_id()));
    std::fs::write(&tmp, format!("{version}\n"))?;
    std::fs::rename(&tmp, &current).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        anyhow::Error::new(e).context("update the current version")
    })
}

/// Delete a file that may be a running program: Windows refuses that, but
/// allows renaming it out of the way first.
fn delete_or_retire(p: &Path) -> Result<()> {
    if std::fs::remove_file(p).is_ok() {
        return Ok(());
    }
    let retired = p.with_file_name(format!("magnitude-retired-{}.exe", random_id()));
    std::fs::rename(p, &retired).with_context(|| format!("remove {}; stop Magnitude first", p.display()))?;
    let _ = std::fs::remove_file(&retired);
    Ok(())
}

/// Put the launcher at `dst` the way Magnitude's installer does: leave an
/// identical one alone, otherwise copy it in beside the old one, move the old
/// one out of the way (a running program cannot be deleted, but can be
/// renamed) and rename the new one into place.
fn install_launcher(src: &Path, dst: &Path) -> Result<()> {
    let dir = dst.parent().context("launcher path has no folder")?;
    std::fs::create_dir_all(dir)?;
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let n = e.file_name().to_string_lossy().into_owned();
        if n.ends_with(".exe") && (n.starts_with("magnitude-incoming-") || n.starts_with("magnitude-retired-")) {
            let _ = std::fs::remove_file(e.path());
        }
    }
    if dst.is_file() && sha256_file(dst).ok() == Some(sha256_file(src)?) {
        return Ok(());
    }
    let incoming = dir.join(format!("magnitude-incoming-{}.exe", random_id()));
    std::fs::copy(src, &incoming).with_context(|| format!("copy the launcher to {}", incoming.display()))?;
    let mut retired = None;
    if dst.exists() {
        let r = dir.join(format!("magnitude-retired-{}.exe", random_id()));
        if let Err(e) = std::fs::rename(dst, &r) {
            let _ = std::fs::remove_file(&incoming);
            return Err(anyhow::Error::new(e).context(format!("replace {}; stop Magnitude first", dst.display())));
        }
        retired = Some(r);
    }
    if let Err(e) = std::fs::rename(&incoming, dst) {
        if let Some(r) = &retired {
            let _ = std::fs::rename(r, dst);
        }
        let _ = std::fs::remove_file(&incoming);
        return Err(anyhow::Error::new(e).context(format!("install {}", dst.display())));
    }
    if let Some(r) = retired {
        let _ = std::fs::remove_file(r);
    }
    Ok(())
}

/// Make the command point at the version in `version_dir`.
fn install_command(l: &Layout, version_dir: &Path) -> Result<()> {
    if l.windows {
        return install_launcher(&version_dir.join("magnitude-launcher.exe"), &l.command);
    }
    std::fs::create_dir_all(l.command.parent().context("command path has no folder")?)?;
    replace_symlink(Path::new("../cli/current/magnitude"), &l.command)
}

/// The files of a CLI-only package: (required, optional). Nothing else may be in it.
fn payload_files(windows: bool) -> (&'static [&'static str], &'static [&'static str]) {
    if windows {
        (&["magnitude.exe", "magnitude-service.exe", "desktop-host.node", "magnitude-launcher.exe", "update-configuration.json", "update-trust.json"], &["LICENSE"])
    } else {
        (&["magnitude", "magnitude-service", "desktop-host.node", "update-configuration.json", "update-trust.json"], &["magnitude-command", "LICENSE"])
    }
}

/// Check an unpacked package holds exactly the files Magnitude's layout
/// expects, all of them regular files at the top level.
fn validate_payload(dir: &Path, windows: bool) -> Result<()> {
    let (required, optional) = payload_files(windows);
    let mut seen: Vec<String> = Vec::new();
    for e in std::fs::read_dir(dir)? {
        let e = e?;
        let name = e.file_name().to_string_lossy().into_owned();
        // symlink_metadata: a link must not pass as a regular file.
        if !std::fs::symlink_metadata(e.path())?.file_type().is_file() {
            bail!("the package has {name}, which is not a regular file");
        }
        if !required.contains(&name.as_str()) && !optional.contains(&name.as_str()) {
            bail!("the package has an unexpected file: {name}");
        }
        seen.push(name);
    }
    let missing: Vec<&str> = required.iter().copied().filter(|r| !seen.iter().any(|n| n == r)).collect();
    if !missing.is_empty() {
        bail!("the package is missing {}", missing.join(", "));
    }
    Ok(())
}

/// Files Magnitude signs on Windows.
const SIGNED_FILES: [&str; 4] = ["magnitude.exe", "magnitude-service.exe", "desktop-host.node", "magnitude-launcher.exe"];
/// The publisher name that must appear in the signer's certificate subject.
const PUBLISHER: &str = "Magnitude AI Inc.";

/// Prints `<file name>|<status>|<signer subject>` per file. The folder and the
/// names arrive through the environment, so no path is built into the script.
const SIGNATURE_SCRIPT: &str = r#"
$ErrorActionPreference = 'Stop'
foreach ($n in $env:OPENMODEL_SIGN_FILES.Split('|')) {
  $s = Get-AuthenticodeSignature -LiteralPath ([System.IO.Path]::Combine($env:OPENMODEL_SIGN_DIR, $n))
  $c = ''
  if ($s.SignerCertificate) { $c = $s.SignerCertificate.Subject }
  '{0}|{1}|{2}' -f $n, $s.Status, $c
}
"#;

/// Judge the output of [`SIGNATURE_SCRIPT`]: every file in `files` needs a line
/// with status `Valid` and a signer subject that names [`PUBLISHER`]. Missing or
/// unreadable lines fail.
fn check_signatures(out: &str, files: &[&str]) -> Result<()> {
    for f in files {
        let line = out.lines().find_map(|l| {
            let mut p = l.trim().splitn(3, '|');
            (p.next()? == *f).then(|| (p.next().unwrap_or("").trim(), p.next().unwrap_or("").trim()))
        });
        let Some((status, subject)) = line else { bail!("no signature result for {f}") };
        if status != "Valid" {
            bail!("{f} is not validly signed (status: {})", status.chars().take(40).collect::<String>());
        }
        if !subject.contains(PUBLISHER) {
            bail!("{f} is not signed by {PUBLISHER} (signer: {})", subject.chars().take(120).collect::<String>());
        }
    }
    Ok(())
}

/// Run PowerShell's `Get-AuthenticodeSignature` over `names` in `dir`. Fails
/// when PowerShell does not run or exits with an error.
fn signature_report(dir: &Path, names: &[&str]) -> Result<String> {
    let mut c = std::process::Command::new("powershell");
    c.args(["-NoProfile", "-NonInteractive", "-Command", SIGNATURE_SCRIPT]).env("OPENMODEL_SIGN_DIR", dir).env("OPENMODEL_SIGN_FILES", names.join("|")).stdin(std::process::Stdio::null());
    // A PowerShell 7 parent leaves a module path Windows PowerShell 5.1 cannot load its modules from.
    c.env_remove("PSModulePath");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let out = c.output().context("run PowerShell to check the signatures")?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        bail!("the signature check did not run: {}", err.lines().find(|l| !l.trim().is_empty()).unwrap_or("PowerShell failed").trim());
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Windows: the four signed files in `dir` carry a valid signature from Magnitude.
fn verify_signatures(dir: &Path) -> Result<()> {
    check_signatures(&signature_report(dir, &SIGNED_FILES)?, &SIGNED_FILES)
}

/// Keep the executable bits and drop anything else special from unpacked files.
#[cfg(unix)]
fn fix_modes(dir: &Path) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    for e in std::fs::read_dir(dir)? {
        let e = e?;
        let mut mode = std::fs::metadata(e.path())?.permissions().mode() & 0o777;
        if matches!(e.file_name().to_str(), Some("magnitude" | "magnitude-service" | "magnitude-command")) {
            mode |= 0o755;
        }
        std::fs::set_permissions(e.path(), std::fs::Permissions::from_mode(mode))?;
    }
    Ok(())
}

#[cfg(not(unix))]
fn fix_modes(_dir: &Path) -> Result<()> {
    Ok(())
}

/// Delete everything in the CLI folder except `current` and the versions in `keep`; best effort.
fn prune(cli_root: &Path, keep: &[&str]) {
    for e in std::fs::read_dir(cli_root).into_iter().flatten().flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if name == "current" || keep.contains(&name.as_str()) {
            continue;
        }
        // DirEntry::file_type does not follow links, so a link is removed as a file.
        let _ = if e.file_type().is_ok_and(|t| t.is_dir()) { std::fs::remove_dir_all(e.path()) } else { std::fs::remove_file(e.path()) };
    }
}

/// Folders of the previous design under `<engines>/magnitude` (a folder per
/// version with a `magnitude.json`, or an unfinished unpack); best effort.
fn remove_old_style(dir: &Path) {
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let p = e.path();
        let old = p.join("magnitude.json").is_file() || p.extension().is_some_and(|x| x == "incoming");
        if p.is_dir() && old {
            let _ = std::fs::remove_dir_all(&p);
        }
    }
}

/// The Magnitude CLI this app can use: the command in the official location
/// for this platform, else `on_path` (a `magnitude` found on PATH). Nothing is run.
fn pick_installed(l: Option<&Layout>, on_path: Option<PathBuf>) -> Option<MagnitudeInstall> {
    if let Some(l) = l.filter(|l| l.command.is_file()) {
        return Some(MagnitudeInstall { version: read_current(l), bin: l.command.clone(), managed: l.managed() });
    }
    on_path.map(|bin| MagnitudeInstall { version: None, bin, managed: false })
}

/// The Magnitude CLI this app can use, if any (see [`pick_installed`] for the order).
pub fn installed(s: &Settings) -> Option<MagnitudeInstall> {
    pick_installed(Layout::from_env(s).as_ref(), which::which("magnitude").ok())
}

/// Undo this app's install: Magnitude's `cli` folder and its command. Only
/// when this app made the install (the marker); everything else in
/// `.magnitude` (models, settings, logs) stays. With the desktop app present
/// the command is its own, so only the marker goes.
fn remove_at(l: &Layout) -> Result<()> {
    if !l.marker.is_file() {
        return Ok(());
    }
    if !l.desktop_present() {
        if l.cli_root.exists() {
            std::fs::remove_dir_all(&l.cli_root).with_context(|| format!("remove {}; stop Magnitude first", l.cli_root.display()))?;
        }
        // symlink_metadata: the Unix command is a link that now points nowhere.
        if std::fs::symlink_metadata(&l.command).is_ok() {
            if l.windows {
                delete_or_retire(&l.command)?;
            } else {
                std::fs::remove_file(&l.command).with_context(|| format!("remove {}", l.command.display()))?;
            }
        }
        if l.windows {
            // Only succeeds when the folder is empty.
            let _ = l.command.parent().map(std::fs::remove_dir);
        }
    }
    if let Some(dir) = l.marker.parent() {
        remove_old_style(dir);
    }
    std::fs::remove_file(&l.marker).with_context(|| format!("remove {}", l.marker.display()))
}

/// Remove what this app installed (see [`remove_at`]). Copies Magnitude or the user installed are left alone.
pub fn remove(s: &Settings) -> Result<()> {
    match Layout::from_env(s) {
        Some(l) => remove_at(&l),
        None => Ok(()),
    }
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

/// Refuse a .tar.gz that tries to leave the extraction folder: entry paths
/// that are absolute or contain `..`, any kind of link, and device nodes. The
/// package is flat files, so a link has no business in it.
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
        match e.header().entry_type() {
            T::Symlink | T::Link => bail!("link in archive: {}", path.display()),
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

/// Install a downloaded package into Magnitude's CLI-only layout, the way its
/// own install script does: unpack to a staging folder, check the files (and
/// `verify`, the signature check) there, move it to `<cli>/<version>`, make
/// `current` name it, install the command, drop older versions except the
/// previous one, and record the marker. PATH and shell files are never touched.
fn place(l: &Layout, archive: &Path, version: &str, verify: &dyn Fn(&Path) -> Result<()>) -> Result<MagnitudeInstall> {
    ensure_no_desktop(l)?;
    if !safe_component(version) || version == "current" {
        bail!("not a usable version: {version}");
    }
    std::fs::create_dir_all(&l.cli_root)?;
    let staging = l.cli_root.join(format!(".staging-{version}"));
    if staging.exists() {
        std::fs::remove_dir_all(&staging)?;
    }
    let checked = unpack(archive, &staging).and_then(|_| validate_payload(&staging, l.windows)).and_then(|_| verify(&staging)).and_then(|_| fix_modes(&staging));
    if let Err(e) = checked {
        let _ = std::fs::remove_dir_all(&staging);
        return Err(e);
    }

    // What `current` names now is the version to keep as a fallback.
    let previous = read_current(l);
    let dir = l.cli_root.join(version);
    if dir.exists() {
        std::fs::remove_dir_all(&dir).context("this version is in use; stop Magnitude first")?;
    }
    std::fs::rename(&staging, &dir)?;
    write_current(l, version)?;
    install_command(l, &dir)?;

    let mut keep = vec![version];
    keep.extend(previous.as_deref());
    prune(&l.cli_root, &keep);
    if let Some(m) = l.marker.parent() {
        std::fs::create_dir_all(m)?;
        remove_old_style(m);
    }
    std::fs::write(&l.marker, serde_json::to_vec_pretty(&serde_json::json!({ "version": version }))?)?;
    Ok(MagnitudeInstall { version: Some(version.to_string()), bin: l.command.clone(), managed: l.managed() })
}

/// Download the newest CLI package, check its size and SHA-256 against the
/// release file and install it into Magnitude's own `.magnitude/cli` layout
/// (see [`place`]). The checksum comes from the same release as the archive
/// (see the module notes). On Windows the signatures of the signed files are
/// checked as well, which does bind the files to their publisher.
pub async fn install(s: &Settings, cancel: &CancellationToken, job_id: &str, progress: &ProgressFn) -> Result<MagnitudeInstall> {
    let layout = Layout::from_env(s).context("cannot find your home folder")?;
    ensure_no_desktop(&layout)?;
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

    let r = {
        let (dl, version) = (dl.clone(), art.version.clone());
        tokio::task::spawn_blocking(move || {
            let signed = |dir: &Path| if layout.windows { verify_signatures(dir) } else { Ok(()) };
            place(&layout, &dl, &version, &signed)
        })
        .await?
    };
    let _ = std::fs::remove_file(&dl);
    r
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

    fn layout(d: &Path, windows: bool) -> Layout {
        Layout::new(&d.join("home"), Some(&d.join("local")), &d.join("engines").join("magnitude"), windows).unwrap()
    }

    /// Write `name` under `dir` with `body`, making folders as needed.
    fn put(dir: &Path, name: &str, body: &str) -> PathBuf {
        let p = dir.join(name);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, body).unwrap();
        p
    }

    #[test]
    fn layout_paths() {
        let l = Layout::new(Path::new("/h"), Some(Path::new("/l")), Path::new("/e/magnitude"), true).unwrap();
        assert_eq!(l.cli_root, Path::new("/h").join(".magnitude").join("cli"));
        assert_eq!(l.command, Path::new("/l").join("Programs").join("Magnitude CLI").join("magnitude.exe"));
        assert_eq!(l.desktop_app, Some(Path::new("/l").join("Programs").join("Magnitude").join("Magnitude.exe")));
        assert_eq!(l.marker, Path::new("/e/magnitude").join("managed.json"));
        let l = Layout::new(Path::new("/h"), None, Path::new("/e/magnitude"), false).unwrap();
        assert_eq!(l.command, Path::new("/h").join(".magnitude").join("bin").join("magnitude"));
        assert!(l.desktop_app.is_none() && !l.desktop_present());
        // Windows needs LOCALAPPDATA.
        assert!(Layout::new(Path::new("/h"), None, Path::new("/e/magnitude"), true).is_none());
    }

    #[test]
    fn payload_validation() {
        for windows in [true, false] {
            let (required, optional) = payload_files(windows);
            let d = tempfile::tempdir().unwrap();
            for n in required {
                put(d.path(), n, "x");
            }
            validate_payload(d.path(), windows).unwrap();
            for n in optional {
                put(d.path(), n, "x");
            }
            validate_payload(d.path(), windows).unwrap();
            // A required file missing: every missing name is listed.
            std::fs::remove_file(d.path().join(required[0])).unwrap();
            std::fs::remove_file(d.path().join(required[1])).unwrap();
            let e = validate_payload(d.path(), windows).unwrap_err().to_string();
            assert!(e.contains("missing") && e.contains(required[0]) && e.contains(required[1]), "{e}");
            put(d.path(), required[0], "x");
            put(d.path(), required[1], "x");
            // Something unexpected: a stray file, then a folder.
            put(d.path(), "extra.txt", "x");
            assert!(validate_payload(d.path(), windows).unwrap_err().to_string().contains("unexpected file: extra.txt"));
            std::fs::remove_file(d.path().join("extra.txt")).unwrap();
            std::fs::create_dir(d.path().join("sub")).unwrap();
            assert!(validate_payload(d.path(), windows).unwrap_err().to_string().contains("not a regular file"));
        }
        // The other platform's set does not pass: names differ (and `magnitude-launcher.exe` is only expected on Windows).
        let d = tempfile::tempdir().unwrap();
        for n in payload_files(false).0 {
            put(d.path(), n, "x");
        }
        assert!(validate_payload(d.path(), true).is_err());
        put(d.path(), "magnitude-launcher.exe", "x");
        assert!(validate_payload(d.path(), false).is_err());
        assert!(validate_payload(&d.path().join("nope"), false).is_err());
    }

    #[test]
    fn current_is_written_replaced_and_read_back() {
        let d = tempfile::tempdir().unwrap();
        let l = layout(d.path(), true);
        std::fs::create_dir_all(&l.cli_root).unwrap();
        assert_eq!(read_current(&l), None);
        write_current(&l, "0.3.19").unwrap();
        assert_eq!(std::fs::read_to_string(l.cli_root.join("current")).unwrap(), "0.3.19\n");
        assert_eq!(read_current(&l).as_deref(), Some("0.3.19"));
        write_current(&l, "0.4.0-alpha.1").unwrap();
        assert_eq!(read_current(&l).as_deref(), Some("0.4.0-alpha.1"));
        // Only `current` is left: the temporary file was renamed over it.
        assert_eq!(std::fs::read_dir(&l.cli_root).unwrap().count(), 1);
        // Content that is not a version is not trusted.
        std::fs::write(l.cli_root.join("current"), "..\\evil\n").unwrap();
        assert_eq!(read_current(&l), None);
    }

    #[cfg(unix)]
    #[test]
    fn current_link_is_written_replaced_and_read_back() {
        let d = tempfile::tempdir().unwrap();
        let l = layout(d.path(), false);
        std::fs::create_dir_all(&l.cli_root).unwrap();
        assert_eq!(read_current(&l), None);
        write_current(&l, "0.3.19").unwrap();
        assert_eq!(std::fs::read_link(l.cli_root.join("current")).unwrap(), Path::new("0.3.19"));
        write_current(&l, "0.4.0").unwrap();
        assert_eq!(read_current(&l).as_deref(), Some("0.4.0"));
        assert_eq!(std::fs::read_dir(&l.cli_root).unwrap().count(), 1);
    }

    fn names(dir: &Path) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        v.sort();
        v
    }

    #[test]
    fn launcher_fresh_identical_and_replaced() {
        let d = tempfile::tempdir().unwrap();
        let src = put(d.path(), "src/magnitude-launcher.exe", "v1");
        let dst = d.path().join("Programs").join("Magnitude CLI").join("magnitude.exe");
        let dir = dst.parent().unwrap().to_path_buf();
        // Fresh: the folder is made, and stale leftovers of earlier runs go.
        put(&dir, "magnitude-incoming-aaa.exe", "old");
        put(&dir, "magnitude-retired-bbb.exe", "old");
        put(&dir, "notes.txt", "mine");
        install_launcher(&src, &dst).unwrap();
        assert_eq!(std::fs::read_to_string(&dst).unwrap(), "v1");
        assert_eq!(names(&dir), ["magnitude.exe", "notes.txt"]);
        // Identical: the file is not touched.
        let before = std::fs::metadata(&dst).unwrap().modified().unwrap();
        install_launcher(&src, &dst).unwrap();
        assert_eq!(std::fs::metadata(&dst).unwrap().modified().unwrap(), before);
        assert_eq!(names(&dir), ["magnitude.exe", "notes.txt"]);
        // Different: replaced, with nothing left over.
        let src2 = put(d.path(), "src2/magnitude-launcher.exe", "v2");
        install_launcher(&src2, &dst).unwrap();
        assert_eq!(std::fs::read_to_string(&dst).unwrap(), "v2");
        assert_eq!(names(&dir), ["magnitude.exe", "notes.txt"]);
    }

    /// A package for `windows` whose file bodies carry `tag`.
    fn make_archive(d: &Path, windows: bool, tag: &str, extra: &[(&str, &str)]) -> PathBuf {
        let (required, optional) = payload_files(windows);
        let mut files: Vec<(String, String)> = required.iter().chain(optional.iter().take(1)).map(|n| (n.to_string(), format!("{n}:{tag}"))).collect();
        files.extend(extra.iter().map(|(n, b)| (n.to_string(), b.to_string())));
        let entries: Vec<(&str, u8, &str)> = files.iter().map(|(n, b)| (n.as_str(), b'0', b.as_str())).collect();
        let p = d.join(format!("{tag}.tar.gz"));
        std::fs::write(&p, raw_tar_gz(&entries)).unwrap();
        p
    }

    fn accept(_: &Path) -> Result<()> {
        Ok(())
    }

    #[test]
    fn place_installs_updates_and_prunes() {
        let d = tempfile::tempdir().unwrap();
        let l = layout(d.path(), true);
        let a1 = make_archive(d.path(), true, "1.0.0", &[]);
        let r = place(&l, &a1, "1.0.0", &accept).unwrap();
        assert_eq!((r.version.as_deref(), r.bin.as_path(), r.managed), (Some("1.0.0"), l.command.as_path(), true));
        assert_eq!(names(&l.cli_root), ["1.0.0", "current"]);
        assert_eq!(std::fs::read_to_string(l.cli_root.join("1.0.0").join("magnitude.exe")).unwrap(), "magnitude.exe:1.0.0");
        assert_eq!(read_current(&l).as_deref(), Some("1.0.0"));
        assert_eq!(std::fs::read_to_string(&l.command).unwrap(), "magnitude-launcher.exe:1.0.0");
        let marker: serde_json::Value = serde_json::from_slice(&std::fs::read(&l.marker).unwrap()).unwrap();
        assert_eq!(marker, serde_json::json!({ "version": "1.0.0" }));
        assert_eq!(pick_installed(Some(&l), None), Some(r));

        // Two more versions: the previous one stays, the one before it goes, and
        // other things in the folder (leftover staging) go with it.
        std::fs::create_dir_all(l.cli_root.join(".staging-junk")).unwrap();
        put(&l.cli_root, ".current-leftover", "x");
        place(&l, &make_archive(d.path(), true, "1.1.0", &[]), "1.1.0", &accept).unwrap();
        assert_eq!(names(&l.cli_root), ["1.0.0", "1.1.0", "current"]);
        place(&l, &make_archive(d.path(), true, "1.2.0", &[]), "1.2.0", &accept).unwrap();
        assert_eq!(names(&l.cli_root), ["1.1.0", "1.2.0", "current"]);
        assert_eq!(read_current(&l).as_deref(), Some("1.2.0"));
        assert_eq!(std::fs::read_to_string(&l.command).unwrap(), "magnitude-launcher.exe:1.2.0");

        // The same version again replaces its folder; the previous version is then
        // the one `current` already named, so the older fallback goes.
        place(&l, &make_archive(d.path(), true, "1.2.0", &[("LICENSE", "changed")]), "1.2.0", &accept).unwrap();
        assert_eq!(names(&l.cli_root), ["1.2.0", "current"]);
        assert_eq!(std::fs::read_to_string(l.cli_root.join("1.2.0").join("LICENSE")).unwrap(), "changed");
    }

    #[test]
    fn place_cleans_stale_staging_and_old_style_copies() {
        let d = tempfile::tempdir().unwrap();
        let l = layout(d.path(), true);
        put(&l.cli_root, ".staging-1.0.0/junk.txt", "x");
        let old = l.marker.parent().unwrap().to_path_buf();
        put(&old, "0.3.0/magnitude.json", "{}");
        put(&old, "0.3.1.incoming/x", "x");
        put(&old, "keepme/readme.txt", "x");
        place(&l, &make_archive(d.path(), true, "1.0.0", &[]), "1.0.0", &accept).unwrap();
        assert_eq!(names(&l.cli_root), ["1.0.0", "current"]);
        assert_eq!(names(&old), ["keepme", "managed.json"]);
    }

    #[test]
    fn place_changes_nothing_when_the_package_or_signature_is_bad() {
        let d = tempfile::tempdir().unwrap();
        let l = layout(d.path(), true);
        place(&l, &make_archive(d.path(), true, "1.0.0", &[]), "1.0.0", &accept).unwrap();
        let state = |l: &Layout| (names(&l.cli_root), std::fs::read_to_string(&l.command).unwrap(), read_current(l));
        let before = state(&l);

        // Failing signature check: it saw the unpacked files, and nothing stays behind.
        let saw = std::cell::Cell::new(false);
        let deny = |dir: &Path| -> Result<()> {
            saw.set(dir.join("magnitude-launcher.exe").is_file());
            bail!("bad signature")
        };
        let e = place(&l, &make_archive(d.path(), true, "2.0.0", &[]), "2.0.0", &deny).unwrap_err().to_string();
        assert_eq!(e, "bad signature");
        assert!(saw.get());
        assert_eq!(state(&l), before);

        // An extra file, a missing file, a folder entry and a link entry.
        let extra = make_archive(d.path(), true, "3.0.0", &[("surprise.dll", "x")]);
        assert!(place(&l, &extra, "3.0.0", &accept).unwrap_err().to_string().contains("unexpected"));
        let (required, _) = payload_files(true);
        let entries: Vec<(&str, u8, &str)> = required.iter().skip(1).map(|n| (*n, b'0', "x")).collect();
        let missing = d.path().join("missing.tar.gz");
        std::fs::write(&missing, raw_tar_gz(&entries)).unwrap();
        assert!(place(&l, &missing, "4.0.0", &accept).unwrap_err().to_string().contains("missing"));
        let nested = d.path().join("nested.tar.gz");
        std::fs::write(&nested, raw_tar_gz(&[("pkg/", b'5', ""), ("pkg/magnitude.exe", b'0', "x")])).unwrap();
        assert!(place(&l, &nested, "5.0.0", &accept).is_err());
        let linked = d.path().join("linked.tar.gz");
        std::fs::write(&linked, raw_tar_gz(&[("magnitude.exe", b'2', "magnitude-service.exe")])).unwrap();
        assert!(place(&l, &linked, "6.0.0", &accept).unwrap_err().to_string().contains("link"));
        // A version that is not a plain name.
        assert!(place(&l, &extra, "../x", &accept).is_err());
        assert!(place(&l, &extra, "current", &accept).is_err());
        assert_eq!(state(&l), before);
    }

    #[cfg(unix)]
    #[test]
    fn place_installs_with_links_on_unix() {
        use std::os::unix::fs::PermissionsExt;
        let d = tempfile::tempdir().unwrap();
        let l = layout(d.path(), false);
        place(&l, &make_archive(d.path(), false, "1.0.0", &[]), "1.0.0", &accept).unwrap();
        assert_eq!(std::fs::read_link(l.cli_root.join("current")).unwrap(), Path::new("1.0.0"));
        assert_eq!(std::fs::read_link(&l.command).unwrap(), Path::new("../cli/current/magnitude"));
        // The relative link resolves through `current` to the file in the version folder.
        assert_eq!(std::fs::read_to_string(&l.command).unwrap(), "magnitude:1.0.0");
        assert!(std::fs::metadata(l.cli_root.join("1.0.0").join("magnitude")).unwrap().permissions().mode() & 0o111 != 0);
        place(&l, &make_archive(d.path(), false, "1.1.0", &[]), "1.1.0", &accept).unwrap();
        assert_eq!(std::fs::read_to_string(&l.command).unwrap(), "magnitude:1.1.0");
        assert_eq!(read_current(&l).as_deref(), Some("1.1.0"));
        assert_eq!(names(&l.cli_root), ["1.0.0", "1.1.0", "current"]);
        assert!(l.managed());
        // Removing drops the link even though it dangles once `cli` is gone.
        put(&d.path().join("home"), ".magnitude/models/m.gguf", "m");
        remove_at(&l).unwrap();
        assert!(!l.cli_root.exists() && std::fs::symlink_metadata(&l.command).is_err() && !l.marker.exists());
        assert!(d.path().join("home/.magnitude/models/m.gguf").is_file());
    }

    #[test]
    fn desktop_app_blocks_install_and_remove_keeps_everything_but_the_marker() {
        let d = tempfile::tempdir().unwrap();
        let l = layout(d.path(), true);
        put(d.path(), "local/Programs/Magnitude/Magnitude.exe", "desktop");
        // Install is refused before anything is created.
        let a = make_archive(d.path(), true, "1.0.0", &[]);
        let e = place(&l, &a, "1.0.0", &accept).unwrap_err().to_string();
        assert!(e.contains("desktop app"), "{e}");
        assert!(!l.cli_root.exists() && !l.command.exists() && !l.marker.exists());
        // Something from an earlier install of ours: not managed now, and remove only drops the marker.
        put(&l.cli_root, "0.9.0/magnitude.exe", "x");
        put(&l.cli_root, "current", "0.9.0\n");
        put(l.command.parent().unwrap(), "magnitude.exe", "launcher");
        put(l.marker.parent().unwrap(), "managed.json", "{}");
        assert!(!l.managed());
        remove_at(&l).unwrap();
        assert!(!l.marker.exists());
        assert!(l.cli_root.join("0.9.0").join("magnitude.exe").is_file() && l.cli_root.join("current").is_file() && l.command.is_file());
        assert!(d.path().join("local/Programs/Magnitude/Magnitude.exe").is_file());
    }

    #[test]
    fn remove_deletes_ours_and_keeps_the_rest() {
        let d = tempfile::tempdir().unwrap();
        let l = layout(d.path(), true);
        place(&l, &make_archive(d.path(), true, "1.0.0", &[]), "1.0.0", &accept).unwrap();
        let magnitude = d.path().join("home").join(".magnitude");
        put(&magnitude, "models/m.gguf", "model");
        put(&magnitude, "config.json", "{}");
        put(&magnitude, "logs/a.log", "log");
        put(l.marker.parent().unwrap(), "0.3.0/magnitude.json", "{}");
        let other = put(d.path(), "local/Programs/Other/other.exe", "other");
        assert!(l.managed());
        remove_at(&l).unwrap();
        assert!(!l.cli_root.exists() && !l.command.exists() && !l.marker.exists());
        // The `Magnitude CLI` folder went because it was empty; the previous design's copy went too.
        assert!(!l.command.parent().unwrap().exists());
        assert!(!l.marker.parent().unwrap().join("0.3.0").exists());
        assert_eq!(names(&magnitude), ["config.json", "logs", "models"]);
        assert!(other.is_file() && magnitude.join("models").join("m.gguf").is_file());
        // Nothing left to do the second time.
        remove_at(&l).unwrap();
    }

    #[test]
    fn remove_without_marker_does_nothing_and_keeps_a_non_empty_command_folder() {
        let d = tempfile::tempdir().unwrap();
        let l = layout(d.path(), true);
        put(&l.cli_root, "1.0.0/magnitude.exe", "x");
        put(l.command.parent().unwrap(), "magnitude.exe", "launcher");
        // Not ours: untouched.
        remove_at(&l).unwrap();
        assert!(l.cli_root.join("1.0.0").is_dir() && l.command.is_file());
        // Ours, with another file in the command's folder: the folder stays.
        put(l.marker.parent().unwrap(), "managed.json", "{}");
        put(l.command.parent().unwrap(), "notes.txt", "mine");
        remove_at(&l).unwrap();
        assert!(!l.command.exists() && l.command.parent().unwrap().join("notes.txt").is_file());
    }

    #[test]
    fn managed_needs_marker_command_and_no_desktop_app() {
        let d = tempfile::tempdir().unwrap();
        let l = layout(d.path(), true);
        assert!(!l.managed());
        put(l.marker.parent().unwrap(), "managed.json", "{}");
        assert!(!l.managed(), "no command");
        put(l.command.parent().unwrap(), "magnitude.exe", "x");
        assert!(l.managed());
        let desktop = put(d.path(), "local/Programs/Magnitude/Magnitude.exe", "x");
        assert!(!l.managed(), "desktop app present");
        std::fs::remove_file(desktop).unwrap();
        std::fs::remove_file(&l.marker).unwrap();
        assert!(!l.managed(), "no marker");
    }

    #[test]
    fn installed_order() {
        let d = tempfile::tempdir().unwrap();
        let l = layout(d.path(), true);
        let on_path = PathBuf::from("/usr/bin/magnitude");
        // Nothing anywhere.
        assert_eq!(pick_installed(Some(&l), None), None);
        assert_eq!(pick_installed(None, None), None);
        // Only PATH: version unknown, not ours.
        let i = pick_installed(Some(&l), Some(on_path.clone())).unwrap();
        assert_eq!((i.bin.as_path(), i.managed, i.version.as_deref()), (on_path.as_path(), false, None));
        assert_eq!(pick_installed(None, Some(on_path.clone())).unwrap().bin, on_path);
        // The official location beats PATH; without the marker it is not ours, but the version is read.
        put(l.command.parent().unwrap(), "magnitude.exe", "x");
        put(&l.cli_root, "current", "0.3.19\n");
        let i = pick_installed(Some(&l), Some(on_path.clone())).unwrap();
        assert_eq!((i.bin.as_path(), i.managed, i.version.as_deref()), (l.command.as_path(), false, Some("0.3.19")));
        // With the marker it is ours.
        put(l.marker.parent().unwrap(), "managed.json", "{}");
        assert!(pick_installed(Some(&l), Some(on_path.clone())).unwrap().managed);
        // A command that is a folder, not a file, does not count.
        let d2 = tempfile::tempdir().unwrap();
        let l2 = layout(d2.path(), false);
        std::fs::create_dir_all(&l2.command).unwrap();
        assert_eq!(pick_installed(Some(&l2), None), None);
    }

    #[test]
    fn signature_output_is_judged() {
        let files = ["magnitude.exe", "desktop-host.node"];
        let ok = "magnitude.exe|Valid|CN=Magnitude AI Inc., O=Magnitude AI Inc., L=SF, C=US\r\ndesktop-host.node|Valid|CN=\"Magnitude AI Inc.\", C=US\r\n";
        check_signatures(ok, &files).unwrap();
        // Only the listed files matter, and order does not.
        check_signatures("x.dll|NotSigned|\ndesktop-host.node|Valid|CN=Magnitude AI Inc.\nmagnitude.exe|Valid|CN=Magnitude AI Inc.", &files).unwrap();
        // Valid, but someone else's certificate.
        let e = check_signatures("magnitude.exe|Valid|CN=Magnitude AI Inc.\ndesktop-host.node|Valid|CN=Somebody Else Ltd", &files).unwrap_err().to_string();
        assert!(e.contains("desktop-host.node") && e.contains("not signed by"), "{e}");
        // Not signed, altered, or not trusted.
        for status in ["NotSigned", "HashMismatch", "UnknownError", "NotTrusted", "valid", ""] {
            let out = format!("magnitude.exe|Valid|CN=Magnitude AI Inc.\ndesktop-host.node|{status}|CN=Magnitude AI Inc.");
            let e = check_signatures(&out, &files).unwrap_err().to_string();
            assert!(e.contains("not validly signed"), "{status}: {e}");
        }
        // A file without a line, a line without a subject, and plain garbage all fail.
        assert!(check_signatures("magnitude.exe|Valid|CN=Magnitude AI Inc.", &files).unwrap_err().to_string().contains("no signature result"));
        assert!(check_signatures("magnitude.exe|Valid\ndesktop-host.node|Valid|CN=Magnitude AI Inc.", &files).is_err());
        for bad in ["", "garbage", "\n\n", "|||", "Valid|Magnitude AI Inc.", "magnitude.exe Valid CN=Magnitude AI Inc."] {
            assert!(check_signatures(bad, &files).is_err(), "{bad:?}");
        }
        assert!(check_signatures("", &[]).is_ok());
    }

    /// Runs the real PowerShell script on files that are not signed (no download of Magnitude):
    /// `cargo test -p openmodel-core magnitude::tests::live_signature_check -- --ignored --nocapture`.
    #[cfg(windows)]
    #[test]
    #[ignore]
    fn live_signature_check() {
        let d = tempfile::tempdir().unwrap();
        let exe = std::env::current_exe().unwrap();
        for n in SIGNED_FILES {
            std::fs::copy(&exe, d.path().join(n)).unwrap();
        }
        let out = signature_report(d.path(), &SIGNED_FILES).unwrap();
        println!("{out}");
        assert_eq!(out.lines().filter(|l| l.contains('|')).count(), 4);
        let e = verify_signatures(d.path()).unwrap_err().to_string();
        assert!(e.contains("not validly signed"), "{e}");
        // A file that is not there makes the script fail instead of passing.
        std::fs::remove_file(d.path().join("desktop-host.node")).unwrap();
        assert!(signature_report(d.path(), &SIGNED_FILES).is_err());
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
    fn unpack_writes_flat_files() {
        let (d, r) = try_unpack(&[("a.txt", b'0', "x"), ("./b.txt", b'0', "y")]);
        r.unwrap();
        let out = d.path().join("out").join("inner");
        assert_eq!(std::fs::read_to_string(out.join("a.txt")).unwrap(), "x");
        assert_eq!(std::fs::read_to_string(out.join("b.txt")).unwrap(), "y");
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
        // Links are refused, wherever they point.
        assert!(try_unpack(&[("link", b'2', "../../etc/passwd")]).1.unwrap_err().to_string().contains("link"));
        assert!(try_unpack(&[("d/link", b'2', "../../x")]).1.is_err());
        assert!(try_unpack(&[("link", b'2', "/etc/passwd")]).1.is_err());
        assert!(try_unpack(&[("hard", b'1', "../x")]).1.is_err());
        // Special files are refused.
        assert!(try_unpack(&[("dev", b'3', "")]).1.is_err());
    }

    #[test]
    fn unpack_refuses_links_even_inside_the_folder() {
        let (d, r) = try_unpack(&[("a/real.txt", b'0', "x"), ("b/link", b'2', "../a/real.txt")]);
        assert!(r.unwrap_err().to_string().contains("link in archive"));
        assert!(!d.path().join("out").join("inner").join("b").join("link").exists());
        assert!(try_unpack(&[("a/real.txt", b'0', "x"), ("hard", b'1', "a/real.txt")]).1.is_err());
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
