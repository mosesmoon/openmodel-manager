//! The OpenAI API clients connect to.
//!
//! This gateway always answers on the server port (and on the chosen network
//! cards); model servers run behind it on 127.0.0.1 and the next free ports.
//! It also answers the routes agents probe that llama-server lacks, such as
//! `GET /v1/models/{id}`.
//!
//! With "keep the API on" (JIT), `GET /v1/models` lists every downloaded
//! model and a call naming one that is not running loads it first. A second
//! model stays loaded next to the first only when the GPU has room for it;
//! otherwise the loaded models are stopped before the new one starts.
//! Without JIT, calls go to whatever model runs.

use super::*;
use axum::body::{Body, Bytes};
use axum::extract::State as AxState;
use axum::http::{header, HeaderMap, Method, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use std::net::IpAddr;
use tokio::task::JoinHandle;

pub struct Jit {
    restarting: tokio::sync::Mutex<()>,
    listeners: Mutex<Vec<JoinHandle<()>>>,
    status: Mutex<JitStatus>,
    /// One model load at a time.
    loading: tokio::sync::Mutex<()>,
    /// Models loaded beside the main one (`AppState::llm`), oldest first.
    extra: Mutex<Vec<Extra>>,
    /// Magnitude's model list and when it was asked; see `magnitude_models`.
    magnitude_seen: Mutex<Option<(std::time::Instant, Vec<String>)>>,
}

struct Extra {
    path: PathBuf,
    server: ManagedServer,
}

#[derive(Clone, Default, Serialize)]
pub struct JitStatus {
    running: bool,
    port: u16,
    urls: Vec<String>,
    /// Why an address is not open (yet).
    error: Option<String>,
}

#[derive(Serialize)]
pub struct JitLoaded {
    name: String,
    port: u16,
}

impl Default for Jit {
    fn default() -> Self {
        Jit { restarting: tokio::sync::Mutex::new(()), listeners: Mutex::new(vec![]), status: Mutex::new(JitStatus::default()), loading: tokio::sync::Mutex::new(()), extra: Mutex::new(vec![]), magnitude_seen: Mutex::new(None) }
    }
}

/// Addresses model servers open themselves: none, the gateway does it.
pub fn server_exposure(_s: &Settings) -> Vec<IpAddr> {
    vec![]
}

/// (Re)start the gateway from the current settings.
pub async fn restart(app: AppHandle) {
    let state = app.state::<AppState>();
    let _one = state.jit.restarting.lock().await;
    let old: Vec<JoinHandle<()>> = state.jit.listeners.lock().unwrap().drain(..).collect();
    for h in old {
        h.abort();
        let _ = h.await;
    }
    let s = state.settings();
    if !s.jit_api {
        stop_extra(&state).await;
    }
    *state.jit.status.lock().unwrap() = JitStatus { port: s.server_port, ..Default::default() };
    let router = Router::new().route("/health", get(|| async { "ok" })).route("/v1", get(models))
        .route("/v1/models", get(models))
        .route("/v1/models/{id}", get(model))
        .route("/props", get(props))
        .route("/v1/props", get(props))
        .fallback(call).with_state(app.clone());
    let ips: Vec<IpAddr> = std::iter::once(IpAddr::from([127, 0, 0, 1])).chain(s.exposed_ips()).collect();
    let port = s.server_port;
    let handles = ips
        .into_iter()
        .map(|ip| {
            let r = router.clone();
            let app = app.clone();
            // A model started before the gateway may still hold the port:
            // keep trying until it is stopped.
            tokio::spawn(async move {
                let url = format!("http://{ip}:{port}/v1");
                loop {
                    match tokio::net::TcpListener::bind((ip, port)).await {
                        Ok(l) => {
                            set_open(&app, &url, None);
                            let _ = axum::serve(l, r).await;
                            return;
                        }
                        Err(e) => set_open(&app, &url, Some(format!("{ip}:{port}: {e}"))),
                    }
                    tokio::time::sleep(Duration::from_secs(2)).await;
                }
            })
        })
        .collect();
    *state.jit.listeners.lock().unwrap() = handles;
}

fn set_open(app: &AppHandle, url: &str, error: Option<String>) {
    let state = app.state::<AppState>();
    let mut st = state.jit.status.lock().unwrap();
    match error {
        None => {
            if !st.urls.iter().any(|u| u == url) {
                st.urls.push(url.to_string());
            }
            st.running = true;
            st.error = None;
        }
        Some(e) => st.error = Some(e),
    }
}

pub fn status(state: &AppState) -> JitStatus {
    state.jit.status.lock().unwrap().clone()
}

/// Models loaded beside the main one.
pub fn loaded(state: &AppState) -> Vec<JitLoaded> {
    state
        .jit
        .extra
        .lock()
        .unwrap()
        .iter()
        .map(|x| JitLoaded { name: model_name(&x.path), port: x.server.status().port })
        .collect()
}

pub async fn stop_extra(state: &AppState) {
    let all: Vec<Extra> = state.jit.extra.lock().unwrap().drain(..).collect();
    for x in all {
        x.server.stop().await;
    }
}

/// The id a model goes by in `/v1/models`: its file name without the
/// `.gguf` or split suffix (as the Models page shows it).
fn model_name(p: &Path) -> String {
    let n = p.file_name().map(|f| f.to_string_lossy().to_string()).unwrap_or_else(|| p.display().to_string());
    match gguf::split_parts(&n) {
        Some((stem, _, _)) => stem.to_string(),
        None => n.trim_end_matches(".gguf").trim_end_matches(".GGUF").to_string(),
    }
}

fn oai_error(code: StatusCode, message: impl Into<String>) -> Response {
    (code, Json(json!({"error": {"message": message.into(), "type": "invalid_request_error"}}))).into_response()
}

fn authorized(s: &Settings, headers: &HeaderMap) -> bool {
    let Some(key) = s.server_key() else { return true };
    let sent = headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()).and_then(|v| v.strip_prefix("Bearer ")).map(str::trim);
    sent == Some(key.as_str())
}

/// `GET /v1/models`, also answered on `GET /v1`.
async fn models(AxState(app): AxState<AppHandle>, headers: HeaderMap) -> Response {
    let state = app.state::<AppState>();
    if !authorized(&state.settings(), &headers) {
        return oai_error(StatusCode::UNAUTHORIZED, "invalid API key");
    }
    let own = model_ids(&state);
    let mut data: Vec<Value> = own.iter().cloned().map(|id| model_obj(id, "openmodel")).collect();
    // Our own models win a name clash, so a clash is listed once.
    data.extend(magnitude_models(&state).await.into_iter().filter(|m| !own.iter().any(|o| o.eq_ignore_ascii_case(m))).map(|id| model_obj(id, "magnitude")));
    Json(json!({"object": "list", "data": data})).into_response()
}

fn model_obj(id: String, owner: &str) -> Value {
    json!({"id": id, "object": "model", "created": 0, "owned_by": owner})
}

/// Model ids of a running Magnitude; empty when it is not running. The
/// answer is kept for a few seconds: every gateway call asks, and on Windows
/// a refused connection to a closed local port takes a second or two, which
/// would otherwise be added to each request while Magnitude is not running.
async fn magnitude_models(state: &AppState) -> Vec<String> {
    const KEEP: Duration = Duration::from_secs(5);
    if let Some((at, ids)) = state.jit.magnitude_seen.lock().unwrap().as_ref() {
        if at.elapsed() < KEEP {
            return ids.clone();
        }
    }
    let ids = tokio::time::timeout(Duration::from_millis(1500), magnitude::models(&state.local_http)).await.ok().and_then(|r| r.ok()).unwrap_or_default();
    *state.jit.magnitude_seen.lock().unwrap() = Some((std::time::Instant::now(), ids.clone()));
    ids
}

/// Where a request for Magnitude goes: its OpenAI API lives under `/inference`.
/// `/v1/chat/completions?x=1` becomes `<base>/inference/v1/chat/completions?x=1`.
fn magnitude_url(base: &str, path_and_query: &str) -> Option<String> {
    let rest = path_and_query.strip_prefix("/v1/")?;
    Some(format!("{}/inference/v1/{rest}", base.trim_end_matches('/')))
}

/// With JIT every downloaded model, otherwise the ones running.
fn model_ids(state: &AppState) -> Vec<String> {
    let s = state.settings();
    let mut ids: Vec<String> = if s.jit_api { library::list(&s.models_dir, &data_dir()).into_iter().map(|m| m.name).collect() } else { vec![] };
    for x in state.jit.extra.lock().unwrap().iter() {
        let name = model_name(&x.path);
        if !ids.contains(&name) {
            ids.push(name);
        }
    }
    let st = state.llm.status();
    if let (ServerState::Ready, Some(m)) = (st.state, st.model.as_ref()) {
        let name = model_name(m);
        if !ids.contains(&name) {
            ids.push(name);
        }
    }
    ids
}

/// `GET /v1/models/{id}`: agents check the model they were given exists.
async fn model(AxState(app): AxState<AppHandle>, axum::extract::Path(id): axum::extract::Path<String>, headers: HeaderMap) -> Response {
    let state = app.state::<AppState>();
    if !authorized(&state.settings(), &headers) {
        return oai_error(StatusCode::UNAUTHORIZED, "invalid API key");
    }
    if let Some(m) = model_ids(&state).into_iter().find(|m| m.eq_ignore_ascii_case(id.trim())) {
        return Json(model_obj(m, "openmodel")).into_response();
    }
    match magnitude_models(&state).await.into_iter().find(|m| m.eq_ignore_ascii_case(id.trim())) {
        Some(m) => Json(model_obj(m, "magnitude")).into_response(),
        None => oai_error(StatusCode::NOT_FOUND, format!("model \"{id}\" not found (see GET /v1/models)")),
    }
}

/// llama.cpp's `/props` (context size and so on) of the running model.
async fn props(AxState(app): AxState<AppHandle>, method: Method, uri: Uri, headers: HeaderMap) -> Response {
    let state = app.state::<AppState>();
    if !authorized(&state.settings(), &headers) {
        return oai_error(StatusCode::UNAUTHORIZED, "invalid API key");
    }
    let st = state.llm.status();
    if st.state != ServerState::Ready {
        return oai_error(StatusCode::NOT_FOUND, "no model is running");
    }
    forward(&state, method, &uri, &headers, Bytes::new(), st.port).await
}

/// Port of a running server for `wanted` (a model name or path), if any.
fn running_port(state: &AppState, wanted: &str) -> Option<u16> {
    let st = state.llm.status();
    if st.state == ServerState::Ready && st.model.as_deref().is_some_and(|m| matches(m, wanted)) {
        return Some(st.port);
    }
    state.jit.extra.lock().unwrap().iter().find(|x| matches(&x.path, wanted) && x.server.status().state == ServerState::Ready).map(|x| x.server.status().port)
}

fn matches(path: &Path, wanted: &str) -> bool {
    let w = wanted.trim();
    w.eq_ignore_ascii_case(&model_name(path)) || Path::new(w) == path || path.file_name().is_some_and(|f| f.to_string_lossy().eq_ignore_ascii_case(w))
}

async fn call(AxState(app): AxState<AppHandle>, method: Method, uri: Uri, headers: HeaderMap, body: Bytes) -> Response {
    let state = app.state::<AppState>();
    let s = state.settings();
    if !uri.path().starts_with("/v1/") {
        return oai_error(StatusCode::NOT_FOUND, "not found");
    }
    if !authorized(&s, &headers) {
        return oai_error(StatusCode::UNAUTHORIZED, "invalid API key");
    }
    let wanted = serde_json::from_slice::<Value>(&body).ok().and_then(|v| v.get("model").and_then(Value::as_str).map(String::from)).unwrap_or_default();
    if let Some(url) = magnitude_target(&state, &s, wanted.trim(), &uri).await {
        release_own_models(&state).await;
        return send(&state.local_http, method, url, &headers, body, true).await;
    }
    let port = if !s.jit_api || wanted.trim().is_empty() {
        // No model named: whatever runs now.
        let st = state.llm.status();
        match st.state {
            ServerState::Ready => st.port,
            _ if s.jit_api => return oai_error(StatusCode::BAD_REQUEST, "no model is loaded; name one in \"model\" (see GET /v1/models)"),
            _ => return oai_error(StatusCode::SERVICE_UNAVAILABLE, "no model is running; start one on the Run page, or turn on \"Keep the API on (JIT)\""),
        }
    } else if let Some(p) = running_port(&state, &wanted) {
        p
    } else {
        match load(&state, &wanted).await {
            Ok(p) => p,
            Err(e) => return oai_error(StatusCode::BAD_REQUEST, e),
        }
    };
    forward(&state, method, &uri, &headers, body, port).await
}

/// The Magnitude URL for a request whose `model` is one Magnitude serves, or
/// None when it goes to this app's own models: no model named, Magnitude not
/// running, a model it does not list, or a name this app's models also use.
async fn magnitude_target(state: &AppState, s: &Settings, wanted: &str, uri: &Uri) -> Option<String> {
    if wanted.is_empty() {
        return None;
    }
    // This app's models win a name clash, and are checked first: no network needed.
    let own = running_port(state, wanted).is_some() || library::list(&s.models_dir, &data_dir()).iter().any(|m| matches(&m.path, wanted));
    if own || !magnitude_models(state).await.iter().any(|m| m == wanted) {
        return None;
    }
    magnitude_url(&magnitude::base_url(), uri.path_and_query()?.as_str())
}

/// Unload this app's models so both engines do not hold the GPU at once.
async fn release_own_models(state: &AppState) {
    let _one = state.jit.loading.lock().await;
    stop_extra(state).await;
    if matches!(state.llm.status().state, ServerState::Ready | ServerState::Starting) {
        state.llm.stop().await;
    }
}

/// The other half of the hand-over: before one of this app's models loads,
/// ask a running Magnitude to unload its model. Best effort and bounded; a
/// failure never holds the request back.
async fn release_magnitude(state: &AppState) {
    if !magnitude::healthy(&state.local_http).await {
        return;
    }
    let Some(i) = magnitude::installed(&state.settings()) else { return };
    let mut cmd = magnitude::stop_models_command(&i.bin);
    cmd.stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).kill_on_drop(true);
    let _ = tokio::time::timeout(Duration::from_secs(5), cmd.status()).await;
}

/// Load `wanted`, keeping what is loaded when the GPU has room for both.
async fn load(state: &AppState, wanted: &str) -> Res<u16> {
    let _one = state.jit.loading.lock().await;
    if let Some(p) = running_port(state, wanted) {
        return Ok(p); // another request loaded it meanwhile
    }
    let s = state.settings();
    let model = library::list(&s.models_dir, &data_dir())
        .into_iter()
        .find(|m| matches(&m.path, wanted))
        .ok_or_else(|| format!("model \"{wanted}\" is not downloaded (see GET /v1/models)"))?;
    release_magnitude(state).await;
    let opts = RunOptions { path: model.path.clone(), ctx: None, custom_args: None, vision: true, engine: None };
    let machine = state.machine().await;

    let main_busy = matches!(state.llm.status().state, ServerState::Ready | ServerState::Starting);
    if !main_busy {
        stop_extra(state).await;
        launch_llama(state, &state.llm, &opts, machine).await?;
        return Ok(state.llm.status().port);
    }
    // Something is loaded: keep it only if the new model fits beside it. The
    // counter that decides is the one of the GPU planning uses (a laptop's
    // iGPU may be listed first); unified memory is judged by free RAM. Without
    // a match nothing is known, so the loaded models are unloaded first.
    let (shape, _, mmproj) = shape_for_file(&opts.path, opts.vision).map_err(errs)?;
    let plan = tiering::plan(&shape, &machine, &PlanOptions { safe_level: 0, ..base_options(&s, &opts, mmproj) });
    let gpu = state.hardware(false).await.primary_gpu().map(|g| g.name.clone());
    let (live, ram_now) = tokio::task::spawn_blocking(|| (hardware::live_vram(), hardware::available_ram())).await.unwrap_or_default();
    let free = gpu.as_deref().and_then(|n| hardware::vram_of_gpu(&live, n)).map(|(used, total)| total.saturating_sub(used));
    if hardware::second_model_fits(machine.unified_memory, plan.gpu_bytes, plan.ram_bytes, free, machine.vram_reserve, ram_now, machine.ram_reserve) {
        let server = ManagedServer::new();
        let mut room = machine.clone();
        if machine.unified_memory {
            room.ram_available = ram_now;
            room.vram_bytes = machine.vram_bytes.min(ram_now.saturating_sub(machine.ram_reserve));
        } else {
            room.vram_bytes = free.unwrap_or(0);
        }
        launch_llama(state, &server, &opts, room).await?;
        let port = server.status().port;
        state.jit.extra.lock().unwrap().push(Extra { path: model.path, server });
        return Ok(port);
    }
    stop_extra(state).await;
    state.llm.stop().await;
    launch_llama(state, &state.llm, &opts, machine).await?;
    Ok(state.llm.status().port)
}

async fn forward(state: &AppState, method: Method, uri: &Uri, headers: &HeaderMap, body: Bytes, port: u16) -> Response {
    let url = format!("http://127.0.0.1:{port}{}", uri.path_and_query().map(|p| p.as_str()).unwrap_or("/"));
    send(&state.http, method, url, headers, body, false).await
}

/// Pass a request to `url` and stream the answer back. `drop_auth` keeps the
/// client's `Authorization` (this app's API key) from reaching a backend that
/// needs none.
async fn send(http: &reqwest::Client, method: Method, url: String, headers: &HeaderMap, body: Bytes, drop_auth: bool) -> Response {
    let mut req = http.request(method, url).body(body);
    for (k, v) in headers {
        if k != header::HOST && k != header::CONTENT_LENGTH && k != header::CONNECTION && !(drop_auth && k == header::AUTHORIZATION) {
            req = req.header(k, v);
        }
    }
    match req.send().await {
        Ok(r) => {
            let mut out = Response::builder().status(r.status().as_u16());
            for (k, v) in r.headers() {
                if k != header::CONTENT_LENGTH && k != header::TRANSFER_ENCODING && k != header::CONNECTION {
                    out = out.header(k, v);
                }
            }
            out.body(Body::from_stream(r.bytes_stream())).unwrap_or_else(|_| oai_error(StatusCode::BAD_GATEWAY, "bad response"))
        }
        Err(e) => oai_error(StatusCode::BAD_GATEWAY, format!("model server: {e}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn magnitude_paths() {
        let b = "http://127.0.0.1:10100";
        assert_eq!(magnitude_url(b, "/v1/chat/completions").as_deref(), Some("http://127.0.0.1:10100/inference/v1/chat/completions"));
        assert_eq!(magnitude_url(b, "/v1/embeddings?a=1&b=x%20y").as_deref(), Some("http://127.0.0.1:10100/inference/v1/embeddings?a=1&b=x%20y"));
        assert_eq!(magnitude_url("http://h:1/", "/v1/models/x").as_deref(), Some("http://h:1/inference/v1/models/x"));
        // Only the OpenAI routes are forwarded.
        assert_eq!(magnitude_url(b, "/props"), None);
        assert_eq!(magnitude_url(b, "/v1"), None);
    }

    /// The API key of this app must not reach Magnitude; other headers and the body do.
    #[tokio::test]
    async fn forward_to_magnitude_drops_the_api_key() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        let seen = tokio::spawn(async move {
            let (mut c, _) = l.accept().await.unwrap();
            let mut buf = vec![0u8; 4096];
            let n = c.read(&mut buf).await.unwrap();
            let body = r#"{"ok":true}"#;
            let r = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
            c.write_all(r.as_bytes()).await.unwrap();
            String::from_utf8_lossy(&buf[..n]).to_lowercase()
        });
        let mut h = HeaderMap::new();
        h.insert(header::AUTHORIZATION, "Bearer secret-key".parse().unwrap());
        h.insert("x-trace", "t1".parse().unwrap());
        let http = reqwest::Client::builder().no_proxy().build().unwrap();
        let url = magnitude_url(&format!("http://{addr}"), "/v1/chat/completions?q=1").unwrap();
        let r = send(&http, Method::POST, url, &h, Bytes::from_static(b"{\"model\":\"m\"}"), true).await;
        assert_eq!(r.status(), StatusCode::OK);
        let req = seen.await.unwrap();
        assert!(req.starts_with("post /inference/v1/chat/completions?q=1 "), "{req}");
        assert!(req.contains("x-trace: t1") && req.contains("{\"model\":\"m\"}"), "{req}");
        assert!(!req.contains("authorization") && !req.contains("secret-key"), "{req}");
    }
}
