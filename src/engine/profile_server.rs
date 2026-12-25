//! Ported from Python: dragha_engine/engine/profile_server.py.
//!
//! CPU/std-only adaptation of the per-engine profiling HTTP interface.
//!
//! * FastAPI/uvicorn -> a std TcpListener with one thread per connection;
//!   JSON body/query validation reproduces Params (extra keys forbidden,
//!   num_steps in 1..=50, booleans rejected).
//! * torch.profiler.profile -> Profiler, a CPU stub. FIXME(gpu): real tracing
//!   and export_chrome_trace need the device profiler.
//! * concurrent.futures.Future -> ReplyCell (Mutex + Condvar), preserving
//!   try_claim / cancel / set_result / wait semantics.
//! * datetime.now() -> timestamp_tag (UTC, millisecond precision).
//! * Envs, utils::get_ip and logger are the shared crate equivalents;
//!   device::*, AttrDict, sampling_params, structure_output and
//!   model_output are not part of this HTTP surface.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Map, Value};

use crate::environ::Envs;
use crate::logger::{init_logger, Logger};
use crate::utils::get_ip;

/// Python _ENDPOINT.
pub const ENDPOINT: &str = "/profile";
/// _PICKUP_TIMEOUT_S.
pub const PICKUP_TIMEOUT_S: f64 = 30.0;
/// _COMPLETION_TIMEOUT_S.
pub const COMPLETION_TIMEOUT_S: f64 = 600.0;
/// _DEFAULT_NUM_STEPS.
pub const DEFAULT_NUM_STEPS: usize = 20;
/// _MAX_NUM_STEPS.
pub const MAX_NUM_STEPS: usize = 50;
/// Maximum JSON request body accepted by the profile/prediction HTTP server.
pub const MAX_REQUEST_BODY_BYTES: usize = 64 * 1024;

fn logger() -> &'static Logger {
    static LOGGER: OnceLock<Logger> = OnceLock::new();
    LOGGER.get_or_init(|| init_logger("dragha_engine.engine.profile_server"))
}

/// _Reply: HTTP status plus the JSON body. HTTPStatus becomes u16.
#[derive(Clone, Debug, PartialEq)]
pub struct Reply {
    pub status: u16,
    pub body: Value,
}

impl Reply {
    /// _Reply.ok(message, **extra).
    pub fn ok(message: &str, extra: &[(&str, Value)]) -> Self {
        let mut body = Map::new();
        body.insert("status".to_string(), json!("ok"));
        body.insert("message".to_string(), json!(message));
        for (key, value) in extra {
            body.insert((*key).to_string(), value.clone());
        }
        Self {
            status: 200,
            body: Value::Object(body),
        }
    }

    /// _Reply.error(status, message).
    pub fn error(status: u16, message: &str) -> Self {
        Self {
            status,
            body: json!({"status": "error", "message": message}),
        }
    }

    /// Starlette HTTPException handler: normalise the body shape.
    pub fn http_error(status: u16, method: &str, path: &str) -> Self {
        let detail = if status == 404 {
            "Not Found".to_string()
        } else if status == 405 {
            "Method Not Allowed".to_string()
        } else {
            "HTTP error".to_string()
        };
        Self::error(status, &format!("{detail} ({method} {path})"))
    }

    /// Render as a minimal HTTP/1.1 response.
    pub fn to_http_response(&self) -> String {
        let body = serde_json::to_string(&self.body).unwrap_or_else(|_| "{}".to_string());
        let reason = match self.status {
            200 => "OK",
            400 => "Bad Request",
            404 => "Not Found",
            405 => "Method Not Allowed",
            409 => "Conflict",
            500 => "Internal Server Error",
            503 => "Service Unavailable",
            _ => "Unknown",
        };
        format!(
            "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.status,
            reason,
            body.len(),
            body
        )
    }
}

/// One Chrome Trace Event (the subset emitted by the CPU-side timer registry).
#[derive(Clone, Debug, PartialEq)]
pub struct TraceEvent {
    pub name: String,
    pub category: String,
    /// Microseconds from an arbitrary epoch.
    pub start_us: f64,
    pub duration_us: f64,
    pub pid: u32,
    pub tid: u32,
}

impl TraceEvent {
    /// Complete event (`ph: "X"`) in the Chrome Trace Event format.
    pub fn to_json(&self) -> Value {
        json!({
            "name": self.name,
            "cat": self.category,
            "ph": "X",
            "ts": self.start_us,
            "dur": self.duration_us,
            "pid": self.pid,
            "tid": self.tid,
        })
    }
}

/// Serialize a set of events into a Chrome Trace Event document.
pub fn chrome_trace_document(events: &[TraceEvent]) -> Value {
    let events: Vec<Value> = events.iter().map(TraceEvent::to_json).collect();
    json!({
        "traceEvents": events,
        "profiling": { "source": "dragha_engine-rust" },
    })
}

/// _PendingTrace: profiling has stopped, only the export is left.
#[derive(Clone, Debug, PartialEq)]
pub struct PendingTrace {
    pub path: String,
    pub gpu_id: usize,
    /// Captured CPU-side events; GPU events need `torch.profiler` (FIXME(gpu)).
    pub events: Vec<TraceEvent>,
}

impl PendingTrace {
    pub fn new(path: String, gpu_id: usize) -> Self {
        Self {
            path,
            gpu_id,
            events: Vec::new(),
        }
    }

    /// _PendingTrace.export(): write a Chrome Trace Event document.
    pub fn export(&self) -> Reply {
        let mut trace = chrome_trace_document(&self.events);
        trace["profiling"]["gpu_id"] = json!(self.gpu_id);
        let bytes = serde_json::to_vec_pretty(&trace).unwrap_or_default();
        match std::fs::write(&self.path, bytes) {
            Ok(()) => {
                logger().info(
                    file!(),
                    line!(),
                    &format!("gpu{}: trace dumped to {}", self.gpu_id, self.path),
                );
                Reply::ok(
                    "profiling finished",
                    &[
                        ("gpu_id", json!(self.gpu_id)),
                        ("trace_file", json!(self.path)),
                    ],
                )
            }
            Err(error) => {
                logger().error(
                    file!(),
                    line!(),
                    &format!("failed to export trace: {error}"),
                );
                Reply::error(500, &format!("IoError: {error}"))
            }
        }
    }
}

/// Outcome of a profile request: either an immediate reply or a pending trace.
#[derive(Clone, Debug, PartialEq)]
pub enum Outcome {
    Reply(Reply),
    Trace(PendingTrace),
}

impl From<Reply> for Outcome {
    fn from(reply: Reply) -> Self {
        Outcome::Reply(reply)
    }
}

#[derive(Debug)]
enum ReplyState {
    Pending,
    Claimed,
    Cancelled,
    Done(Outcome),
}

/// Future replacement used between the asyncio-side waiter and the engine
/// thread. try_claim mirrors set_running_or_notify_cancel(); cancel succeeds
/// only while pending, exactly like Future.cancel().
#[derive(Debug)]
pub struct ReplyCell {
    state: Mutex<ReplyState>,
    cond: Condvar,
}

impl ReplyCell {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(ReplyState::Pending),
            cond: Condvar::new(),
        }
    }

    pub fn is_cancelled(&self) -> bool {
        matches!(*self.state.lock().unwrap(), ReplyState::Cancelled)
    }

    pub fn try_claim(&self) -> bool {
        let mut state = self.state.lock().unwrap();
        if matches!(*state, ReplyState::Pending) {
            *state = ReplyState::Claimed;
            true
        } else {
            false
        }
    }

    /// Future.cancel().
    pub fn cancel(&self) -> bool {
        let mut state = self.state.lock().unwrap();
        if matches!(*state, ReplyState::Pending) {
            *state = ReplyState::Cancelled;
            self.cond.notify_all();
            true
        } else {
            false
        }
    }

    /// Future.set_result(); only the claiming engine thread may succeed.
    pub fn set_result(&self, outcome: Outcome) -> bool {
        let mut state = self.state.lock().unwrap();
        if !matches!(*state, ReplyState::Claimed) {
            return false;
        }
        *state = ReplyState::Done(outcome);
        self.cond.notify_all();
        true
    }

    /// Wait up to timeout for a result; None on timeout.
    pub fn wait_timeout(&self, timeout: Duration) -> Option<Outcome> {
        let (state, wait) = self
            .cond
            .wait_timeout_while(self.state.lock().unwrap(), timeout, |s| {
                !matches!(s, ReplyState::Done(_))
            })
            .unwrap();
        if wait.timed_out() {
            None
        } else {
            match &*state {
                ReplyState::Done(outcome) => Some(outcome.clone()),
                _ => None,
            }
        }
    }

    /// asyncio.wait_for cancels the wrapped future on timeout.
    pub fn wait_or_cancel(&self, timeout: Duration) -> WaitResult {
        match self.wait_timeout(timeout) {
            Some(outcome) => WaitResult::Ready(outcome),
            None => {
                self.cancel();
                WaitResult::TimedOut
            }
        }
    }
}

impl Default for ReplyCell {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum WaitResult {
    Ready(Outcome),
    TimedOut,
}

/// _ProfileRequest: one HTTP-side hand-off to the engine thread.
#[derive(Clone, Debug)]
pub struct ProfileRequest {
    pub output_dir: String,
    pub num_steps: usize,
    pub reply: Arc<ReplyCell>,
}

/// Params: validated request parameters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Params {
    pub output_dir: Option<String>,
    pub num_steps: usize,
}

fn percent_decode(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'%' if i + 2 < bytes.len() => {
                let hex = &raw[i + 1..i + 3];
                if let Ok(byte) = u8::from_str_radix(hex, 16) {
                    out.push(byte);
                    i += 3;
                } else {
                    out.push(bytes[i]);
                    i += 1;
                }
            }
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            byte => {
                out.push(byte);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn parse_query(query: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for pair in query.split('&').filter(|p| !p.is_empty()) {
        let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
        out.insert(percent_decode(key), percent_decode(value));
    }
    out
}

/// _fmt_error / Params.model_validate port: query and JSON body are
/// merged (body wins), unknown keys are rejected and num_steps is bounded.
pub fn parse_params(query: &str, body: &[u8]) -> Result<Params, String> {
    let mut values: HashMap<String, Value> = parse_query(query)
        .into_iter()
        .map(|(key, value)| (key, Value::String(value)))
        .collect();
    if !body.iter().all(u8::is_ascii_whitespace) {
        let parsed: Value =
            serde_json::from_slice(body).map_err(|error| format!("invalid JSON: {error}"))?;
        let object = parsed
            .as_object()
            .ok_or_else(|| "request body must be a JSON object".to_string())?;
        for (key, value) in object {
            values.insert(key.clone(), value.clone());
        }
    }
    for key in values.keys() {
        if key != "output_dir" && key != "num_steps" {
            return Err(format!("{key}: Extra inputs are not permitted"));
        }
    }
    let output_dir = match values.get("output_dir") {
        None | Some(Value::Null) => None,
        Some(Value::String(value)) => Some(value.clone()),
        Some(_) => return Err("output_dir: Input should be a valid string".to_string()),
    };
    let num_steps = match values.get("num_steps") {
        None => DEFAULT_NUM_STEPS,
        Some(Value::Bool(_)) => {
            return Err("num_steps: must be an integer, not a bool".to_string());
        }
        Some(Value::Number(number)) => match number.as_u64() {
            Some(value) => value as usize,
            None => return Err("num_steps: Input should be a valid integer".to_string()),
        },
        Some(Value::String(raw)) => raw
            .trim()
            .parse::<usize>()
            .map_err(|_| "num_steps: Input should be a valid integer".to_string())?,
        Some(_) => return Err("num_steps: Input should be a valid integer".to_string()),
    };
    if num_steps < 1 {
        return Err("num_steps: Input should be greater than or equal to 1".to_string());
    }
    if num_steps > MAX_NUM_STEPS {
        return Err(format!(
            "num_steps: Input should be less than or equal to {MAX_NUM_STEPS}"
        ));
    }
    Ok(Params {
        output_dir,
        num_steps,
    })
}

/// CPU stand-in for torch.profiler.profile.
#[derive(Debug)]
pub struct Profiler {
    started: Instant,
}

impl Profiler {
    fn start() -> Self {
        Self {
            started: Instant::now(),
        }
    }

    /// FIXME(gpu): real profiler.stop(); here only elapsed time is recorded.
    fn stop(&self) -> Duration {
        self.started.elapsed()
    }
}

#[derive(Default)]
struct SlotState {
    req: Option<ProfileRequest>,
}

struct EngineState {
    profiler: Option<Profiler>,
    output_dir: String,
    remaining_steps: usize,
    pending: Option<Arc<ReplyCell>>,
}

impl Default for EngineState {
    fn default() -> Self {
        Self {
            profiler: None,
            output_dir: String::new(),
            remaining_steps: 0,
            pending: None,
        }
    }
}

/// Configured KV blocks, converted only through explicit block/token units.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct KvCapacity {
    pub configured_blocks: u64,
    pub tokens_per_block: u64,
    pub configured_token_capacity: u64,
    /// Capacity assumes full attention; it does not model MLA compression.
    pub full_attention_bytes: u64,
}

#[derive(Clone, Debug, Default)]
pub struct ServeCastHttpState {
    pub runtime: Option<crate::engine::servecast::runtime::ServeCastRuntime>,
    pub kv_capacity: Option<KvCapacity>,
}

impl ServeCastHttpState {
    /// Serve `POST /predict` using the shared runtime and KV capacity metadata.
    pub fn route_predict(&self, method: &str, target: &str, body: &[u8]) -> Reply {
        if method != "POST" {
            return Reply::http_error(405, method, "/predict");
        }
        if !target
            .split_once('?')
            .map_or(true, |(_, query)| query.is_empty())
        {
            return Reply::error(400, "/predict accepts a JSON body, not query parameters");
        }
        if body.len() > MAX_REQUEST_BODY_BYTES {
            return Reply::error(400, "request body exceeds the 64 KiB limit");
        }
        let Some(runtime) = self.runtime.as_ref() else {
            return Reply::error(404, "ServeCast predictor is not configured");
        };
        crate::engine::servecast::runtime::prediction_reply(runtime, body, &self.kv_capacity)
    }
}

/// ProfileManager: the engine-side profiling state machine plus the HTTP
/// front end. The single request slot prevents queueing; the engine mutex
/// serialises profiler state.
pub struct ProfileManager {
    pub gpu_id: usize,
    pub global_rank: usize,
    pub port: u16,
    pub ip: String,
    slot: Mutex<SlotState>,
    slot_cond: Condvar,
    engine: Mutex<EngineState>,
    prediction: Arc<RwLock<ServeCastHttpState>>,
}

impl ProfileManager {
    /// ProfileManager.__init__.
    pub fn new(gpu_id: usize, global_rank: usize) -> Self {
        let base = Envs::dragha_engine_profile_http_port_base().max(0) as u16;
        let port = base.saturating_add(gpu_id as u16);
        let ip = get_ip().unwrap_or_else(|_| "127.0.0.1".to_string());
        Self {
            gpu_id,
            global_rank,
            port,
            ip,
            slot: Mutex::new(SlotState::default()),
            slot_cond: Condvar::new(),
            engine: Mutex::new(EngineState::default()),
            prediction: Arc::new(RwLock::new(ServeCastHttpState::default())),
        }
    }

    /// Attach a read-only predictor and optional capacity without altering
    /// the concurrent profiling state machine.
    pub fn with_servecast(mut self, state: Arc<RwLock<ServeCastHttpState>>) -> Self {
        self.prediction = state;
        self
    }

    fn predict(&self, method: &str, target: &str, body: &[u8]) -> Reply {
        match self.prediction.read() {
            Ok(prediction) => prediction.route_predict(method, target, body),
            Err(_) => Reply::error(500, "ServeCast prediction state is unavailable"),
        }
    }

    /// HTTP side: publish a request; None means the slot is already busy.
    pub fn submit(&self, output_dir: String, num_steps: usize) -> Option<Arc<ReplyCell>> {
        let mut slot = self.slot.lock().unwrap();
        if slot.req.is_some() {
            return None;
        }
        let reply = Arc::new(ReplyCell::new());
        slot.req = Some(ProfileRequest {
            output_dir,
            num_steps,
            reply: reply.clone(),
        });
        drop(slot);
        self.slot_cond.notify_one();
        Some(reply)
    }

    pub fn has_pending(&self) -> bool {
        self.slot.lock().unwrap().req.is_some()
    }

    /// Engine side: take the request out of the slot.
    pub fn take_pending(&self) -> Option<ProfileRequest> {
        self.slot.lock().unwrap().req.take()
    }

    /// ProfileManager.step(), called at the start of every engine step.
    pub fn step(&self) {
        if let Some(req) = self.take_pending() {
            self.handle_request(&req);
        }
        let mut engine = self.engine.lock().unwrap();
        if engine.profiler.is_none() {
            return;
        }
        if engine.remaining_steps == 0 {
            drop(engine);
            self.finish();
        } else {
            engine.remaining_steps -= 1;
        }
    }

    fn handle_request(&self, req: &ProfileRequest) {
        if !req.reply.try_claim() {
            logger().warning(
                file!(),
                line!(),
                "dropping profile request: the client timed out and cancelled it",
            );
            return;
        }
        if self.engine.lock().unwrap().profiler.is_some() {
            req.reply
                .set_result(Reply::error(409, "profiling already in progress").into());
            return;
        }
        match self.start(req) {
            Ok(()) => {}
            Err(error) => {
                logger().error(
                    file!(),
                    line!(),
                    &format!("failed to start profiling: {error}"),
                );
                req.reply.set_result(Reply::error(500, &error).into());
            }
        }
    }

    /// _start: arm the profiler; the reply is deferred until _finish.
    fn start(&self, req: &ProfileRequest) -> Result<(), String> {
        let profiler = Profiler::start();
        let mut engine = self.engine.lock().unwrap();
        engine.profiler = Some(profiler);
        engine.output_dir = req.output_dir.clone();
        engine.remaining_steps = req.num_steps;
        engine.pending = Some(req.reply.clone());
        logger().info(
            file!(),
            line!(),
            &format!(
                "gpu{}: profiling started, output_dir={:?}, num_steps={}",
                self.gpu_id, req.output_dir, req.num_steps
            ),
        );
        Ok(())
    }

    /// _finish: stop and hand the pending trace back to the waiter.
    fn finish(&self) {
        let pending = self.engine.lock().unwrap().pending.take();
        let outcome = match self.stop() {
            Ok(trace) => Outcome::Trace(trace),
            Err(error) => {
                logger().error(
                    file!(),
                    line!(),
                    &format!("failed to stop profiling: {error}"),
                );
                Reply::error(500, &error).into()
            }
        };
        if let Some(reply) = pending {
            reply.set_result(outcome);
        }
    }

    /// _stop: build the trace path with a unique timestamp.
    fn stop(&self) -> Result<PendingTrace, String> {
        let mut engine = self.engine.lock().unwrap();
        let profiler = engine
            .profiler
            .take()
            .ok_or_else(|| "no profiler".to_string())?;
        let _elapsed = profiler.stop();
        engine.remaining_steps = 0;
        let path = std::path::Path::new(&engine.output_dir)
            .join(format!(
                "profile-{}-gpu{}-rank{}-{}.json",
                self.ip,
                self.gpu_id,
                self.global_rank,
                timestamp_tag()
            ))
            .to_string_lossy()
            .into_owned();
        logger().info(
            file!(),
            line!(),
            &format!(
                "gpu{}: profiling stopped, exporting to {}",
                self.gpu_id, path
            ),
        );
        Ok(PendingTrace::new(path, self.gpu_id))
    }

    /// _wait: two-stage timeout with cancellation on pickup timeout.
    fn wait(&self, reply: &Arc<ReplyCell>) -> Outcome {
        match reply.wait_or_cancel(Duration::from_secs_f64(PICKUP_TIMEOUT_S)) {
            WaitResult::Ready(outcome) => outcome,
            WaitResult::TimedOut => {
                if reply.is_cancelled() {
                    return Reply::error(
                        503,
                        "engine did not pick up the request within 30s (engine loop may be stalled, suspended, or still loading the model); the request was cancelled and will NOT take effect",
                    )
                    .into();
                }
                match reply.wait_timeout(Duration::from_secs_f64(COMPLETION_TIMEOUT_S)) {
                    Some(outcome) => outcome,
                    None => Reply::error(
                        503,
                        "profiling is still running after 630s (engine steps are unusually slow); giving up waiting, so the trace will NOT be written - see the engine log",
                    )
                    .into(),
                }
            }
        }
    }

    /// route: validate, enqueue and wait; exported trace reply is produced
    /// inline (the Python version uses a one-worker IO pool).
    pub fn route(&self, method: &str, target: &str, body: &[u8]) -> Reply {
        let (path, query) = target.split_once('?').unwrap_or((target, ""));
        if path == "/predict" {
            return self.predict(method, target, body);
        }
        if path != ENDPOINT {
            return Reply::http_error(404, method, path);
        }
        if method != "GET" && method != "POST" {
            return Reply::http_error(405, method, path);
        }
        let params = match parse_params(query, body) {
            Ok(params) => params,
            Err(message) => return Reply::error(400, &message),
        };
        let output_dir = params
            .output_dir
            .unwrap_or_else(Envs::dragha_engine_torch_profiler_dir);
        if let Err(error) = std::fs::create_dir_all(&output_dir) {
            return Reply::error(
                400,
                &format!("output_dir {output_dir:?} is not usable: {error}"),
            );
        }
        let reply = match self.submit(output_dir, params.num_steps) {
            Some(reply) => reply,
            None => return Reply::error(409, "another profile request is already queued"),
        };
        match self.wait(&reply) {
            Outcome::Reply(reply) => reply,
            Outcome::Trace(trace) => trace.export(),
        }
    }

    /// Serve one connection: parse the request line/headers/body and reply.
    pub fn serve_connection(&self, mut stream: TcpStream) -> std::io::Result<()> {
        let mut reader = BufReader::new(stream.try_clone()?);
        let mut request_line = String::new();
        if reader.read_line(&mut request_line)? == 0 {
            return Ok(());
        }
        let mut parts = request_line.trim_end().split_whitespace();
        let method = parts.next().unwrap_or("").to_string();
        let target = parts.next().unwrap_or("").to_string();
        let mut content_length = 0usize;
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line)? == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            if let Some((key, value)) = line.split_once(':') {
                if key.eq_ignore_ascii_case("content-length") {
                    content_length = match value.trim().parse() {
                        Ok(value) => value,
                        Err(_) => {
                            stream.write_all(
                                Reply::error(400, "invalid Content-Length")
                                    .to_http_response()
                                    .as_bytes(),
                            )?;
                            return Ok(());
                        }
                    };
                }
            }
        }
        if content_length > MAX_REQUEST_BODY_BYTES {
            stream.write_all(
                Reply::error(400, "request body exceeds the 64 KiB limit")
                    .to_http_response()
                    .as_bytes(),
            )?;
            return Ok(());
        }
        let mut body = vec![0u8; content_length];
        reader.read_exact(&mut body)?;
        let reply = self.route(&method, &target, &body);
        stream.write_all(reply.to_http_response().as_bytes())
    }

    /// start_http_server: bind and run uvicorn on a daemon thread in Python;
    /// here a named thread accepts one connection per spawned thread. Returns
    /// None when DRAGHAENGINE_PROFILE_HTTP_ENABLE is off (the default).
    pub fn start_http_server(self: &Arc<Self>) -> std::io::Result<Option<JoinHandle<()>>> {
        if !Envs::dragha_engine_profile_http_enable() {
            logger().info(file!(), line!(), "profile http server disabled by env");
            return Ok(None);
        }
        let listener = match TcpListener::bind(("0.0.0.0", self.port)) {
            Ok(listener) => listener,
            Err(error) => {
                logger().error(
                    file!(),
                    line!(),
                    &format!(
                        "profile http server failed to bind port {}: {}. Profiling API disabled.",
                        self.port, error
                    ),
                );
                return Ok(None);
            }
        };
        let manager = self.clone();
        let handle = std::thread::Builder::new()
            .name("profile-http-server".to_string())
            .spawn(move || {
                logger().info(
                    file!(),
                    line!(),
                    &format!(
                        "profile http server up, try: curl -XPOST http://{}:{}{}",
                        manager.ip, manager.port, ENDPOINT
                    ),
                );
                for stream in listener.incoming() {
                    match stream {
                        Ok(stream) => {
                            let manager = manager.clone();
                            std::thread::spawn(move || {
                                if let Err(error) = manager.serve_connection(stream) {
                                    logger().error(
                                        file!(),
                                        line!(),
                                        &format!("profile request failed: {error}"),
                                    );
                                }
                            });
                        }
                        Err(error) => logger().error(
                            file!(),
                            line!(),
                            &format!("profile accept failed: {error}"),
                        ),
                    }
                }
            })?;
        Ok(Some(handle))
    }
}

/// datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3] in UTC.
pub fn timestamp_tag() -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let secs = now.as_secs() as i64;
    let millis = now.subsec_millis();
    let (year, month, day, hour, minute, second) = epoch_to_civil(secs);
    format!("{year:04}{month:02}{day:02}-{hour:02}{minute:02}{second:02}-{millis:03}")
}

fn epoch_to_civil(secs: i64) -> (i64, u32, u32, u32, u32, u32) {
    let days = secs.div_euclid(86400);
    let rem = secs.rem_euclid(86400);
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z.rem_euclid(146097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = if month <= 2 { year + 1 } else { year };
    (
        year,
        month,
        day,
        (rem / 3600) as u32,
        ((rem % 3600) / 60) as u32,
        (rem % 60) as u32,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chrome_trace_document_emits_complete_events() {
        let events = vec![TraceEvent {
            name: "decode_step".to_string(),
            category: "scheduler".to_string(),
            start_us: 100.0,
            duration_us: 25.5,
            pid: 1,
            tid: 2,
        }];
        let doc = chrome_trace_document(&events);
        let arr = doc["traceEvents"].as_array().unwrap();
        assert_eq!(arr.len(), 1);
        assert_eq!(arr[0]["ph"], "X");
        assert_eq!(arr[0]["name"], "decode_step");
        assert_eq!(arr[0]["dur"], 25.5);
    }

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("dragha_engine-profile-{}-{tag}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn reply_shapes() {
        let ok = Reply::ok("done", &[("gpu_id", json!(2))]);
        assert_eq!(ok.status, 200);
        assert_eq!(ok.body["status"], "ok");
        assert_eq!(ok.body["gpu_id"], 2);
        let error = Reply::error(409, "busy");
        assert_eq!(error.body, json!({"status": "error", "message": "busy"}));
        let http = Reply::http_error(404, "PUT", "/other");
        assert_eq!(http.status, 404);
        assert!(http.body["message"]
            .as_str()
            .unwrap()
            .contains("PUT /other"));
        assert!(ok.to_http_response().starts_with("HTTP/1.1 200 OK\r\n"));
    }

    #[test]
    fn params_merge_and_validate() {
        let params = parse_params("num_steps=3", br#"{"output_dir":"/tmp/p"}"#).unwrap();
        assert_eq!(params.num_steps, 3);
        assert_eq!(params.output_dir.as_deref(), Some("/tmp/p"));
        assert_eq!(parse_params("", b"").unwrap().num_steps, DEFAULT_NUM_STEPS);
        assert!(parse_params("", br#"{"num_steps":true}"#)
            .unwrap_err()
            .contains("not a bool"));
        assert!(parse_params("", br#"{"num_steps":0}"#)
            .unwrap_err()
            .contains("greater than or equal"));
        assert!(parse_params("", br#"{"num_steps":51}"#)
            .unwrap_err()
            .contains("less than or equal"));
        assert!(parse_params("", br#"{"extra":1}"#)
            .unwrap_err()
            .contains("Extra inputs"));
        assert!(parse_params("", b"[]").is_err());
        assert!(parse_params("", b"{bad json").is_err());
        // Python passes all query keys to Params (extra="forbid"), so an
        // unknown key is rejected; the decoded key appears in the error.
        assert!(parse_params("a%20b=x+y", b"")
            .unwrap_err()
            .contains("a b: Extra inputs"));
    }

    #[test]
    fn reply_cell_claim_cancel_and_result() {
        let cell = ReplyCell::new();
        assert!(cell.try_claim());
        assert!(!cell.try_claim());
        assert!(!cell.cancel());
        assert!(cell.set_result(Reply::ok("x", &[]).into()));
        assert!(!cell.set_result(Reply::ok("y", &[]).into()));
        let outcome = cell.wait_timeout(Duration::from_millis(1)).unwrap();
        assert_eq!(outcome, Outcome::Reply(Reply::ok("x", &[])));
        let other = ReplyCell::new();
        assert!(other.cancel());
        assert!(!other.try_claim());
        assert!(other.is_cancelled());
        assert_eq!(
            other.wait_or_cancel(Duration::from_millis(1)),
            WaitResult::TimedOut
        );
    }

    #[test]
    fn manager_step_drives_state_machine() {
        let dir = temp_dir("state");
        let manager = ProfileManager::new(1, 3);
        let path = dir.to_string_lossy().into_owned();
        assert!(manager.submit(path.clone(), 2).is_some());
        assert!(manager.has_pending());
        assert!(manager.submit(path.clone(), 2).is_none());
        // Python step() handles a queued request and then ticks the countdown
        // in the same call: _start sets num_steps, then immediately decrements.
        manager.step();
        assert!(!manager.has_pending());
        assert_eq!(manager.engine.lock().unwrap().remaining_steps, 1);
        let reply = manager
            .engine
            .lock()
            .unwrap()
            .pending
            .as_ref()
            .unwrap()
            .clone();
        manager.step();
        assert_eq!(manager.engine.lock().unwrap().remaining_steps, 0);
        assert!(manager.engine.lock().unwrap().profiler.is_some());
        manager.step();
        assert!(manager.engine.lock().unwrap().profiler.is_none());
        let outcome = reply.wait_timeout(Duration::from_millis(1)).unwrap();
        match outcome {
            Outcome::Trace(trace) => {
                assert_eq!(trace.gpu_id, 1);
                assert!(trace.path.contains("gpu1-rank3"));
                assert!(trace.path.ends_with(".json"));
                let reply = trace.export();
                assert_eq!(reply.status, 200);
                assert!(std::path::Path::new(&trace.path).exists());
            }
            other => panic!("unexpected outcome: {other:?}"),
        }
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn route_validates_before_enqueueing() {
        let manager = ProfileManager::new(0, 0);
        assert_eq!(manager.route("PUT", ENDPOINT, b"").status, 405);
        assert_eq!(manager.route("POST", "/other", b"").status, 404);
        assert_eq!(
            manager
                .route("POST", ENDPOINT, br#"{"num_steps":0}"#)
                .status,
            400
        );
        assert!(!manager.has_pending());
    }

    #[test]
    fn predict_uses_same_configured_runtime_and_handles_errors() {
        let mut manager = ProfileManager::new(0, 0);
        assert_eq!(manager.route("POST", "/predict", b"{}").status, 404);
        assert_eq!(manager.route("GET", "/predict", b"").status, 405);
        let mut runtime = crate::engine::servecast::runtime::servecast_test_runtime();
        runtime.kv_capacity = Some(KvCapacity {
            configured_blocks: 2,
            tokens_per_block: 8,
            configured_token_capacity: 16,
            full_attention_bytes: 3072,
        });
        manager.prediction = Arc::new(RwLock::new(ServeCastHttpState {
            runtime: Some(runtime.runtime.clone().unwrap()),
            kv_capacity: runtime.kv_capacity,
        }));
        let body = br#"{"requests":1,"input_tokens":2,"output_tokens":1,"prefill_chunk_tokens":1}"#;
        let expected = crate::engine::servecast::advisor::estimate_workload(
            &manager
                .prediction
                .read()
                .unwrap()
                .runtime
                .as_ref()
                .unwrap()
                .predictor,
            &serde_json::from_slice(body).unwrap(),
        )
        .unwrap();
        let response = manager.route("POST", "/predict", body);
        assert_eq!(response.status, 200);
        assert_eq!(
            response.body["prediction"]["prediction"]["estimate"],
            serde_json::to_value(expected.estimate).unwrap()
        );
        assert_eq!(
            response.body["prediction"]["kv_capacity"]["configured_blocks"],
            json!(2)
        );
        assert_eq!(
            manager.route("POST", "/predict?requests=1", body).status,
            400
        );
        assert_eq!(manager.route("POST", "/predict", b"not-json").status, 400);
    }

    #[test]
    fn timestamp_has_python_shape() {
        let tag = timestamp_tag();
        assert_eq!(tag.len(), 19);
        assert_eq!(&tag[15..16], "-");
        assert!(tag[..8].bytes().all(|b| b.is_ascii_digit()));
        assert!(tag[9..15].bytes().all(|b| b.is_ascii_digit()));
    }
}
