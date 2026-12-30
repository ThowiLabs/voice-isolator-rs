//! `serve` subcommand: embedded web UI plus a small JSON API over
//! std-only HTTP. One file is processed at a time (windows still run
//! in parallel across the device slots); further uploads queue.
//! Uploads and stems live in a per-job temp directory and are
//! deleted one hour after the job finishes, or on DELETE.

use crate::executor::{cpu_specs, WindowPool};
use crate::pipeline::{process_file, CheckpointMode, FileEvent, FileJob, OutputFormatChoice};
use crate::{default_model_path, eta_seconds, resolve_devices, VERSION};
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use voice_isolator_core::json::quote;
use voice_isolator_core::{kernels, probe_gpus, DeviceChoice, Model, Policy};

/// Upload cap. Long recordings stream, so this only bounds disk use
/// of the temp copy, not duration.
const MAX_UPLOAD_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const JOB_TTL: Duration = Duration::from_secs(3600);

pub struct ServeArgs {
    pub host: String,
    pub port: u16,
    pub model: Option<PathBuf>,
    pub device: DeviceChoice,
    pub threads: usize,
    pub batch: usize,
}

#[derive(Clone)]
struct JobState {
    status: &'static str,
    percent: Option<f64>,
    eta_seconds: Option<f64>,
    elapsed_seconds: f64,
    windows_done: usize,
    windows_total: Option<usize>,
    device: Option<String>,
    warning: Option<String>,
    notice: Option<String>,
    error: Option<String>,
    duration_seconds: Option<f64>,
    process_seconds: Option<f64>,
    finished_at: Option<Instant>,
}

impl JobState {
    fn new() -> JobState {
        JobState {
            status: "queued",
            percent: None,
            eta_seconds: None,
            elapsed_seconds: 0.0,
            windows_done: 0,
            windows_total: None,
            device: None,
            warning: None,
            notice: None,
            error: None,
            duration_seconds: None,
            process_seconds: None,
            finished_at: None,
        }
    }
}

struct Job {
    id: String,
    name: String,
    dir: PathBuf,
    input: PathBuf,
    voice: PathBuf,
    background: PathBuf,
    policy: Policy,
    device: DeviceChoice,
    state: Mutex<JobState>,
}

impl Job {
    fn json(&self) -> String {
        let state = self.state.lock().unwrap();
        let done = state.status == "done";
        let opt_num = |v: Option<f64>, digits: usize| match v {
            Some(n) => format!("{n:.digits$}"),
            None => "null".to_string(),
        };
        format!(
            "{{\"id\":{},\"name\":{},\"status\":{},\"policy\":{},\"device\":{},\"percent\":{},\"eta_seconds\":{},\"elapsed_seconds\":{:.1},\"windows_done\":{},\"windows_total\":{},\"duration_seconds\":{},\"process_seconds\":{},\"warning\":{},\"notice\":{},\"error\":{},\"voice_url\":{},\"background_url\":{}}}",
            quote(&self.id),
            quote(&self.name),
            quote(state.status),
            quote(self.policy.name()),
            state.device.as_ref().map(|d| quote(d)).unwrap_or_else(|| "null".into()),
            opt_num(state.percent, 1),
            opt_num(state.eta_seconds, 1),
            state.elapsed_seconds,
            state.windows_done,
            state.windows_total.map(|n| n.to_string()).unwrap_or_else(|| "null".into()),
            opt_num(state.duration_seconds, 3),
            opt_num(state.process_seconds, 3),
            state.warning.as_ref().map(|w| quote(w)).unwrap_or_else(|| "null".into()),
            state.notice.as_ref().map(|n| quote(n)).unwrap_or_else(|| "null".into()),
            state.error.as_ref().map(|e| quote(e)).unwrap_or_else(|| "null".into()),
            if done { quote(&format!("/api/jobs/{}/voice", self.id)) } else { "null".into() },
            if done { quote(&format!("/api/jobs/{}/background", self.id)) } else { "null".into() },
        )
    }
}

#[derive(Default)]
struct Pools {
    cpu: Option<WindowPool>,
    cuda: Option<WindowPool>,
    cuda_warning: Option<String>,
    cuda_notice: Option<String>,
    cuda_error: Option<String>,
    cuda_tried: bool,
}

struct Server {
    model: Arc<Model>,
    model_path: PathBuf,
    default_device: DeviceChoice,
    batch: usize,
    started: Instant,
    jobs: Mutex<HashMap<String, Arc<Job>>>,
    queue: Sender<String>,
    pools: Mutex<Pools>,
    counter: AtomicU64,
}

impl Server {
    fn cpu_pool(&self, pools: &mut Pools) -> WindowPool {
        if let Some(pool) = &pools.cpu {
            return pool.clone();
        }
        let pool = WindowPool::spawn_owned(
            Arc::clone(&self.model),
            cpu_specs(1),
            "cpu".to_string(),
        );
        pools.cpu = Some(pool.clone());
        pool
    }

    /// Resolves a job device to a pool, creating the CUDA pool on
    /// first use. Auto without a GPU is a normal CPU job with a
    /// neutral notice; explicit CUDA without a GPU is an error.
    fn pool_for(
        &self,
        choice: &DeviceChoice,
    ) -> Result<(WindowPool, Option<String>, Option<String>), String> {
        let mut pools = self.pools.lock().unwrap();
        match choice {
            DeviceChoice::Cpu => Ok((self.cpu_pool(&mut pools), None, None)),
            DeviceChoice::Auto | DeviceChoice::Cuda(_) => {
                if let Some(pool) = &pools.cuda {
                    return Ok((pool.clone(), pools.cuda_warning.clone(), None));
                }
                if pools.cuda_tried {
                    return match choice {
                        DeviceChoice::Auto => Ok((
                            self.cpu_pool(&mut pools),
                            pools.cuda_warning.clone(),
                            pools.cuda_notice.clone(),
                        )),
                        _ => Err(pools.cuda_error.clone().unwrap_or_else(|| {
                            crate::no_gpu_message("no supported CUDA GPU")
                        })),
                    };
                }
                pools.cuda_tried = true;
                let resolved = match resolve_devices(choice, &self.model, 1) {
                    Ok(resolved) => resolved,
                    Err(message) => {
                        pools.cuda_error = Some(message.clone());
                        return Err(message);
                    }
                };
                pools.cuda_warning = resolved.warning.clone();
                pools.cuda_notice = resolved.notice.clone();
                if resolved.label.starts_with("cpu") {
                    pools.cuda_error = Some(crate::no_gpu_message(
                        "no supported CUDA GPU",
                    ));
                    let mut pool = self.cpu_pool(&mut pools);
                    pool.label = resolved.label;
                    return Ok((pool, resolved.warning, resolved.notice));
                }
                let mut pool = WindowPool::spawn_owned(
                    Arc::clone(&self.model),
                    resolved.specs,
                    resolved.label,
                );
                pool.in_flight_limit =
                    if self.batch > 0 { self.batch } else { pool.slots }.max(1);
                pools.cuda = Some(pool.clone());
                Ok((pool, resolved.warning, resolved.notice))
            }
        }
    }

    fn run_job(&self, job: &Arc<Job>) {
        let (pool, warning, notice) = match self.pool_for(&job.device) {
            Ok(resolved) => resolved,
            Err(message) => {
                let mut state = job.state.lock().unwrap();
                state.status = "error";
                state.finished_at = Some(Instant::now());
                eprintln!("job {} error: {message}", job.id);
                state.error = Some(message);
                return;
            }
        };
        {
            let mut state = job.state.lock().unwrap();
            state.status = "running";
            state.device = Some(pool.label.clone());
            state.warning = warning;
            state.notice = notice;
        }
        eprintln!("job {} {} on {}", job.id, job.name, pool.label);
        let file_job = FileJob {
            input: job.input.clone(),
            voice_path: job.voice.clone(),
            background_path: Some(job.background.clone()),
            policy: job.policy,
            overlap: Some(0.5),
            output_format: OutputFormatChoice::Auto,
            checkpoint: CheckpointMode::Off,
            resume: false,
            executor: pool,
        };
        let report_job = Arc::clone(job);
        let report = move |event: FileEvent| {
            let mut state = report_job.state.lock().unwrap();
            match event {
                FileEvent::Started(start) => {
                    state.duration_seconds = start.info.duration_seconds();
                    state.windows_total = start.windows_total;
                }
                FileEvent::Progress(progress) => {
                    state.windows_done = progress.windows_done;
                    state.windows_total = progress.windows_total;
                    state.elapsed_seconds = progress.elapsed_seconds;
                    if let Some(fraction) = progress.fraction {
                        state.percent = Some(fraction * 100.0);
                        state.eta_seconds =
                            eta_seconds(progress.elapsed_seconds, fraction);
                    }
                }
            }
        };
        let outcome = process_file(&file_job, &self.model, &self.model_path, &report);
        let _ = std::fs::remove_file(&job.input);
        let mut state = job.state.lock().unwrap();
        state.finished_at = Some(Instant::now());
        match outcome {
            Ok(result) => {
                state.status = "done";
                state.percent = Some(100.0);
                state.eta_seconds = Some(0.0);
                state.duration_seconds = Some(result.duration_seconds);
                state.process_seconds = Some(result.process_seconds);
                state.elapsed_seconds = result.process_seconds;
                if result.warning.is_some() {
                    state.warning = result.warning;
                }
                eprintln!(
                    "job {} done in {:.2} s ({:.2}x real time)",
                    job.id,
                    result.process_seconds,
                    result.duration_seconds / result.process_seconds.max(0.001)
                );
            }
            Err(error) => {
                state.status = "error";
                eprintln!("job {} error: {error}", job.id);
                state.error = Some(error);
            }
        }
    }
}

pub fn run(args: ServeArgs) -> i32 {
    let cores = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1);
    kernels::set_threads(if args.threads > 0 { args.threads } else { cores });
    let model_path = match &args.model {
        Some(path) => path.clone(),
        None => match default_model_path() {
            Some(path) => path,
            None => {
                eprintln!(
                    "error: no model found: pass --model <path> or place models/denoiser-q4.viq beside the executable"
                );
                return 1;
            }
        },
    };
    let model = match Model::load(&model_path) {
        Ok(model) => Arc::new(model),
        Err(e) => {
            eprintln!("error: {e}");
            return 1;
        }
    };
    let listener = match TcpListener::bind((args.host.as_str(), args.port)) {
        Ok(listener) => listener,
        Err(e) => {
            eprintln!("error: cannot listen on {}:{}: {e}", args.host, args.port);
            return 1;
        }
    };
    let (queue, receiver) = channel::<String>();
    let server = Arc::new(Server {
        model,
        model_path: model_path.clone(),
        default_device: args.device.clone(),
        batch: args.batch,
        started: Instant::now(),
        jobs: Mutex::new(HashMap::new()),
        queue,
        pools: Mutex::new(Pools::default()),
        counter: AtomicU64::new(0),
    });
    {
        let server = Arc::clone(&server);
        std::thread::spawn(move || {
            while let Ok(id) = receiver.recv() {
                let job = server.jobs.lock().unwrap().get(&id).cloned();
                if let Some(job) = job {
                    server.run_job(&job);
                }
            }
        });
    }
    {
        let server = Arc::clone(&server);
        std::thread::spawn(move || loop {
            std::thread::sleep(Duration::from_secs(60));
            let mut jobs = server.jobs.lock().unwrap();
            let expired: Vec<String> = jobs
                .values()
                .filter(|job| {
                    job.state
                        .lock()
                        .unwrap()
                        .finished_at
                        .is_some_and(|at| at.elapsed() > JOB_TTL)
                })
                .map(|job| job.id.clone())
                .collect();
            for id in expired {
                if let Some(job) = jobs.remove(&id) {
                    let _ = std::fs::remove_dir_all(&job.dir);
                }
            }
        });
    }
    eprintln!("model: {} ({})", model_path.display(), server.model.format());
    eprintln!("voice-isolator-rs {VERSION} serving on http://{}:{}/", args.host, args.port);
    if args.host != "127.0.0.1" && args.host != "localhost" && args.host != "::1" {
        eprintln!(
            "warning: listening on {} exposes the UI and API to your network; anyone who can reach it can upload files and use this machine's CPU/GPU",
            args.host
        );
    }
    eprintln!("press Ctrl+C to stop");
    for stream in listener.incoming() {
        match stream {
            Ok(stream) => {
                let server = Arc::clone(&server);
                std::thread::spawn(move || handle(stream, &server));
            }
            Err(e) => eprintln!("warning: accept failed: {e}"),
        }
    }
    0
}

struct Request {
    method: String,
    path: String,
    query: HashMap<String, String>,
    content_length: Option<u64>,
    range: Option<String>,
}

fn read_request(stream: &mut TcpStream) -> Option<Request> {
    let mut buf: Vec<u8> = Vec::new();
    let mut byte = [0u8; 1];
    while !buf.ends_with(b"\r\n\r\n") && !buf.ends_with(b"\n\n") {
        match stream.read(&mut byte) {
            Ok(0) => return None,
            Ok(_) => {
                buf.push(byte[0]);
                if buf.len() > 64 * 1024 {
                    return None;
                }
            }
            Err(_) => return None,
        }
    }
    let text = String::from_utf8_lossy(&buf);
    let mut lines = text.lines();
    let first = lines.next()?;
    let mut parts = first.split_whitespace();
    let method = parts.next()?.to_string();
    let target = parts.next()?.to_string();
    let mut content_length = None;
    let mut range = None;
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                content_length = value.trim().parse::<u64>().ok();
            } else if name.trim().eq_ignore_ascii_case("range") {
                range = Some(value.trim().to_string());
            }
        }
    }
    let (path, query) = match target.split_once('?') {
        Some((path, qs)) => (path.to_string(), parse_query(qs)),
        None => (target, HashMap::new()),
    };
    Some(Request { method, path, query, content_length, range })
}

fn parse_query(qs: &str) -> HashMap<String, String> {
    qs.split('&')
        .filter_map(|pair| pair.split_once('='))
        .map(|(k, v)| (percent_decode(k), percent_decode(v)))
        .collect()
}

fn percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'%' if i + 2 < bytes.len() => {
                let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or("");
                match u8::from_str_radix(hex, 16) {
                    Ok(value) => {
                        out.push(value);
                        i += 3;
                    }
                    Err(_) => {
                        out.push(bytes[i]);
                        i += 1;
                    }
                }
            }
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            other => {
                out.push(other);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Keeps only a safe basename for display and the temp input name.
fn sanitize_filename(name: &str) -> String {
    let base = name.rsplit(['/', '\\']).next().unwrap_or("audio");
    let cleaned: String = base
        .chars()
        .map(|c| if c.is_alphanumeric() || matches!(c, '.' | '-' | '_') { c } else { '_' })
        .collect();
    let trimmed = cleaned.trim_matches('.').chars().take(120).collect::<String>();
    if trimmed.is_empty() {
        "audio".to_string()
    } else {
        trimmed
    }
}

fn respond(stream: &mut TcpStream, status: u16, content_type: &str, body: &[u8]) {
    let reason = match status {
        200 => "OK",
        201 => "Created",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        206 => "Partial Content",
        409 => "Conflict",
        416 => "Range Not Satisfiable",
        413 => "Payload Too Large",
        500 => "Internal Server Error",
        _ => "Status",
    };
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

fn respond_json(stream: &mut TcpStream, status: u16, body: &str) {
    respond(stream, status, "application/json", body.as_bytes());
}

fn respond_error(stream: &mut TcpStream, status: u16, message: &str) {
    respond_json(stream, status, &format!("{{\"error\":{}}}", quote(message)));
}

fn handle(mut stream: TcpStream, server: &Arc<Server>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(300)));
    let Some(request) = read_request(&mut stream) else {
        respond_error(&mut stream, 400, "bad request");
        return;
    };
    let path = request.path.as_str();
    match (request.method.as_str(), path) {
        ("GET", "/") => respond(&mut stream, 200, "text/html; charset=utf-8", INDEX_HTML.as_bytes()),
        ("GET", "/api/health") => {
            let body = format!(
                "{{\"status\":\"ok\",\"version\":{},\"model\":{},\"model_format\":{},\"uptime_seconds\":{:.0}}}",
                quote(VERSION),
                quote(&server.model_path.display().to_string()),
                quote(server.model.format()),
                server.started.elapsed().as_secs_f64(),
            );
            respond_json(&mut stream, 200, &body);
        }
        ("GET", "/api/devices") => devices(&mut stream, server),
        ("POST", "/api/jobs") => create_job(&mut stream, server, &request),
        _ => {
            if let Some(rest) = path.strip_prefix("/api/jobs/") {
                let mut parts = rest.split('/');
                let id = parts.next().unwrap_or("");
                let action = parts.next();
                let job = server.jobs.lock().unwrap().get(id).cloned();
                let Some(job) = job else {
                    respond_error(&mut stream, 404, "unknown job");
                    return;
                };
                match (request.method.as_str(), action) {
                    ("GET", None) => respond_json(&mut stream, 200, &job.json()),
                    ("GET", Some("events")) => events(&mut stream, &job),
                    ("GET", Some("voice")) | ("HEAD", Some("voice")) => download(
                        &mut stream,
                        &job,
                        &job.voice,
                        "voice",
                        request.range.as_deref(),
                        request.method == "HEAD",
                    ),
                    ("GET", Some("background")) | ("HEAD", Some("background")) => download(
                        &mut stream,
                        &job,
                        &job.background,
                        "background",
                        request.range.as_deref(),
                        request.method == "HEAD",
                    ),
                    ("DELETE", None) => {
                        let status = job.state.lock().unwrap().status;
                        if status == "running" {
                            respond_error(&mut stream, 409, "job is running");
                            return;
                        }
                        server.jobs.lock().unwrap().remove(id);
                        let _ = std::fs::remove_dir_all(&job.dir);
                        respond_json(&mut stream, 200, "{\"deleted\":true}");
                    }
                    _ => respond_error(&mut stream, 405, "method not allowed"),
                }
            } else if path.starts_with("/api/") {
                respond_error(&mut stream, 404, "unknown endpoint");
            } else {
                respond_error(&mut stream, 404, "not found");
            }
        }
    }
}

fn devices(stream: &mut TcpStream, server: &Server) {
    let cores = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1);
    // No GPU is a normal state: auto simply uses the CPU.
    let (gpus, notice) = match probe_gpus() {
        Ok(gpus) => {
            let any_supported = gpus.iter().any(|gpu| gpu.supported());
            let list: Vec<String> = gpus
                .iter()
                .map(|gpu| {
                    format!(
                        "{{\"index\":{},\"name\":{},\"total_mem_bytes\":{},\"compute_capability\":\"{}.{}\",\"supported\":{}}}",
                        gpu.index,
                        quote(&gpu.name),
                        gpu.total_mem,
                        gpu.compute_capability.0,
                        gpu.compute_capability.1,
                        gpu.supported(),
                    )
                })
                .collect();
            let notice = if any_supported {
                "null".to_string()
            } else {
                quote("CPU (no GPU found)")
            };
            (list.join(","), notice)
        }
        Err(_) => (String::new(), quote("CPU (no GPU found)")),
    };
    let cuda_available = notice == "null";
    let default_device = match &server.default_device {
        DeviceChoice::Auto => "auto",
        DeviceChoice::Cpu => "cpu",
        DeviceChoice::Cuda(_) => "cuda",
    };
    let body = format!(
        "{{\"cpu\":{{\"cores\":{cores}}},\"gpus\":[{gpus}],\"cuda_available\":{cuda_available},\"notice\":{notice},\"default_device\":{}}}",
        quote(default_device)
    );
    respond_json(stream, 200, &body);
}

fn create_job(stream: &mut TcpStream, server: &Arc<Server>, request: &Request) {
    let policy = match request.query.get("policy").map(|s| s.as_str()) {
        None => Policy::Foreground,
        Some(name) => match Policy::from_name(name) {
            Ok(policy) => policy,
            Err(e) => {
                respond_error(stream, 400, &e.to_string());
                return;
            }
        },
    };
    let device = match request.query.get("device") {
        None => server.default_device.clone(),
        Some(name) => match DeviceChoice::parse(name) {
            Ok(device) => device,
            Err(e) => {
                respond_error(stream, 400, &e);
                return;
            }
        },
    };
    let Some(length) = request.content_length else {
        respond_error(stream, 400, "Content-Length is required");
        return;
    };
    if length == 0 {
        respond_error(stream, 400, "empty upload");
        return;
    }
    if length > MAX_UPLOAD_BYTES {
        respond_error(
            stream,
            413,
            &format!("upload exceeds the {} GiB limit", MAX_UPLOAD_BYTES / (1024 * 1024 * 1024)),
        );
        return;
    }
    let name = sanitize_filename(request.query.get("filename").map(|s| s.as_str()).unwrap_or("audio"));
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let seq = server.counter.fetch_add(1, Ordering::Relaxed);
    let id = format!("{millis:x}{seq:x}");
    let dir = std::env::temp_dir().join("voice-isolator-rs").join("jobs").join(&id);
    if let Err(e) = std::fs::create_dir_all(&dir) {
        respond_error(stream, 500, &format!("cannot create job directory: {e}"));
        return;
    }
    let stem = Path::new(&name)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("audio")
        .to_string();
    let input = dir.join(format!("input-{name}"));
    let voice = dir.join(format!("{stem}.voice.wav"));
    let background = dir.join(format!("{stem}.background.wav"));
    // Stream the upload to disk; never hold it in memory.
    let written = (|| -> std::io::Result<u64> {
        let mut file = std::fs::File::create(&input)?;
        let mut remaining = length;
        let mut buffer = [0u8; 64 * 1024];
        while remaining > 0 {
            let want = remaining.min(buffer.len() as u64) as usize;
            let read = stream.read(&mut buffer[..want])?;
            if read == 0 {
                break;
            }
            file.write_all(&buffer[..read])?;
            remaining -= read as u64;
        }
        Ok(length - remaining)
    })();
    match written {
        Ok(n) if n == length => {}
        Ok(_) => {
            let _ = std::fs::remove_dir_all(&dir);
            respond_error(stream, 400, "upload truncated");
            return;
        }
        Err(e) => {
            let _ = std::fs::remove_dir_all(&dir);
            respond_error(stream, 500, &format!("cannot store upload: {e}"));
            return;
        }
    }
    let job = Arc::new(Job {
        id: id.clone(),
        name,
        dir,
        input,
        voice,
        background,
        policy,
        device,
        state: Mutex::new(JobState::new()),
    });
    server.jobs.lock().unwrap().insert(id.clone(), Arc::clone(&job));
    if server.queue.send(id).is_err() {
        respond_error(stream, 500, "job queue unavailable");
        return;
    }
    respond_json(stream, 201, &job.json());
}

fn events(stream: &mut TcpStream, job: &Job) {
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n";
    if stream.write_all(head.as_bytes()).is_err() {
        return;
    }
    loop {
        let status = job.state.lock().unwrap().status;
        let json = job.json();
        if stream
            .write_all(format!("event: progress\ndata: {json}\n\n").as_bytes())
            .is_err()
        {
            return;
        }
        let _ = stream.flush();
        if status == "done" || status == "error" {
            return;
        }
        std::thread::sleep(Duration::from_millis(500));
    }
}

/// Parses a single HTTP byte range against a file length.
/// Returns the inclusive (start, end) to serve, or Err for a
/// range that cannot be satisfied (answered 416). Browsers need
/// this to seek inside the stem players.
fn parse_range(header: &str, length: u64) -> Result<(u64, u64), ()> {
    let spec = header.trim().strip_prefix("bytes=").ok_or(())?;
    if spec.contains(',') || length == 0 {
        return Err(());
    }
    let (first, last) = spec.split_once('-').ok_or(())?;
    let (first, last) = (first.trim(), last.trim());
    if first.is_empty() {
        // Suffix range: the last N bytes.
        let suffix: u64 = last.parse().map_err(|_| ())?;
        if suffix == 0 {
            return Err(());
        }
        let start = length.saturating_sub(suffix);
        return Ok((start, length - 1));
    }
    let start: u64 = first.parse().map_err(|_| ())?;
    if start >= length {
        return Err(());
    }
    let end = if last.is_empty() {
        length - 1
    } else {
        let end: u64 = last.parse().map_err(|_| ())?;
        if end < start {
            return Err(());
        }
        end.min(length - 1)
    };
    Ok((start, end))
}

fn download(
    stream: &mut TcpStream,
    job: &Job,
    path: &Path,
    stem: &str,
    range: Option<&str>,
    head_only: bool,
) {
    let status = job.state.lock().unwrap().status;
    if status != "done" {
        respond_error(stream, 409, &format!("job is {status}"));
        return;
    }
    let Ok(mut file) = std::fs::File::open(path) else {
        respond_error(stream, 404, "stem file missing");
        return;
    };
    let length = file.metadata().map(|m| m.len()).unwrap_or(0);
    let filename = path.file_name().and_then(|s| s.to_str()).unwrap_or(stem);
    let (start, end, partial) = match range {
        None => (0, length.saturating_sub(1), false),
        Some(header) => match parse_range(header, length) {
            Ok((start, end)) => (start, end, true),
            Err(()) => {
                let head = format!(
                    "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */{length}\r\nContent-Length: 0\r\nAccept-Ranges: bytes\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n"
                );
                let _ = stream.write_all(head.as_bytes());
                let _ = stream.flush();
                return;
            }
        },
    };
    let count = if length == 0 { 0 } else { end - start + 1 };
    let mut head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: audio/wav\r\nContent-Length: {count}\r\nAccept-Ranges: bytes\r\nContent-Disposition: inline; filename=\"{filename}\"\r\nCache-Control: no-store\r\nConnection: close\r\n",
        if partial { 206 } else { 200 },
        if partial { "Partial Content" } else { "OK" },
    );
    if partial {
        head.push_str(&format!("Content-Range: bytes {start}-{end}/{length}\r\n"));
    }
    head.push_str("\r\n");
    if stream.write_all(head.as_bytes()).is_err() || head_only {
        let _ = stream.flush();
        return;
    }
    if file.seek(SeekFrom::Start(start)).is_ok() {
        let _ = std::io::copy(&mut file.take(count), stream);
    }
    let _ = stream.flush();
}

const INDEX_HTML: &str = include_str!("serve.html");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filenames_are_sanitized() {
        assert_eq!(sanitize_filename("../../etc/passwd"), "passwd");
        assert_eq!(sanitize_filename("my song (1).mp3"), "my_song__1_.mp3");
        assert_eq!(sanitize_filename(""), "audio");
        assert_eq!(sanitize_filename("..."), "audio");
    }

    #[test]
    fn query_and_percent_decoding() {
        let query = parse_query("filename=my%20song.mp3&policy=both&device=cuda%3A0");
        assert_eq!(query["filename"], "my song.mp3");
        assert_eq!(query["policy"], "both");
        assert_eq!(query["device"], "cuda:0");
    }

    #[test]
    fn byte_ranges_parse_for_seeking() {
        assert_eq!(parse_range("bytes=0-99", 1000), Ok((0, 99)));
        assert_eq!(parse_range("bytes=500-", 1000), Ok((500, 999)));
        assert_eq!(parse_range("bytes=-100", 1000), Ok((900, 999)));
        assert_eq!(parse_range("bytes=-5000", 1000), Ok((0, 999)));
        assert_eq!(parse_range("bytes=900-5000", 1000), Ok((900, 999)));
        assert_eq!(parse_range("bytes=1000-", 1000), Err(()));
        assert_eq!(parse_range("bytes=500-499", 1000), Err(()));
        assert_eq!(parse_range("bytes=-0", 1000), Err(()));
        assert_eq!(parse_range("bytes=0-1,5-6", 1000), Err(()));
        assert_eq!(parse_range("items=0-1", 1000), Err(()));
        assert_eq!(parse_range("bytes=abc-", 1000), Err(()));
        assert_eq!(parse_range("bytes=0-", 0), Err(()));
    }
}
