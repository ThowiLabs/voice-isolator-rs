//! CUDA backend: own kernels (cuda/kernels.cu) compiled to PTX for
//! compute_75, embedded in the binary and JIT-compiled by the
//! display driver at runtime. The driver library (libcuda.so.1 on
//! Linux, nvcuda.dll on Windows) is loaded dynamically, so the
//! binary has no CUDA dependency at build or install time and runs
//! on machines without a GPU, where the caller falls back to CPU.
//!
//! The whole window forward runs on the GPU: STFT, band encoders,
//! transformer/Mamba blocks, decoder heads, mask correction and
//! iSTFT. Weights are uploaded once per GPU (fp16 by default with
//! tensor-core GEMMs and fp32 accumulation; VI_CUDA_PRECISION=fp32
//! selects the plain fp32 GEMM and fp32 weights). Activations stay
//! on the device between kernels; only the window audio crosses
//! the bus in each direction.

use crate::fft;
use crate::kernels::PackedWeight;
use crate::model::{AttnBlock, BidirMamba, Block, Linear, MambaLayer, Model, Norm, Policy};
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::sync::{Arc, OnceLock};

const PTX: &str = include_str!("../cuda/kernels.ptx");

// Activation codes shared with kernels.cu.
const ACT_NONE: i32 = 0;
const ACT_GELU: i32 = 1;
const ACT_SOFTPLUS: i32 = 3;

/// Scores buffer cap per attention group (floats). Attention runs
/// in head groups so this buffer stays bounded at any sequence
/// length instead of holding batch*heads*seq*seq scores.
const SCORES_CAP: usize = 32 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeviceChoice {
    Auto,
    Cpu,
    Cuda(Vec<usize>),
}

impl DeviceChoice {
    pub fn parse(text: &str) -> Result<DeviceChoice, String> {
        match text {
            "auto" => Ok(DeviceChoice::Auto),
            "cpu" => Ok(DeviceChoice::Cpu),
            // Empty index list means every supported GPU.
            "cuda" => Ok(DeviceChoice::Cuda(Vec::new())),
            other => {
                if let Some(rest) = other.strip_prefix("cuda:") {
                    let mut indices = Vec::new();
                    for part in rest.split(',') {
                        let index: usize = part.parse().map_err(|_| {
                            format!("bad device '{text}' (expected auto, cpu, cuda or cuda:N[,M...])")
                        })?;
                        if !indices.contains(&index) {
                            indices.push(index);
                        }
                    }
                    if indices.is_empty() {
                        return Err(format!(
                            "bad device '{text}' (expected auto, cpu, cuda or cuda:N[,M...])"
                        ));
                    }
                    Ok(DeviceChoice::Cuda(indices))
                } else {
                    Err(format!(
                        "bad device '{text}' (expected auto, cpu, cuda or cuda:N[,M...])"
                    ))
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct GpuInfo {
    pub index: usize,
    pub name: String,
    pub total_mem: u64,
    pub compute_capability: (i32, i32),
}

impl GpuInfo {
    pub fn label(&self) -> String {
        format!("cuda:{} ({})", self.index, self.name)
    }
    /// The embedded PTX targets compute_75; older GPUs cannot run it.
    pub fn supported(&self) -> bool {
        self.compute_capability >= (7, 5)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    Fp16,
    Fp32,
}

pub fn precision_from_env() -> Precision {
    match std::env::var("VI_CUDA_PRECISION").as_deref() {
        Ok("fp32") => Precision::Fp32,
        _ => Precision::Fp16,
    }
}

fn profiling() -> bool {
    std::env::var_os("VI_CUDA_PROFILE").is_some()
}

/// VI_CUDA_PROFILE=2 also dumps per-stage activation statistics
/// (min/max/mean and non-finite count) to stderr.
fn profile_stats() -> bool {
    std::env::var("VI_CUDA_PROFILE").as_deref() == Ok("2")
}

// ------------------------------------------------------------------
// Driver loading. Only the driver API is used; every symbol is
// resolved at runtime from the dynamically loaded library. Note
// the _v2 symbol names: the unversioned exports keep a legacy ABI
// (cuCtxCreate reported out of memory and cuMemAlloc an invalid
// context on a real T4); cuda.h maps the plain names to _v2.
// ------------------------------------------------------------------

type CuResult = c_int;
type CuDevice = c_int;
type CuContext = *mut c_void;
type CuModule = *mut c_void;
type CuFunction = *mut c_void;
type CuStream = *mut c_void;
type CuDevicePtr = u64;

struct Driver {
    cu_init: unsafe extern "C" fn(c_uint) -> CuResult,
    cu_device_get_count: unsafe extern "C" fn(*mut c_int) -> CuResult,
    cu_device_get: unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult,
    cu_device_get_name: unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult,
    cu_device_total_mem: unsafe extern "C" fn(*mut usize, CuDevice) -> CuResult,
    cu_device_get_attribute: unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult,
    cu_device_primary_ctx_retain: unsafe extern "C" fn(*mut CuContext, CuDevice) -> CuResult,
    cu_device_primary_ctx_release: unsafe extern "C" fn(CuDevice) -> CuResult,
    cu_ctx_set_current: unsafe extern "C" fn(CuContext) -> CuResult,
    cu_mem_alloc: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult,
    cu_mem_free: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
    cu_mem_get_info: unsafe extern "C" fn(*mut usize, *mut usize) -> CuResult,
    cu_memcpy_hto_d_async: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult,
    cu_memcpy_dto_h_async: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult,
    cu_module_load_data: unsafe extern "C" fn(*mut CuModule, *const c_void) -> CuResult,
    cu_module_get_function: unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult,
    cu_launch_kernel: unsafe extern "C" fn(
        CuFunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint,
        CuStream, *mut *mut c_void, *mut *mut c_void,
    ) -> CuResult,
    cu_stream_create: unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult,
    cu_stream_destroy: unsafe extern "C" fn(CuStream) -> CuResult,
    cu_stream_synchronize: unsafe extern "C" fn(CuStream) -> CuResult,
    cu_get_error_string: unsafe extern "C" fn(CuResult, *mut *const c_char) -> CuResult,
}

// The driver is process-global and its entry points are thread-safe;
// contexts are made current per thread before use.
unsafe impl Send for Driver {}
unsafe impl Sync for Driver {}

#[cfg(unix)]
mod dynload {
    use std::ffi::{c_char, c_int, c_void};
    #[link(name = "dl")]
    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    pub fn open(names: &[&str]) -> Result<*mut c_void, String> {
        for name in names {
            let cname = std::ffi::CString::new(*name).unwrap();
            // SAFETY: dlopen with a NUL-terminated library name.
            let handle = unsafe { dlopen(cname.as_ptr(), 2) }; // RTLD_NOW
            if !handle.is_null() {
                return Ok(handle);
            }
        }
        Err(format!("could not load {} (no NVIDIA driver?)", names.join(" or ")))
    }
    pub fn symbol(handle: *mut c_void, name: &str) -> Result<*mut c_void, String> {
        let cname = std::ffi::CString::new(name).unwrap();
        // SAFETY: handle came from dlopen; name is NUL-terminated.
        let ptr = unsafe { dlsym(handle, cname.as_ptr()) };
        if ptr.is_null() {
            Err(format!("driver library has no symbol {name}"))
        } else {
            Ok(ptr)
        }
    }
}

#[cfg(windows)]
mod dynload {
    use std::ffi::{c_char, c_void};
    unsafe extern "system" {
        fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    pub fn open(names: &[&str]) -> Result<*mut c_void, String> {
        for name in names {
            let cname = std::ffi::CString::new(*name).unwrap();
            // SAFETY: LoadLibraryA with a NUL-terminated library name.
            let handle = unsafe { LoadLibraryA(cname.as_ptr()) };
            if !handle.is_null() {
                return Ok(handle);
            }
        }
        Err(format!("could not load {} (no NVIDIA driver?)", names.join(" or ")))
    }
    pub fn symbol(handle: *mut c_void, name: &str) -> Result<*mut c_void, String> {
        let cname = std::ffi::CString::new(name).unwrap();
        // SAFETY: handle came from LoadLibraryA; name is NUL-terminated.
        let ptr = unsafe { GetProcAddress(handle, cname.as_ptr()) };
        if ptr.is_null() {
            Err(format!("driver library has no symbol {name}"))
        } else {
            Ok(ptr)
        }
    }
}

#[cfg(not(any(unix, windows)))]
mod dynload {
    use std::ffi::c_void;
    pub fn open(_names: &[&str]) -> Result<*mut c_void, String> {
        Err("CUDA is not supported on this platform".to_string())
    }
    pub fn symbol(_handle: *mut c_void, _name: &str) -> Result<*mut c_void, String> {
        Err("CUDA is not supported on this platform".to_string())
    }
}

fn driver() -> Result<&'static Driver, String> {
    static DRIVER: OnceLock<Result<Driver, String>> = OnceLock::new();
    DRIVER
        .get_or_init(|| {
            #[cfg(unix)]
            let names = ["libcuda.so.1", "libcuda.so"];
            #[cfg(windows)]
            let names = ["nvcuda.dll"];
            #[cfg(not(any(unix, windows)))]
            let names: [&str; 0] = [];
            let handle = dynload::open(&names)?;
            macro_rules! sym {
                ($name:literal) => {{
                    let ptr = dynload::symbol(handle, $name)?;
                    // SAFETY: the driver exports these exact signatures.
                    unsafe { std::mem::transmute(ptr) }
                }};
            }
            Ok(Driver {
                cu_init: sym!("cuInit"),
                cu_device_get_count: sym!("cuDeviceGetCount"),
                cu_device_get: sym!("cuDeviceGet"),
                cu_device_get_name: sym!("cuDeviceGetName"),
                cu_device_total_mem: sym!("cuDeviceTotalMem_v2"),
                cu_device_get_attribute: sym!("cuDeviceGetAttribute"),
                cu_device_primary_ctx_retain: sym!("cuDevicePrimaryCtxRetain"),
                cu_device_primary_ctx_release: sym!("cuDevicePrimaryCtxRelease"),
                cu_ctx_set_current: sym!("cuCtxSetCurrent"),
                cu_mem_alloc: sym!("cuMemAlloc_v2"),
                cu_mem_free: sym!("cuMemFree_v2"),
                cu_mem_get_info: sym!("cuMemGetInfo_v2"),
                cu_memcpy_hto_d_async: sym!("cuMemcpyHtoDAsync_v2"),
                cu_memcpy_dto_h_async: sym!("cuMemcpyDtoHAsync_v2"),
                cu_module_load_data: sym!("cuModuleLoadData"),
                cu_module_get_function: sym!("cuModuleGetFunction"),
                cu_launch_kernel: sym!("cuLaunchKernel"),
                cu_stream_create: sym!("cuStreamCreate"),
                cu_stream_destroy: sym!("cuStreamDestroy_v2"),
                cu_stream_synchronize: sym!("cuStreamSynchronize"),
                cu_get_error_string: sym!("cuGetErrorString"),
            })
        })
        .as_ref()
        .map_err(|e| e.clone())
}

impl Driver {
    fn check(&self, what: &str, result: CuResult) -> Result<(), String> {
        if result == 0 {
            return Ok(());
        }
        let mut text: *const c_char = std::ptr::null();
        // SAFETY: cuGetErrorString writes a static string pointer.
        let _ = unsafe { (self.cu_get_error_string)(result, &mut text) };
        let detail = if text.is_null() {
            format!("CUDA error {result}")
        } else {
            // SAFETY: driver-owned NUL-terminated string.
            unsafe { std::ffi::CStr::from_ptr(text) }.to_string_lossy().into_owned()
        };
        Err(format!("{what}: {detail}"))
    }
}

/// Lists CUDA devices without creating a context. Errors when the
/// driver library is missing or reports no usable device.
pub fn probe_gpus() -> Result<Vec<GpuInfo>, String> {
    let drv = driver()?;
    // SAFETY: driver entry points with valid arguments.
    unsafe {
        drv.check("cuInit", (drv.cu_init)(0))?;
        let mut count: c_int = 0;
        drv.check("cuDeviceGetCount", (drv.cu_device_get_count)(&mut count))?;
        if count <= 0 {
            return Err("the NVIDIA driver reports no CUDA devices".to_string());
        }
        let mut gpus = Vec::new();
        for index in 0..count {
            let mut device: CuDevice = 0;
            drv.check("cuDeviceGet", (drv.cu_device_get)(&mut device, index))?;
            let mut name_buf = [0 as c_char; 256];
            drv.check(
                "cuDeviceGetName",
                (drv.cu_device_get_name)(name_buf.as_mut_ptr(), name_buf.len() as c_int, device),
            )?;
            // SAFETY: name_buf is NUL-terminated by the driver.
            let name = std::ffi::CStr::from_ptr(name_buf.as_ptr()).to_string_lossy().into_owned();
            let mut total: usize = 0;
            drv.check("cuDeviceTotalMem", (drv.cu_device_total_mem)(&mut total, device))?;
            // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR/MINOR.
            let (mut major, mut minor) = (0 as c_int, 0 as c_int);
            drv.check("cuDeviceGetAttribute", (drv.cu_device_get_attribute)(&mut major, 75, device))?;
            drv.check("cuDeviceGetAttribute", (drv.cu_device_get_attribute)(&mut minor, 76, device))?;
            gpus.push(GpuInfo {
                index: index as usize,
                name,
                total_mem: total as u64,
                compute_capability: (major, minor),
            });
        }
        Ok(gpus)
    }
}

// ------------------------------------------------------------------
// Weight upload. One GpuEngine per GPU holds the context, the JIT
// module and every weight; slots (parallel windows) share it and
// own only activation buffers and a stream.
// ------------------------------------------------------------------

/// f32 -> fp16 bits, round to nearest even.
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7fffff;
    if exp == 255 {
        // Inf / NaN.
        return sign | 0x7c00 | if frac != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        // Subnormal fp16.
        let m = frac | 0x800000;
        let shift = (14 - e) as u32;
        let mut half = (m >> shift) as u16;
        let rest = m & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if rest > halfway || (rest == halfway && half & 1 == 1) {
            half += 1;
        }
        return sign | half;
    }
    let mut half = sign | ((e as u16) << 10) | (frac >> 13) as u16;
    let rest = frac & 0x1fff;
    if rest > 0x1000 || (rest == 0x1000 && half & 1 == 1) {
        half += 1;
    }
    half
}

fn unpack(pw: &PackedWeight) -> Vec<f32> {
    let mut out = vec![0.0f32; pw.n * pw.k];
    for col in 0..pw.n {
        let panel = col / pw.panel;
        let j = col % pw.panel;
        for kk in 0..pw.k {
            out[col * pw.k + kk] = pw.data[(panel * pw.k + kk) * pw.panel + j];
        }
    }
    out
}

struct GpuLinear {
    w: CuDevicePtr,
    n: usize,
    k: usize,
    /// Padded row count / row stride of the stored weight (fp16
    /// weights are zero-padded to multiples of 16; fp32 are exact).
    w_rows: usize,
    k_pad: usize,
    bias: CuDevicePtr,
}

struct GpuNorm {
    weight: CuDevicePtr,
    bias: CuDevicePtr,
}

struct GpuAttn {
    norm1: GpuNorm,
    qkv: GpuLinear,
    proj: GpuLinear,
    norm2: GpuNorm,
    ffn_up: GpuLinear,
    ffn_down: GpuLinear,
}

struct GpuMambaLayer {
    in_proj: GpuLinear,
    conv_w: CuDevicePtr,
    conv_bias: CuDevicePtr,
    x_proj: GpuLinear,
    dt_proj: GpuLinear,
    a_t: CuDevicePtr,
    d: CuDevicePtr,
    out_proj: GpuLinear,
}

struct GpuBidir {
    forward: GpuMambaLayer,
    backward: GpuMambaLayer,
    output_proj: GpuLinear,
    norm: GpuNorm,
}

enum GpuBlock {
    Transformer { time: GpuAttn, band: GpuAttn },
    Mamba { time: GpuBidir, freq: GpuBidir },
}

struct GpuHead {
    norm: GpuNorm,
    hidden: GpuLinear,
    out: GpuLinear,
}

/// Model geometry the kernels need, copied from the checkpoint
/// config so slots do not borrow the CPU model.
#[derive(Clone)]
struct Geometry {
    width: usize,
    heads: usize,
    head_dim: usize,
    inner: usize,
    dt_rank: usize,
    xbc_width: usize,
    bands: usize,
    edges: Vec<(usize, usize)>,
    n_fft: usize,
    hop: usize,
    bins: usize,
    chunk_samples: usize,
    max_frames: usize,
    max_tokens: usize,
    bound: f32,
}

pub struct GpuEngine {
    drv: &'static Driver,
    ctx: CuContext,
    device: CuDevice,
    #[allow(dead_code)]
    module: CuModule,
    functions: HashMap<&'static str, CuFunction>,
    pub info: GpuInfo,
    pub precision: Precision,
    geo: Geometry,
    encoders: Vec<(GpuNorm, GpuLinear)>,
    encoder_bias: [Vec<CuDevicePtr>; 2],
    blocks: Vec<GpuBlock>,
    heads: Vec<GpuHead>,
    decoder_scale: CuDevicePtr,
    decoder_shift: CuDevicePtr,
    hann: CuDevicePtr,
    rope_inv: CuDevicePtr,
    weight_bytes: u64,
}

// Contexts and device pointers are used from worker threads after
// making the context current there; the driver serializes access.
unsafe impl Send for GpuEngine {}
unsafe impl Sync for GpuEngine {}

const KERNELS: &[&str] = &[
    "gemm_half", "gemm_half_t", "gemm_fp32", "gemm_fp32_t", "layernorm",
    "affine", "transpose_ab", "cat_add", "rope", "extract_qkv_half",
    "extract_qkv_fp32", "softmax_rows", "scatter_attn", "exclusive",
    "conv_silu", "selective_scan", "stft", "istft_frames", "overlap_add", "row_scale",
    "correction",
];

impl GpuEngine {
    pub fn new(model: &Model, info: GpuInfo, precision: Precision) -> Result<Arc<GpuEngine>, String> {
        let config = &model.config;
        if config.mamba_state != 16 || config.mamba_conv != 4 {
            return Err("CUDA backend needs mamba_state 16 and mamba_conv 4".to_string());
        }
        if !config.n_fft.is_power_of_two() || config.n_fft > 2048 {
            return Err("CUDA backend needs a power-of-two n_fft up to 2048".to_string());
        }
        if config.width % config.num_heads != 0 {
            return Err("CUDA backend needs width divisible by num_heads".to_string());
        }
        let drv = driver()?;
        // SAFETY: driver entry points; context made current before
        // any allocation or module load on this thread.
        unsafe {
            drv.check("cuInit", (drv.cu_init)(0))?;
            let mut device: CuDevice = 0;
            drv.check("cuDeviceGet", (drv.cu_device_get)(&mut device, info.index as c_int))?;
            let mut ctx: CuContext = std::ptr::null_mut();
            // Primary context: cuCtxCreate reported out of memory
            // on a T4 with 15 GiB free; the primary context
            // is also what the CUDA runtime itself uses.
            drv.check(
                "cuDevicePrimaryCtxRetain",
                (drv.cu_device_primary_ctx_retain)(&mut ctx, device),
            )?;
            drv.check("cuCtxSetCurrent", (drv.cu_ctx_set_current)(ctx))?;

            let ptx = CString::new(PTX).map_err(|_| "embedded PTX is invalid".to_string())?;
            let mut module: CuModule = std::ptr::null_mut();
            drv.check(
                "cuModuleLoadData (PTX JIT)",
                (drv.cu_module_load_data)(&mut module, ptx.as_ptr() as *const c_void),
            )?;
            let mut functions = HashMap::new();
            for name in KERNELS {
                let cname = CString::new(*name).unwrap();
                let mut function: CuFunction = std::ptr::null_mut();
                drv.check(
                    "cuModuleGetFunction",
                    (drv.cu_module_get_function)(&mut function, module, cname.as_ptr()),
                )?;
                functions.insert(*name, function);
            }

            let width = config.width;
            let inner = width * config.mamba_expand;
            let dt_rank = width.div_ceil(16);
            let max_frames = fft::frame_count(model.chunk_samples(), config.hop_length);
            let geo = Geometry {
                width,
                heads: config.num_heads,
                head_dim: width / config.num_heads,
                inner,
                dt_rank,
                xbc_width: dt_rank + 2 * config.mamba_state,
                bands: model.edges.len(),
                edges: model.edges.clone(),
                n_fft: config.n_fft,
                hop: config.hop_length,
                bins: config.n_fft / 2 + 1,
                chunk_samples: model.chunk_samples(),
                max_frames,
                max_tokens: model.edges.len() * max_frames,
                bound: config.correction_bound,
            };

            let mut engine = GpuEngine {
                drv,
                ctx,
                device,
                module,
                functions,
                info,
                precision,
                geo,
                encoders: Vec::new(),
                encoder_bias: [Vec::new(), Vec::new()],
                blocks: Vec::new(),
                heads: Vec::new(),
                decoder_scale: 0,
                decoder_shift: 0,
                hann: 0,
                rope_inv: 0,
                weight_bytes: 0,
            };
            engine.upload(model)?;
            Ok(Arc::new(engine))
        }
    }

    pub fn label(&self) -> String {
        self.info.label()
    }

    /// Free VRAM on this GPU right now (context current on caller).
    pub fn free_mem(&self) -> u64 {
        let _ = self.make_current();
        let (mut free, mut total) = (0usize, 0usize);
        // SAFETY: valid out pointers with the context current.
        let _ = unsafe { (self.drv.cu_mem_get_info)(&mut free, &mut total) };
        free as u64
    }

    pub fn weight_bytes(&self) -> u64 {
        self.weight_bytes
    }

    /// Activation bytes one slot (one parallel window) allocates.
    pub fn slot_bytes(&self) -> u64 {
        let g = &self.geo;
        let t = g.max_tokens as u64;
        let f32s = 6 * t * g.width as u64          // features, g, e, f, h, attn_v
            + t * 4 * g.width as u64               // a (qkv / ffn / xz)
            + 3 * t * g.inner as u64               // b, d, m
            + t * 128                              // small
            + (g.max_frames * g.bins * 2) as u64   // spec
            + (g.max_frames * g.bins * 4) as u64   // raw
            + SCORES_CAP as u64                    // attention scores
            + (g.max_frames * g.n_fft) as u64      // frame_out
            + (t * g.heads as u64)                 // row_scales
            + 2 * g.chunk_samples as u64;          // audio in / voice out
        f32s * 4
    }

    fn make_current(&self) -> Result<(), String> {
        // SAFETY: ctx is owned by this engine.
        unsafe { self.drv.check("cuCtxSetCurrent", (self.drv.cu_ctx_set_current)(self.ctx)) }
    }

    fn alloc(&mut self, bytes: usize) -> Result<CuDevicePtr, String> {
        let mut ptr: CuDevicePtr = 0;
        // SAFETY: context current on this thread during upload.
        unsafe {
            self.drv.check("cuMemAlloc", (self.drv.cu_mem_alloc)(&mut ptr, bytes.max(4)))?;
        }
        self.weight_bytes += bytes as u64;
        Ok(ptr)
    }

    fn upload_bytes(&mut self, bytes: &[u8]) -> Result<CuDevicePtr, String> {
        let ptr = self.alloc(bytes.len())?;
        // SAFETY: ptr covers bytes.len(); stream 0 is synchronous
        // enough for upload (checked by the following operations).
        unsafe {
            self.drv.check(
                "cuMemcpyHtoDAsync",
                (self.drv.cu_memcpy_hto_d_async)(
                    ptr,
                    bytes.as_ptr() as *const c_void,
                    bytes.len(),
                    std::ptr::null_mut(),
                ),
            )?;
        }
        Ok(ptr)
    }

    fn upload_f32(&mut self, values: &[f32]) -> Result<CuDevicePtr, String> {
        let bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(values.as_ptr() as *const u8, values.len() * 4)
        };
        self.upload_bytes(bytes)
    }

    fn upload_linear(&mut self, linear: &Linear) -> Result<GpuLinear, String> {
        let (n, k) = (linear.pw.n, linear.pw.k);
        let flat = unpack(&linear.pw);
        let (w, w_rows, k_pad) = match self.precision {
            Precision::Fp16 => {
                let w_rows = n.div_ceil(16) * 16;
                let k_pad = k.div_ceil(16) * 16;
                let mut half = vec![0u16; w_rows * k_pad];
                for row in 0..n {
                    for col in 0..k {
                        half[row * k_pad + col] = f32_to_f16(flat[row * k + col].clamp(-65504.0, 65504.0));
                    }
                }
                let bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(half.as_ptr() as *const u8, half.len() * 2)
                };
                (self.upload_bytes(bytes)?, w_rows, k_pad)
            }
            Precision::Fp32 => (self.upload_f32(&flat)?, n, k),
        };
        let bias = match &linear.bias {
            Some(bias) => self.upload_f32(bias)?,
            None => 0,
        };
        Ok(GpuLinear { w, n, k, w_rows, k_pad, bias })
    }

    fn upload_norm(&mut self, norm: &Norm) -> Result<GpuNorm, String> {
        Ok(GpuNorm {
            weight: self.upload_f32(&norm.weight)?,
            bias: self.upload_f32(&norm.bias)?,
        })
    }

    fn upload_attn(&mut self, block: &AttnBlock) -> Result<GpuAttn, String> {
        Ok(GpuAttn {
            norm1: self.upload_norm(&block.norm1)?,
            qkv: self.upload_linear(&block.qkv)?,
            proj: self.upload_linear(&block.proj)?,
            norm2: self.upload_norm(&block.norm2)?,
            ffn_up: self.upload_linear(&block.ffn_up)?,
            ffn_down: self.upload_linear(&block.ffn_down)?,
        })
    }

    fn upload_mamba_layer(&mut self, layer: &MambaLayer) -> Result<GpuMambaLayer, String> {
        Ok(GpuMambaLayer {
            in_proj: self.upload_linear(&layer.in_proj)?,
            conv_w: self.upload_f32(&layer.conv_w_t)?,
            conv_bias: self.upload_f32(&layer.conv_bias)?,
            x_proj: self.upload_linear(&layer.x_proj)?,
            dt_proj: self.upload_linear(&layer.dt_proj)?,
            a_t: self.upload_f32(&layer.a_t)?,
            d: self.upload_f32(&layer.d)?,
            out_proj: self.upload_linear(&layer.out_proj)?,
        })
    }

    fn upload_bidir(&mut self, block: &BidirMamba) -> Result<GpuBidir, String> {
        Ok(GpuBidir {
            forward: self.upload_mamba_layer(&block.forward)?,
            backward: self.upload_mamba_layer(&block.backward)?,
            output_proj: self.upload_linear(&block.output_proj)?,
            norm: self.upload_norm(&block.norm)?,
        })
    }

    fn upload(&mut self, model: &Model) -> Result<(), String> {
        for (band, (norm, linear)) in model.encoders.iter().enumerate() {
            let uploaded = (self.upload_norm(norm)?, self.upload_linear(linear)?);
            self.encoders.push(uploaded);
            for policy in 0..2 {
                let bias = self.upload_f32(&model.encoder_bias[policy][band])?;
                self.encoder_bias[policy].push(bias);
            }
        }
        for block in &model.blocks {
            let uploaded = match block {
                Block::Transformer { time, band } => GpuBlock::Transformer {
                    time: self.upload_attn(time)?,
                    band: self.upload_attn(band)?,
                },
                Block::Mamba { time, freq } => GpuBlock::Mamba {
                    time: self.upload_bidir(time)?,
                    freq: self.upload_bidir(freq)?,
                },
            };
            self.blocks.push(uploaded);
        }
        for head in &model.heads {
            let uploaded = GpuHead {
                norm: self.upload_norm(&head.norm)?,
                hidden: self.upload_linear(&head.hidden)?,
                out: self.upload_linear(&head.out)?,
            };
            self.heads.push(uploaded);
        }
        self.decoder_scale = self.upload_f32(&model.decoder_scale)?;
        self.decoder_shift = self.upload_f32(&model.decoder_shift)?;
        self.hann = self.upload_f32(&model.window)?;
        let half = self.geo.head_dim / 2;
        let inv: Vec<f32> = (0..half)
            .map(|i| 10000f64.powf(-(i as f64) / half as f64) as f32)
            .collect();
        self.rope_inv = self.upload_f32(&inv)?;
        Ok(())
    }
}

impl Drop for GpuEngine {
    fn drop(&mut self) {
        // Device memory is reclaimed with the context; destroying it
        // here keeps repeated engine creation in one process clean.
        // SAFETY: slots hold an Arc to this engine, so no slot can
        // outlive it.
        unsafe {
            let _ = (self.drv.cu_ctx_set_current)(self.ctx);
            let _ = (self.drv.cu_device_primary_ctx_release)(self.device);
        }
    }
}

// ------------------------------------------------------------------
// One slot = one window in flight on a GPU: its own stream and
// activation buffers, shared weights from the engine.
// ------------------------------------------------------------------

pub struct GpuSlot {
    engine: Arc<GpuEngine>,
    stream: CuStream,
    features: CuDevicePtr,
    g: CuDevicePtr,
    e: CuDevicePtr,
    f: CuDevicePtr,
    h: CuDevicePtr,
    a: CuDevicePtr,
    b: CuDevicePtr,
    d: CuDevicePtr,
    m: CuDevicePtr,
    small: CuDevicePtr,
    spec: CuDevicePtr,
    raw: CuDevicePtr,
    scores: CuDevicePtr,
    frame_out: CuDevicePtr,
    attn_v: CuDevicePtr,
    row_scales: CuDevicePtr,
    audio_in: CuDevicePtr,
    voice_out: CuDevicePtr,
}

unsafe impl Send for GpuSlot {}

fn off(ptr: CuDevicePtr, elems: usize) -> CuDevicePtr {
    ptr + (elems as u64) * 4
}

impl GpuSlot {
    pub fn new(engine: Arc<GpuEngine>) -> Result<GpuSlot, String> {
        engine.make_current()?;
        let drv = engine.drv;
        let geo = &engine.geo;
        let t = geo.max_tokens;
        let alloc = |floats: usize| -> Result<CuDevicePtr, String> {
            let mut ptr: CuDevicePtr = 0;
            // SAFETY: context current; size in bytes.
            unsafe {
                drv.check("cuMemAlloc (slot)", (drv.cu_mem_alloc)(&mut ptr, (floats * 4).max(4)))?;
            }
            Ok(ptr)
        };
        let mut stream: CuStream = std::ptr::null_mut();
        // SAFETY: context current; CU_STREAM_NON_BLOCKING = 1 keeps
        // slots from synchronizing against the legacy default stream.
        unsafe {
            drv.check("cuStreamCreate", (drv.cu_stream_create)(&mut stream, 1))?;
        }
        Ok(GpuSlot {
            features: alloc(t * geo.width)?,
            g: alloc(t * geo.width)?,
            e: alloc(t * geo.width)?,
            f: alloc(t * geo.width)?,
            h: alloc(t * geo.width)?,
            a: alloc(t * 4 * geo.width)?,
            b: alloc(t * geo.inner)?,
            d: alloc(t * geo.inner)?,
            m: alloc(t * geo.inner)?,
            small: alloc(t * 128)?,
            spec: alloc(geo.max_frames * geo.bins * 2)?,
            raw: alloc(geo.max_frames * geo.bins * 4)?,
            scores: alloc(SCORES_CAP)?,
            frame_out: alloc(geo.max_frames * geo.n_fft)?,
            attn_v: alloc(t * geo.width)?,
            row_scales: alloc(t * geo.heads)?,
            audio_in: alloc(geo.chunk_samples)?,
            voice_out: alloc(geo.chunk_samples)?,
            engine,
            stream,
        })
    }

    pub fn label(&self) -> String {
        self.engine.label()
    }

    fn launch(
        &self,
        name: &'static str,
        grid: (u32, u32, u32),
        block: u32,
        args: &mut [*mut c_void],
    ) -> Result<(), String> {
        let function = *self
            .engine
            .functions
            .get(name)
            .ok_or_else(|| format!("kernel {name} was not loaded"))?;
        // SAFETY: args point at live locals matching the kernel
        // signature; the driver copies them during the launch.
        unsafe {
            self.engine.drv.check(
                name,
                (self.engine.drv.cu_launch_kernel)(
                    function, grid.0, grid.1, grid.2, block, 1, 1, 0,
                    self.stream, args.as_mut_ptr(), std::ptr::null_mut(),
                ),
            )
        }
    }

    fn sync(&self, what: &str) -> Result<(), String> {
        // SAFETY: stream owned by this slot.
        unsafe {
            self.engine
                .drv
                .check(what, (self.engine.drv.cu_stream_synchronize)(self.stream))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm(
        &self,
        a: CuDevicePtr,
        rsa: usize,
        w: CuDevicePtr,
        w_rows: usize,
        k_pad: usize,
        m: usize,
        n: usize,
        k: usize,
        bias: CuDevicePtr,
        act: i32,
        c: CuDevicePtr,
        rsc: usize,
        residual: CuDevicePtr,
        alpha: f32,
        batch: usize,
        a_batch_stride: usize,
        w_batch_stride: usize,
        c_batch_stride: usize,
        transposed_w: bool,
    ) -> Result<(), String> {
        // fp16 GEMMs scale each A row into fp16 range first;
        // activations have outlier rows beyond fp16 max.
        let row_scales = if self.engine.precision == Precision::Fp16 {
            let (mut a_p, mut rsa_i, mut k_i, mut scales) =
                (a, rsa as i32, k as i32, self.row_scales);
            let mut args: Vec<*mut c_void> = vec![
                &mut a_p as *mut _ as *mut c_void,
                &mut rsa_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut scales as *mut _ as *mut c_void,
            ];
            self.launch("row_scale", ((m * batch) as u32, 1, 1), 256, &mut args)?;
            self.row_scales
        } else {
            0
        };
        let name = match (self.engine.precision, transposed_w) {
            (Precision::Fp16, false) => "gemm_half",
            (Precision::Fp16, true) => "gemm_half_t",
            (Precision::Fp32, false) => "gemm_fp32",
            (Precision::Fp32, true) => "gemm_fp32_t",
        };
        let (mut a, mut rsa, mut w, mut w_rows, mut k_pad) =
            (a, rsa as i32, w, w_rows as i32, k_pad as i32);
        let (mut m_i, mut n_i, mut k_i) = (m as i32, n as i32, k as i32);
        let (mut bias, mut act, mut c, mut rsc) = (bias, act, c, rsc as i32);
        let (mut residual, mut alpha) = (residual, alpha);
        let (mut abs, mut wbs, mut cbs) = (
            a_batch_stride as i32,
            w_batch_stride as i32,
            c_batch_stride as i32,
        );
        let mut row_scales = row_scales;
        let mut args: Vec<*mut c_void> = vec![
            &mut a as *mut _ as *mut c_void,
            &mut rsa as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut w_rows as *mut _ as *mut c_void,
            &mut k_pad as *mut _ as *mut c_void,
            &mut m_i as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
            &mut bias as *mut _ as *mut c_void,
            &mut act as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut rsc as *mut _ as *mut c_void,
            &mut residual as *mut _ as *mut c_void,
            &mut alpha as *mut _ as *mut c_void,
            &mut abs as *mut _ as *mut c_void,
            &mut wbs as *mut _ as *mut c_void,
            &mut cbs as *mut _ as *mut c_void,
            &mut row_scales as *mut _ as *mut c_void,
        ];
        let grid = (
            n.div_ceil(128) as u32,
            m.div_ceil(128) as u32,
            batch as u32,
        );
        self.launch(name, grid, 256, &mut args)
    }

    /// Linear layer over rows of x (row stride rsa) into c (rsc).
    #[allow(clippy::too_many_arguments)]
    fn linear(
        &self,
        x: CuDevicePtr,
        rsa: usize,
        rows: usize,
        linear: &GpuLinear,
        bias_override: Option<CuDevicePtr>,
        act: i32,
        c: CuDevicePtr,
        rsc: usize,
        residual: CuDevicePtr,
    ) -> Result<(), String> {
        self.gemm(
            x, rsa, linear.w, linear.w_rows, linear.k_pad, rows, linear.n,
            linear.k, bias_override.unwrap_or(linear.bias), act, c, rsc,
            residual, 1.0, 1, 0, 0, 0, false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn layernorm(
        &self,
        x: CuDevicePtr,
        in_stride: usize,
        in_off: usize,
        rows: usize,
        width: usize,
        norm: &GpuNorm,
        out: CuDevicePtr,
        out_stride: usize,
        out_off: usize,
        residual: CuDevicePtr,
        res_stride: usize,
        res_off: usize,
    ) -> Result<(), String> {
        let (mut x, mut in_stride, mut in_off, mut width) =
            (x, in_stride as i32, in_off as i32, width as i32);
        let (mut weight, mut bias) = (norm.weight, norm.bias);
        let (mut out, mut out_stride, mut out_off) =
            (out, out_stride as i32, out_off as i32);
        let (mut residual, mut res_stride, mut res_off) =
            (residual, res_stride as i32, res_off as i32);
        let mut args: Vec<*mut c_void> = vec![
            &mut x as *mut _ as *mut c_void,
            &mut in_stride as *mut _ as *mut c_void,
            &mut in_off as *mut _ as *mut c_void,
            &mut width as *mut _ as *mut c_void,
            &mut weight as *mut _ as *mut c_void,
            &mut bias as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut out_stride as *mut _ as *mut c_void,
            &mut out_off as *mut _ as *mut c_void,
            &mut residual as *mut _ as *mut c_void,
            &mut res_stride as *mut _ as *mut c_void,
            &mut res_off as *mut _ as *mut c_void,
        ];
        self.launch("layernorm", (rows as u32, 1, 1), 256, &mut args)
    }

    fn attention(
        &self,
        qkv: CuDevicePtr,
        batch: usize,
        seq: usize,
        exclusive: bool,
        out: CuDevicePtr,
    ) -> Result<(), String> {
        let geo = &self.engine.geo;
        let (width, heads, hd) = (geo.width, geo.heads, geo.head_dim);
        let tokens = batch * seq;
        // q -> f (fp32), k -> h, v -> attn_v (fp16 or fp32).
        {
            let (mut qkv, mut seq_i, mut width_i, mut heads_i, mut hd_i) =
                (qkv, seq as i32, width as i32, heads as i32, hd as i32);
            let (mut q, mut k, mut v) = (self.f, self.h, self.attn_v);
            let mut args: Vec<*mut c_void> = vec![
                &mut qkv as *mut _ as *mut c_void,
                &mut seq_i as *mut _ as *mut c_void,
                &mut width_i as *mut _ as *mut c_void,
                &mut heads_i as *mut _ as *mut c_void,
                &mut hd_i as *mut _ as *mut c_void,
                &mut q as *mut _ as *mut c_void,
                &mut k as *mut _ as *mut c_void,
                &mut v as *mut _ as *mut c_void,
            ];
            let name = match self.engine.precision {
                Precision::Fp16 => "extract_qkv_half",
                Precision::Fp32 => "extract_qkv_fp32",
            };
            self.launch(name, (tokens as u32, 1, 1), 512, &mut args)?;
        }
        let kv_elem_bytes: u64 = match self.engine.precision {
            Precision::Fp16 => 2,
            Precision::Fp32 => 4,
        };
        let bh = batch * heads;
        let group = (SCORES_CAP / (seq * seq)).clamp(1, bh);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut start = 0;
        while start < bh {
            let count = group.min(bh - start);
            // scores = scale * q @ k^T, per head.
            self.gemm(
                off(self.f, start * seq * hd), hd,
                self.h + (start * seq * hd) as u64 * kv_elem_bytes,
                seq, hd, seq, seq, hd, 0, ACT_NONE, self.scores, seq, 0,
                scale, count, seq * hd, seq * hd, seq * seq, false,
            )?;
            {
                let (mut scores, mut width_i) = (self.scores, seq as i32);
                let mut args: Vec<*mut c_void> = vec![
                    &mut scores as *mut _ as *mut c_void,
                    &mut width_i as *mut _ as *mut c_void,
                ];
                self.launch("softmax_rows", ((count * seq) as u32, 1, 1), 256, &mut args)?;
            }
            // pv = scores @ v, per head, into e.
            self.gemm(
                self.scores, seq,
                self.attn_v + (start * seq * hd) as u64 * kv_elem_bytes,
                hd, hd, seq, hd, seq, 0, ACT_NONE,
                off(self.e, start * seq * hd), hd, 0, 1.0, count,
                seq * seq, seq * hd, seq * hd, true,
            )?;
            start += count;
        }
        {
            let (mut pv, mut seq_i, mut width_i, mut heads_i, mut hd_i, mut out) =
                (self.e, seq as i32, width as i32, heads as i32, hd as i32, out);
            let mut args: Vec<*mut c_void> = vec![
                &mut pv as *mut _ as *mut c_void,
                &mut seq_i as *mut _ as *mut c_void,
                &mut width_i as *mut _ as *mut c_void,
                &mut heads_i as *mut _ as *mut c_void,
                &mut hd_i as *mut _ as *mut c_void,
                &mut out as *mut _ as *mut c_void,
            ];
            self.launch("scatter_attn", (tokens as u32, 1, 1), 512, &mut args)?;
        }
        if exclusive {
            let warps = batch * seq * heads;
            let (mut out, mut qkv, mut seq_i, mut width_i, mut heads_i, mut hd_i) =
                (out, qkv, seq as i32, width as i32, heads as i32, hd as i32);
            let mut args: Vec<*mut c_void> = vec![
                &mut out as *mut _ as *mut c_void,
                &mut qkv as *mut _ as *mut c_void,
                &mut seq_i as *mut _ as *mut c_void,
                &mut width_i as *mut _ as *mut c_void,
                &mut heads_i as *mut _ as *mut c_void,
                &mut hd_i as *mut _ as *mut c_void,
            ];
            self.launch("exclusive", (warps.div_ceil(8) as u32, 1, 1), 256, &mut args)?;
        }
        Ok(())
    }

    fn attn_block(
        &self,
        block: &GpuAttn,
        x: CuDevicePtr,
        batch: usize,
        seq: usize,
        rope: bool,
    ) -> Result<(), String> {
        let geo = &self.engine.geo;
        let width = geo.width;
        let tokens = batch * seq;
        self.layernorm(x, width, 0, tokens, width, &block.norm1, self.e, width, 0, 0, 0, 0)?;
        self.linear(self.e, width, tokens, &block.qkv, None, ACT_NONE, self.a, 3 * width, 0)?;
        if rope {
            let (mut qkv, mut seq_i, mut width_i, mut heads_i, mut hd_i, mut inv) = (
                self.a, seq as i32, width as i32, geo.heads as i32,
                geo.head_dim as i32, self.engine.rope_inv,
            );
            let mut args: Vec<*mut c_void> = vec![
                &mut qkv as *mut _ as *mut c_void,
                &mut seq_i as *mut _ as *mut c_void,
                &mut width_i as *mut _ as *mut c_void,
                &mut heads_i as *mut _ as *mut c_void,
                &mut hd_i as *mut _ as *mut c_void,
                &mut inv as *mut _ as *mut c_void,
            ];
            self.launch("rope", (tokens as u32, 1, 1), 512, &mut args)?;
        }
        self.attention(self.a, batch, seq, rope, self.f)?;
        self.linear(self.f, width, tokens, &block.proj, None, ACT_NONE, self.e, width, x)?;
        self.layernorm(self.e, width, 0, tokens, width, &block.norm2, self.f, width, 0, 0, 0, 0)?;
        self.linear(self.f, width, tokens, &block.ffn_up, None, ACT_GELU, self.a, 4 * width, 0)?;
        self.linear(self.a, 4 * width, tokens, &block.ffn_down, None, ACT_NONE, x, width, self.e)?;
        Ok(())
    }

    fn mamba_layer(
        &self,
        layer: &GpuMambaLayer,
        x: CuDevicePtr,
        rows: usize,
        seq: usize,
        reverse: bool,
        out: CuDevicePtr,
    ) -> Result<(), String> {
        let geo = &self.engine.geo;
        let (width, inner) = (geo.width, geo.inner);
        let tokens = rows * seq;
        self.linear(x, width, tokens, &layer.in_proj, None, ACT_NONE, self.a, 2 * inner, 0)?;
        {
            let (mut xz, mut seq_i, mut inner_i, mut stride_i, mut rev_i) =
                (self.a, seq as i32, inner as i32, (2 * inner) as i32, reverse as i32);
            let (mut conv_w, mut bias, mut out_b) = (layer.conv_w, layer.conv_bias, self.b);
            let mut args: Vec<*mut c_void> = vec![
                &mut xz as *mut _ as *mut c_void,
                &mut seq_i as *mut _ as *mut c_void,
                &mut inner_i as *mut _ as *mut c_void,
                &mut stride_i as *mut _ as *mut c_void,
                &mut rev_i as *mut _ as *mut c_void,
                &mut conv_w as *mut _ as *mut c_void,
                &mut bias as *mut _ as *mut c_void,
                &mut out_b as *mut _ as *mut c_void,
            ];
            let grid = (inner.div_ceil(256) as u32, rows as u32, 1);
            self.launch("conv_silu", grid, 256, &mut args)?;
        }
        self.linear(self.b, inner, tokens, &layer.x_proj, None, ACT_NONE, self.small, geo.xbc_width, 0)?;
        // delta = softplus(xbc[:, :dt_rank] @ dt_proj^T + bias)
        self.gemm(
            self.small, geo.xbc_width, layer.dt_proj.w, layer.dt_proj.w_rows,
            layer.dt_proj.k_pad, tokens, inner, geo.dt_rank, layer.dt_proj.bias,
            ACT_SOFTPLUS, self.d, inner, 0, 1.0, 1, 0, 0, 0, false,
        )?;
        {
            let (mut u, mut delta, mut xbc, mut xbc_w, mut dt_rank) = (
                self.b, self.d, self.small, geo.xbc_width as i32, geo.dt_rank as i32,
            );
            let (mut z, mut z_stride, mut a_t, mut dvec) =
                (off(self.a, inner), (2 * inner) as i32, layer.a_t, layer.d);
            let (mut seq_i, mut inner_i, mut rev_i, mut y) =
                (seq as i32, inner as i32, reverse as i32, self.m);
            let mut args: Vec<*mut c_void> = vec![
                &mut u as *mut _ as *mut c_void,
                &mut delta as *mut _ as *mut c_void,
                &mut xbc as *mut _ as *mut c_void,
                &mut xbc_w as *mut _ as *mut c_void,
                &mut dt_rank as *mut _ as *mut c_void,
                &mut z as *mut _ as *mut c_void,
                &mut z_stride as *mut _ as *mut c_void,
                &mut a_t as *mut _ as *mut c_void,
                &mut dvec as *mut _ as *mut c_void,
                &mut seq_i as *mut _ as *mut c_void,
                &mut inner_i as *mut _ as *mut c_void,
                &mut rev_i as *mut _ as *mut c_void,
                &mut y as *mut _ as *mut c_void,
            ];
            let grid = (inner.div_ceil(256) as u32, rows as u32, 1);
            self.launch("selective_scan", grid, 256, &mut args)?;
        }
        self.linear(self.m, inner, tokens, &layer.out_proj, None, ACT_NONE, out, width, 0)?;
        Ok(())
    }

    fn bidir_mamba(
        &self,
        block: &GpuBidir,
        x: CuDevicePtr,
        rows: usize,
        seq: usize,
        out: CuDevicePtr,
    ) -> Result<(), String> {
        let width = self.engine.geo.width;
        let tokens = rows * seq;
        self.mamba_layer(&block.forward, x, rows, seq, false, self.h)?;
        self.mamba_layer(&block.backward, x, rows, seq, true, self.f)?;
        {
            let (mut h, mut f, mut x_i, mut width_i, mut out_b) =
                (self.h, self.f, x, width as i32, self.b);
            let mut args: Vec<*mut c_void> = vec![
                &mut h as *mut _ as *mut c_void,
                &mut f as *mut _ as *mut c_void,
                &mut x_i as *mut _ as *mut c_void,
                &mut width_i as *mut _ as *mut c_void,
                &mut out_b as *mut _ as *mut c_void,
            ];
            self.launch("cat_add", (tokens as u32, 1, 1), 256, &mut args)?;
        }
        self.linear(self.b, 2 * width, tokens, &block.output_proj, None, ACT_NONE, self.e, width, 0)?;
        self.layernorm(self.e, width, 0, tokens, width, &block.norm, out, width, 0, x, width, 0)?;
        Ok(())
    }

    fn transpose(&self, x: CuDevicePtr, a_dim: usize, b_dim: usize, out: CuDevicePtr) -> Result<(), String> {
        let (mut x, mut a_i, mut b_i, mut width_i, mut out) = (
            x, a_dim as i32, b_dim as i32, self.engine.geo.width as i32, out,
        );
        let mut args: Vec<*mut c_void> = vec![
            &mut x as *mut _ as *mut c_void,
            &mut a_i as *mut _ as *mut c_void,
            &mut b_i as *mut _ as *mut c_void,
            &mut width_i as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
        ];
        self.launch("transpose_ab", (b_dim as u32, a_dim as u32, 1), 256, &mut args)
    }

    fn run_block(&self, block: &GpuBlock, bands: usize, frames: usize) -> Result<(), String> {
        match block {
            GpuBlock::Transformer { time, band } => {
                self.attn_block(time, self.features, bands, frames, true)?;
                self.transpose(self.features, bands, frames, self.g)?;
                self.attn_block(band, self.g, frames, bands, false)?;
                self.transpose(self.g, frames, bands, self.features)?;
            }
            GpuBlock::Mamba { time, freq } => {
                self.bidir_mamba(time, self.features, bands, frames, self.features)?;
                self.transpose(self.features, bands, frames, self.g)?;
                self.bidir_mamba(freq, self.g, frames, bands, self.g)?;
                self.transpose(self.g, frames, bands, self.features)?;
            }
        }
        Ok(())
    }

    fn dump_stats(&self, name: &str, ptr: CuDevicePtr, elems: usize) {
        if !profile_stats() {
            return;
        }
        let mut values = vec![0.0f32; elems];
        // SAFETY: ptr covers elems floats in this slot's buffers.
        let result = unsafe {
            (self.engine.drv.cu_memcpy_dto_h_async)(
                values.as_mut_ptr() as *mut c_void,
                ptr,
                elems * 4,
                self.stream,
            )
        };
        if result != 0 || self.sync(name).is_err() {
            eprintln!("cuda stats: {name} download failed");
            return;
        }
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        let mut sum = 0.0f64;
        let mut non_finite = 0usize;
        for v in &values {
            if v.is_finite() {
                min = min.min(*v);
                max = max.max(*v);
                sum += *v as f64;
            } else {
                non_finite += 1;
            }
        }
        eprintln!(
            "cuda stats: {name} min {min:.4} max {max:.4} mean {:.6} non_finite {non_finite}/{}",
            sum / elems.max(1) as f64,
            elems
        );
    }

    /// Voice for one window of model-rate audio, mirroring
    /// Model::forward_window on CPU.
    pub fn forward_window(&mut self, audio: &[f32], policy: Policy) -> Result<Vec<f32>, String> {
        if audio.iter().all(|v| v.abs() < 1e-5) {
            return Ok(vec![0.0; audio.len()]);
        }
        let engine = Arc::clone(&self.engine);
        engine.make_current()?;
        let geo = &engine.geo;
        let (width, bands, bins) = (geo.width, geo.bands, geo.bins);
        let frames = fft::frame_count(audio.len(), geo.hop);
        let tokens = bands * frames;
        let profile = profiling();
        let mut stage = std::time::Instant::now();
        let mut mark = |slot: &GpuSlot, name: &str| -> Result<(), String> {
            if profile {
                slot.sync(name)?;
                eprintln!("cuda profile: {name} {:.2} ms", stage.elapsed().as_secs_f64() * 1e3);
                stage = std::time::Instant::now();
            }
            Ok(())
        };

        // Upload audio and run the STFT.
        // SAFETY: audio_in covers chunk_samples >= audio.len().
        unsafe {
            engine.drv.check(
                "cuMemcpyHtoDAsync (audio)",
                (engine.drv.cu_memcpy_hto_d_async)(
                    self.audio_in,
                    audio.as_ptr() as *const c_void,
                    audio.len() * 4,
                    self.stream,
                ),
            )?;
        }
        {
            let bits = geo.n_fft.trailing_zeros() as i32;
            let (mut audio_p, mut len_i, mut n_fft, mut hop, mut bins_i, mut bits_i) = (
                self.audio_in, audio.len() as i32, geo.n_fft as i32,
                geo.hop as i32, bins as i32, bits,
            );
            let (mut window, mut spec) = (engine.hann, self.spec);
            let mut args: Vec<*mut c_void> = vec![
                &mut audio_p as *mut _ as *mut c_void,
                &mut len_i as *mut _ as *mut c_void,
                &mut n_fft as *mut _ as *mut c_void,
                &mut hop as *mut _ as *mut c_void,
                &mut bins_i as *mut _ as *mut c_void,
                &mut bits_i as *mut _ as *mut c_void,
                &mut window as *mut _ as *mut c_void,
                &mut spec as *mut _ as *mut c_void,
            ];
            self.launch("stft", (frames as u32, 1, 1), 512, &mut args)?;
        }

        // Band encoders into features[band, frame, width].
        for (band, &(start, end)) in geo.edges.iter().enumerate() {
            let band_width = 2 * (end - start);
            let (norm, linear) = &engine.encoders[band];
            self.layernorm(
                self.spec, bins * 2, start * 2, frames, band_width, norm,
                self.small, band_width, 0, 0, 0, 0,
            )?;
            self.linear(
                self.small, band_width, frames, linear,
                Some(engine.encoder_bias[policy.index()][band]), ACT_NONE,
                off(self.features, band * frames * width), width, 0,
            )?;
        }
        self.dump_stats("spec", self.spec, frames * bins * 2);
        self.dump_stats("features-after-encoders", self.features, tokens * width);
        mark(self, "stft+encoders")?;

        for (index, block) in engine.blocks.iter().enumerate() {
            self.run_block(block, bands, frames)?;
            self.dump_stats(&format!("features-after-block-{index}"), self.features, tokens * width);
            mark(self, &format!("block {index}"))?;
        }

        // Decoder condition affine, then per-band heads into raw.
        {
            let (mut features, mut width_i, mut scale, mut shift) = (
                self.features, width as i32, engine.decoder_scale, engine.decoder_shift,
            );
            let mut args: Vec<*mut c_void> = vec![
                &mut features as *mut _ as *mut c_void,
                &mut width_i as *mut _ as *mut c_void,
                &mut scale as *mut _ as *mut c_void,
                &mut shift as *mut _ as *mut c_void,
            ];
            self.launch("affine", (tokens as u32, 1, 1), 256, &mut args)?;
        }
        for (band, &(start, end)) in geo.edges.iter().enumerate() {
            let head = &engine.heads[band];
            self.layernorm(
                self.features, width, band * frames * width, frames, width,
                &head.norm, self.e, width, 0, 0, 0, 0,
            )?;
            self.linear(self.e, width, frames, &head.hidden, None, ACT_GELU, self.f, width, 0)?;
            self.linear(
                self.f, width, frames, &head.out, None, ACT_NONE,
                off(self.raw, start * 4), bins * 4, 0,
            )?;
            let _ = end;
        }
        {
            let total = frames * bins;
            let (mut spec, mut raw, mut bins_i, mut bound, mut total_i) =
                (self.spec, self.raw, bins as i32, geo.bound, total as i32);
            let mut args: Vec<*mut c_void> = vec![
                &mut spec as *mut _ as *mut c_void,
                &mut raw as *mut _ as *mut c_void,
                &mut bins_i as *mut _ as *mut c_void,
                &mut bound as *mut _ as *mut c_void,
                &mut total_i as *mut _ as *mut c_void,
            ];
            self.launch("correction", (total.div_ceil(256) as u32, 1, 1), 256, &mut args)?;
        }
        {
            let bits = geo.n_fft.trailing_zeros() as i32;
            let (mut spec, mut n_fft, mut bins_i, mut bits_i, mut window, mut frame_out) = (
                self.spec, geo.n_fft as i32, bins as i32, bits, engine.hann, self.frame_out,
            );
            let mut args: Vec<*mut c_void> = vec![
                &mut spec as *mut _ as *mut c_void,
                &mut n_fft as *mut _ as *mut c_void,
                &mut bins_i as *mut _ as *mut c_void,
                &mut bits_i as *mut _ as *mut c_void,
                &mut window as *mut _ as *mut c_void,
                &mut frame_out as *mut _ as *mut c_void,
            ];
            self.launch("istft_frames", (frames as u32, 1, 1), 512, &mut args)?;
        }
        {
            let (mut frame_out, mut frames_i, mut n_fft, mut hop, mut window) = (
                self.frame_out, frames as i32, geo.n_fft as i32, geo.hop as i32, engine.hann,
            );
            let (mut audio_p, mut len_i, mut voice) =
                (self.audio_in, audio.len() as i32, self.voice_out);
            let mut args: Vec<*mut c_void> = vec![
                &mut frame_out as *mut _ as *mut c_void,
                &mut frames_i as *mut _ as *mut c_void,
                &mut n_fft as *mut _ as *mut c_void,
                &mut hop as *mut _ as *mut c_void,
                &mut window as *mut _ as *mut c_void,
                &mut audio_p as *mut _ as *mut c_void,
                &mut len_i as *mut _ as *mut c_void,
                &mut voice as *mut _ as *mut c_void,
            ];
            self.launch(
                "overlap_add",
                (audio.len().div_ceil(256) as u32, 1, 1),
                256,
                &mut args,
            )?;
        }
        self.dump_stats("raw", self.raw, frames * bins * 4);
        self.dump_stats("spec-corrected", self.spec, frames * bins * 2);
        mark(self, "heads+istft")?;

        let mut voice = vec![0.0f32; audio.len()];
        // SAFETY: voice_out covers audio.len() floats.
        unsafe {
            engine.drv.check(
                "cuMemcpyDtoHAsync (voice)",
                (engine.drv.cu_memcpy_dto_h_async)(
                    voice.as_mut_ptr() as *mut c_void,
                    self.voice_out,
                    audio.len() * 4,
                    self.stream,
                ),
            )?;
        }
        self.sync("cuda window")?;
        if voice.iter().any(|v| !v.is_finite()) {
            return Err("CUDA forward produced non-finite samples".to_string());
        }
        Ok(voice)
    }
}

impl Drop for GpuSlot {
    fn drop(&mut self) {
        let drv = self.engine.drv;
        // SAFETY: context made current; buffers owned by this slot.
        unsafe {
            let _ = (drv.cu_ctx_set_current)(self.engine.ctx);
            let _ = (drv.cu_stream_synchronize)(self.stream);
            for ptr in [
                self.features, self.g, self.e, self.f, self.h, self.a,
                self.b, self.d, self.m, self.small, self.spec, self.raw,
                self.scores, self.frame_out, self.attn_v, self.row_scales, self.audio_in, self.voice_out,
            ] {
                let _ = (drv.cu_mem_free)(ptr);
            }
            let _ = (drv.cu_stream_destroy)(self.stream);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_choice_parses() {
        assert_eq!(DeviceChoice::parse("auto").unwrap(), DeviceChoice::Auto);
        assert_eq!(DeviceChoice::parse("cpu").unwrap(), DeviceChoice::Cpu);
        assert_eq!(DeviceChoice::parse("cuda").unwrap(), DeviceChoice::Cuda(vec![]));
        assert_eq!(DeviceChoice::parse("cuda:0,2").unwrap(), DeviceChoice::Cuda(vec![0, 2]));
        assert_eq!(DeviceChoice::parse("cuda:2").unwrap(), DeviceChoice::Cuda(vec![2]));
        assert!(DeviceChoice::parse("gpu").is_err());
        assert!(DeviceChoice::parse("cuda:x").is_err());
        assert!(DeviceChoice::parse("cuda:-1").is_err());
    }

    #[test]
    fn f16_conversion() {
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(-2.0), 0xc000);
        assert_eq!(f32_to_f16(65504.0), 0x7bff);
        assert_eq!(f32_to_f16(1e9), 0x7c00);
        assert_eq!(f32_to_f16(0.5), 0x3800);
        // Smallest subnormal and round-to-even at the halfway point.
        assert_eq!(f32_to_f16(5.9604645e-8), 0x0001);
        assert_eq!(f32_to_f16(1.0004883), 0x3c00);
        assert_eq!(f32_to_f16(1.0014648), 0x3c02);
    }

    #[test]
    fn embedded_ptx_has_every_kernel() {
        for name in KERNELS {
            assert!(PTX.contains(&format!(".entry {name}(")), "missing {name}");
        }
        assert!(PTX.contains(".target sm_75"));
    }
}
