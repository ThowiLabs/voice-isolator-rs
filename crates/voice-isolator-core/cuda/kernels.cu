// Own CUDA kernels for the voice isolator forward. Compiled to PTX
// (compute_75) by scripts/build-cuda-ptx.sh and embedded in the
// binary; the driver JITs the PTX for the actual GPU, so no CUDA
// toolkit or runtime library is needed on the target machine, only
// the display driver (libcuda.so.1 / nvcuda.dll).
//
// Precision: activations and accumulation are fp32. The default
// GEMM stages fp16 tiles and uses tensor cores (wmma 16x16x16,
// fp32 accumulate); weights are stored fp16. A plain fp32 GEMM with
// the same interface is kept for comparison and for GPUs where
// fp16 tensor cores are slow (VI_CUDA_PRECISION=fp32).

#include <cuda_fp16.h>
#include <mma.h>

using namespace nvcuda;

// Activation codes shared with the Rust side.
#define ACT_NONE 0
#define ACT_GELU 1
#define ACT_SILU 2
#define ACT_SOFTPLUS 3

__device__ __forceinline__ float act_apply(int act, float x) {
    if (act == ACT_GELU) {
        return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
    }
    if (act == ACT_SILU) {
        return x / (1.0f + __expf(-x));
    }
    if (act == ACT_SOFTPLUS) {
        return x > 20.0f ? x : log1pf(__expf(x));
    }
    return x;
}

// ------------------------------------------------------------------
// GEMM: c[m, n] = alpha * a[m, k] @ w[n, k]^T (+ bias, activation,
// residual). a is fp32 with row stride rsa. w is fp16 row-major
// [w_rows, k_pad] with zero padding past n and k. With W_T the
// weight is stored transposed as w[k, n] with row stride w_rows
// (used for the attention PV product, where V is [seq, head_dim]).
// Batched through gridDim.z and the *_batch_stride element strides
// (bias is shared across batches; residual follows c's stride).
// ------------------------------------------------------------------

#define BM 128
#define BN 128
#define BK 32
#define BTHREADS 256

template <bool W_T>
__device__ void gemm_half_kernel(
    const float* __restrict__ a, int rsa,
    const __half* __restrict__ w, int w_rows, int k_pad,
    int m, int n, int k,
    const float* __restrict__ bias, int act,
    float* __restrict__ c, int rsc,
    const float* __restrict__ residual, float alpha,
    int a_batch_stride, int w_batch_stride, int c_batch_stride,
    const float* __restrict__ row_scales) {
    // Activations have outlier rows far beyond fp16 range (the
    // backbone features reach thousands); each A row is scaled by
    // 1/row_scales[row] into fp16 and the epilogue scales back.
    if (row_scales) row_scales += (long long)blockIdx.z * m;
    __shared__ __half As[BM][BK + 8];
    __shared__ __half Ws[BN][BK + 8];
    const int tid = threadIdx.x;
    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;
    a += (long long)blockIdx.z * a_batch_stride;
    w += (long long)blockIdx.z * w_batch_stride;
    c += (long long)blockIdx.z * c_batch_stride;
    if (residual) residual += (long long)blockIdx.z * c_batch_stride;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_row = warp >> 1;        // 0..3, warp tile 32 rows
    const int warp_col = warp & 1;         // 0..1, warp tile 64 cols
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) wmma::fill_fragment(acc[i][j], 0.0f);

    for (int kk = 0; kk < k; kk += BK) {
        // Stage A tile: fp32 -> fp16, zero outside [m, k).
        #pragma unroll 1
        for (int i = 0; i < BM * BK / BTHREADS; i++) {
            int idx = tid + i * BTHREADS;
            int row = idx >> 5;
            int col = idx & 31;
            float v = 0.0f;
            if (m0 + row < m && kk + col < k) {
                v = a[(long long)(m0 + row) * rsa + kk + col];
                if (row_scales) v /= row_scales[m0 + row];
            }
            As[row][col] = __float2half(v);
        }
        // Stage W tile into Ws[n][k] layout.
        if (W_T) {
            // w[k, n] with row stride w_rows (= n for PV).
            #pragma unroll 1
            for (int i = 0; i < BN * BK / BTHREADS; i++) {
                int idx = tid + i * BTHREADS;
                int krow = idx >> 7;
                int ncol = idx & 127;
                __half v = __float2half(0.0f);
                if (kk + krow < k && n0 + ncol < n) {
                    v = w[(long long)(kk + krow) * w_rows + n0 + ncol];
                }
                Ws[ncol][krow] = v;
            }
        } else {
            #pragma unroll 1
            for (int i = 0; i < BN * BK / BTHREADS; i++) {
                int idx = tid + i * BTHREADS;
                int row = idx >> 5;
                int col = idx & 31;
                __half v = __float2half(0.0f);
                if (n0 + row < w_rows && kk + col < k_pad) {
                    v = w[(long long)(n0 + row) * k_pad + kk + col];
                }
                Ws[row][col] = v;
            }
        }
        __syncthreads();
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af[2];
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bf[4];
        #pragma unroll
        for (int s = 0; s < BK / 16; s++) {
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                wmma::load_matrix_sync(af[i], &As[warp_row * 32 + i * 16][s * 16], BK + 8);
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                wmma::load_matrix_sync(bf[j], &Ws[warp_col * 64 + j * 16][s * 16], BK + 8);
            }
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    wmma::mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);
                }
        }
        __syncthreads();
    }

    // Epilogue through a per-warp shared tile (reuses As storage).
    __shared__ float epi[BTHREADS / 32][256];
    #pragma unroll 1
    for (int i = 0; i < 2; i++) {
        #pragma unroll 1
        for (int j = 0; j < 4; j++) {
            wmma::store_matrix_sync(epi[warp], acc[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            for (int t = 0; t < 8; t++) {
                int idx = lane + t * 32;
                int row = m0 + warp_row * 32 + i * 16 + (idx >> 4);
                int col = n0 + warp_col * 64 + j * 16 + (idx & 15);
                if (row < m && col < n) {
                    float v = epi[warp][idx] * alpha;
                    if (row_scales) v *= row_scales[row];
                    if (bias) v += bias[col];
                    v = act_apply(act, v);
                    if (residual) v += residual[(long long)row * rsc + col];
                    c[(long long)row * rsc + col] = v;
                }
            }
            __syncwarp();
        }
    }
}

extern "C" __global__ void gemm_half(
    const float* a, int rsa, const __half* w, int w_rows, int k_pad,
    int m, int n, int k, const float* bias, int act,
    float* c, int rsc, const float* residual, float alpha,
    int a_batch_stride, int w_batch_stride, int c_batch_stride,
    const float* row_scales) {
    gemm_half_kernel<false>(a, rsa, w, w_rows, k_pad, m, n, k, bias, act,
                            c, rsc, residual, alpha, a_batch_stride,
                            w_batch_stride, c_batch_stride, row_scales);
}

extern "C" __global__ void gemm_half_t(
    const float* a, int rsa, const __half* w, int w_rows, int k_pad,
    int m, int n, int k, const float* bias, int act,
    float* c, int rsc, const float* residual, float alpha,
    int a_batch_stride, int w_batch_stride, int c_batch_stride,
    const float* row_scales) {
    gemm_half_kernel<true>(a, rsa, w, w_rows, k_pad, m, n, k, bias, act,
                           c, rsc, residual, alpha, a_batch_stride,
                           w_batch_stride, c_batch_stride, row_scales);
}

// Plain fp32 GEMM, same interface (w is fp32 [n, k], w_rows = n,
// k_pad = k). Register tile 8x8 per thread.
#define FBK 16
template <bool W_T>
__device__ void gemm_fp32_kernel(
    const float* __restrict__ a, int rsa,
    const float* __restrict__ w, int w_rows, int k_pad,
    int m, int n, int k,
    const float* __restrict__ bias, int act,
    float* __restrict__ c, int rsc,
    const float* __restrict__ residual, float alpha,
    int a_batch_stride, int w_batch_stride, int c_batch_stride,
    const float* __restrict__ row_scales) {
    (void)row_scales;
    __shared__ float As[BM][FBK + 1];
    __shared__ float Ws[BN][FBK + 1];
    const int tid = threadIdx.x;
    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;
    a += (long long)blockIdx.z * a_batch_stride;
    w += (long long)blockIdx.z * w_batch_stride;
    c += (long long)blockIdx.z * c_batch_stride;
    if (residual) residual += (long long)blockIdx.z * c_batch_stride;
    const int tr = tid >> 4;   // 0..15
    const int tc = tid & 15;   // 0..15
    float acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; i++)
        #pragma unroll
        for (int j = 0; j < 8; j++) acc[i][j] = 0.0f;

    for (int kk = 0; kk < k; kk += FBK) {
        #pragma unroll 1
        for (int i = 0; i < BM * FBK / BTHREADS; i++) {
            int idx = tid + i * BTHREADS;
            int row = idx >> 4;
            int col = idx & 15;
            float v = 0.0f;
            if (m0 + row < m && kk + col < k) {
                v = a[(long long)(m0 + row) * rsa + kk + col];
            }
            As[row][col] = v;
        }
        if (W_T) {
            #pragma unroll 1
            for (int i = 0; i < BN * FBK / BTHREADS; i++) {
                int idx = tid + i * BTHREADS;
                int krow = idx >> 7;
                int ncol = idx & 127;
                float v = 0.0f;
                if (kk + krow < k && n0 + ncol < n) {
                    v = w[(long long)(kk + krow) * w_rows + n0 + ncol];
                }
                Ws[ncol][krow] = v;
            }
        } else {
            #pragma unroll 1
            for (int i = 0; i < BN * FBK / BTHREADS; i++) {
                int idx = tid + i * BTHREADS;
                int row = idx >> 4;
                int col = idx & 15;
                float v = 0.0f;
                if (n0 + row < n && kk + col < k) {
                    v = w[(long long)(n0 + row) * k_pad + kk + col];
                }
                Ws[row][col] = v;
            }
        }
        __syncthreads();
        #pragma unroll 1
        for (int s = 0; s < FBK; s++) {
            float ar[8];
            float wr[8];
            #pragma unroll
            for (int i = 0; i < 8; i++) ar[i] = As[tr * 8 + i][s];
            #pragma unroll
            for (int j = 0; j < 8; j++) wr[j] = Ws[tc * 8 + j][s];
            #pragma unroll
            for (int i = 0; i < 8; i++)
                #pragma unroll
                for (int j = 0; j < 8; j++) acc[i][j] += ar[i] * wr[j];
        }
        __syncthreads();
    }
    #pragma unroll 1
    for (int i = 0; i < 8; i++) {
        int row = m0 + tr * 8 + i;
        if (row >= m) continue;
        #pragma unroll 1
        for (int j = 0; j < 8; j++) {
            int col = n0 + tc * 8 + j;
            if (col >= n) continue;
            float v = acc[i][j] * alpha;
            if (bias) v += bias[col];
            v = act_apply(act, v);
            if (residual) v += residual[(long long)row * rsc + col];
            c[(long long)row * rsc + col] = v;
        }
    }
}

extern "C" __global__ void gemm_fp32(
    const float* a, int rsa, const float* w, int w_rows, int k_pad,
    int m, int n, int k, const float* bias, int act,
    float* c, int rsc, const float* residual, float alpha,
    int a_batch_stride, int w_batch_stride, int c_batch_stride,
    const float* row_scales) {
    gemm_fp32_kernel<false>(a, rsa, w, w_rows, k_pad, m, n, k, bias, act,
                            c, rsc, residual, alpha, a_batch_stride,
                            w_batch_stride, c_batch_stride, row_scales);
}

extern "C" __global__ void gemm_fp32_t(
    const float* a, int rsa, const float* w, int w_rows, int k_pad,
    int m, int n, int k, const float* bias, int act,
    float* c, int rsc, const float* residual, float alpha,
    int a_batch_stride, int w_batch_stride, int c_batch_stride,
    const float* row_scales) {
    gemm_fp32_kernel<true>(a, rsa, w, w_rows, k_pad, m, n, k, bias, act,
                           c, rsc, residual, alpha, a_batch_stride,
                           w_batch_stride, c_batch_stride, row_scales);
}

// Per-row fp16 scale for GEMM A operands: scales[row] maps the
// row's max magnitude to 32768 (1 for an all-zero row). One block
// per row.
extern "C" __global__ void row_scale(const float* __restrict__ a, int rsa,
                                     int k, float* __restrict__ scales) {
    const float* row = a + (long long)blockIdx.x * rsa;
    float local = 0.0f;
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        local = fmaxf(local, fabsf(row[i]));
    }
    __shared__ float warp_max[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    float v = local;
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, s));
    if (lane == 0) warp_max[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = lane < (blockDim.x >> 5) ? warp_max[lane] : 0.0f;
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, s));
        if (lane == 0) scales[blockIdx.x] = v > 0.0f ? v / 32768.0f : 1.0f;
    }
}

// ------------------------------------------------------------------
// Elementwise / norm / layout kernels. Block-per-row mappings keep
// index math division-free on the hot paths.
// ------------------------------------------------------------------

__device__ __forceinline__ float block_reduce_sum(float v) {
    __shared__ float warp_sums[16];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) v += __shfl_down_sync(0xffffffffu, v, s);
    if (lane == 0) warp_sums[warp] = v;
    __syncthreads();
    int warps = (blockDim.x + 31) >> 5;
    v = (threadIdx.x < warps) ? warp_sums[threadIdx.x] : 0.0f;
    if (warp == 0) {
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) v += __shfl_down_sync(0xffffffffu, v, s);
        if (lane == 0) warp_sums[0] = v;
    }
    __syncthreads();
    return warp_sums[0];
}

// out[row] = residual[row] + LayerNorm(x[row]) (residual optional).
// Rows are strided views; out may alias residual elementwise.
extern "C" __global__ void layernorm(
    const float* __restrict__ x, int in_stride, int in_off, int width,
    const float* __restrict__ weight, const float* __restrict__ bias,
    float* __restrict__ out, int out_stride, int out_off,
    const float* __restrict__ residual, int res_stride, int res_off) {
    int row = blockIdx.x;
    const float* xr = x + (long long)row * in_stride + in_off;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) sum += xr[i];
    float mean = block_reduce_sum(sum) / width;
    float var = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float d = xr[i] - mean;
        var += d * d;
    }
    float inv = rsqrtf(block_reduce_sum(var) / width + 1e-5f);
    float* orow = out + (long long)row * out_stride + out_off;
    const float* rrow = residual ? residual + (long long)row * res_stride + res_off : nullptr;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float v = (xr[i] - mean) * inv * weight[i] + bias[i];
        if (rrow) v += rrow[i];
        orow[i] = v;
    }
}

// x[token, width] = x * scale + shift, in place. One block per token.
extern "C" __global__ void affine(float* __restrict__ x, int width,
                                  const float* __restrict__ scale,
                                  const float* __restrict__ shift) {
    float* row = x + (long long)blockIdx.x * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        row[i] = row[i] * scale[i] + shift[i];
    }
}

// out[b, a, width] = x[a, b, width]. One block per (a, b) pair.
extern "C" __global__ void transpose_ab(const float* __restrict__ x,
                                        int a_dim, int b_dim, int width,
                                        float* __restrict__ out) {
    int a = blockIdx.y;
    int b = blockIdx.x;
    const float* src = x + ((long long)a * b_dim + b) * width;
    float* dst = out + ((long long)b * a_dim + a) * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) dst[i] = src[i];
}

// out[token, 2*width] = cat(h + x, f + x). One block per token.
extern "C" __global__ void cat_add(const float* __restrict__ h,
                                   const float* __restrict__ f,
                                   const float* __restrict__ x, int width,
                                   float* __restrict__ out) {
    long long base = (long long)blockIdx.x * width;
    float* dst = out + (long long)blockIdx.x * 2 * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float xv = x[base + i];
        dst[i] = h[base + i] + xv;
        dst[width + i] = f[base + i] + xv;
    }
}

// Rotary embedding on the Q and K thirds of qkv[token, 3*width],
// in place. One block per token, threads cover 2*heads*head_dim/2
// pairs (512 for this model). inv[i] = 10000^(-i/(head_dim/2)).
extern "C" __global__ void rope(float* __restrict__ qkv, int seq,
                                int width, int heads, int head_dim,
                                const float* __restrict__ inv) {
    int token = blockIdx.x;
    int t = token % seq;
    int half = head_dim >> 1;
    int pairs = 2 * heads * half;
    float* row = qkv + (long long)token * 3 * width;
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        int i = p % half;
        int tmp = p / half;
        int h = tmp % heads;
        int third = tmp / heads;
        float angle = t * inv[i];
        float c = cosf(angle);
        float s = sinf(angle);
        int base = third * width + h * head_dim;
        float x1 = row[base + i];
        float x2 = row[base + i + half];
        row[base + i] = x1 * c - x2 * s;
        row[base + i + half] = x1 * s + x2 * c;
    }
}

// Split qkv[batch, seq, 3*width] into per-head q (fp32), k and v
// (fp16 or fp32) buffers laid out [batch*heads, seq, head_dim].
// One block per token, threads cover width.
template <bool HALF_KV>
__device__ void extract_qkv_kernel(const float* __restrict__ qkv, int seq,
                                   int width, int heads, int head_dim,
                                   float* __restrict__ q, void* __restrict__ k,
                                   void* __restrict__ v) {
    int token = blockIdx.x;
    int batch = token / seq;
    int t = token % seq;
    const float* row = qkv + (long long)token * 3 * width;
    for (int w = threadIdx.x; w < width; w += blockDim.x) {
        int h = w / head_dim;
        int d = w % head_dim;
        long long dst = ((long long)(batch * heads + h) * seq + t) * head_dim + d;
        q[dst] = row[w];
        if (HALF_KV) {
            ((__half*)k)[dst] = __float2half(fminf(fmaxf(row[width + w], -65504.0f), 65504.0f));
            ((__half*)v)[dst] = __float2half(fminf(fmaxf(row[2 * width + w], -65504.0f), 65504.0f));
        } else {
            ((float*)k)[dst] = row[width + w];
            ((float*)v)[dst] = row[2 * width + w];
        }
    }
}

extern "C" __global__ void extract_qkv_half(const float* qkv, int seq,
                                            int width, int heads, int head_dim,
                                            float* q, void* k, void* v) {
    extract_qkv_kernel<true>(qkv, seq, width, heads, head_dim, q, k, v);
}

extern "C" __global__ void extract_qkv_fp32(const float* qkv, int seq,
                                            int width, int heads, int head_dim,
                                            float* q, void* k, void* v) {
    extract_qkv_kernel<false>(qkv, seq, width, heads, head_dim, q, k, v);
}

// Softmax over each row of width, in place. One block per row.
extern "C" __global__ void softmax_rows(float* __restrict__ x, int width) {
    float* row = x + (long long)blockIdx.x * width;
    float local_max = -1e30f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        local_max = fmaxf(local_max, row[i]);
    }
    // Block max through shared memory.
    __shared__ float warp_max[16];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    float v = local_max;
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, s));
    if (lane == 0) warp_max[warp] = v;
    __syncthreads();
    int warps = (blockDim.x + 31) >> 5;
    v = (threadIdx.x < warps) ? warp_max[threadIdx.x] : -1e30f;
    if (warp == 0) {
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, s));
        if (lane == 0) warp_max[0] = v;
    }
    __syncthreads();
    float max_v = warp_max[0];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float e = __expf(row[i] - max_v);
        row[i] = e;
        sum += e;
    }
    float inv = 1.0f / block_reduce_sum(sum);
    for (int i = threadIdx.x; i < width; i += blockDim.x) row[i] *= inv;
}

// out[batch, seq, width] = pv[batch*heads, seq, head_dim] scattered
// back to token layout. One block per token.
extern "C" __global__ void scatter_attn(const float* __restrict__ pv, int seq,
                                        int width, int heads, int head_dim,
                                        float* __restrict__ out) {
    int token = blockIdx.x;
    int batch = token / seq;
    int t = token % seq;
    float* dst = out + (long long)token * width;
    for (int w = threadIdx.x; w < width; w += blockDim.x) {
        int h = w / head_dim;
        int d = w % head_dim;
        dst[w] = pv[((long long)(batch * heads + h) * seq + t) * head_dim + d];
    }
}

// Exclusive self-attention correction, in place on out: remove each
// token's own value component. One warp per (batch, t, head).
extern "C" __global__ void exclusive(float* __restrict__ out,
                                     const float* __restrict__ qkv, int seq,
                                     int width, int heads, int head_dim) {
    int warp = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int h = warp % heads;
    int token = warp / heads;
    const float* v = qkv + (long long)token * 3 * width + 2 * width + h * head_dim;
    float* o = out + (long long)token * width + h * head_dim;
    float dot = 0.0f;
    float norm = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        dot += o[d] * v[d];
        norm += v[d] * v[d];
    }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        dot += __shfl_down_sync(0xffffffffu, dot, s);
        norm += __shfl_down_sync(0xffffffffu, norm, s);
    }
    dot = __shfl_sync(0xffffffffu, dot, 0);
    norm = __shfl_sync(0xffffffffu, norm, 0);
    float coef = dot / fmaxf(norm, 1e-6f);
    for (int d = lane; d < head_dim; d += 32) o[d] -= coef * v[d];
    (void)seq;
}

// ------------------------------------------------------------------
// Mamba: depthwise causal conv + SiLU and the selective scan.
// One thread per (row, channel); the sequence loop is sequential,
// matching the recurrence exactly. State dimension is 16 for this
// model (checked on the host before the CUDA path is chosen).
// ------------------------------------------------------------------

// out[row, t, ch] = silu(bias + sum_j w[j, ch] * xz[row, t-3+j, ch])
// in scan order (reverse flips the sequence). xz rows have stride
// xz_stride (the z half sits after the x half); out is compact.
extern "C" __global__ void conv_silu(const float* __restrict__ xz, int seq,
                                     int inner, int xz_stride, int reverse,
                                     const float* __restrict__ conv_w,
                                     const float* __restrict__ bias,
                                     float* __restrict__ out) {
    int row = blockIdx.y;
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= inner) return;
    const float* src = xz + (long long)row * seq * xz_stride + ch;
    float* dst = out + (long long)row * seq * inner + ch;
    float w0 = conv_w[ch];
    float w1 = conv_w[inner + ch];
    float w2 = conv_w[2 * inner + ch];
    float w3 = conv_w[3 * inner + ch];
    float b = bias[ch];
    for (int s = 0; s < seq; s++) {
        int t = reverse ? seq - 1 - s : s;
        float acc = b;
        // Neighbours in scan order: s-3, s-2, s-1, s.
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int ss = s - 3 + j;
            if (ss >= 0) {
                int tt = reverse ? seq - 1 - ss : ss;
                float w = j == 0 ? w0 : j == 1 ? w1 : j == 2 ? w2 : w3;
                acc += w * src[(long long)tt * xz_stride];
            }
        }
        dst[(long long)t * inner] = acc / (1.0f + __expf(-acc));
    }
}

// Selective scan: h = exp(delta * a) * h + delta * b * u;
// y = (c . h + d * u) * silu(z). u is the conv output [rows, seq,
// inner], z is strided inside xz, delta is [rows, seq, inner], and
// b/c are columns of xbc [rows, seq, xbc_width] at dt_rank and
// dt_rank + 16. a_t is [16, inner] (already -exp(A_log)).
extern "C" __global__ void selective_scan(
    const float* __restrict__ u, const float* __restrict__ delta,
    const float* __restrict__ xbc, int xbc_width, int dt_rank,
    const float* __restrict__ z, int z_stride,
    const float* __restrict__ a_t, const float* __restrict__ d,
    int seq, int inner, int reverse, float* __restrict__ y) {
    int row = blockIdx.y;
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= inner) return;
    long long token0 = (long long)row * seq;
    const float* u_row = u + token0 * inner + ch;
    const float* d_row = delta + token0 * inner + ch;
    const float* z_row = z + token0 * z_stride + ch;
    const float* xbc_row = xbc + token0 * xbc_width;
    float* y_row = y + token0 * inner + ch;
    float a[16];
    #pragma unroll
    for (int n = 0; n < 16; n++) a[n] = a_t[n * inner + ch];
    float dch = d[ch];
    float h[16];
    #pragma unroll
    for (int n = 0; n < 16; n++) h[n] = 0.0f;
    for (int s = 0; s < seq; s++) {
        int t = reverse ? seq - 1 - s : s;
        float step = d_row[(long long)t * inner];
        float x = u_row[(long long)t * inner];
        float drive = step * x;
        const float* bt = xbc_row + (long long)t * xbc_width + dt_rank;
        const float* ct = bt + 16;
        float out = x * dch;
        #pragma unroll
        for (int n = 0; n < 16; n++) {
            float hv = __expf(step * a[n]) * h[n] + drive * bt[n];
            h[n] = hv;
            out += hv * ct[n];
        }
        float zv = z_row[(long long)t * z_stride];
        y_row[(long long)t * inner] = out * (zv / (1.0f + __expf(-zv)));
    }
}

// ------------------------------------------------------------------
// STFT / iSTFT and the bounded mask correction. One block per
// frame, radix-2 FFT in shared memory (n_fft = 2048 here).
// ------------------------------------------------------------------

__device__ __forceinline__ int bit_reverse(int i, int bits) {
    return __brev(i) >> (32 - bits);
}

// Iterative FFT over shared re/im, twiddles in shared tw_re/tw_im
// (exp(sign * 2*pi*i*k/n) for k < n/2). blockDim.x = n/4 threads.
__device__ void fft_shared(float* re, float* im, const float* tw_re,
                           const float* tw_im, int n) {
    for (int len = 2; len <= n; len <<= 1) {
        int half = len >> 1;
        int step = n / len;
        for (int b = threadIdx.x; b < n / 2; b += blockDim.x) {
            int group = b / half;
            int k = b % half;
            int i1 = group * len + k;
            int i2 = i1 + half;
            float wr = tw_re[k * step];
            float wi = tw_im[k * step];
            float xr = re[i2] * wr - im[i2] * wi;
            float xi = re[i2] * wi + im[i2] * wr;
            re[i2] = re[i1] - xr;
            im[i2] = im[i1] - xi;
            re[i1] += xr;
            im[i1] += xi;
        }
        __syncthreads();
    }
}

__device__ void make_twiddles(float* tw_re, float* tw_im, int n, float sign) {
    for (int k = threadIdx.x; k < n / 2; k += blockDim.x) {
        float angle = sign * 6.283185307179586f * k / n;
        tw_re[k] = cosf(angle);
        tw_im[k] = sinf(angle);
    }
    __syncthreads();
}

// spec[frame, bins, 2] from mono audio with center padding (reflect
// for long clips, zero for short ones, matching the CPU STFT).
extern "C" __global__ void stft(const float* __restrict__ audio, int len,
                                int n_fft, int hop, int bins, int bits,
                                const float* __restrict__ window,
                                float* __restrict__ spec) {
    __shared__ float re[2048];
    __shared__ float im[2048];
    __shared__ float tw_re[1024];
    __shared__ float tw_im[1024];
    int frame = blockIdx.x;
    int pad = n_fft >> 1;
    int start = frame * hop - pad;
    int reflect = len > pad;
    for (int i = threadIdx.x; i < n_fft; i += blockDim.x) {
        int idx = start + i;
        float v = 0.0f;
        if (idx >= 0 && idx < len) {
            v = audio[idx];
        } else if (reflect) {
            int period = 2 * (len - 1);
            int mm = idx % period;
            if (mm < 0) mm += period;
            if (mm >= len) mm = period - mm;
            v = audio[mm];
        }
        int r = bit_reverse(i, bits);
        re[r] = v * window[i];
        im[r] = 0.0f;
    }
    __syncthreads();
    make_twiddles(tw_re, tw_im, n_fft, -1.0f);
    fft_shared(re, im, tw_re, tw_im, n_fft);
    float* dst = spec + (long long)frame * bins * 2;
    for (int b = threadIdx.x; b < bins; b += blockDim.x) {
        dst[b * 2] = re[b];
        dst[b * 2 + 1] = im[b];
    }
}

// frame_out[frame, n_fft] = window * IFFT(spec[frame]) with the
// conjugate-symmetric spectrum rebuilt, as in the CPU iSTFT.
extern "C" __global__ void istft_frames(const float* __restrict__ spec,
                                        int n_fft, int bins, int bits,
                                        const float* __restrict__ window,
                                        float* __restrict__ frame_out) {
    __shared__ float re[2048];
    __shared__ float im[2048];
    __shared__ float tw_re[1024];
    __shared__ float tw_im[1024];
    int frame = blockIdx.x;
    const float* src = spec + (long long)frame * bins * 2;
    for (int i = threadIdx.x; i < n_fft; i += blockDim.x) {
        float vr, vi;
        if (i < bins) {
            vr = src[i * 2];
            vi = src[i * 2 + 1];
        } else {
            int b = n_fft - i;
            vr = src[b * 2];
            vi = -src[b * 2 + 1];
        }
        int r = bit_reverse(i, bits);
        re[r] = vr;
        im[r] = vi;
    }
    __syncthreads();
    make_twiddles(tw_re, tw_im, n_fft, 1.0f);
    fft_shared(re, im, tw_re, tw_im, n_fft);
    float* dst = frame_out + (long long)frame * n_fft;
    float scale = 1.0f / n_fft;
    for (int i = threadIdx.x; i < n_fft; i += blockDim.x) {
        dst[i] = re[i] * scale * window[i];
    }
}

// voice[i] = audio[i] + overlap-add correction at sample i, with
// the squared-window envelope normalization of the CPU iSTFT.
extern "C" __global__ void overlap_add(const float* __restrict__ frame_out,
                                       int frames, int n_fft, int hop,
                                       const float* __restrict__ window,
                                       const float* __restrict__ audio,
                                       int len, float* __restrict__ voice) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    int idx = i + (n_fft >> 1);
    int t_hi = idx / hop;
    if (t_hi >= frames) t_hi = frames - 1;
    int t_lo = (idx - n_fft) / hop + 1;
    if (t_lo < 0) t_lo = 0;
    float acc = 0.0f;
    float envelope = 0.0f;
    for (int t = t_lo; t <= t_hi; t++) {
        int j = idx - t * hop;
        if (j < 0 || j >= n_fft) continue;
        acc += frame_out[(long long)t * n_fft + j];
        envelope += window[j] * window[j];
    }
    float correction = envelope > 1e-11f ? acc / envelope : 0.0f;
    voice[i] = audio[i] + correction;
}

// Bounded complex mask + bounded residual, in place on spec.
// raw[frame, bins, 4] holds the decoder head output.
extern "C" __global__ void correction(float* __restrict__ spec,
                                      const float* __restrict__ raw,
                                      int bins, float bound, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const float* r = raw + (long long)idx * 4;
    float mask_re = 2.0f * tanhf(r[0]);
    float mask_im = 2.0f * tanhf(r[1]);
    float res_re = tanhf(r[2]);
    float res_im = tanhf(r[3]);
    float spec_re = spec[idx * 2];
    float spec_im = spec[idx * 2 + 1];
    float magnitude = sqrtf(spec_re * spec_re + spec_im * spec_im);
    float norm = fmaxf(sqrtf(res_re * res_re + res_im * res_im), 1.0f);
    float res_scale = bound * magnitude / norm;
    spec[idx * 2] = spec_re * mask_re - spec_im * mask_im + res_re * res_scale;
    spec[idx * 2 + 1] = spec_re * mask_im + spec_im * mask_re + res_im * res_scale;
}
