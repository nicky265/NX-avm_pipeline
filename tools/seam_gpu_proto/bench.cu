// Standalone CUDA prototype for per-frame seam placement on the AVM panorama.
//
// Stage A  low-res grey remap of the 4 source frames through the shipped LUT
//          (tex2D bilinear), output 1/N panorama greys + validity
// Stage B  per-seam cost map inside the overlap bands:
//            "abs"  : |I_a - I_b|
//            "grad" : 0.4*norm_p5p95(|I_a-I_b|) + 0.4*norm_p5p95(||grad_a-grad_b||^2)
// Stage C  Viterbi/DP, one thread block per seam (columns parallel, rows
//          serial, shared double buffer), then the same median9 + MA9 post
//          filter that seam.solve_seam applies
// Stage D  per-row int16 seam offset table (768x4) and a banded update of the
//          full-resolution 3072x768x4 feather weight buffer
//
// The DP is fed the corridor energy exported by prep_inputs.py (produced with
// the unmodified reference math), so the parity check isolates the DP.

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#define CK(x)                                                              \
    do {                                                                   \
        cudaError_t e_ = (x);                                              \
        if (e_ != cudaSuccess) {                                           \
            std::fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__,   \
                         cudaGetErrorString(e_));                          \
            std::exit(1);                                                  \
        }                                                                  \
    } while (0)

static const float kBig = 1e6f;
static const float kLam = 0.05f;
static const float kKappa = 0.05f;
static const float kEgMax = 8.4e6f;
static const int kSeams = 4;

// --------------------------------------------------------------------------
// host helpers
// --------------------------------------------------------------------------
static std::vector<float> read_f32(const std::string& path, size_t count) {
    std::vector<float> out(count);
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "cannot open %s\n", path.c_str());
        std::exit(1);
    }
    f.read(reinterpret_cast<char*>(out.data()), std::streamsize(count * sizeof(float)));
    if (static_cast<size_t>(f.gcount()) != count * sizeof(float)) {
        std::fprintf(stderr, "short read %s\n", path.c_str());
        std::exit(1);
    }
    return out;
}

static std::vector<int32_t> read_i32(const std::string& path, size_t count) {
    std::vector<int32_t> out(count);
    std::ifstream f(path, std::ios::binary);
    f.read(reinterpret_cast<char*>(out.data()), std::streamsize(count * sizeof(int32_t)));
    if (static_cast<size_t>(f.gcount()) != count * sizeof(int32_t)) {
        std::fprintf(stderr, "short read %s\n", path.c_str());
        std::exit(1);
    }
    return out;
}

static std::vector<uint8_t> read_u8(const std::string& path, size_t count) {
    std::vector<uint8_t> out(count);
    std::ifstream f(path, std::ios::binary);
    f.read(reinterpret_cast<char*>(out.data()), std::streamsize(count));
    if (static_cast<size_t>(f.gcount()) != count) {
        std::fprintf(stderr, "short read %s\n", path.c_str());
        std::exit(1);
    }
    return out;
}

static float percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0f;
    std::sort(v.begin(), v.end());
    const double pos = p * (v.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = std::min(lo + 1, v.size() - 1);
    const double frac = pos - lo;
    return static_cast<float>(v[lo] * (1.0 - frac) + v[hi] * frac);
}

// --------------------------------------------------------------------------
// stage A
// --------------------------------------------------------------------------
struct CamArgs {
    cudaTextureObject_t tex[4];
    const float* mx[4];
    const float* my[4];
    const uint8_t* valid[4];
    float* out[4];
    uint8_t* out_valid[4];
};

__global__ void remap_gray_kernel(CamArgs a, int per_cam) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= per_cam) return;
    const int cam = blockIdx.y;
    if (!a.valid[cam][idx]) {
        a.out[cam][idx] = 0.0f;
        a.out_valid[cam][idx] = 0;
        return;
    }
    a.out[cam][idx] = tex2D<float>(a.tex[cam], a.mx[cam][idx] + 0.5f,
                                   a.my[cam][idx] + 0.5f);
    a.out_valid[cam][idx] = 1;
}

// --------------------------------------------------------------------------
// small device helpers
// --------------------------------------------------------------------------
__device__ __forceinline__ int refl101(int i, int n) {
    if (i < 0) return 1;  // only +-1 is requested
    if (i >= n) return n - 2;
    return i;
}

__device__ __forceinline__ float sobel_dx(const float* p, int x, int y, int w, int h) {
    const int xm = refl101(x - 1, w), xp = refl101(x + 1, w);
    const int ym = refl101(y - 1, h), yp = refl101(y + 1, h);
    return -p[ym * w + xm] - 2.0f * p[y * w + xm] - p[yp * w + xm] +
           p[ym * w + xp] + 2.0f * p[y * w + xp] + p[yp * w + xp];
}

__device__ __forceinline__ float sobel_dy(const float* p, int x, int y, int w, int h) {
    const int xm = refl101(x - 1, w), xp = refl101(x + 1, w);
    const int ym = refl101(y - 1, h), yp = refl101(y + 1, h);
    return -p[ym * w + xm] - 2.0f * p[ym * w + x] - p[ym * w + xp] +
           p[yp * w + xm] + 2.0f * p[yp * w + x] + p[yp * w + xp];
}

__device__ __forceinline__ int pair_a(int seam) {
    return seam == 0 ? 0 : (seam == 1 ? 3 : (seam == 2 ? 2 : 1));
}
__device__ __forceinline__ int pair_b(int seam) {
    return seam == 0 ? 3 : (seam == 1 ? 2 : (seam == 2 ? 1 : 0));
}
__device__ __forceinline__ const float* pick_w(const float* w0, const float* w1,
                                               const float* w2, const float* w3, int c) {
    return c == 0 ? w0 : (c == 1 ? w1 : (c == 2 ? w2 : w3));
}
__device__ __forceinline__ const uint8_t* pick_v(const uint8_t* v0, const uint8_t* v1,
                                                 const uint8_t* v2, const uint8_t* v3, int c) {
    return c == 0 ? v0 : (c == 1 ? v1 : (c == 2 ? v2 : v3));
}

// --------------------------------------------------------------------------
// stage B
// --------------------------------------------------------------------------
__global__ void hist_kernel(const float* __restrict__ w0, const float* __restrict__ w1,
                            const float* __restrict__ w2, const float* __restrict__ w3,
                            const uint8_t* __restrict__ v0, const uint8_t* __restrict__ v1,
                            const uint8_t* __restrict__ v2, const uint8_t* __restrict__ v3,
                            int h, int w, int blocks_per_seam,
                            unsigned int* __restrict__ hist) {
    extern __shared__ unsigned int sh[];  // 256 ec bins + 1024 eg bins
    unsigned int* sh_ec = sh;
    unsigned int* sh_eg = sh + 256;
    for (int i = threadIdx.x; i < 1280; i += blockDim.x) sh[i] = 0u;
    __syncthreads();

    const int seam = blockIdx.y;
    const int a = pair_a(seam), b = pair_b(seam);
    const float* wa = pick_w(w0, w1, w2, w3, a);
    const float* wb = pick_w(w0, w1, w2, w3, b);
    const uint8_t* va = pick_v(v0, v1, v2, v3, a);
    const uint8_t* vb = pick_v(v0, v1, v2, v3, b);

    for (int y = blockIdx.x; y < h; y += blocks_per_seam) {
        for (int x = threadIdx.x; x < w; x += blockDim.x) {
            const int idx = y * w + x;
            if (!(va[idx] && vb[idx])) continue;
            const float ec = fabsf(wa[idx] - wb[idx]);
            const float gx = sobel_dx(wa, x, y, w, h) - sobel_dx(wb, x, y, w, h);
            const float gy = sobel_dy(wa, x, y, w, h) - sobel_dy(wb, x, y, w, h);
            const float eg = gx * gx + gy * gy;
            int be = static_cast<int>(ec);
            if (be < 0) be = 0;
            if (be > 255) be = 255;
            int bg = static_cast<int>(log10f(eg + 1.0f) / log10f(kEgMax + 1.0f) * 1023.0f);
            if (bg < 0) bg = 0;
            if (bg > 1023) bg = 1023;
            atomicAdd(&sh_ec[be], 1u);
            atomicAdd(&sh_eg[bg], 1u);
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 256; i += blockDim.x)
        if (sh_ec[i]) atomicAdd(&hist[seam * 1281 + i], sh_ec[i]);
    for (int i = threadIdx.x; i < 1024; i += blockDim.x)
        if (sh_eg[i]) atomicAdd(&hist[seam * 1281 + 256 + i], sh_eg[i]);
}

__global__ void hist_finalize_kernel(const unsigned int* __restrict__ hist, int nseams,
                                     float* __restrict__ norm) {
    const int seam = threadIdx.x;
    if (seam >= nseams) return;
    const unsigned int* h = hist + seam * 1281;
    unsigned long long total = 0;
    for (int i = 0; i < 256; i++) total += h[i];
    float ec_lo = 0.0f, ec_hi = 1.0f;
    if (total > 0) {
        const double t5 = 0.05 * static_cast<double>(total);
        const double t95 = 0.95 * static_cast<double>(total);
        unsigned long long c = 0;
        int b5 = 255, b95 = 255;
        for (int i = 0; i < 256; i++) {
            c += h[i];
            if (b5 == 255 && static_cast<double>(c) >= t5) b5 = i;
            if (static_cast<double>(c) >= t95) {
                b95 = i;
                break;
            }
        }
        ec_lo = b5 + 0.5f;
        ec_hi = b95 + 0.5f;
    }
    unsigned long long total_g = 0;
    for (int i = 0; i < 1024; i++) total_g += h[256 + i];
    float eg_lo = 0.0f, eg_hi = 1.0f;
    if (total_g > 0) {
        const double t5 = 0.05 * static_cast<double>(total_g);
        const double t95 = 0.95 * static_cast<double>(total_g);
        unsigned long long c = 0;
        int b5 = 1023, b95 = 1023;
        for (int i = 0; i < 1024; i++) {
            c += h[256 + i];
            if (b5 == 1023 && static_cast<double>(c) >= t5) b5 = i;
            if (static_cast<double>(c) >= t95) {
                b95 = i;
                break;
            }
        }
        const float lg = log10f(kEgMax + 1.0f);
        eg_lo = powf(10.0f, ((b5 + 0.5f) / 1024.0f) * lg) - 1.0f;
        eg_hi = powf(10.0f, ((b95 + 0.5f) / 1024.0f) * lg) - 1.0f;
    }
    norm[seam * 4 + 0] = ec_lo;
    norm[seam * 4 + 1] = ec_hi;
    norm[seam * 4 + 2] = eg_lo;
    norm[seam * 4 + 3] = eg_hi;
}

__global__ void combine_kernel(const float* __restrict__ w0, const float* __restrict__ w1,
                               const float* __restrict__ w2, const float* __restrict__ w3,
                               const int* __restrict__ lo, const int* __restrict__ hi,
                               const float* __restrict__ norm, int h, int wmax, int w,
                               int variant, float* __restrict__ out) {
    const int seam = blockIdx.y;
    const int total = h * wmax;
    const int a = pair_a(seam), b = pair_b(seam);
    const float* wa = pick_w(w0, w1, w2, w3, a);
    const float* wb = pick_w(w0, w1, w2, w3, b);
    const float* nm = norm + seam * 4;
    lo += seam * h;
    hi += seam * h;
    float* dst = out + static_cast<size_t>(seam) * total;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += blockDim.x * gridDim.x) {
        const int r = idx / wmax;
        const int j = idx - r * wmax;
        const int n = hi[r] - lo[r] + 1;
        if (lo[r] < 0 || j >= n) {
            dst[idx] = 0.0f;
            continue;
        }
        const int x = lo[r] + j;
        const float ec = fabsf(wa[r * w + x] - wb[r * w + x]);
        if (variant == 0) {
            dst[idx] = ec;
        } else {
            const float gx = sobel_dx(wa, x, r, w, h) - sobel_dx(wb, x, r, w, h);
            const float gy = sobel_dy(wa, x, r, w, h) - sobel_dy(wb, x, r, w, h);
            const float eg = gx * gx + gy * gy;
            float nec = (ec - nm[0]) / fmaxf(nm[1] - nm[0], 1e-9f);
            float neg = (eg - nm[2]) / fmaxf(nm[3] - nm[2], 1e-9f);
            nec = fminf(fmaxf(nec, 0.0f), 1.0f);
            neg = fminf(fmaxf(neg, 0.0f), 1.0f);
            dst[idx] = 0.4f * nec + 0.4f * neg;
        }
    }
}

// --------------------------------------------------------------------------
// stage C
// --------------------------------------------------------------------------
__global__ void dp_kernel(const float* __restrict__ E, const uint8_t* __restrict__ band,
                          const float* __restrict__ xeq, const int* __restrict__ lo,
                          const int* __restrict__ hi, int h, int wmax, int corridor,
                          int8_t* __restrict__ choice, float* __restrict__ raw) {
    extern __shared__ float sm[];
    float* prev = sm;
    float* cur = sm + wmax;
    float* path = sm + 2 * wmax;
    const int seam = blockIdx.x;
    const size_t stride = static_cast<size_t>(h) * wmax;
    E += seam * stride;
    band += seam * stride;
    choice += seam * stride;
    lo += seam * h;
    hi += seam * h;
    xeq += seam * h;
    raw += seam * h;

    for (int i = threadIdx.x; i < h; i += blockDim.x) path[i] = NAN;

    int plo = 0, phi = -1, first = -1, last = -1;
    for (int r = 0; r < h; r++) {
        const int l = lo[r], u = hi[r];
        if (l < 0) continue;
        const int n = u - l + 1;
        const float center = xeq[r];
        const bool first_row = (first < 0);
        for (int j = threadIdx.x; j < n; j += blockDim.x) {
            const int col = l + j;
            const int cell = r * wmax + j;
            float e = E[cell];
            if (!band[cell]) e = kBig;
            float c;
            if (first_row) {
                c = e + kKappa * fabsf(static_cast<float>(col) - center) /
                            static_cast<float>(corridor);
                choice[cell] = 0;
            } else {
                float best = 1e30f;
                int8_t ch = 0;
                int pc = col - 1;
                if (pc >= plo && pc <= phi) {
                    const float cand = prev[pc - plo] + kLam;
                    if (cand < best) {
                        best = cand;
                        ch = -1;
                    }
                }
                pc = col;
                if (pc >= plo && pc <= phi) {
                    const float cand = prev[pc - plo];
                    if (cand < best) {
                        best = cand;
                        ch = 0;
                    }
                }
                pc = col + 1;
                if (pc >= plo && pc <= phi) {
                    const float cand = prev[pc - plo] + kLam;
                    if (cand < best) {
                        best = cand;
                        ch = 1;
                    }
                }
                c = e + best;
                choice[cell] = ch;
            }
            cur[j] = c;
        }
        __syncthreads();
        for (int j = threadIdx.x; j < n; j += blockDim.x) prev[j] = cur[j];
        __syncthreads();
        plo = l;
        phi = u;
        if (first < 0) first = r;
        last = r;
    }

    if (threadIdx.x == 0 && last >= 0) {
        const int n = phi - plo + 1;
        int best = 0;
        float bv = prev[0];
        for (int j = 1; j < n; j++) {
            if (prev[j] < bv) {
                bv = prev[j];
                best = j;
            }
        }
        int col = plo + best;
        for (int r = last; r >= 0; r--) {
            if (lo[r] < 0) continue;
            path[r] = static_cast<float>(col);
            if (r == first) break;
            const int idx = col - lo[r];
            if (idx < 0 || idx >= wmax) break;
            col += static_cast<int>(choice[r * wmax + idx]);
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < h; i += blockDim.x) raw[i] = path[i];
}


// Warp-per-seam DP: all seams live in one block (4 warps on one SM) so the four
// independent row chains interleave and hide the global/local latency that the
// block-per-seam version pays serially.  Per-warp double buffer, __syncwarp only.
__global__ void dp_warp_kernel(const float* __restrict__ E, const uint8_t* __restrict__ band,
                               const float* __restrict__ xeq, const int* __restrict__ lo,
                               const int* __restrict__ hi, int h, int wmax, int corridor,
                               int8_t* __restrict__ choice, float* __restrict__ raw,
                               int nseams) {
    extern __shared__ float smw[];  // nseams * 2 * wmax
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= nseams) return;
    const size_t stride = static_cast<size_t>(h) * wmax;
    const float* Ew = E + warp * stride;
    const uint8_t* Bw = band + warp * stride;
    int8_t* Cw = choice + warp * stride;
    const int* low = lo + warp * h;
    const int* hiv = hi + warp * h;
    const float* xq = xeq + warp * h;
    float* rw = raw + warp * h;
    float* buf = smw + warp * 2 * wmax;

    for (int i = lane; i < h; i += 32) rw[i] = NAN;

    int cur = 0, prv = 1;
    int plo = 0, phi = -1, first = -1, last = -1;
    for (int r = 0; r < h; r++) {
        const int l = low[r], u = hiv[r];
        if (l < 0) continue;
        const int n = u - l + 1;
        const float center = xq[r];
        const bool first_row = (first < 0);
        for (int j = lane; j < n; j += 32) {
            const int col = l + j;
            const int cell = r * wmax + j;
            float e = Ew[cell];
            if (!Bw[cell]) e = kBig;
            float c;
            if (first_row) {
                c = e + kKappa * fabsf(static_cast<float>(col) - center) /
                            static_cast<float>(corridor);
                Cw[cell] = 0;
            } else {
                float best = 1e30f;
                int8_t ch = 0;
                int pc = col - 1;
                if (pc >= plo && pc <= phi) {
                    const float cand = buf[prv * wmax + (pc - plo)] + kLam;
                    if (cand < best) { best = cand; ch = -1; }
                }
                pc = col;
                if (pc >= plo && pc <= phi) {
                    const float cand = buf[prv * wmax + (pc - plo)];
                    if (cand < best) { best = cand; ch = 0; }
                }
                pc = col + 1;
                if (pc >= plo && pc <= phi) {
                    const float cand = buf[prv * wmax + (pc - plo)] + kLam;
                    if (cand < best) { best = cand; ch = 1; }
                }
                c = e + best;
                Cw[cell] = ch;
            }
            buf[cur * wmax + j] = c;
        }
        __syncwarp();
        const int t = cur;
        cur = prv;
        prv = t;
        plo = l;
        phi = u;
        if (first < 0) first = r;
        last = r;
    }

    if (lane == 0 && last >= 0) {
        const int n = phi - plo + 1;
        int best = 0;
        float bv = buf[prv * wmax];
        for (int j = 1; j < n; j++) {
            const float v = buf[prv * wmax + j];
            if (v < bv) { bv = v; best = j; }
        }
        int col = plo + best;
        for (int r = last; r >= 0; r--) {
            if (low[r] < 0) continue;
            rw[r] = static_cast<float>(col);
            if (r == first) break;
            const int idx = col - low[r];
            if (idx < 0 || idx >= wmax) break;
            col += static_cast<int>(Cw[r * wmax + idx]);
        }
    }
}

__global__ void filter_kernel(const float* __restrict__ raw, const float* __restrict__ xeq,
                              const int* __restrict__ lo, int h, int corridor, int width,
                              float* __restrict__ out) {
    extern __shared__ float sm[];
    float* interp = sm;
    float* med = sm + h;
    float* pat = sm + 2 * h;
    int* pv = reinterpret_cast<int*>(sm + 3 * h);
    int* nv = pv + h;

    const int seam = blockIdx.x;
    raw += seam * h;
    xeq += seam * h;
    lo += seam * h;
    out += seam * h;

    for (int i = threadIdx.x; i < h; i += blockDim.x) pat[i] = raw[i];
    __syncthreads();
    if (threadIdx.x == 0) {
        int last = -1;
        for (int i = 0; i < h; i++) {
            if (lo[i] >= 0) last = i;
            pv[i] = last;
        }
        int next = -1;
        for (int i = h - 1; i >= 0; i--) {
            if (lo[i] >= 0) next = i;
            nv[i] = next;
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < h; i += blockDim.x) {
        if (lo[i] >= 0) {
            interp[i] = pat[i];
        } else {
            const int a = pv[i], b = nv[i];
            if (a < 0) {
                interp[i] = b >= 0 ? pat[b] : 0.0f;
            } else if (b < 0) {
                interp[i] = pat[a];
            } else {
                const float t = static_cast<float>(i - a) / static_cast<float>(b - a);
                interp[i] = pat[a] + t * (pat[b] - pat[a]);
            }
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < h; i += blockDim.x) {
        float wv[9];
        for (int k = -4; k <= 4; k++) {
            int j = i + k;
            j = j < 0 ? 0 : (j >= h ? h - 1 : j);
            wv[k + 4] = interp[j];
        }
        for (int a = 1; a < 9; a++) {
            const float key = wv[a];
            int b = a - 1;
            while (b >= 0 && wv[b] > key) {
                wv[b + 1] = wv[b];
                b--;
            }
            wv[b + 1] = key;
        }
        med[i] = wv[4];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < h; i += blockDim.x) {
        float s = 0.0f;
        for (int k = -4; k <= 4; k++) {
            int j = i + k;
            j = j < 0 ? 0 : (j >= h ? h - 1 : j);
            s += med[j];
        }
        float v = s * (1.0f / 9.0f);
        if (lo[i] >= 0) {
            const float c = xeq[i];
            v = fminf(fmaxf(v, c - corridor), c + corridor);
            v = fminf(fmaxf(v, 0.0f), static_cast<float>(width - 1));
            out[i] = v;
        } else {
            out[i] = NAN;
        }
    }
}

// --------------------------------------------------------------------------
// stage D
// --------------------------------------------------------------------------
__global__ void offsets_kernel(const float* __restrict__ path, int h, int n, int full_h,
                               int16_t* __restrict__ out) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= full_h) return;
    const int gr = (r * h) / full_h;
    for (int s = 0; s < kSeams; s++) {
        const float v = path[s * h + gr];
        int col = __float2int_rn(v * static_cast<float>(n));
        if (!(v == v)) col = -1;
        else if (col < 0) col = 0;
        else if (col > 3071) col = 3071;
        out[static_cast<size_t>(s) * full_h + r] = static_cast<int16_t>(col);
    }
}

__global__ void band_weights_kernel(const int16_t* __restrict__ off, int full_h, int full_w,
                                    int feather, float* __restrict__ weights) {
    const int seam = blockIdx.y;
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= full_h) return;
    const int xs = off[static_cast<size_t>(seam) * full_h + r];
    if (xs < 0) return;
    const float half = feather * 0.5f;
    const int x0 = max(0, xs - feather / 2);
    const int x1 = min(full_w - 1, xs + feather / 2);
    const int a = pair_a(seam), b = pair_b(seam);
    const int idx = r * full_w;
    for (int x = x0; x <= x1; x++) {
        const float t = fminf(fmaxf((static_cast<float>(x) - (xs - half)) / feather, 0.0f), 1.0f);
        weights[static_cast<size_t>(a) * full_w * full_h + idx + x] = 1.0f - t;
        weights[static_cast<size_t>(b) * full_w * full_h + idx + x] = t;
    }
}

__global__ void fill_weights_kernel(float* __restrict__ w, size_t count, float value) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) w[i] = value;
}

// --------------------------------------------------------------------------
// host data
// --------------------------------------------------------------------------
struct SeamData {
    std::vector<int32_t> lo, hi;
    std::vector<float> xeq, e_abs, e_grad, ref_abs, ref_grad;
    std::vector<uint8_t> band;
};

struct ScaleData {
    int n = 1, h = 0, w = 0, wmax = 0, corridor = 0, feather = 0;
    std::vector<float> mapx[4], mapy[4], warp[4];
    std::vector<uint8_t> valid[4];
    SeamData seams[kSeams];
};

struct GpuScale {
    float* d_mapx[kSeams] = {};
    float* d_mapy[kSeams] = {};
    uint8_t* d_valid[kSeams] = {};
    float* d_warp[kSeams] = {};
    uint8_t* d_warp_valid[kSeams] = {};
    float* d_e_cpu_abs = nullptr;   // 4 * h*wmax
    float* d_e_cpu_grad = nullptr;  // 4 * h*wmax
    float* d_e_gpu = nullptr;       // 4 * h*wmax
    int8_t* d_choice = nullptr;     // 4 * h*wmax
    float* d_raw = nullptr;         // 4 * h
    float* d_final = nullptr;       // 4 * h
    float* d_xeq = nullptr;         // 4 * h
    int32_t* d_lo = nullptr;        // 4 * h
    int32_t* d_hi = nullptr;        // 4 * h
    uint8_t* d_band = nullptr;      // 4 * h*wmax
    unsigned int* d_hist = nullptr;
    float* d_norm = nullptr;
};

static void load_scale(const std::string& dir, int n, ScaleData& s) {
    s.n = n;
    s.h = 768 / n;
    s.w = 3072 / n;
    s.corridor = 96 / n;
    s.feather = std::max(2, 16 / n);
    s.wmax = 2 * s.corridor + 1;
    const std::string nd = dir + "/N" + std::to_string(n);
    for (int k = 0; k < kSeams; k++) {
        const std::string c = std::to_string(k);
        s.mapx[k] = read_f32(nd + "/mapx_c" + c + ".f32", size_t(s.h) * s.w);
        s.mapy[k] = read_f32(nd + "/mapy_c" + c + ".f32", size_t(s.h) * s.w);
        s.valid[k] = read_u8(nd + "/valid_c" + c + ".u8", size_t(s.h) * s.w);
        s.warp[k] = read_f32(nd + "/warp_c" + c + ".f32", size_t(s.h) * s.w);
    }
    for (int p = 0; p < kSeams; p++) {
        const std::string sp = std::to_string(p);
        SeamData& sd = s.seams[p];
        sd.lo = read_i32(nd + "/lo_s" + sp + ".i32", s.h);
        sd.hi = read_i32(nd + "/hi_s" + sp + ".i32", s.h);
        sd.xeq = read_f32(nd + "/xeq_s" + sp + ".f32", s.h);
        sd.e_abs = read_f32(nd + "/ecorr_abs_s" + sp + ".f32", size_t(s.h) * s.wmax);
        sd.e_grad = read_f32(nd + "/ecorr_grad_s" + sp + ".f32", size_t(s.h) * s.wmax);
        sd.band = read_u8(nd + "/bcorr_s" + sp + ".u8", size_t(s.h) * s.wmax);
        sd.ref_abs = read_f32(nd + "/ref_abs_s" + sp + ".f32", s.h);
        sd.ref_grad = read_f32(nd + "/ref_grad_s" + sp + ".f32", s.h);
    }
}

static void upload_scale(const ScaleData& s, GpuScale& g) {
    const size_t npix = size_t(s.h) * s.w;
    const size_t ncells = size_t(s.h) * s.wmax;
    for (int k = 0; k < kSeams; k++) {
        CK(cudaMalloc(&g.d_mapx[k], npix * sizeof(float)));
        CK(cudaMalloc(&g.d_mapy[k], npix * sizeof(float)));
        CK(cudaMalloc(&g.d_valid[k], npix));
        CK(cudaMalloc(&g.d_warp[k], npix * sizeof(float)));
        CK(cudaMalloc(&g.d_warp_valid[k], npix));
        CK(cudaMemcpy(g.d_mapx[k], s.mapx[k].data(), npix * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(g.d_mapy[k], s.mapy[k].data(), npix * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(g.d_valid[k], s.valid[k].data(), npix, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(g.d_warp[k], s.warp[k].data(), npix * sizeof(float), cudaMemcpyHostToDevice));
    }
    CK(cudaMalloc(&g.d_e_cpu_abs, kSeams * ncells * sizeof(float)));
    CK(cudaMalloc(&g.d_e_cpu_grad, kSeams * ncells * sizeof(float)));
    CK(cudaMalloc(&g.d_e_gpu, kSeams * ncells * sizeof(float)));
    CK(cudaMalloc(&g.d_choice, kSeams * ncells));
    CK(cudaMalloc(&g.d_raw, kSeams * s.h * sizeof(float)));
    CK(cudaMalloc(&g.d_final, kSeams * s.h * sizeof(float)));
    CK(cudaMalloc(&g.d_xeq, kSeams * s.h * sizeof(float)));
    CK(cudaMalloc(&g.d_lo, kSeams * s.h * sizeof(int32_t)));
    CK(cudaMalloc(&g.d_hi, kSeams * s.h * sizeof(int32_t)));
    CK(cudaMalloc(&g.d_band, kSeams * ncells));
    CK(cudaMalloc(&g.d_hist, kSeams * 1281 * sizeof(unsigned int)));
    CK(cudaMalloc(&g.d_norm, kSeams * 4 * sizeof(float)));
    for (int k = 0; k < kSeams; k++) {
        const SeamData& sd = s.seams[k];
        CK(cudaMemcpy(g.d_xeq + k * s.h, sd.xeq.data(), s.h * sizeof(float),
                      cudaMemcpyHostToDevice));
        CK(cudaMemcpy(g.d_lo + k * s.h, sd.lo.data(), s.h * sizeof(int32_t),
                      cudaMemcpyHostToDevice));
        CK(cudaMemcpy(g.d_hi + k * s.h, sd.hi.data(), s.h * sizeof(int32_t),
                      cudaMemcpyHostToDevice));
        CK(cudaMemcpy(g.d_band + k * ncells, sd.band.data(), ncells, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(g.d_e_cpu_abs + k * ncells, sd.e_abs.data(),
                      ncells * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(g.d_e_cpu_grad + k * ncells, sd.e_grad.data(),
                      ncells * sizeof(float), cudaMemcpyHostToDevice));
    }
}

static void free_scale(GpuScale& g) {
    for (int k = 0; k < kSeams; k++) {
        cudaFree(g.d_mapx[k]);
        cudaFree(g.d_mapy[k]);
        cudaFree(g.d_valid[k]);
        cudaFree(g.d_warp[k]);
        cudaFree(g.d_warp_valid[k]);
    }
    cudaFree(g.d_e_cpu_abs);
    cudaFree(g.d_e_cpu_grad);
    cudaFree(g.d_e_gpu);
    cudaFree(g.d_choice);
    cudaFree(g.d_raw);
    cudaFree(g.d_final);
    cudaFree(g.d_xeq);
    cudaFree(g.d_lo);
    cudaFree(g.d_hi);
    cudaFree(g.d_band);
    cudaFree(g.d_hist);
    cudaFree(g.d_norm);
    std::memset(&g, 0, sizeof(g));
}

// --------------------------------------------------------------------------
// launches
// --------------------------------------------------------------------------
static void launch_remap(const ScaleData& s, GpuScale& g, cudaTextureObject_t* tex,
                         cudaStream_t st) {
    CamArgs a{};
    for (int k = 0; k < kSeams; k++) {
        a.tex[k] = tex[k];
        a.mx[k] = g.d_mapx[k];
        a.my[k] = g.d_mapy[k];
        a.valid[k] = g.d_valid[k];
        a.out[k] = g.d_warp[k];
        a.out_valid[k] = g.d_warp_valid[k];
    }
    const int per_cam = s.h * s.w;
    const int threads = 256;
    const int blocks = (per_cam + threads - 1) / threads;
    remap_gray_kernel<<<dim3(blocks, kSeams), threads, 0, st>>>(a, per_cam);
}

static void launch_stage_b(const ScaleData& s, GpuScale& g, int nseams, int variant,
                           cudaStream_t st) {
    if (variant == 1) {
        const int blocks = 8;
        CK(cudaMemsetAsync(g.d_hist, 0, kSeams * 1281 * sizeof(unsigned int), st));
        hist_kernel<<<dim3(blocks, nseams), 256, 1280 * sizeof(unsigned int), st>>>(
            g.d_warp[0], g.d_warp[1], g.d_warp[2], g.d_warp[3], g.d_warp_valid[0],
            g.d_warp_valid[1], g.d_warp_valid[2], g.d_warp_valid[3], s.h, s.w, blocks,
            g.d_hist);
        hist_finalize_kernel<<<1, 4, 0, st>>>(g.d_hist, nseams, g.d_norm);
    }
    const int total = s.h * s.wmax;
    const int blocks = (total + 255) / 256;
    combine_kernel<<<dim3(blocks, nseams), 256, 0, st>>>(
        g.d_warp[0], g.d_warp[1], g.d_warp[2], g.d_warp[3], g.d_lo, g.d_hi, g.d_norm, s.h,
        s.wmax, s.w, variant, g.d_e_gpu);
}

static void launch_dp(const ScaleData& s, GpuScale& g, int nseams, cudaStream_t st) {
    const int threads = s.wmax <= 64 ? 64 : (s.wmax <= 128 ? 128 : 256);
    const size_t shm = size_t(2 * s.wmax + s.h) * sizeof(float);
    dp_kernel<<<nseams, threads, shm, st>>>(g.d_e_gpu, g.d_band, g.d_xeq, g.d_lo, g.d_hi, s.h,
                                            s.wmax, s.corridor, g.d_choice, g.d_raw);
}

static void launch_dp_warp(const ScaleData& s, GpuScale& g, int nseams, cudaStream_t st) {
    const size_t shm = size_t(nseams) * 2 * s.wmax * sizeof(float);
    dp_warp_kernel<<<1, 128, shm, st>>>(g.d_e_gpu, g.d_band, g.d_xeq, g.d_lo, g.d_hi, s.h,
                                        s.wmax, s.corridor, g.d_choice, g.d_raw, nseams);
}

static void launch_filter(const ScaleData& s, GpuScale& g, int nseams, cudaStream_t st) {
    const size_t fshm = size_t(5 * s.h) * sizeof(float);
    filter_kernel<<<nseams, 256, fshm, st>>>(g.d_raw, g.d_xeq, g.d_lo, s.h, s.corridor, s.w,
                                             g.d_final);
}

static void launch_offsets(const ScaleData& s, GpuScale& g, int16_t* d_off, cudaStream_t st) {
    offsets_kernel<<<3, 256, 0, st>>>(g.d_final, s.h, s.n, 768, d_off);
}

// --------------------------------------------------------------------------
// timing / parity
// --------------------------------------------------------------------------
static void record(const char* stage, int n, int seams, double p50, double p95, int iters,
                   const char* note) {
    std::printf("TIMING,%s,%d,%d,%.5f,%.5f,%d,%s\n", stage, n, seams, p50, p95, iters, note);
}

static double bench_ms(const std::function<void()>& fn, int iters, bool verbose) {
    for (int i = 0; i < 8; i++) fn();
    CK(cudaDeviceSynchronize());
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    std::vector<double> ms;
    ms.reserve(iters);
    for (int i = 0; i < iters; i++) {
        CK(cudaEventRecord(a));
        fn();
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float dt = 0.0f;
        CK(cudaEventElapsedTime(&dt, a, b));
        ms.push_back(dt);
    }
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    const double p50 = percentile(ms, 0.50), p95 = percentile(ms, 0.95);
    if (verbose) std::printf("    p50 %.4f ms  p95 %.4f ms\n", p50, p95);
    return p50;
}

static void compare_arrays(const char* what, const std::vector<float>& ref,
                           const std::vector<float>& got) {
    double maxd = 0.0, sum = 0.0;
    int bad1 = 0, bad_half = 0, finite = 0;
    std::vector<float> diffs;
    diffs.reserve(ref.size());
    for (size_t i = 0; i < ref.size(); i++) {
        if (std::isnan(ref[i]) || std::isnan(got[i])) continue;
        finite++;
        const float d = std::fabs(ref[i] - got[i]);
        diffs.push_back(d);
        maxd = std::max(maxd, double(d));
        sum += d;
        if (d > 0.5f) bad_half++;
        if (d > 1.0f) bad1++;
    }
    std::sort(diffs.begin(), diffs.end());
    const float p95 = diffs.empty() ? 0.0f : diffs[size_t(0.95 * (diffs.size() - 1))];
    std::printf("PARITY,%s,n=%d,max=%.6f,mean=%.6f,p95=%.6f,gt0.5=%d,gt1=%d\n", what, finite,
                maxd, sum / std::max<int>(1, finite), p95, bad_half, bad1);
}

static void run_parity(const ScaleData& s, GpuScale& g, cudaTextureObject_t* tex) {
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    launch_remap(s, g, tex, st);
    CK(cudaStreamSynchronize(st));
    for (int k = 0; k < kSeams; k++) {
        std::vector<float> got(size_t(s.h) * s.w);
        CK(cudaMemcpy(got.data(), g.d_warp[k], got.size() * sizeof(float),
                      cudaMemcpyDeviceToHost));
        const std::string nm = "A_warp_c" + std::to_string(k);
        compare_arrays(nm.c_str(), s.warp[k], got);
    }
    launch_stage_b(s, g, kSeams, 1, st);
    CK(cudaStreamSynchronize(st));
    for (int p = 0; p < kSeams; p++) {
        std::vector<float> got(size_t(s.h) * s.wmax);
        CK(cudaMemcpy(got.data(), g.d_e_gpu + size_t(p) * s.h * s.wmax,
                      got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        const std::string nm = "B_grad_s" + std::to_string(p);
        compare_arrays(nm.c_str(), s.seams[p].e_grad, got);
    }
    for (int variant = 0; variant < 2; variant++) {
        for (int p = 0; p < kSeams; p++) {
            CK(cudaMemcpy(g.d_e_gpu + size_t(p) * s.h * s.wmax,
                          variant == 0 ? g.d_e_cpu_abs + size_t(p) * s.h * s.wmax
                                       : g.d_e_cpu_grad + size_t(p) * s.h * s.wmax,
                          size_t(s.h) * s.wmax * sizeof(float), cudaMemcpyDeviceToDevice));
        }
        launch_dp(s, g, kSeams, st);
        launch_filter(s, g, kSeams, st);
        CK(cudaStreamSynchronize(st));
        for (int p = 0; p < kSeams; p++) {
            std::vector<float> got(s.h);
            CK(cudaMemcpy(got.data(), g.d_final + p * s.h, s.h * sizeof(float),
                          cudaMemcpyDeviceToHost));
            const std::vector<float>& ref =
                variant == 0 ? s.seams[p].ref_abs : s.seams[p].ref_grad;
            const std::string nm =
                (variant == 0 ? "C_dp_abs_s" : "C_dp_grad_s") + std::to_string(p);
            compare_arrays(nm.c_str(), ref, got);
        }
    }
    // warp-per-seam variant must reproduce the same paths
    for (int p = 0; p < kSeams; p++) {
        CK(cudaMemcpy(g.d_e_gpu + size_t(p) * s.h * s.wmax,
                      g.d_e_cpu_grad + size_t(p) * s.h * s.wmax,
                      size_t(s.h) * s.wmax * sizeof(float), cudaMemcpyDeviceToDevice));
    }
    launch_dp_warp(s, g, kSeams, st);
    launch_filter(s, g, kSeams, st);
    CK(cudaStreamSynchronize(st));
    for (int p = 0; p < kSeams; p++) {
        std::vector<float> got(s.h);
        CK(cudaMemcpy(got.data(), g.d_final + p * s.h, s.h * sizeof(float),
                      cudaMemcpyDeviceToHost));
        const std::string nm = "C_dp1w_grad_s" + std::to_string(p);
        compare_arrays(nm.c_str(), s.seams[p].ref_grad, got);
    }
    CK(cudaStreamDestroy(st));
}

static void run_bench(const ScaleData& s, GpuScale& g, cudaTextureObject_t* tex, int iters) {
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    const int total = s.h * s.wmax;
    int16_t* d_off = nullptr;
    CK(cudaMalloc(&d_off, kSeams * 768 * sizeof(int16_t)));

    // helper to time and record both percentiles
    auto time_stage = [&](const char* name, int seams, const char* note,
                          const std::function<void()>& fn) {
        for (int i = 0; i < 8; i++) fn();
        CK(cudaDeviceSynchronize());
        cudaEvent_t a, b;
        CK(cudaEventCreate(&a));
        CK(cudaEventCreate(&b));
        std::vector<double> ms;
        for (int i = 0; i < iters; i++) {
            CK(cudaEventRecord(a));
            fn();
            CK(cudaEventRecord(b));
            CK(cudaEventSynchronize(b));
            float dt = 0.0f;
            CK(cudaEventElapsedTime(&dt, a, b));
            ms.push_back(dt);
        }
        CK(cudaEventDestroy(a));
        CK(cudaEventDestroy(b));
        record(name, s.n, seams, percentile(ms, 0.50), percentile(ms, 0.95), iters, note);
    };

    time_stage("A_remap", 4, "4 cams tex2D bilinear", [&] { launch_remap(s, g, tex, st); });
    for (int seams : {4, 1}) {
        time_stage("B_abs", seams, "|Ia-Ib| raw", [&] { launch_stage_b(s, g, seams, 0, st); });
        time_stage("B_grad", seams, "0.4*Ec+0.4*Eg band p5/p95 + hist",
                   [&] { launch_stage_b(s, g, seams, 1, st); });
        time_stage("C_dp", seams, "one block per seam, 1 row/step",
                   [&] { launch_dp(s, g, seams, st); });
        time_stage("C_dp1w", seams, "warp per seam, 1 block/1 SM",
                   [&] { launch_dp_warp(s, g, seams, st); });
        time_stage("C_filter", seams, "median9 + MA9 + clip",
                   [&] { launch_filter(s, g, seams, st); });
        time_stage("C_dp_filter", seams, "DP + filter",
                   [&] {
                       launch_dp(s, g, seams, st);
                       launch_filter(s, g, seams, st);
                   });
    }
    time_stage("D_offsets", 4, "768x4 int16 table",
               [&] { launch_offsets(s, g, d_off, st); });

    // stage D full-resolution feather weights (37.7 MB float32 x4)
    const int fw = 3072, fh = 768;
    float* d_weights = nullptr;
    CK(cudaMalloc(&d_weights, size_t(kSeams) * fw * fh * sizeof(float)));
    launch_offsets(s, g, d_off, st);
    CK(cudaStreamSynchronize(st));
    time_stage("D_bandw", 4, "band-rewrite 4x3072x768",
               [&] { band_weights_kernel<<<dim3(3, 4), 256, 0, st>>>(d_off, fh, fw, s.feather, d_weights); });
    time_stage("D_bandw16", 4, "band rewrite, feather=16 (full-res)",
               [&] { band_weights_kernel<<<dim3(3, 4), 256, 0, st>>>(d_off, fh, fw, 16, d_weights); });
    time_stage("D_fullw", 4, "full fill 4x3072x768",
               [&] { fill_weights_kernel<<<dim3(3072 * 768 / 256 + 1, 4), 256, 0, st>>>(d_weights, size_t(kSeams) * fw * fh, 0.5f); });

    // upload costs: 6 KB int16 offsets vs 37.7 MB weights, pinned vs pageable
    int16_t* h_off_pin = nullptr;
    CK(cudaHostAlloc(&h_off_pin, kSeams * fh * sizeof(int16_t), cudaHostAllocDefault));
    for (int i = 0; i < kSeams * fh; i++) h_off_pin[i] = static_cast<int16_t>(1400 + (i % 200));
    std::vector<int16_t> h_off_page(kSeams * fh, 1500);
    float* h_w_pin = nullptr;
    CK(cudaHostAlloc(&h_w_pin, size_t(kSeams) * fw * fh * sizeof(float),
                     cudaHostAllocDefault));
    for (size_t i = 0; i < size_t(kSeams) * fw * fh; i++) h_w_pin[i] = 0.5f;
    std::vector<float> h_w_page(size_t(kSeams) * fw * fh, 0.5f);
    int16_t* d_off2 = nullptr;
    CK(cudaMalloc(&d_off2, kSeams * fh * sizeof(int16_t)));
    time_stage("U_off_pin", 4, "6KB pinned H2D", [&] {
        CK(cudaMemcpyAsync(d_off2, h_off_pin, kSeams * fh * sizeof(int16_t),
                           cudaMemcpyHostToDevice, st));
    });
    time_stage("U_off_page", 4, "6KB pageable H2D", [&] {
        CK(cudaMemcpyAsync(d_off2, h_off_page.data(), kSeams * fh * sizeof(int16_t),
                           cudaMemcpyHostToDevice, st));
    });
    time_stage("U_w_pin", 4, "37.7MB pinned H2D", [&] {
        CK(cudaMemcpyAsync(d_weights, h_w_pin, size_t(kSeams) * fw * fh * sizeof(float),
                           cudaMemcpyHostToDevice, st));
    });
    time_stage("U_w_page", 4, "37.7MB pageable H2D", [&] {
        CK(cudaMemcpyAsync(d_weights, h_w_page.data(), size_t(kSeams) * fw * fh * sizeof(float),
                           cudaMemcpyHostToDevice, st));
    });
    CK(cudaFreeHost(h_off_pin));
    CK(cudaFreeHost(h_w_pin));
    cudaFree(d_off2);
    cudaFree(d_weights);

    // end to end (4 seams, grad variant)
    time_stage("E2E", 4, "A+B_grad+C_dp+C_filter+D_offsets",
               [&] {
                   launch_remap(s, g, tex, st);
                   launch_stage_b(s, g, 4, 1, st);
                   launch_dp(s, g, 4, st);
                   launch_filter(s, g, 4, st);
                   launch_offsets(s, g, d_off, st);
               });

    time_stage("E2E_1w", 4, "A+B_grad+C_dp1w+C_filter+D_offsets",
               [&] {
                   launch_remap(s, g, tex, st);
                   launch_stage_b(s, g, 4, 1, st);
                   launch_dp_warp(s, g, 4, st);
                   launch_filter(s, g, 4, st);
                   launch_offsets(s, g, d_off, st);
               });

    // single-seam end to end (only seam 0, 2 cameras of stage A still needed)
    time_stage("E2E_1seam", 1, "same, only seam 0",
               [&] {
                   launch_remap(s, g, tex, st);
                   launch_stage_b(s, g, 1, 1, st);
                   launch_dp(s, g, 1, st);
                   launch_filter(s, g, 1, st);
                   launch_offsets(s, g, d_off, st);
               });

    CK(cudaStreamDestroy(st));
    cudaFree(d_off);
}

// --------------------------------------------------------------------------
int main(int argc, char** argv) {
    std::string dir = "/tmp/seamgpu";
    std::string mode = "all";
    int iters = 50;
    int scales[3] = {4, 2, 1};
    int nscales = 3;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--dir" && i + 1 < argc) dir = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (a == "--scales" && i + 1 < argc) {
            std::string ss = argv[++i];
            nscales = 0;
            size_t pos = 0;
            while (pos < ss.size() && nscales < 3) {
                const size_t comma = ss.find(',', pos);
                scales[nscales++] = std::atoi(ss.substr(pos, comma - pos).c_str());
                pos = comma == std::string::npos ? ss.size() : comma + 1;
            }
        }
    }

    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("DEVICE,%s,cc=%d.%d,sm=%d,mem=%.1fGB\n", prop.name, prop.major, prop.minor,
                prop.multiProcessorCount, prop.totalGlobalMem / 1e9);

    // full-res source greys -> textures (shared by every scale)
    const int src = 1840;
    float* d_gray[4] = {};
    size_t pitch = 0;
    cudaTextureObject_t tex[4] = {};
    for (int k = 0; k < 4; k++) {
        std::vector<float> host = read_f32(dir + "/gray_c" + std::to_string(k) + ".f32",
                                           size_t(src) * src);
        void* raw = nullptr;
        size_t p = 0;
        CK(cudaMallocPitch(&raw, &p, size_t(src) * sizeof(float), src));
        CK(cudaMemcpy2D(raw, p, host.data(), size_t(src) * sizeof(float),
                        size_t(src) * sizeof(float), src, cudaMemcpyHostToDevice));
        d_gray[k] = static_cast<float*>(raw);
        pitch = p;
        cudaResourceDesc res = {};
        res.resType = cudaResourceTypePitch2D;
        res.res.pitch2D.devPtr = raw;
        res.res.pitch2D.desc = cudaCreateChannelDesc<float>();
        res.res.pitch2D.width = src;
        res.res.pitch2D.height = src;
        res.res.pitch2D.pitchInBytes = p;
        cudaTextureDesc td = {};
        td.addressMode[0] = cudaAddressModeClamp;
        td.addressMode[1] = cudaAddressModeClamp;
        td.filterMode = cudaFilterModeLinear;
        td.readMode = cudaReadModeElementType;
        td.normalizedCoords = 0;
        CK(cudaCreateTextureObject(&tex[k], &res, &td, nullptr));
    }
    (void)pitch;

    for (int si = 0; si < nscales; si++) {
        const int n = scales[si];
        const std::string nd = dir + "/N" + std::to_string(n);
        if (!std::ifstream(nd + "/lo_s0.i32").good()) {
            std::fprintf(stderr, "missing %s (run prep_inputs.py)\n", nd.c_str());
            return 1;
        }
        ScaleData s;
        load_scale(dir, n, s);
        GpuScale g;
        upload_scale(s, g);
        std::printf("SCALE,%d,h=%d,w=%d,wmax=%d,corridor=%d,feather=%d\n", n, s.h, s.w, s.wmax,
                    s.corridor, s.feather);
        if (mode == "parity" || mode == "all") run_parity(s, g, tex);
        if (mode == "bench" || mode == "all") run_bench(s, g, tex, iters);
        free_scale(g);
    }
    for (int k = 0; k < 4; k++) {
        cudaDestroyTextureObject(tex[k]);
        cudaFree(d_gray[k]);
    }
    return 0;
}
