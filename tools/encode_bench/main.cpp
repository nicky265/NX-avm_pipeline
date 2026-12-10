// encode_bench — measure JPEG encode cost for the 3072x768 AVM panorama.
//
// Measures, on the same input frame and with identical iteration counts:
//   * cv::imencode variants (BGR / BGRX input, quality, chroma subsampling,
//     optimize-huffman, progressive, resize-then-encode, 2/4-strip parallel)
//   * nvJPEG encode (hardware JPEG engine on Jetson), BGRI input, 4:2:0/4:4:4,
//     with and without the host->device copy, plus D2H readback of the frame
//     for reference (what the OpenCV path needs before it can encode at all).
//
// Output: CSV on stdout (header + rows) and encoded JPEGs for the quality A/B.
//
// Build: see CMakeLists.txt / build.sh. No runtime pipeline source is touched.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>
#include <nvjpeg.h>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace {

using Clock = std::chrono::steady_clock;

double msSince(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct Stats {
    std::vector<double> ms;
    size_t bytes = 0;
    void add(double v) { ms.push_back(v); }
    double pct(double p) const {
        if (ms.empty()) return 0.0;
        std::vector<double> s = ms;
        std::sort(s.begin(), s.end());
        size_t i = static_cast<size_t>(p * (s.size() - 1) + 0.5);
        return s[std::min(i, s.size() - 1)];
    }
    double mean() const {
        if (ms.empty()) return 0.0;
        double a = 0;
        for (double v : ms) a += v;
        return a / ms.size();
    }
};

std::string csvEscape(const std::string& s) {
    if (s.find(',') == std::string::npos && s.find('"') == std::string::npos) return s;
    std::string o = "\"";
    for (char c : s) { if (c == '"') o += '"'; o += c; }
    o += '"';
    return o;
}

void printRow(const std::string& variant, const std::string& frame, const std::string& notes,
              const Stats& s, int iters) {
    std::printf("%s,%s,%.3f,%.3f,%.3f,%zu,%.2f,%.3f,%s\n", csvEscape(variant).c_str(),
                frame.c_str(), s.pct(0.50), s.pct(0.95), s.mean(), s.bytes,
                s.bytes * 8.0 * 10.0 / 1e6, 100.0 * 10.0 / s.pct(0.50),
                csvEscape(notes).c_str());
    std::fflush(stdout);
}

// ---------------------------------------------------------------- cv::imencode

struct CvVariant {
    std::string name;
    int channels;       // 3 or 4 (input Mat layout)
    int quality;
    int sampling;       // 0 = library default, otherwise 0x420 / 0x422 / 0x411 / 0x444
    bool optimize;
    bool progressive;
    int resize_w;       // 0 = full res, else resize to resize_w x resize_w/4
    int tiles;          // 1 = plain, 2/4 = independent strip JPEGs in parallel
    std::string notes;
};

Stats benchCv(const CvVariant& v, const cv::Mat& bgr, const cv::Mat& bgra,
              int warmup, int iters, std::vector<unsigned char>* first_out) {
    const cv::Mat& src = (v.channels == 4) ? bgra : bgr;
    Stats st;
    std::vector<int> params{cv::IMWRITE_JPEG_QUALITY, v.quality};
    if (v.sampling) params.push_back(cv::IMWRITE_JPEG_SAMPLING_FACTOR);
    if (v.sampling) params.push_back(v.sampling);
    if (v.optimize) { params.push_back(cv::IMWRITE_JPEG_OPTIMIZE); params.push_back(1); }
    if (v.progressive) { params.push_back(cv::IMWRITE_JPEG_PROGRESSIVE); params.push_back(1); }
    if (!v.optimize) params.push_back(cv::IMWRITE_JPEG_OPTIMIZE), params.push_back(0);

    cv::Mat resized;

    auto encode_one = [&](const cv::Mat& m, std::vector<unsigned char>& out) {
        if (v.tiles == 1) {
            if (!cv::imencode(".jpg", m, out, params)) throw std::runtime_error("imencode failed");
        }
    };

    // warmup (resize included, same as the timed loop)
    for (int i = 0; i < warmup; ++i) {
        if (v.resize_w > 0)
            cv::resize(src, resized, cv::Size(v.resize_w, v.resize_w / 4), 0, 0, cv::INTER_AREA);
        const cv::Mat& use = (v.resize_w > 0) ? resized : src;
        std::vector<unsigned char> out;
        encode_one(use, out);
        if (v.tiles > 1) {
            // warm the tile path too
            std::vector<std::thread> th;
            std::vector<std::vector<unsigned char>> bufs(v.tiles);
            int tw = use.cols / v.tiles;
            for (int t = 0; t < v.tiles; ++t) {
                th.emplace_back([&, t]() {
                    cv::Rect r(t * tw, 0, (t == v.tiles - 1) ? use.cols - t * tw : tw, use.rows);
                    cv::imencode(".jpg", use(r), bufs[t], params);
                });
            }
            for (auto& t : th) t.join();
        }
    }

    for (int i = 0; i < iters; ++i) {
        if (v.tiles == 1) {
            std::vector<unsigned char> out;
            auto t0 = Clock::now();
            if (v.resize_w > 0)
                cv::resize(src, resized, cv::Size(v.resize_w, v.resize_w / 4), 0, 0, cv::INTER_AREA);
            const cv::Mat& use = (v.resize_w > 0) ? resized : src;
            encode_one(use, out);
            st.add(msSince(t0));
            if (i == 0) { st.bytes = out.size(); if (first_out) *first_out = out; }
        } else {
            const cv::Mat& use = (v.resize_w > 0) ? resized : src;
            int tw = use.cols / v.tiles;
            std::vector<std::vector<unsigned char>> bufs(v.tiles);
            std::vector<std::thread> th;
            th.reserve(v.tiles);
            auto t0 = Clock::now();
            for (int t = 0; t < v.tiles; ++t) {
                th.emplace_back([&, t]() {
                    cv::Rect r(t * tw, 0, (t == v.tiles - 1) ? use.cols - t * tw : tw, use.rows);
                    cv::imencode(".jpg", use(r), bufs[t], params);
                });
            }
            for (auto& t : th) t.join();
            st.add(msSince(t0));
            if (i == 0) {
                size_t total = 0;
                for (auto& b : bufs) total += b.size();
                st.bytes = total;
                if (first_out) {
                    // quality A/B uses tile 0 only; note it in the report
                    *first_out = bufs[0];
                }
            }
        }
    }
    return st;
}

Stats benchResizeOnly(int w, int h, const cv::Mat& src, int warmup, int iters) {
    Stats st;
    cv::Mat dst;
    for (int i = 0; i < warmup; ++i) cv::resize(src, dst, cv::Size(w, h), 0, 0, cv::INTER_AREA);
    for (int i = 0; i < iters; ++i) {
        auto t0 = Clock::now();
        cv::resize(src, dst, cv::Size(w, h), 0, 0, cv::INTER_AREA);
        st.add(msSince(t0));
    }
    return st;
}

// ---------------------------------------------------------------------- nvJPEG

const char* nvErr(nvjpegStatus_t s) {
    switch (s) {
        case NVJPEG_STATUS_SUCCESS: return "SUCCESS";
        case NVJPEG_STATUS_NOT_INITIALIZED: return "NOT_INITIALIZED";
        case NVJPEG_STATUS_INVALID_PARAMETER: return "INVALID_PARAMETER";
        case NVJPEG_STATUS_BAD_JPEG: return "BAD_JPEG";
        case NVJPEG_STATUS_JPEG_NOT_SUPPORTED: return "JPEG_NOT_SUPPORTED";
        case NVJPEG_STATUS_ALLOCATOR_FAILURE: return "ALLOCATOR_FAILURE";
        case NVJPEG_STATUS_EXECUTION_FAILED: return "EXECUTION_FAILED";
        case NVJPEG_STATUS_ARCH_MISMATCH: return "ARCH_MISMATCH";
        case NVJPEG_STATUS_INTERNAL_ERROR: return "INTERNAL_ERROR";
        case NVJPEG_STATUS_IMPLEMENTATION_NOT_SUPPORTED: return "IMPLEMENTATION_NOT_SUPPORTED";
        default: return "UNKNOWN";
    }
}

struct NvEnc {
    nvjpegHandle_t handle = nullptr;
    nvjpegEncoderState_t state = nullptr;
    nvjpegEncoderParams_t params = nullptr;
    cudaStream_t stream = nullptr;
    unsigned char* d_bgr = nullptr;
    size_t d_bgr_cap = 0;
    unsigned char* h_pinned = nullptr;
    size_t h_cap = 0;
    int w = 0, h = 0, pitch = 0;
    std::string backend_name;
};

bool nvInit(NvEnc& e, int w, int h, int quality, nvjpegChromaSubsampling_t css,
            nvjpegEncBackend_t enc_backend, std::string& err) {
    nvjpegStatus_t st = nvjpegCreateEx(NVJPEG_BACKEND_DEFAULT, nullptr, nullptr,
                                       NVJPEG_FLAGS_DEFAULT, &e.handle);
    if (st != NVJPEG_STATUS_SUCCESS) { err = std::string("nvjpegCreateEx: ") + nvErr(st); return false; }
    if (cudaStreamCreate(&e.stream) != cudaSuccess) { err = "cudaStreamCreate"; return false; }

    st = nvjpegEncoderStateCreateWithBackend(e.handle, &e.state, enc_backend, e.stream);
    if (st != NVJPEG_STATUS_SUCCESS) {
        err = std::string("nvjpegEncoderStateCreateWithBackend(") +
              (enc_backend == NVJPEG_ENC_BACKEND_HARDWARE ? "hardware" : "gpu") +
              "): " + nvErr(st);
        return false;
    }
    e.backend_name = (enc_backend == NVJPEG_ENC_BACKEND_HARDWARE) ? "hardware" : "gpu";

    struct C { nvjpegStatus_t s; const char* what; };
    C calls[] = {
        {nvjpegEncoderParamsCreate(e.handle, &e.params, e.stream), "nvjpegEncoderParamsCreate"},
        {nvjpegEncoderParamsSetQuality(e.params, quality, e.stream), "SetQuality"},
        {nvjpegEncoderParamsSetSamplingFactors(e.params, css, e.stream), "SetSamplingFactors"},
        {nvjpegEncoderParamsSetOptimizedHuffman(e.params, 0, e.stream), "SetOptimizedHuffman(0)"},
    };
    for (auto& c : calls) {
        if (c.s != NVJPEG_STATUS_SUCCESS) { err = std::string(c.what) + ": " + nvErr(c.s); return false; }
    }
    e.w = w; e.h = h;
    e.pitch = w * 3;
    size_t need = static_cast<size_t>(e.pitch) * h;
    if (cudaMalloc(&e.d_bgr, need) != cudaSuccess) { err = "cudaMalloc(device)"; return false; }
    e.d_bgr_cap = need;
    if (cudaHostAlloc(&e.h_pinned, need, cudaHostAllocDefault) != cudaSuccess) {
        err = "cudaHostAlloc(pinned)"; return false;
    }
    e.h_cap = need;
    return true;
}

void nvFree(NvEnc& e) {
    if (e.d_bgr) cudaFree(e.d_bgr);
    if (e.h_pinned) cudaFreeHost(e.h_pinned);
    if (e.params) nvjpegEncoderParamsDestroy(e.params);
    if (e.state) nvjpegEncoderStateDestroy(e.state);
    if (e.stream) cudaStreamDestroy(e.stream);
    if (e.handle) nvjpegDestroy(e.handle);
}

bool nvEncodeOne(NvEnc& e, const unsigned char* bgr_host, std::vector<unsigned char>& out,
                 double* h2d_ms, double* enc_ms, std::string& err) {
    const size_t row_bytes = static_cast<size_t>(e.w) * 3;
    // pack host BGR into the pinned staging buffer only once (outside timing) by caller;
    // here we assume bgr_host is already the pinned buffer.
    auto t_h = Clock::now();
    cudaError_t ce = cudaMemcpy2DAsync(e.d_bgr, e.pitch, bgr_host, row_bytes, row_bytes, e.h,
                                       cudaMemcpyHostToDevice, e.stream);
    if (ce != cudaSuccess) { err = std::string("cudaMemcpy2D: ") + cudaGetErrorString(ce); return false; }
    cudaStreamSynchronize(e.stream);
    double h2d = msSince(t_h);

    nvjpegImage_t img;
    std::memset(&img, 0, sizeof(img));
    img.channel[0] = e.d_bgr;
    img.pitch[0] = static_cast<size_t>(e.pitch);

    auto t0 = Clock::now();
    nvjpegStatus_t st = nvjpegEncodeImage(e.handle, e.state, e.params, &img, NVJPEG_INPUT_BGRI,
                                          e.w, e.h, e.stream);
    if (st != NVJPEG_STATUS_SUCCESS) { err = std::string("nvjpegEncodeImage: ") + nvErr(st); return false; }
    size_t len = 0;
    st = nvjpegEncodeRetrieveBitstream(e.handle, e.state, nullptr, &len, e.stream);
    if (st != NVJPEG_STATUS_SUCCESS) { err = std::string("RetrieveBitstream(len): ") + nvErr(st); return false; }
    out.resize(len);
    st = nvjpegEncodeRetrieveBitstream(e.handle, e.state, out.data(), &len, e.stream);
    if (st != NVJPEG_STATUS_SUCCESS) { err = std::string("RetrieveBitstream: ") + nvErr(st); return false; }
    cudaStreamSynchronize(e.stream);
    double enc = msSince(t0);
    if (h2d_ms) *h2d_ms = h2d;
    if (enc_ms) *enc_ms = enc;
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::string frame_path;
    std::string frame_tag = "bright";
    std::string out_dir = ".";
    int iters = 60;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--frame" && i + 1 < argc) frame_path = argv[++i];
        else if (a == "--tag" && i + 1 < argc) frame_tag = argv[++i];
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
    }
    if (frame_path.empty()) { std::fprintf(stderr, "usage: %s --frame f.png [--tag t] [--iters n] [--out dir]\n", argv[0]); return 2; }

    cv::Mat bgr = cv::imread(frame_path, cv::IMREAD_COLOR);
    if (bgr.empty()) { std::fprintf(stderr, "cannot read %s\n", frame_path.c_str()); return 2; }
    cv::Mat bgra;
    cv::cvtColor(bgr, bgra, cv::COLOR_BGR2BGRA);

    std::printf("variant,frame,ms_p50,ms_p95,ms_mean,bytes,mbps10,fps_capacity,notes\n");

    const int warmup = 5;
    std::vector<CvVariant> variants = {
        {"cv_q82_bgrx", 4, 82, 0, false, false, 0, 1, "baseline: current code path, CV_8UC4 input"},
        {"cv_q82_bgr", 3, 82, 0, false, false, 0, 1, "baseline fused after BGRA->BGR cvtColor"},
        {"cv_q80_bgrx", 4, 80, 0, false, false, 0, 1, ""},
        {"cv_q80_bgr", 3, 80, 0, false, false, 0, 1, "live config default quality"},
        {"cv_q82_bgr_opt", 3, 82, 0, true, false, 0, 1, "optimize huffman ON"},
        {"cv_q80_bgr_prog", 3, 80, 0, false, true, 0, 1, "progressive"},
        {"cv_q80_bgr_420", 3, 80, 0x221111, false, false, 0, 1, "IMWRITE_JPEG_SAMPLING_FACTOR=0x221111 (4:2:0)"},
        {"cv_q75_bgr", 3, 75, 0, false, false, 0, 1, ""},
        {"cv_q75_bgr_420", 3, 75, 0x221111, false, false, 0, 1, "Q75 4:2:0"},
        {"cv_q75_bgr_422", 3, 75, 0x211111, false, false, 0, 1, "0x211111 (4:2:2)"},
        {"cv_q75_bgr_411", 3, 75, 0x411111, false, false, 0, 1, "0x411111 (4:1:1)"},
        {"cv_q80_bgr_444", 3, 80, 0x111111, false, false, 0, 1, "0x111111 (4:4:4)"},
        {"cv_q75_bgr_420_opt", 3, 75, 0x221111, true, false, 0, 1, "Q75 4:2:0 + optimize"},
        {"cv_q80_bgr_420_r2048", 3, 80, 0, false, false, 2048, 1, "resize INTER_AREA 2048x512 then encode"},
        {"cv_q80_bgr_420_r1536", 3, 80, 0, false, false, 1536, 1, "resize INTER_AREA 1536x384 then encode"},
        {"cv_q80_bgr_420_t2", 3, 80, 0, false, false, 0, 2, "2 strips encoded in parallel, client must stitch"},
        {"cv_q80_bgr_420_t4", 3, 80, 0, false, false, 0, 4, "4 strips encoded in parallel, client must stitch"},
    };

    std::string qdir = out_dir;
    for (auto& v : variants) {
        std::vector<unsigned char> first;
        Stats st = benchCv(v, bgr, bgra, warmup, iters, &first);
        char qn[64];
        std::snprintf(qn, sizeof(qn), "quality=%d sampling=0x%x", v.quality, v.sampling);
        std::string notes = std::string(qn) + (v.notes.empty() ? "" : "; " + v.notes);
        printRow(v.name, frame_tag, notes, st, iters);
        if (v.name == "cv_q82_bgr" || v.name == "cv_q80_bgr_420" || v.name == "cv_q75_bgr_420" ||
            v.name == "cv_q75_bgr_422" || v.name == "cv_q80_bgr_420") {
            if (!first.empty()) {
                FILE* f = std::fopen((qdir + "/ab_" + frame_tag + "_" + v.name + ".jpg").c_str(), "wb");
                if (f) { std::fwrite(first.data(), 1, first.size(), f); std::fclose(f); }
            }
        }
    }

    // resize-only cost, for attribution (2048/512 = 4x fewer pixels than 1536/384)
    Stats rs2048 = benchResizeOnly(2048, 512, bgr, warmup, iters);
    printRow("cv_resize_only_2048", frame_tag, "cv::resize INTER_AREA 3072x768->2048x512 on 3-channel BGR, no encode",
             rs2048, iters);
    Stats rs1536 = benchResizeOnly(1536, 384, bgr, warmup, iters);
    printRow("cv_resize_only_1536", frame_tag, "cv::resize INTER_AREA 3072x768->1536x384 on 3-channel BGR, no encode",
             rs1536, iters);

    // BGRA->BGR conversion cost on host (what a 3-channel encoder needs)
    {
        Stats cst;
        cv::Mat tmp;
        for (int i = 0; i < warmup; ++i) cv::cvtColor(bgra, tmp, cv::COLOR_BGRA2BGR);
        for (int i = 0; i < iters; ++i) {
            auto t0 = Clock::now();
            cv::cvtColor(bgra, tmp, cv::COLOR_BGRA2BGR);
            cst.add(msSince(t0));
        }
        printRow("cv_cvtcolor_bgra2bgr", frame_tag, "host conversion 3072x768 4ch->3ch", cst, iters);
    }

    // ---- nvJPEG
    {
        NvEnc e;
        std::string err;
        // BGR source in pinned staging buffer (pack once, outside timing)
        cv::Mat bgr_packed;
        if (!bgr.isContinuous()) bgr_packed = bgr.clone(); else bgr_packed = bgr;
        struct Variant { const char* name; nvjpegChromaSubsampling_t css; int q; nvjpegEncBackend_t be; const char* notes; };
        Variant nv[] = {
            {"nvjpeg_hw_q80_420", NVJPEG_CSS_420, 80, NVJPEG_ENC_BACKEND_HARDWARE, "hardware JPEG engine, 4:2:0, incl H2D"},
            {"nvjpeg_hw_q80_444", NVJPEG_CSS_444, 80, NVJPEG_ENC_BACKEND_HARDWARE, "hardware JPEG engine, 4:4:4, incl H2D"},
            {"nvjpeg_hw_q82_420", NVJPEG_CSS_420, 82, NVJPEG_ENC_BACKEND_HARDWARE, "hardware JPEG engine, 4:2:0, incl H2D (parity with baseline)"},
            {"nvjpeg_gpu_q80_420", NVJPEG_CSS_420, 80, NVJPEG_ENC_BACKEND_GPU, "GPU (CUDA) JPEG encoder, 4:2:0, incl H2D"},
        };
        for (auto& nv : nv) {
            NvEnc enc;
            if (!nvInit(enc, bgr.cols, bgr.rows, nv.q, nv.css, nv.be, err)) {
                std::printf("nvjpeg,%s,,,,,,,unavailable: %s\n", frame_tag.c_str(), csvEscape(err).c_str());
                nvFree(enc);
                continue;
            }
            std::memcpy(enc.h_pinned, bgr_packed.data, static_cast<size_t>(enc.pitch) * enc.h);
            Stats total, h2d, encst;
            std::vector<unsigned char> out, first;
            for (int i = 0; i < warmup; ++i) {
                double a = 0, b = 0;
                if (!nvEncodeOne(enc, enc.h_pinned, out, &a, &b, err)) break;
            }
            for (int i = 0; i < iters; ++i) {
                double a = 0, b = 0;
                auto t0 = Clock::now();
                bool ok = nvEncodeOne(enc, enc.h_pinned, out, &a, &b, err);
                double tot = msSince(t0);
                if (!ok) { std::fprintf(stderr, "nvjpeg %s: %s\n", nv.name, err.c_str()); break; }
                total.add(tot); h2d.add(a); encst.add(b);
                if (i == 0) { first = out; }
            }
            std::printf("%s,%s,%.3f,%.3f,%.3f,%zu,%.2f,%.3f,%s\n", nv.name, frame_tag.c_str(),
                        total.pct(0.50), total.pct(0.95), total.mean(), out.size(),
                        out.size() * 8.0 * 10.0 / 1e6, 100.0 * 10.0 / total.pct(0.50),
                        (std::string(nv.notes) + "; backend=" + enc.backend_name +
                         "; encode+retrieve only p50=" + std::to_string(encst.pct(0.5)) +
                         " p95=" + std::to_string(encst.pct(0.95)) + "; H2D p50=" +
                         std::to_string(h2d.pct(0.5))).c_str());
            std::fflush(stdout);
            if (first.size() && std::string(nv.name) == "nvjpeg_gpu_q80_420") {
                FILE* f = std::fopen((qdir + "/ab_" + frame_tag + "_nvjpeg_q80_420.jpg").c_str(), "wb");
                if (f) { std::fwrite(first.data(), 1, first.size(), f); std::fclose(f); }
            }
            nvFree(enc);
        }
    }

    // ---- D2H readback of a 4-channel frame (cost the OpenCV path pays before encoding)
    {
        const size_t bytes = static_cast<size_t>(bgra.total() * bgra.elemSize());
        unsigned char* d = nullptr;
        unsigned char* h = nullptr;
        if (cudaMalloc(&d, bytes) == cudaSuccess && cudaHostAlloc(&h, bytes, cudaHostAllocDefault) == cudaSuccess) {
            Stats st;
            for (int i = 0; i < 10; ++i) cudaMemcpy(h, d, bytes, cudaMemcpyDeviceToHost);
            for (int i = 0; i < iters; ++i) {
                auto t0 = Clock::now();
                cudaMemcpy(h, d, bytes, cudaMemcpyDeviceToHost);
                st.add(msSince(t0));
            }
            printRow("cuda_d2h_bgra_3072x768", frame_tag,
                     "pinned D2H of 9.4MB CV_8UC4 frame (readback cost avoided by on-GPU encode)", st, iters);
            cudaFreeHost(h);
        }
        if (d) cudaFree(d);
    }
    return 0;
}
