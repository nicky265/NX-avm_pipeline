// Reference panorama: at every output pixel take the single camera with the
// largest blend weight and sample only that camera (same bilinear math and
// clamping as src/stitcher.cpp BlendBody, no blending). Used as the "best
// single camera per pixel" denominator for the ghosting metric.
//
// usage: ref_render --calib DIR [--lut-dir DIR] --src DIR --out DIR
//  --src DIR contains cam0/f%04d.png .. cam3/f%04d.png (frames 0..119).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/core/utility.hpp>
#include <opencv2/imgcodecs.hpp>

#include "hikquad/lut.hpp"

namespace {

struct CamView {
    const uchar* data = nullptr;
    int step = 0;
    int width = 0;
    int height = 0;
};

struct RefBody : cv::ParallelLoopBody {
    std::vector<CamView> views;
    std::vector<const cv::Mat*> mapx, mapy, weight;
    cv::Mat* out;
    void operator()(const cv::Range& range) const override {
        const int n = static_cast<int>(views.size());
        const int w = out->cols;
        for (int y = range.start; y < range.end; ++y) {
            const float* mx[8];
            const float* my[8];
            const float* wt[8];
            float max_sx[8];
            float max_sy[8];
            for (int c = 0; c < n; ++c) {
                mx[c] = mapx[c]->ptr<float>(y);
                my[c] = mapy[c]->ptr<float>(y);
                wt[c] = weight[c]->ptr<float>(y);
                max_sx[c] = static_cast<float>(views[c].width - 1) - 1e-3F;
                max_sy[c] = static_cast<float>(views[c].height - 1) - 1e-3F;
            }
            uchar* dst = out->ptr<uchar>(y);
            for (int x = 0; x < w; ++x) {
                int best = -1;
                float bw = 0.0F;
                for (int c = 0; c < n; ++c) {
                    const float wv = wt[c][x];
                    if (wv > bw && mx[c][x] >= 0.0F && my[c][x] >= 0.0F) {
                        bw = wv;
                        best = c;
                    }
                }
                if (best < 0) {
                    dst[3 * x + 0] = 0;
                    dst[3 * x + 1] = 0;
                    dst[3 * x + 2] = 0;
                    continue;
                }
                const float sx = std::min(mx[best][x], max_sx[best]);
                const float sy = std::min(my[best][x], max_sy[best]);
                const int ix = static_cast<int>(sx);
                const int iy = static_cast<int>(sy);
                const float ax = sx - static_cast<float>(ix);
                const float ay = sy - static_cast<float>(iy);
                const uchar* p0 = views[best].data + static_cast<std::size_t>(iy) * views[best].step + ix * 3;
                const uchar* p1 = p0 + views[best].step;
                const float w00 = (1.0F - ax) * (1.0F - ay);
                const float w10 = ax * (1.0F - ay);
                const float w01 = (1.0F - ax) * ay;
                const float w11 = ax * ay;
                dst[3 * x + 0] = cv::saturate_cast<uchar>(w00 * p0[0] + w10 * p0[3] + w01 * p1[0] + w11 * p1[3]);
                dst[3 * x + 1] = cv::saturate_cast<uchar>(w00 * p0[1] + w10 * p0[4] + w01 * p1[1] + w11 * p1[4]);
                dst[3 * x + 2] = cv::saturate_cast<uchar>(w00 * p0[2] + w10 * p0[5] + w01 * p1[2] + w11 * p1[5]);
            }
        }
    }
};

}  // namespace

int main(int argc, char** argv) {
    std::string calib, lut_dir, src, out_dir;
    int f0 = 0;
    int f1 = 119;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string f = argv[i];
        if (f == "--calib") calib = argv[i + 1];
        else if (f == "--lut-dir") lut_dir = argv[i + 1];
        else if (f == "--src") src = argv[i + 1];
        else if (f == "--out") out_dir = argv[i + 1];
        else if (f == "--f0") f0 = std::stoi(argv[i + 1]);
        else if (f == "--f1") f1 = std::stoi(argv[i + 1]);
        else { std::fprintf(stderr, "unknown flag %s\n", f.c_str()); return 2; }
    }
    if (calib.empty() || src.empty() || out_dir.empty()) {
        std::fprintf(stderr, "usage: ref_render --calib DIR [--lut-dir DIR] --src DIR --out DIR\n");
        return 2;
    }
    const std::string lut_root = lut_dir.empty() ? calib : lut_dir;
    const int kCams = 4;
    std::vector<hikquad::Lut> luts;
    int out_w = 0;
    int out_h = 0;
    for (int camera = 0; camera < kCams; ++camera) {
        const std::string dir = lut_root + "/camera_" + std::to_string(camera);
        hikquad::Lut lut = hikquad::readLutBin(dir + "/lut.bin", camera);
        lut.weight = hikquad::readWeightBin(dir + "/weight.bin", camera);
        if (out_w == 0) { out_w = lut.width; out_h = lut.height; }
        luts.push_back(std::move(lut));
    }
    for (int f = f0; f <= f1; ++f) {
        std::vector<cv::Mat> images;
        for (int camera = 0; camera < kCams; ++camera) {
            char path[512];
            std::snprintf(path, sizeof(path), "%s/cam%d/f%04d.png", src.c_str(), camera, f);
            cv::Mat img = cv::imread(path, cv::IMREAD_COLOR);
            if (img.empty()) { std::fprintf(stderr, "missing %s\n", path); return 1; }
            images.push_back(std::move(img));
        }
        RefBody body;
        for (int c = 0; c < kCams; ++c) {
            CamView v;
            v.data = images[c].ptr<uchar>(0);
            v.step = static_cast<int>(images[c].step);
            v.width = images[c].cols;
            v.height = images[c].rows;
            body.views.push_back(v);
            body.mapx.push_back(&luts[c].mapx);
            body.mapy.push_back(&luts[c].mapy);
            body.weight.push_back(&luts[c].weight);
        }
        cv::Mat out(out_h, out_w, CV_8UC3);
        body.out = &out;
        cv::parallel_for_(cv::Range(0, out_h), body);
        char path[512];
        std::snprintf(path, sizeof(path), "%s/f%04d.png", out_dir.c_str(), f);
        cv::imwrite(path, out);
    }
    return 0;
}
