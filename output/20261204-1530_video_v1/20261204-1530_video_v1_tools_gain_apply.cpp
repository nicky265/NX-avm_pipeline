// Apply per-camera gain tables (camera_k/gain.json) to demosaiced 8-bit BGR
// frames, reproducing the live engine's runtime step exactly.
//
//   LUT[i] = srgb_round(clamp(g * srgb_to_linear(i / 255), 0, 1))
//
// hik_quad_stitch does not consume gain.json, so baking the table into the
// input frames is bit-identical to the engine applying it after demosaic and
// before the LUT remap (the gain is pixel-wise and independent of the remap).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "hikquad/live/gain.hpp"

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    std::string lut_root;
    std::string src_dir;
    std::string dst_dir;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string flag = argv[i];
        const std::string value = argv[i + 1];
        if (flag == "--lut-root") {
            lut_root = value;
        } else if (flag == "--src") {
            src_dir = value;
        } else if (flag == "--dst") {
            dst_dir = value;
        } else {
            std::fprintf(stderr, "unknown flag %s\n", flag.c_str());
            return 2;
        }
    }
    if (lut_root.empty() || src_dir.empty() || dst_dir.empty()) {
        std::fprintf(stderr, "usage: gain_apply --lut-root DIR --src DIR --dst DIR\n");
        return 2;
    }

    hikquad::live::GainTables tables;
    std::string error;
    if (!hikquad::live::loadGainTables(lut_root, 4, &tables, &error)) {
        std::fprintf(stderr, "loadGainTables: %s\n", error.c_str());
        return 1;
    }
    std::printf("gain found=%d any=%d\n", tables.found ? 1 : 0, tables.any ? 1 : 0);

    for (int camera = 0; camera < 4; ++camera) {
        const auto& gain = tables.cameras[camera];
        std::printf("cam%d configured=%d identity=%d luma=%.3f bgr=%.3f/%.3f/%.3f\n", camera,
                    gain.configured ? 1 : 0, gain.identity ? 1 : 0, gain.luma, gain.bgr[0],
                    gain.bgr[1], gain.bgr[2]);
        const fs::path src = fs::path(src_dir) / ("cam" + std::to_string(camera));
        const fs::path dst = fs::path(dst_dir) / ("cam" + std::to_string(camera));
        fs::create_directories(dst);
        std::vector<fs::path> files;
        for (const auto& entry : fs::directory_iterator(src)) {
            if (entry.path().extension() == ".png") {
                files.push_back(entry.path());
            }
        }
        std::sort(files.begin(), files.end());
        cv::Mat lut[3];
        for (int channel = 0; channel < 3; ++channel) {
            lut[channel] = cv::Mat(1, 256, CV_8UC1);
            for (int value = 0; value < 256; ++value) {
                lut[channel].at<unsigned char>(0, value) = gain.table[channel][value];
            }
        }
        for (const auto& file : files) {
            cv::Mat image = cv::imread(file.string(), cv::IMREAD_COLOR);
            if (image.empty()) {
                std::fprintf(stderr, "cannot read %s\n", file.string().c_str());
                return 1;
            }
            std::vector<cv::Mat> channels;
            cv::split(image, channels);
            for (int channel = 0; channel < 3; ++channel) {
                cv::LUT(channels[static_cast<size_t>(channel)],
                        lut[channel],
                        channels[static_cast<size_t>(channel)]);
            }
            cv::Mat out;
            cv::merge(channels, out);
            const fs::path target = dst / file.filename();
            if (!cv::imwrite(target.string(), out)) {
                std::fprintf(stderr, "cannot write %s\n", target.string().c_str());
                return 1;
            }
        }
        std::printf("cam%d wrote %zu frame(s)\n", camera, files.size());
    }
    return 0;
}
