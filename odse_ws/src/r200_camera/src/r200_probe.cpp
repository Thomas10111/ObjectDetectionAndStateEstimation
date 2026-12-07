// Checks the R200 without ROS: sets intent and emitter, streams color and depth
// for a few seconds, aligns depth to color, prints rates, valid pixels and timing,
// optionally writes the last frames (bgr, depth, aligned depth) as raw files.
//
//   r200_probe [seconds] [output prefix]

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "r200_camera/r200.hpp"
#include "r200_camera/v4l2_capture.hpp"

using Clock = std::chrono::steady_clock;

int main(int argc, char** argv)
{
    const double seconds = argc > 1 ? std::atof(argv[1]) : 5.0;
    const std::string prefix = argc > 2 ? argv[2] : "";
    constexpr int W = 640, H = 360;

    r200::Controls ctl("/dev/video0");
    int rc = 0;
    try {
        ctl.set(r200::SEL_STREAM_INTENT, r200::INTENT_DEPTH | r200::INTENT_COLOR);
        ctl.set(r200::SEL_EMITTER, 1);
        r200::V4l2Capture depth("/dev/video2", r200::DEPTH_W, r200::DEPTH_ROWS,
                                r200::V4l2Capture::fourcc('Z', '1', '6', ' '), 30);
        r200::V4l2Capture color("/dev/video4", W, H, r200::V4l2Capture::fourcc('Y', 'U', 'Y', 'V'), 30);
        r200::DepthToColor align(*r200::colorIntrinsics(W, H), W, H);
        depth.start();
        color.start();

        std::vector<uint8_t> bgr(size_t(W) * H * 3);
        std::vector<uint16_t> d(size_t(r200::DEPTH_W) * r200::DEPTH_H), aligned(size_t(W) * H);
        std::atomic<bool> run{true};
        int n_color = 0;
        double conv_ms = 0;
        std::thread ct([&] {
            while (run)
                color.grab(500, [&](const uint8_t* p, size_t) {
                    auto t0 = Clock::now();
                    r200::yuyvToBgr(p, color.bytesPerLine(), bgr.data(), W, H);
                    conv_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                    ++n_color;
                });
        });
        int n_depth = 0;
        double align_ms = 0, align_max = 0;
        bool emitter_checked = false;
        unsigned emitter = 0;
        const auto end = Clock::now() + std::chrono::duration<double>(seconds);
        while (Clock::now() < end) {
            depth.grab(500, [&](const uint8_t* p, size_t) {
                for (int v = 0; v < r200::DEPTH_H; ++v)
                    std::memcpy(&d[size_t(v) * r200::DEPTH_W], p + size_t(v) * depth.bytesPerLine(),
                                r200::DEPTH_W * 2);
                auto t0 = Clock::now();
                align(p, depth.bytesPerLine(), aligned.data());
                double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                align_ms += ms;
                align_max = std::max(align_max, ms);
                ++n_depth;
            });
            if (!emitter_checked && n_depth > 0) {
                emitter_checked = true;
                emitter = ctl.get(r200::SEL_EMITTER);
            }
        }
        run = false;
        ct.join();

        auto valid = [](const std::vector<uint16_t>& v) {
            return 100.0 * double(std::count_if(v.begin(), v.end(), [](uint16_t x) { return x != 0; })) / v.size();
        };
        std::vector<uint16_t> nz;
        for (auto x : d)
            if (x) nz.push_back(x);
        std::sort(nz.begin(), nz.end());
        std::printf("color %.1f frames/s, YUYV to BGR %.2f ms\n", n_color / seconds, n_color ? conv_ms / n_color : 0);
        std::printf("depth %.1f frames/s, emitter byte while streaming 0x%02x\n", n_depth / seconds, emitter);
        std::printf("depth valid %.1f %%, 5 %% %u mm, median %u mm, 95 %% %u mm\n", valid(d),
                    nz.empty() ? 0 : nz[nz.size() / 20], nz.empty() ? 0 : nz[nz.size() / 2],
                    nz.empty() ? 0 : nz[nz.size() * 19 / 20]);
        std::printf("aligned valid %.1f %% of the color image, align mean %.2f ms, max %.2f ms\n", valid(aligned),
                    n_depth ? align_ms / n_depth : 0, align_max);
        if (!prefix.empty()) {
            std::ofstream(prefix + "_bgr_640x360.raw", std::ios::binary)
                .write(reinterpret_cast<const char*>(bgr.data()), bgr.size());
            std::ofstream(prefix + "_depth_628x468.raw", std::ios::binary)
                .write(reinterpret_cast<const char*>(d.data()), d.size() * 2);
            std::ofstream(prefix + "_aligned_640x360.raw", std::ios::binary)
                .write(reinterpret_cast<const char*>(aligned.data()), aligned.size() * 2);
            std::printf("wrote %s_*.raw\n", prefix.c_str());
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        rc = 1;
    }
    // streams are closed here (end of the try block); leave the camera as it was
    try {
        ctl.set(r200::SEL_EMITTER, 0);
        ctl.set(r200::SEL_STREAM_INTENT, 0);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "restore: %s\n", e.what());
        rc = 1;
    }
    return rc;
}
