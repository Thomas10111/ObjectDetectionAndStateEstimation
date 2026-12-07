// RealSense R200 without librealsense: vendor controls, factory calibration,
// depth registered to color, YUYV to BGR.
//
// Vendor controls: the R200's UVC extension unit (unit 2, on the infrared
// device /dev/video0) is reached with the UVCIOC_CTRL_QUERY ioctl. Selector
// numbers come from legacy librealsense 1.x. Without the emitter almost no
// depth pixel is valid; the camera switches the emitter off whenever the depth
// stream stops, so it is set again each time before the stream starts.
//
// Calibration: read once from this camera (serial 2401007511, firmware
// 1.0.72.06) with librealsense 1.12.1 on the host
// (LocalizationAndMapping/scripts/r200_calib.c). Another R200 differs slightly.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace r200 {

// ---- vendor controls -------------------------------------------------------

constexpr uint8_t SEL_STREAM_INTENT = 3;
constexpr uint8_t SEL_EMITTER = 8;
constexpr uint8_t INTENT_DEPTH = 0x01, INTENT_INFRARED = 0x02, INTENT_COLOR = 0x04;
constexpr uint8_t EMITTER_ON_BIT = 0x02;   // reads 0x04 (intent set), 0x06 (on), 0x0F (on, streaming)

class Controls {
public:
    explicit Controls(const std::string& device = "/dev/video0");
    ~Controls();
    Controls(const Controls&) = delete;
    Controls& operator=(const Controls&) = delete;

    // Both retry for a while: right after a stream stops the camera answers EIO,
    // and while both streams run a GET can answer EBUSY.
    uint8_t get(uint8_t selector);
    void set(uint8_t selector, uint8_t value);

private:
    void query(uint8_t selector, uint8_t request, uint8_t* value);
    int fd_ = -1;
    std::string device_;
};

// ---- formats and calibration -----------------------------------------------

// Depth as V4L2 delivers it: 628 x 469 Z16, the last row is metadata.
constexpr int DEPTH_W = 628, DEPTH_H = 468, DEPTH_ROWS = 469;
constexpr float DEPTH_SCALE = 0.001f;   // m per unit

struct Intrinsics {
    float fx, fy, ppx, ppy;
};

constexpr Intrinsics DEPTH_K{597.132f, 597.132f, 313.500f, 233.057f};       // 628 x 468, rectified
constexpr Intrinsics COLOR_1080P_K{1414.556f, 1417.454f, 974.530f, 562.845f};
constexpr std::array<float, 5> COLOR_D{-0.09156f, 0.06473f, -0.00155f, 0.00094f, 0.0f};  // k1 k2 p1 p2 k3
// depth -> color: p_color = R * p_depth + t (row major here)
constexpr std::array<float, 9> R_DEPTH_TO_COLOR{0.999996f, -0.001486f, -0.002443f,
                                                0.001447f, 0.999870f, -0.016031f,
                                                0.002467f, 0.016028f, 0.999869f};
constexpr std::array<float, 3> T_DEPTH_TO_COLOR{-0.059340f, -0.000206f, -0.000380f};

// Factory color intrinsics scaled from 1920 x 1080 to a 16:9 size; nothing for other sizes.
std::optional<Intrinsics> colorIntrinsics(int width, int height);

// ---- depth registered to color ---------------------------------------------

// Each valid depth pixel becomes a 3D point, is moved into the color camera with
// the factory extrinsics and projected with the color intrinsics and distortion
// (librealsense's modified Brown-Conrady). The nearest point per color pixel wins.
class DepthToColor {
public:
    DepthToColor(Intrinsics color, int width, int height);
    // depth: DEPTH_H rows of DEPTH_W values (mm), row stride in bytes;
    // out: width * height values (mm), 0 = no depth
    void operator()(const uint8_t* depth, size_t depth_stride, uint16_t* out) const;

private:
    Intrinsics color_;
    int width_, height_;
    std::vector<float> rx_, ry_, rz_;   // R * ray per depth pixel
};

// ---- color -----------------------------------------------------------------

// YUYV 4:2:2 (BT.601, limited range, as OpenCV's COLOR_YUV2BGR_YUYV) to packed BGR.
void yuyvToBgr(const uint8_t* yuyv, size_t yuyv_stride, uint8_t* bgr, int width, int height);

}  // namespace r200
