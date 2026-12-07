#include <cmath>
#include <cstring>

#include "r200_camera/r200.hpp"

namespace r200 {

std::optional<Intrinsics> colorIntrinsics(int width, int height)
{
    if (width * 9 != height * 16) return std::nullopt;
    const float s = float(width) / 1920.0f;
    const Intrinsics& k = COLOR_1080P_K;
    // pixel centers: a coordinate c at 1080p becomes (c + 0.5) * s - 0.5
    return Intrinsics{k.fx * s, k.fy * s, (k.ppx + 0.5f) * s - 0.5f, (k.ppy + 0.5f) * s - 0.5f};
}

DepthToColor::DepthToColor(Intrinsics color, int width, int height)
    : color_(color), width_(width), height_(height)
{
    // p_color = R * (z * ray) + t = z * (R * ray) + t, so R * ray is fixed per depth pixel
    const auto& R = R_DEPTH_TO_COLOR;
    const size_t n = size_t(DEPTH_W) * DEPTH_H;
    rx_.resize(n);
    ry_.resize(n);
    rz_.resize(n);
    for (int v = 0; v < DEPTH_H; ++v)
        for (int u = 0; u < DEPTH_W; ++u) {
            const float x = (u - DEPTH_K.ppx) / DEPTH_K.fx, y = (v - DEPTH_K.ppy) / DEPTH_K.fy;
            const size_t i = size_t(v) * DEPTH_W + u;
            rx_[i] = R[0] * x + R[1] * y + R[2];
            ry_[i] = R[3] * x + R[4] * y + R[5];
            rz_[i] = R[6] * x + R[7] * y + R[8];
        }
}

void DepthToColor::operator()(const uint8_t* depth, size_t depth_stride, uint16_t* out) const
{
    std::memset(out, 0, size_t(width_) * height_ * sizeof(uint16_t));
    const auto& t = T_DEPTH_TO_COLOR;
    const auto& d = COLOR_D;
    for (int v = 0; v < DEPTH_H; ++v) {
        uint16_t row[DEPTH_W];   // copy: the V4L2 buffer row need not be 2-byte aligned
        std::memcpy(row, depth + size_t(v) * depth_stride, sizeof(row));
        for (int u = 0; u < DEPTH_W; ++u) {
            if (row[u] == 0) continue;
            const size_t i = size_t(v) * DEPTH_W + u;
            const float z = row[u] * DEPTH_SCALE;
            const float pz = z * rz_[i] + t[2];
            if (pz <= 0.0f) continue;
            float x = (z * rx_[i] + t[0]) / pz;
            float y = (z * ry_[i] + t[1]) / pz;
            // modified Brown-Conrady, exactly as rs_project_point_to_pixel in librealsense 1.x
            const float r2 = x * x + y * y;
            const float f = 1.0f + d[0] * r2 + d[1] * r2 * r2 + d[4] * r2 * r2 * r2;
            x *= f;
            y *= f;
            const float xd = x + 2.0f * d[2] * x * y + d[3] * (r2 + 2.0f * x * x);
            const float yd = y + 2.0f * d[3] * x * y + d[2] * (r2 + 2.0f * y * y);
            const int uc = int(std::lrint(xd * color_.fx + color_.ppx));
            const int vc = int(std::lrint(yd * color_.fy + color_.ppy));
            if (uc < 0 || uc >= width_ || vc < 0 || vc >= height_) continue;
            const long zmm = std::lrint(pz / DEPTH_SCALE);
            if (zmm <= 0 || zmm > 65535) continue;
            uint16_t& o = out[size_t(vc) * width_ + uc];
            if (o == 0 || zmm < o) o = uint16_t(zmm);   // z-buffer: the nearest point wins
        }
    }
}

}  // namespace r200
