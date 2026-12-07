#include "r200_camera/r200.hpp"

namespace r200 {

namespace {
inline uint8_t clamp8(int v)
{
    return uint8_t(v < 0 ? 0 : v > 255 ? 255 : v);
}
}  // namespace

// BT.601 limited range, fixed point with 14 fraction bits:
//   R = 1.164 (Y - 16) + 1.596 (V - 128)
//   G = 1.164 (Y - 16) - 0.391 (U - 128) - 0.813 (V - 128)
//   B = 1.164 (Y - 16) + 2.018 (U - 128)
void yuyvToBgr(const uint8_t* yuyv, size_t yuyv_stride, uint8_t* bgr, int width, int height)
{
    constexpr int SHIFT = 14, ROUND = 1 << (SHIFT - 1);
    constexpr int CY = 19071, CRV = 26149, CGU = -6406, CGV = -13320, CBU = 33063;
    for (int y = 0; y < height; ++y) {
        const uint8_t* s = yuyv + size_t(y) * yuyv_stride;
        uint8_t* o = bgr + size_t(y) * width * 3;
        for (int x = 0; x + 1 < width; x += 2, s += 4, o += 6) {
            const int u = s[1] - 128, v = s[3] - 128;
            const int r = CRV * v + ROUND, g = CGU * u + CGV * v + ROUND, b = CBU * u + ROUND;
            const int y0 = CY * (s[0] - 16), y1 = CY * (s[2] - 16);
            o[0] = clamp8((y0 + b) >> SHIFT);
            o[1] = clamp8((y0 + g) >> SHIFT);
            o[2] = clamp8((y0 + r) >> SHIFT);
            o[3] = clamp8((y1 + b) >> SHIFT);
            o[4] = clamp8((y1 + g) >> SHIFT);
            o[5] = clamp8((y1 + r) >> SHIFT);
        }
    }
}

}  // namespace r200
