// Minimal V4L2 streaming capture with mmap buffers (no OpenCV, no libv4l).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace r200 {

class V4l2Capture {
public:
    // Opens the device and sets the format; throws std::system_error or std::runtime_error.
    V4l2Capture(const std::string& device, uint32_t width, uint32_t height, uint32_t fourcc,
                uint32_t fps, unsigned buffers = 4);
    ~V4l2Capture();
    V4l2Capture(const V4l2Capture&) = delete;
    V4l2Capture& operator=(const V4l2Capture&) = delete;

    void start();
    void stop();

    // Waits up to timeout_ms for a frame and hands it to `use` (valid only during
    // the call). Returns false on timeout.
    bool grab(int timeout_ms, const std::function<void(const uint8_t* data, size_t bytes)>& use);

    uint32_t width() const { return width_; }
    uint32_t height() const { return height_; }
    uint32_t bytesPerLine() const { return bytes_per_line_; }
    const std::string& device() const { return device_; }

    static constexpr uint32_t fourcc(char a, char b, char c, char d)
    {
        return uint32_t(uint8_t(a)) | uint32_t(uint8_t(b)) << 8 | uint32_t(uint8_t(c)) << 16 |
               uint32_t(uint8_t(d)) << 24;
    }

private:
    struct Buffer {
        void* start;
        size_t length;
    };
    std::string device_;
    int fd_ = -1;
    uint32_t width_ = 0, height_ = 0, bytes_per_line_ = 0;
    std::vector<Buffer> buffers_;
    bool streaming_ = false;
};

}  // namespace r200
