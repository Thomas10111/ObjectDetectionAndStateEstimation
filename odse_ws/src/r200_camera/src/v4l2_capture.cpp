#include "r200_camera/v4l2_capture.hpp"

#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <system_error>

namespace r200 {

namespace {

int xioctl(int fd, unsigned long request, void* arg)
{
    int r;
    do {
        r = ioctl(fd, request, arg);
    } while (r < 0 && errno == EINTR);
    return r;
}

[[noreturn]] void fail(const std::string& device, const char* what)
{
    throw std::system_error(errno, std::generic_category(), device + ": " + what);
}

std::string fourccText(uint32_t f)
{
    return {char(f & 0xff), char(f >> 8 & 0xff), char(f >> 16 & 0xff), char(f >> 24 & 0xff)};
}

}  // namespace

V4l2Capture::V4l2Capture(const std::string& device, uint32_t width, uint32_t height, uint32_t fourcc,
                         uint32_t fps, unsigned buffers)
    : device_(device)
{
    fd_ = ::open(device.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
    if (fd_ < 0) fail(device, "open");

    v4l2_format fmt{};
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    fmt.fmt.pix.width = width;
    fmt.fmt.pix.height = height;
    fmt.fmt.pix.pixelformat = fourcc;
    fmt.fmt.pix.field = V4L2_FIELD_NONE;
    if (xioctl(fd_, VIDIOC_S_FMT, &fmt) < 0) fail(device, "VIDIOC_S_FMT");
    if (fmt.fmt.pix.width != width || fmt.fmt.pix.height != height || fmt.fmt.pix.pixelformat != fourcc)
        throw std::runtime_error(device + ": asked for " + std::to_string(width) + "x" + std::to_string(height) +
                                 " " + fourccText(fourcc) + ", got " + std::to_string(fmt.fmt.pix.width) + "x" +
                                 std::to_string(fmt.fmt.pix.height) + " " + fourccText(fmt.fmt.pix.pixelformat));
    width_ = fmt.fmt.pix.width;
    height_ = fmt.fmt.pix.height;
    bytes_per_line_ = fmt.fmt.pix.bytesperline;

    v4l2_streamparm parm{};   // frame rate; not every device supports it, so failure is ignored
    parm.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    parm.parm.capture.timeperframe.numerator = 1;
    parm.parm.capture.timeperframe.denominator = fps;
    xioctl(fd_, VIDIOC_S_PARM, &parm);

    v4l2_requestbuffers req{};
    req.count = buffers;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if (xioctl(fd_, VIDIOC_REQBUFS, &req) < 0) fail(device, "VIDIOC_REQBUFS");
    for (unsigned i = 0; i < req.count; ++i) {
        v4l2_buffer buf{};
        buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        buf.memory = V4L2_MEMORY_MMAP;
        buf.index = i;
        if (xioctl(fd_, VIDIOC_QUERYBUF, &buf) < 0) fail(device, "VIDIOC_QUERYBUF");
        void* p = mmap(nullptr, buf.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, buf.m.offset);
        if (p == MAP_FAILED) fail(device, "mmap");
        buffers_.push_back({p, buf.length});
    }
}

V4l2Capture::~V4l2Capture()
{
    stop();
    for (auto& b : buffers_) munmap(b.start, b.length);
    if (fd_ >= 0) ::close(fd_);
}

void V4l2Capture::start()
{
    if (streaming_) return;
    for (unsigned i = 0; i < buffers_.size(); ++i) {
        v4l2_buffer buf{};
        buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        buf.memory = V4L2_MEMORY_MMAP;
        buf.index = i;
        if (xioctl(fd_, VIDIOC_QBUF, &buf) < 0) fail(device_, "VIDIOC_QBUF");
    }
    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(fd_, VIDIOC_STREAMON, &type) < 0) fail(device_, "VIDIOC_STREAMON");
    streaming_ = true;
}

void V4l2Capture::stop()
{
    if (!streaming_) return;
    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    xioctl(fd_, VIDIOC_STREAMOFF, &type);
    streaming_ = false;
}

bool V4l2Capture::grab(int timeout_ms, const std::function<void(const uint8_t*, size_t)>& use)
{
    pollfd pfd{fd_, POLLIN, 0};
    int r = poll(&pfd, 1, timeout_ms);
    if (r < 0) {
        if (errno == EINTR) return false;
        fail(device_, "poll");
    }
    if (r == 0) return false;

    v4l2_buffer buf{};
    buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    buf.memory = V4L2_MEMORY_MMAP;
    if (xioctl(fd_, VIDIOC_DQBUF, &buf) < 0) {
        if (errno == EAGAIN) return false;
        fail(device_, "VIDIOC_DQBUF");
    }
    bool good = !(buf.flags & V4L2_BUF_FLAG_ERROR);
    if (good) use(static_cast<const uint8_t*>(buffers_[buf.index].start), buf.bytesused);
    if (xioctl(fd_, VIDIOC_QBUF, &buf) < 0) fail(device_, "VIDIOC_QBUF");
    return good;
}

}  // namespace r200
