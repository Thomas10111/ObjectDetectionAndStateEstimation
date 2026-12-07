#include <fcntl.h>
#include <linux/usb/video.h>   // UVC_SET_CUR, UVC_GET_CUR
#include <linux/uvcvideo.h>    // UVCIOC_CTRL_QUERY, uvc_xu_control_query
#include <sys/ioctl.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <system_error>
#include <thread>

#include "r200_camera/r200.hpp"

namespace r200 {

namespace {
constexpr uint8_t XU_UNIT = 2;
constexpr int ATTEMPTS = 20;
constexpr auto RETRY_DELAY = std::chrono::milliseconds(50);
}  // namespace

Controls::Controls(const std::string& device) : device_(device)
{
    fd_ = ::open(device.c_str(), O_RDWR | O_CLOEXEC);
    if (fd_ < 0) throw std::system_error(errno, std::generic_category(), device + ": open");
}

Controls::~Controls()
{
    if (fd_ >= 0) ::close(fd_);
}

void Controls::query(uint8_t selector, uint8_t request, uint8_t* value)
{
    uvc_xu_control_query q{};
    q.unit = XU_UNIT;
    q.selector = selector;
    q.query = request;
    q.size = 1;
    q.data = value;
    for (int attempt = 1;; ++attempt) {
        if (ioctl(fd_, UVCIOC_CTRL_QUERY, &q) == 0) return;
        bool transient = errno == EIO || errno == EBUSY || errno == EINTR;
        if (!transient || attempt == ATTEMPTS)
            throw std::system_error(errno, std::generic_category(),
                                    device_ + ": extension unit selector " + std::to_string(selector));
        std::this_thread::sleep_for(RETRY_DELAY);
    }
}

uint8_t Controls::get(uint8_t selector)
{
    uint8_t v = 0;
    query(selector, UVC_GET_CUR, &v);
    return v;
}

void Controls::set(uint8_t selector, uint8_t value)
{
    query(selector, UVC_SET_CUR, &value);
}

}  // namespace r200
