// RealSense R200 color and depth as a ROS 2 node, through plain V4L2 (no librealsense,
// no OpenCV). Replaces odse_driving's Python r200_camera; same topics for color, so
// yolo, target and policy run unchanged.
//
//   /camera/color/image_raw                     bgr8, default 640 x 360
//   /camera/color/camera_info                   factory intrinsics and distortion (16:9 sizes)
//   /camera/depth/image_rect_raw                16UC1 in mm, 628 x 468, depth camera frame
//   /camera/depth/camera_info                   factory intrinsics (rectified, no distortion)
//   /camera/aligned_depth_to_color/image_raw    16UC1 in mm, depth reprojected into the color image
//   /camera/aligned_depth_to_color/camera_info  same as the color camera_info
//
// The aligned depth is for RTAB-Map's RGB-D mode (rgbd_sync expects depth registered
// to color). It is only computed while something subscribes.
//
// Startup order matters: stream intent (depth + color) and emitter are set before
// the depth stream starts; the camera switches the emitter off when the stream stops.
// Stamps use the node clock (use_sim_time works as before).

#include <atomic>
#include <cmath>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <thread>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>

#include "r200_camera/r200.hpp"
#include "r200_camera/v4l2_capture.hpp"

using sensor_msgs::msg::CameraInfo;
using sensor_msgs::msg::Image;

namespace {

constexpr double PI = 3.14159265358979323846;
constexpr double HFOV_DEG = 70.0, VFOV_DEG = 43.0;   // only for sizes without factory calibration

CameraInfo makeInfo(const std::string& frame_id, int width, int height, const r200::Intrinsics& k,
                    const std::array<float, 5>& d)
{
    CameraInfo info;
    info.header.frame_id = frame_id;
    info.width = width;
    info.height = height;
    info.distortion_model = "plumb_bob";
    info.d.assign(d.begin(), d.end());
    info.k = {k.fx, 0.0, k.ppx, 0.0, k.fy, k.ppy, 0.0, 0.0, 1.0};
    info.r = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    info.p = {k.fx, 0.0, k.ppx, 0.0, 0.0, k.fy, k.ppy, 0.0, 0.0, 0.0, 1.0, 0.0};
    return info;
}

std::unique_ptr<Image> makeImage(const std::string& frame_id, int width, int height,
                                 const std::string& encoding, int bytes_per_pixel)
{
    auto msg = std::make_unique<Image>();
    msg->header.frame_id = frame_id;
    msg->width = width;
    msg->height = height;
    msg->encoding = encoding;
    msg->is_bigendian = 0;
    msg->step = width * bytes_per_pixel;
    msg->data.resize(size_t(msg->step) * height);
    return msg;
}

}  // namespace

class R200CameraNode : public rclcpp::Node {
public:
    R200CameraNode() : Node("r200_camera")
    {
        const int device = declare_parameter("device", 4);   // /dev/video4: color
        width_ = declare_parameter("width", 640);
        height_ = declare_parameter("height", 360);
        const int fps = declare_parameter("fps", 30);
        frame_id_ = declare_parameter("frame_id", std::string("camera_color_optical_frame"));
        bool depth = declare_parameter("depth", true);
        const int depth_device = declare_parameter("depth_device", 2);       // /dev/video2: Z16
        const int control_device = declare_parameter("control_device", 0);   // /dev/video0: extension unit
        depth_frame_id_ = declare_parameter("depth_frame_id", std::string("camera_depth_optical_frame"));

        if (depth) {
            try {
                controls_ = std::make_unique<r200::Controls>("/dev/video" + std::to_string(control_device));
                controls_->set(r200::SEL_STREAM_INTENT, r200::INTENT_DEPTH | r200::INTENT_COLOR);
                controls_->set(r200::SEL_EMITTER, 1);
                depth_ = std::make_unique<r200::V4l2Capture>(
                    "/dev/video" + std::to_string(depth_device), r200::DEPTH_W, r200::DEPTH_ROWS,
                    r200::V4l2Capture::fourcc('Z', '1', '6', ' '), fps);
            } catch (const std::exception& e) {
                RCLCPP_ERROR(get_logger(), "%s; depth disabled", e.what());
                depth_.reset();
                depth = false;
            }
        }
        try {
            color_ = std::make_unique<r200::V4l2Capture>("/dev/video" + std::to_string(device), width_, height_,
                                                         r200::V4l2Capture::fourcc('Y', 'U', 'Y', 'V'), fps);
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string(e.what()) +
                                     "; was the camera plugged in after the container started?");
        }

        auto color_k = r200::colorIntrinsics(width_, height_);
        if (color_k) {
            color_info_ = makeInfo(frame_id_, width_, height_, *color_k, r200::COLOR_D);
        } else {
            const double fx = (width_ / 2.0) / std::tan(HFOV_DEG * PI / 360.0);
            const double fy = (height_ / 2.0) / std::tan(VFOV_DEG * PI / 360.0);
            color_k = r200::Intrinsics{float(fx), float(fy), width_ / 2.0f, height_ / 2.0f};
            color_info_ = makeInfo(frame_id_, width_, height_, *color_k, {});
            RCLCPP_WARN(get_logger(), "no factory calibration for %d x %d (not 16:9); intrinsics from the field of view",
                        width_, height_);
        }

        const auto qos = rclcpp::SensorDataQoS();
        color_pub_ = create_publisher<Image>("/camera/color/image_raw", qos);
        color_info_pub_ = create_publisher<CameraInfo>("/camera/color/camera_info", qos);
        if (depth) {
            depth_info_ = makeInfo(depth_frame_id_, r200::DEPTH_W, r200::DEPTH_H, r200::DEPTH_K, {});
            aligned_info_ = color_info_;   // own copy: only the depth thread stamps it
            align_ = std::make_unique<r200::DepthToColor>(*color_k, width_, height_);
            depth_pub_ = create_publisher<Image>("/camera/depth/image_rect_raw", qos);
            depth_info_pub_ = create_publisher<CameraInfo>("/camera/depth/camera_info", qos);
            aligned_pub_ = create_publisher<Image>("/camera/aligned_depth_to_color/image_raw", qos);
            aligned_info_pub_ = create_publisher<CameraInfo>("/camera/aligned_depth_to_color/camera_info", qos);
            depth_->start();
            depth_thread_ = std::thread([this] { depthLoop(); });
        }
        color_->start();
        color_thread_ = std::thread([this] { colorLoop(); });

        RCLCPP_INFO(get_logger(), "/dev/video%d, %d x %d at %d frames/s, fx %.1f, fy %.1f; %s", device, width_,
                    height_, fps, color_info_.k[0], color_info_.k[4],
                    depth ? ("depth /dev/video" + std::to_string(depth_device) + ", 628 x 468, emitter on").c_str()
                          : "no depth");
    }

    ~R200CameraNode() override
    {
        running_ = false;
        if (color_thread_.joinable()) color_thread_.join();
        if (depth_thread_.joinable()) depth_thread_.join();
        color_.reset();
        depth_.reset();
        if (controls_) {
            try {   // leave the camera as it was: emitter off, no stream intent
                controls_->set(r200::SEL_EMITTER, 0);
                controls_->set(r200::SEL_STREAM_INTENT, 0);
            } catch (const std::exception& e) {
                RCLCPP_WARN(get_logger(), "could not switch the emitter off: %s", e.what());
            }
        }
    }

private:
    void colorLoop()
    {
        int failures = 0;
        while (running_ && rclcpp::ok()) {
            std::unique_ptr<Image> msg;
            const bool ok = color_->grab(1000, [&](const uint8_t* data, size_t bytes) {
                if (bytes < size_t(color_->bytesPerLine()) * height_) return;
                msg = makeImage(frame_id_, width_, height_, "bgr8", 3);
                r200::yuyvToBgr(data, color_->bytesPerLine(), msg->data.data(), width_, height_);
            });
            if (!ok || !msg) {
                RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "no frame from the color camera");
                if (++failures > 100) {
                    RCLCPP_ERROR(get_logger(), "color camera stopped delivering frames");
                    return;
                }
                continue;
            }
            failures = 0;
            const auto stamp = now();
            msg->header.stamp = stamp;
            color_info_.header.stamp = stamp;
            color_pub_->publish(std::move(msg));
            color_info_pub_->publish(color_info_);
        }
    }

    void depthLoop()
    {
        int failures = 0;
        bool emitter_checked = false;
        const size_t needed = size_t(depth_->bytesPerLine()) * r200::DEPTH_ROWS;
        while (running_ && rclcpp::ok()) {
            std::unique_ptr<Image> msg, aligned;
            const bool want_aligned = aligned_pub_->get_subscription_count() > 0;
            const bool ok = depth_->grab(1000, [&](const uint8_t* data, size_t bytes) {
                if (bytes < needed) return;
                msg = makeImage(depth_frame_id_, r200::DEPTH_W, r200::DEPTH_H, "16UC1", 2);
                for (int v = 0; v < r200::DEPTH_H; ++v)   // drop the metadata row (the last one)
                    std::memcpy(msg->data.data() + size_t(v) * msg->step,
                                data + size_t(v) * depth_->bytesPerLine(), msg->step);
                if (want_aligned) {
                    aligned = makeImage(frame_id_, width_, height_, "16UC1", 2);
                    (*align_)(data, depth_->bytesPerLine(), reinterpret_cast<uint16_t*>(aligned->data.data()));
                }
            });
            if (!ok || !msg) {
                RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "no frame from the depth camera");
                if (++failures > 100) {
                    RCLCPP_ERROR(get_logger(), "depth camera stopped delivering frames");
                    return;
                }
                continue;
            }
            failures = 0;
            if (!emitter_checked) {   // the stream runs now; make sure the emitter stayed on
                emitter_checked = true;
                try {
                    if (!(controls_->get(r200::SEL_EMITTER) & r200::EMITTER_ON_BIT)) {
                        RCLCPP_WARN(get_logger(), "emitter was off after the stream started; switching it on");
                        controls_->set(r200::SEL_EMITTER, 1);
                    }
                } catch (const std::exception& e) {
                    RCLCPP_WARN(get_logger(), "could not check the emitter: %s", e.what());
                }
            }
            const auto stamp = now();
            msg->header.stamp = stamp;
            depth_info_.header.stamp = stamp;
            depth_pub_->publish(std::move(msg));
            depth_info_pub_->publish(depth_info_);
            if (aligned) {
                aligned->header.stamp = stamp;
                aligned_info_.header.stamp = stamp;
                aligned_pub_->publish(std::move(aligned));
                aligned_info_pub_->publish(aligned_info_);
            }
        }
    }

    int width_, height_;
    std::string frame_id_, depth_frame_id_;
    std::unique_ptr<r200::Controls> controls_;
    std::unique_ptr<r200::V4l2Capture> color_, depth_;
    std::unique_ptr<r200::DepthToColor> align_;
    CameraInfo color_info_, depth_info_, aligned_info_;
    rclcpp::Publisher<Image>::SharedPtr color_pub_, depth_pub_, aligned_pub_;
    rclcpp::Publisher<CameraInfo>::SharedPtr color_info_pub_, depth_info_pub_, aligned_info_pub_;
    std::atomic<bool> running_{true};
    std::thread color_thread_, depth_thread_;
};

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    int rc = 0;
    try {
        auto node = std::make_shared<R200CameraNode>();
        rclcpp::spin(node);
        node.reset();   // stops the streams and switches the emitter off
    } catch (const std::exception& e) {
        RCLCPP_FATAL(rclcpp::get_logger("r200_camera"), "%s", e.what());
        rc = 1;
    }
    rclcpp::shutdown();
    return rc;
}
