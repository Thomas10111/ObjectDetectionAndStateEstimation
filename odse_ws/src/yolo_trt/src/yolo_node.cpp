// YOLO detector node on the GPU (TensorRT). Drop-in replacement for odse_driving's
// Python yolo node: same parameters (model, conf), same topics
// (/camera/color/image_raw in, vision_msgs/Detection2DArray on /detections out),
// same COCO class names as class_id.
//
// The subscription keeps only the newest image, so when YOLO is slower than the
// camera, frames are skipped rather than queued. Every 5 s it logs the rate, the
// time per stage and how old the image was when its detections went out.
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>

#include "yolo_trt/yolo.hpp"

using sensor_msgs::msg::Image;
using vision_msgs::msg::Detection2DArray;

class YoloNode : public rclcpp::Node {
public:
  YoloNode() : Node("yolo") {
    const auto model = declare_parameter("model", std::string());
    const auto engine = declare_parameter("engine", std::string());  // empty: cached next to the model
    const bool fp16 = declare_parameter("fp16", true);
    // 0.25 like the Python node: the Gazebo ball often scores between 0.25 and 0.5
    conf_ = static_cast<float>(declare_parameter("conf", 0.25));
    iou_ = static_cast<float>(declare_parameter("iou", 0.45));
    yolo_ = std::make_unique<yolo_trt::Yolo>(model, engine, fp16);
    RCLCPP_INFO(get_logger(), "model %s, engine %s, input %d x %d, confidence %.2f", model.c_str(),
                yolo_->enginePath().c_str(), yolo_->inputWidth(), yolo_->inputHeight(), conf_);

    pub_ = create_publisher<Detection2DArray>("/detections", 10);
    sub_ = create_subscription<Image>("/camera/color/image_raw", rclcpp::SensorDataQoS().keep_last(1),
                                      [this](Image::ConstSharedPtr msg) { onImage(*msg); });
    last_log_ = std::chrono::steady_clock::now();
  }

private:
  void onImage(const Image& msg) {
    const bool bgr = msg.encoding == "bgr8";
    if (!bgr && msg.encoding != "rgb8") {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "unsupported encoding %s", msg.encoding.c_str());
      return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const auto boxes = yolo_->detect(msg.data.data(), static_cast<int>(msg.width), static_cast<int>(msg.height),
                                     msg.step, bgr, conf_, iou_);
    total_ms_.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    infer_ms_.push_back(yolo_->lastTiming().inference_ms);

    Detection2DArray out;
    out.header = msg.header;
    out.detections.reserve(boxes.size());
    for (const auto& b : boxes) {
      auto& det = out.detections.emplace_back();
      det.header = msg.header;
      auto& hyp = det.results.emplace_back();
      hyp.hypothesis.class_id = std::string(yolo_trt::cocoClass(b.class_id));
      hyp.hypothesis.score = b.score;
      det.bbox.center.position.x = b.u;
      det.bbox.center.position.y = b.v;
      det.bbox.size_x = b.width;
      det.bbox.size_y = b.height;
    }
    pub_->publish(out);
    age_ms_.push_back((now() - rclcpp::Time(msg.header.stamp)).seconds() * 1e3);
    ++frames_;
    logTiming(boxes);
  }

  static double median(std::vector<double> v) {
    if (v.empty()) return 0;
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
  }

  void logTiming(const std::vector<yolo_trt::Box>& boxes) {
    const auto t = std::chrono::steady_clock::now();
    const double dt = std::chrono::duration<double>(t - last_log_).count();
    if (dt < 5.0) return;
    std::ostringstream found;
    for (size_t i = 0; i < std::min<size_t>(3, boxes.size()); ++i)
      found << (i ? ", " : "") << yolo_trt::cocoClass(boxes[i].class_id) << " " << std::fixed
            << std::setprecision(2) << boxes[i].score;
    RCLCPP_INFO(get_logger(),
                "%.1f frames/s | YOLO %.1f ms median (GPU %.1f ms), %.1f ms max | image age %.0f ms median | last: %s",
                frames_ / dt, median(total_ms_), median(infer_ms_),
                *std::max_element(total_ms_.begin(), total_ms_.end()), median(age_ms_),
                boxes.empty() ? "nothing" : found.str().c_str());
    total_ms_.clear();
    infer_ms_.clear();
    age_ms_.clear();
    frames_ = 0;
    last_log_ = t;
  }

  std::unique_ptr<yolo_trt::Yolo> yolo_;
  float conf_, iou_;
  rclcpp::Publisher<Detection2DArray>::SharedPtr pub_;
  rclcpp::Subscription<Image>::SharedPtr sub_;
  std::vector<double> total_ms_, infer_ms_, age_ms_;
  int frames_ = 0;
  std::chrono::steady_clock::time_point last_log_;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<YoloNode>();
  rclcpp::spin(node);
  node.reset();
  rclcpp::shutdown();
  return 0;
}
