// Benchmark and check of yolo_trt without ROS:
//   yolo_bench <model.onnx> [image] [runs] [fp32]
// Runs YOLO on the image (or a gray test image) and prints the time per stage, the
// CPU time per image and the detections. With an image, also writes <image>_boxes.jpg.
#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "yolo_trt/yolo.hpp"

static double cpuSeconds() {
  rusage u{};
  getrusage(RUSAGE_SELF, &u);
  return u.ru_utime.tv_sec + u.ru_stime.tv_sec + (u.ru_utime.tv_usec + u.ru_stime.tv_usec) * 1e-6;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <model.onnx> [image] [runs] [fp32]\n", argv[0]);
    return 1;
  }
  const std::string image_path = argc > 2 ? argv[2] : "";
  const int runs = argc > 3 ? std::stoi(argv[3]) : 200;
  const bool fp16 = !(argc > 4 && std::string(argv[4]) == "fp32");

  yolo_trt::Yolo yolo(argv[1], "", fp16);
  std::printf("engine %s, input %d x %d\n", yolo.enginePath().c_str(), yolo.inputWidth(), yolo.inputHeight());

  cv::Mat img = image_path.empty() ? cv::Mat(360, 640, CV_8UC3, cv::Scalar(90, 120, 150)) : cv::imread(image_path);
  if (img.empty()) {
    std::fprintf(stderr, "cannot read %s\n", image_path.c_str());
    return 1;
  }
  for (int i = 0; i < 10; ++i) yolo.detect(img.data, img.cols, img.rows, img.step, true);  // warm up

  std::vector<double> pre, inf, post, total, launch;
  std::vector<yolo_trt::Box> boxes;
  const double c0 = cpuSeconds();
  const auto w0 = std::chrono::steady_clock::now();
  for (int i = 0; i < runs; ++i) {
    const auto t = std::chrono::steady_clock::now();
    boxes = yolo.detect(img.data, img.cols, img.rows, img.step, true);
    total.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
    pre.push_back(yolo.lastTiming().preprocess_ms);
    inf.push_back(yolo.lastTiming().inference_ms);
    post.push_back(yolo.lastTiming().postprocess_ms);
    launch.push_back(yolo.lastTiming().launch_ms);
  }
  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
  const double cpu = cpuSeconds() - c0;
  auto med = [](std::vector<double> v) {
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
  };
  std::printf("%d runs, %s: total %.2f ms median (preprocess %.2f, GPU incl. copies %.2f, postprocess %.2f), "
              "max %.2f ms\n",
              runs, fp16 ? "FP16" : "FP32", med(total), med(pre), med(inf), med(post),
              *std::max_element(total.begin(), total.end()));
  std::printf("queueing the GPU work (CPU): %.2f ms median\n", med(launch));
  std::printf("CPU time %.2f ms per image (%.0f %% of one core while running back to back)\n", 1e3 * cpu / runs,
              100 * cpu / wall);
  for (const auto& b : boxes)
    std::printf("  %-14s %.2f  center %.0f, %.0f  size %.0f x %.0f\n", std::string(yolo_trt::cocoClass(b.class_id)).c_str(),
                b.score, b.u, b.v, b.width, b.height);
  if (!image_path.empty()) {
    for (const auto& b : boxes) {
      cv::rectangle(img, cv::Rect(cv::Point(b.u - b.width / 2, b.v - b.height / 2), cv::Size(b.width, b.height)),
                    cv::Scalar(0, 0, 255), 2);
      cv::putText(img, std::string(yolo_trt::cocoClass(b.class_id)), cv::Point(b.u - b.width / 2, b.v - b.height / 2 - 4),
                  cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 255), 1);
    }
    const auto out = image_path.substr(0, image_path.rfind('.')) + "_boxes.jpg";
    cv::imwrite(out, img);
    std::printf("wrote %s\n", out.c_str());
  }
  return 0;
}
