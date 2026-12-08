// YOLOv8 detection with TensorRT on the Jetson GPU.
//
// Takes an ultralytics ONNX export with a fixed input size (the same file the Python
// yolo node uses) and builds a TensorRT engine from it on first use; the engine is
// cached next to the ONNX file, since it is only valid for this GPU and TensorRT
// version. Preprocessing (letterbox, as ultralytics does) and decoding plus
// non-maximum suppression run on the CPU; they take about a millisecond.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace yolo_trt {

struct Box {
  int class_id;
  float score;
  float u, v;           // center, pixels of the original image from the left and the top
  float width, height;  // pixels of the original image
};

struct Timing {
  double preprocess_ms = 0, inference_ms = 0, postprocess_ms = 0;
  double launch_ms = 0;  // CPU time to queue the GPU work (part of inference_ms)
};

// The 80 COCO classes in the order YOLOv8 was trained on
std::string_view cocoClass(int id);

class Yolo {
public:
  // engine_path empty: <onnx without .onnx>_<fp16|fp32>_trt<version>.engine
  Yolo(const std::string& onnx_path, const std::string& engine_path = "", bool fp16 = true);
  ~Yolo();
  Yolo(const Yolo&) = delete;
  Yolo& operator=(const Yolo&) = delete;

  // All boxes with score >= conf in an 8 bit 3 channel image (BGR if bgr, else RGB),
  // sorted by score, after non-maximum suppression per class.
  std::vector<Box> detect(const uint8_t* image, int width, int height, size_t step, bool bgr,
                          float conf = 0.25f, float iou = 0.45f);

  const Timing& lastTiming() const { return timing_; }
  int inputWidth() const { return in_w_; }
  int inputHeight() const { return in_h_; }
  const std::string& enginePath() const { return engine_path_; }

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  int in_w_ = 0, in_h_ = 0, candidates_ = 0, classes_ = 0;
  std::string engine_path_;
  Timing timing_;
};

}  // namespace yolo_trt
