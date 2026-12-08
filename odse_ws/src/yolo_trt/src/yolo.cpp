#include "yolo_trt/yolo.hpp"

#include <NvInfer.h>
#include <NvInferVersion.h>
#include <NvOnnxParser.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

namespace yolo_trt {
namespace {

constexpr std::array<std::string_view, 80> COCO = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush"};

void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

class Logger : public nvinfer1::ILogger {
public:
  void log(Severity severity, const char* msg) noexcept override {
    if (severity <= Severity::kWARNING) std::fprintf(stderr, "[TensorRT] %s\n", msg);
  }
};
Logger g_logger;

using Clock = std::chrono::steady_clock;
double msSince(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

std::vector<char> buildEngine(const std::string& onnx_path, bool fp16) {
  std::fprintf(stderr, "[yolo_trt] building a TensorRT engine from %s (%s), this takes a few minutes\n",
               onnx_path.c_str(), fp16 ? "FP16" : "FP32");
  std::unique_ptr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(g_logger));
  std::unique_ptr<nvinfer1::INetworkDefinition> network(builder->createNetworkV2(0));
  std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, g_logger));
  if (!parser->parseFromFile(onnx_path.c_str(), static_cast<int>(nvinfer1::ILogger::Severity::kWARNING)))
    throw std::runtime_error("cannot parse " + onnx_path);
  std::unique_ptr<nvinfer1::IBuilderConfig> config(builder->createBuilderConfig());
  config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 1ULL << 30);
  // kFP16 is deprecated in TensorRT 10 in favor of strongly typed networks (FP16 in the
  // ONNX file itself); it still works and keeps the ONNX file shared with the Python node.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
  if (fp16) config->setFlag(nvinfer1::BuilderFlag::kFP16);
#pragma GCC diagnostic pop
  std::unique_ptr<nvinfer1::IHostMemory> plan(builder->buildSerializedNetwork(*network, *config));
  if (!plan) throw std::runtime_error("TensorRT engine build failed");
  const auto* p = static_cast<const char*>(plan->data());
  return {p, p + plan->size()};
}

}  // namespace

std::string_view cocoClass(int id) {
  return id >= 0 && id < static_cast<int>(COCO.size()) ? COCO[id] : std::string_view("unknown");
}

struct Yolo::Impl {
  std::unique_ptr<nvinfer1::IRuntime> runtime;
  std::unique_ptr<nvinfer1::ICudaEngine> engine;
  std::unique_ptr<nvinfer1::IExecutionContext> context;
  cudaStream_t stream = nullptr;
  cudaEvent_t done = nullptr;  // blocking sync: the CPU sleeps while the GPU works
  float* host_in = nullptr;   // pinned
  float* host_out = nullptr;  // pinned
  void* dev_in = nullptr;
  void* dev_out = nullptr;
  size_t in_count = 0, out_count = 0;
  cv::Mat resized;
  // The network's ~100 kernel launches cost about 1.7 ms of CPU per image; recorded
  // once as a CUDA graph they are replayed with a single call.
  cudaGraphExec_t graph = nullptr;
  bool graph_failed = false;
  int runs = 0;

  void launch() {
    // TensorRT initializes lazily on the first run, so record from the second run on
    if (!graph && !graph_failed && runs > 0) {
      cudaGraph_t g = nullptr;
      bool ok = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
      if (ok) {
        ok = context->enqueueV3(stream);
        ok = cudaStreamEndCapture(stream, &g) == cudaSuccess && ok;
        ok = ok && cudaGraphInstantiate(&graph, g, 0) == cudaSuccess;
        if (g) cudaGraphDestroy(g);
      }
      if (!ok) {
        cudaGetLastError();  // clear the error, run without a graph from now on
        graph = nullptr;
        graph_failed = true;
        std::fprintf(stderr, "[yolo_trt] CUDA graph capture failed, launching the layers one by one\n");
      }
    }
    ++runs;
    if (graph) {
      check(cudaGraphLaunch(graph, stream), "cudaGraphLaunch");
    } else if (!context->enqueueV3(stream)) {
      throw std::runtime_error("TensorRT inference failed");
    }
  }

  ~Impl() {
    if (graph) cudaGraphExecDestroy(graph);
    if (done) cudaEventDestroy(done);
    if (stream) cudaStreamDestroy(stream);
    cudaFreeHost(host_in);
    cudaFreeHost(host_out);
    cudaFree(dev_in);
    cudaFree(dev_out);
  }
};

Yolo::Yolo(const std::string& onnx_path, const std::string& engine_path, bool fp16)
    : impl_(std::make_unique<Impl>()) {
  namespace fs = std::filesystem;
  // Sleep while waiting for the GPU instead of spinning on a CPU core (set before the
  // CUDA context exists; fails harmlessly if another part of the process made one).
  cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
  engine_path_ = engine_path;
  if (engine_path_.empty()) {
    fs::path p(onnx_path);
    p.replace_extension();
    engine_path_ = p.string() + (fp16 ? "_fp16" : "_fp32") + "_trt" + std::to_string(NV_TENSORRT_MAJOR) + "." +
                   std::to_string(NV_TENSORRT_MINOR) + "." + std::to_string(NV_TENSORRT_PATCH) + ".engine";
  }

  std::vector<char> blob;
  if (fs::exists(engine_path_)) {
    std::ifstream f(engine_path_, std::ios::binary);
    blob.assign(std::istreambuf_iterator<char>(f), {});
  } else {
    blob = buildEngine(onnx_path, fp16);
    std::ofstream f(engine_path_, std::ios::binary);
    f.write(blob.data(), static_cast<std::streamsize>(blob.size()));
    if (!f) std::fprintf(stderr, "[yolo_trt] could not cache the engine in %s\n", engine_path_.c_str());
  }

  impl_->runtime.reset(nvinfer1::createInferRuntime(g_logger));
  impl_->engine.reset(impl_->runtime->deserializeCudaEngine(blob.data(), blob.size()));
  if (!impl_->engine) throw std::runtime_error("cannot load the engine " + engine_path_);
  impl_->context.reset(impl_->engine->createExecutionContext());
  check(cudaStreamCreate(&impl_->stream), "cudaStreamCreate");
  check(cudaEventCreateWithFlags(&impl_->done, cudaEventBlockingSync | cudaEventDisableTiming), "cudaEventCreate");

  for (int i = 0; i < impl_->engine->getNbIOTensors(); ++i) {
    const char* name = impl_->engine->getIOTensorName(i);
    const auto dims = impl_->engine->getTensorShape(name);
    if (impl_->engine->getTensorDataType(name) != nvinfer1::DataType::kFLOAT)
      throw std::runtime_error(std::string("tensor ") + name + " is not float");
    size_t count = 1;
    for (int d = 0; d < dims.nbDims; ++d) count *= static_cast<size_t>(dims.d[d]);
    if (impl_->engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT) {
      if (dims.nbDims != 4 || dims.d[1] != 3) throw std::runtime_error("expected an input of 1 x 3 x H x W");
      in_h_ = static_cast<int>(dims.d[2]);
      in_w_ = static_cast<int>(dims.d[3]);
      impl_->in_count = count;
      check(cudaMallocHost(reinterpret_cast<void**>(&impl_->host_in), count * sizeof(float)), "cudaMallocHost");
      check(cudaMalloc(&impl_->dev_in, count * sizeof(float)), "cudaMalloc");
      impl_->context->setTensorAddress(name, impl_->dev_in);
    } else {
      // (1, 4 + classes, candidates): per candidate cx, cy, w, h, then the class scores
      if (dims.nbDims != 3) throw std::runtime_error("expected an output of 1 x (4 + classes) x N");
      classes_ = static_cast<int>(dims.d[1]) - 4;
      candidates_ = static_cast<int>(dims.d[2]);
      impl_->out_count = count;
      check(cudaMallocHost(reinterpret_cast<void**>(&impl_->host_out), count * sizeof(float)), "cudaMallocHost");
      check(cudaMalloc(&impl_->dev_out, count * sizeof(float)), "cudaMalloc");
      impl_->context->setTensorAddress(name, impl_->dev_out);
    }
  }
  if (!impl_->host_in || !impl_->host_out) throw std::runtime_error("engine needs one input and one output");
}

Yolo::~Yolo() = default;

std::vector<Box> Yolo::detect(const uint8_t* image, int width, int height, size_t step, bool bgr, float conf,
                              float iou) {
  auto t0 = Clock::now();
  // Letterbox: scale to fit keeping the aspect ratio, pad with gray 114, as ultralytics does
  const float scale = std::min(static_cast<float>(in_w_) / width, static_cast<float>(in_h_) / height);
  const int new_w = static_cast<int>(std::lround(width * scale));
  const int new_h = static_cast<int>(std::lround(height * scale));
  const int left = static_cast<int>(std::lround((in_w_ - new_w) / 2.0 - 0.1));
  const int top = static_cast<int>(std::lround((in_h_ - new_h) / 2.0 - 0.1));
  cv::Mat src(height, width, CV_8UC3, const_cast<uint8_t*>(image), step);
  const cv::Mat* scaled = &src;
  if (new_w != width || new_h != height) {
    cv::resize(src, impl_->resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);
    scaled = &impl_->resized;
  }
  // Planar RGB in 0 to 1
  const size_t plane = static_cast<size_t>(in_w_) * in_h_;
  float* r = impl_->host_in;
  float* g = r + plane;
  float* b = g + plane;
  // Gray (114) only in the padding bars; the image area is overwritten below
  constexpr float pad = 114.0f / 255.0f;
  for (float* p : {r, g, b}) {
    std::fill(p, p + static_cast<size_t>(top) * in_w_, pad);
    std::fill(p + static_cast<size_t>(top + new_h) * in_w_, p + plane, pad);
    if (new_w != in_w_)
      for (int y = top; y < top + new_h; ++y) {
        std::fill(p + static_cast<size_t>(y) * in_w_, p + static_cast<size_t>(y) * in_w_ + left, pad);
        std::fill(p + static_cast<size_t>(y) * in_w_ + left + new_w, p + static_cast<size_t>(y + 1) * in_w_, pad);
      }
  }
  const int ri = bgr ? 2 : 0, bi = bgr ? 0 : 2;
  constexpr float k = 1.0f / 255.0f;
  for (int y = 0; y < new_h; ++y) {
    const uint8_t* row = scaled->ptr<uint8_t>(y);
    const size_t o = static_cast<size_t>(y + top) * in_w_ + left;
    for (int x = 0; x < new_w; ++x) {
      r[o + x] = row[3 * x + ri] * k;
      g[o + x] = row[3 * x + 1] * k;
      b[o + x] = row[3 * x + bi] * k;
    }
  }
  timing_.preprocess_ms = msSince(t0);

  auto t1 = Clock::now();
  check(cudaMemcpyAsync(impl_->dev_in, impl_->host_in, impl_->in_count * sizeof(float), cudaMemcpyHostToDevice,
                        impl_->stream), "copy to GPU");
  const auto tl = Clock::now();
  impl_->launch();
  timing_.launch_ms = msSince(tl);
  check(cudaMemcpyAsync(impl_->host_out, impl_->dev_out, impl_->out_count * sizeof(float), cudaMemcpyDeviceToHost,
                        impl_->stream), "copy from GPU");
  check(cudaEventRecord(impl_->done, impl_->stream), "cudaEventRecord");
  check(cudaEventSynchronize(impl_->done), "cudaEventSynchronize");
  timing_.inference_ms = msSince(t1);

  auto t2 = Clock::now();
  // Best class per candidate; walk the class rows in memory order
  const int n = candidates_;
  const float* out = impl_->host_out;
  std::vector<float> best(out + 4 * static_cast<size_t>(n), out + 5 * static_cast<size_t>(n));
  std::vector<int> cls(n, 0);
  for (int c = 1; c < classes_; ++c) {
    const float* s = out + static_cast<size_t>(4 + c) * n;
    for (int i = 0; i < n; ++i)
      if (s[i] > best[i]) best[i] = s[i], cls[i] = c;
  }
  std::vector<Box> cand;
  for (int i = 0; i < n; ++i) {
    if (best[i] < conf) continue;
    cand.push_back({cls[i], best[i], (out[i] - left) / scale, (out[n + i] - top) / scale, out[2 * n + i] / scale,
                    out[3 * n + i] / scale});
  }
  std::sort(cand.begin(), cand.end(), [](const Box& a, const Box& b) { return a.score > b.score; });
  // Non-maximum suppression per class
  auto overlap = [](const Box& a, const Box& b) {
    const float ix = std::max(0.0f, std::min(a.u + a.width / 2, b.u + b.width / 2) -
                                        std::max(a.u - a.width / 2, b.u - b.width / 2));
    const float iy = std::max(0.0f, std::min(a.v + a.height / 2, b.v + b.height / 2) -
                                        std::max(a.v - a.height / 2, b.v - b.height / 2));
    const float inter = ix * iy;
    return inter / (a.width * a.height + b.width * b.height - inter);
  };
  std::vector<Box> result;
  for (const Box& c : cand) {
    bool keep = true;
    for (const Box& r2 : result)
      if (r2.class_id == c.class_id && overlap(c, r2) > iou) {
        keep = false;
        break;
      }
    if (keep) result.push_back(c);
  }
  timing_.postprocess_ms = msSince(t2);
  return result;
}

}  // namespace yolo_trt
