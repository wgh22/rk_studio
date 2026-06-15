#pragma once

#include <condition_variable>
#include <deque>
#include <filesystem>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

#include <opencv2/core.hpp>

#include "rk_studio/vision_core/vision_types.h"

namespace rkstudio::media {

class OverlayVideoRecorder {
 public:
  OverlayVideoRecorder();
  ~OverlayVideoRecorder();

  OverlayVideoRecorder(const OverlayVideoRecorder&) = delete;
  OverlayVideoRecorder& operator=(const OverlayVideoRecorder&) = delete;

  bool Start(const std::filesystem::path& output_dir, int fps, std::string* err);
  void Stop();
  bool active() const;
  std::string output_path() const;

  void Submit(cv::Mat rgb_frame,
              vision::MediapipeResult mediapipe_result,
              std::optional<vision::MultimodalResult> multimodal_result);

 private:
  struct PendingFrame {
    cv::Mat rgb_frame;
    vision::MediapipeResult mediapipe_result;
    std::optional<vision::MultimodalResult> multimodal_result;
  };

  void WorkerLoop();
  void RenderOverlay(PendingFrame& frame) const;

  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::deque<PendingFrame> queue_;
  std::thread worker_;
  std::filesystem::path output_dir_;
  std::string output_path_;
  int fps_ = 15;
  bool active_ = false;
  bool stop_requested_ = false;
};

}  // namespace rkstudio::media
