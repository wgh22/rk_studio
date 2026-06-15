#include "rk_studio/media_core/overlay_video_recorder.h"

#include <algorithm>
#include <iostream>

#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <QFont>
#include <QImage>
#include <QPainter>
#include <QPen>

namespace rkstudio::media {
namespace {

constexpr size_t kMaxQueueFrames = 4;

QPointF Point(float x, float y) {
  return QPointF(static_cast<qreal>(x), static_cast<qreal>(y));
}

QRectF RoiToRect(const vision::RoiRect& roi) {
  return QRectF(QPointF(roi.x1, roi.y1), QPointF(roi.x2, roi.y2)).normalized();
}

QRectF TargetToFrameRect(const vision::RoiRect& bbox, int width, int height) {
  const qreal x1 = static_cast<qreal>(bbox.x1) * width / 1000.0;
  const qreal y1 = static_cast<qreal>(bbox.y1) * height / 1000.0;
  const qreal x2 = static_cast<qreal>(bbox.x2) * width / 1000.0;
  const qreal y2 = static_cast<qreal>(bbox.y2) * height / 1000.0;
  return QRectF(QPointF(x1, y1), QPointF(x2, y2)).normalized();
}

void DrawLabel(QPainter& painter, QRectF anchor, const QString& text, const QColor& color) {
  if (text.isEmpty()) {
    return;
  }
  const QRect text_rect = painter.fontMetrics().boundingRect(text).adjusted(-6, -3, 6, 3);
  QRectF box(anchor.left(), anchor.top() - text_rect.height() - 2,
             text_rect.width(), text_rect.height());
  if (box.top() < 0) {
    box.moveTop(anchor.top() + 2);
  }
  painter.fillRect(box, color);
  painter.setPen(Qt::black);
  painter.drawText(box.adjusted(6, 0, -6, 0), Qt::AlignVCenter | Qt::AlignLeft, text);
}

}  // namespace

OverlayVideoRecorder::OverlayVideoRecorder() = default;

OverlayVideoRecorder::~OverlayVideoRecorder() {
  Stop();
}

bool OverlayVideoRecorder::Start(const std::filesystem::path& output_dir,
                                 int fps,
                                 std::string* err) {
  Stop();
  try {
    std::filesystem::create_directories(output_dir);
  } catch (const std::exception& ex) {
    if (err) *err = std::string("failed to create overlay recording dir: ") + ex.what();
    return false;
  }

  {
    std::lock_guard<std::mutex> lock(mu_);
    output_dir_ = output_dir;
    output_path_ = (output_dir_ / "mediapipe_overlay.avi").string();
    fps_ = std::max(1, fps);
    stop_requested_ = false;
    active_ = true;
    queue_.clear();
  }

  worker_ = std::thread([this] { WorkerLoop(); });
  return true;
}

void OverlayVideoRecorder::Stop() {
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (!active_ && !worker_.joinable()) {
      return;
    }
    stop_requested_ = true;
    active_ = false;
  }
  cv_.notify_all();
  if (worker_.joinable()) {
    worker_.join();
  }
  {
    std::lock_guard<std::mutex> lock(mu_);
    queue_.clear();
  }
}

bool OverlayVideoRecorder::active() const {
  std::lock_guard<std::mutex> lock(mu_);
  return active_;
}

std::string OverlayVideoRecorder::output_path() const {
  std::lock_guard<std::mutex> lock(mu_);
  return output_path_;
}

void OverlayVideoRecorder::Submit(cv::Mat rgb_frame,
                                  vision::MediapipeResult mediapipe_result,
                                  std::optional<vision::MultimodalResult> multimodal_result) {
  if (rgb_frame.empty()) {
    return;
  }
  std::lock_guard<std::mutex> lock(mu_);
  if (!active_) {
    return;
  }
  PendingFrame frame;
  frame.rgb_frame = std::move(rgb_frame);
  frame.mediapipe_result = std::move(mediapipe_result);
  frame.multimodal_result = std::move(multimodal_result);
  if (queue_.size() >= kMaxQueueFrames) {
    queue_.pop_front();
  }
  queue_.push_back(std::move(frame));
  cv_.notify_one();
}

void OverlayVideoRecorder::WorkerLoop() {
  cv::VideoWriter writer;
  cv::Size writer_size;

  while (true) {
    PendingFrame frame;
    {
      std::unique_lock<std::mutex> lock(mu_);
      cv_.wait(lock, [this] { return stop_requested_ || !queue_.empty(); });
      if (queue_.empty() && stop_requested_) {
        break;
      }
      if (queue_.empty()) {
        continue;
      }
      frame = std::move(queue_.front());
      queue_.pop_front();
    }

    RenderOverlay(frame);
    const cv::Size frame_size(frame.rgb_frame.cols, frame.rgb_frame.rows);
    if (!writer.isOpened() || writer_size != frame_size) {
      if (writer.isOpened()) {
        writer.release();
      }
      writer_size = frame_size;
      std::string path;
      int fps = 15;
      {
        std::lock_guard<std::mutex> lock(mu_);
        path = output_path_;
        fps = fps_;
      }
      writer.open(path, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), fps, frame_size);
      if (!writer.isOpened()) {
        std::cerr << "[overlay-recorder] failed to open video writer\n";
        continue;
      }
    }

    cv::Mat bgr;
    cv::cvtColor(frame.rgb_frame, bgr, cv::COLOR_RGB2BGR);
    writer.write(bgr);
  }

  if (writer.isOpened()) {
    writer.release();
  }
}

void OverlayVideoRecorder::RenderOverlay(PendingFrame& frame) const {
  cv::Mat rgb = frame.rgb_frame;
  if (rgb.empty() || rgb.type() != CV_8UC3) {
    return;
  }

  QImage image(rgb.data, rgb.cols, rgb.rows, static_cast<int>(rgb.step), QImage::Format_RGB888);
  QPainter painter(&image);
  painter.setRenderHint(QPainter::Antialiasing);
  painter.setFont(QFont(QStringLiteral("Sans Serif"), 18, QFont::DemiBold));

  static const QColor kRoiColor(255, 170, 0);
  static const QColor kLandmarkColor(0, 255, 100);
  static const QColor kTargetColor(255, 50, 50);

  for (const auto& hand : frame.mediapipe_result.hands) {
    if (hand.roi.has_value()) {
      const QRectF roi = RoiToRect(*hand.roi);
      painter.setPen(QPen(kRoiColor, 3));
      painter.setBrush(Qt::NoBrush);
      painter.drawRect(roi);
      const QString label = hand.gesture.empty()
          ? QStringLiteral("hand")
          : QString("%1 %2")
                .arg(QString::fromStdString(hand.gesture))
                .arg(hand.gesture_score, 0, 'f', 2);
      DrawLabel(painter, roi, label, kRoiColor);
    }

    painter.setPen(Qt::NoPen);
    painter.setBrush(kLandmarkColor);
    for (const auto& point : hand.landmarks) {
      painter.drawEllipse(Point(point.x, point.y), 4.0, 4.0);
    }
  }

  if (frame.multimodal_result.has_value() &&
      frame.multimodal_result->target.has_value() &&
      frame.multimodal_result->status == "ok") {
    const auto& result = *frame.multimodal_result;
    const int frame_width = frame.mediapipe_result.frame_width > 0
        ? frame.mediapipe_result.frame_width
        : frame.rgb_frame.cols;
    const int frame_height = frame.mediapipe_result.frame_height > 0
        ? frame.mediapipe_result.frame_height
        : frame.rgb_frame.rows;
    const QRectF target_rect = TargetToFrameRect(
        result.target->bbox, frame_width, frame_height);
    painter.setPen(QPen(kTargetColor, 5));
    painter.setBrush(Qt::NoBrush);
    painter.drawRect(target_rect);

    const QString summary = result.summary.empty()
        ? QString::fromStdString(result.target->name)
        : QString::fromStdString(result.summary);
    DrawLabel(painter, target_rect, summary, kTargetColor);
  }
}

}  // namespace rkstudio::media
