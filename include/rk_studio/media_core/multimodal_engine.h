#pragma once

#include <filesystem>
#include <memory>
#include <string>

#include <QObject>
#include <QProcess>
#include <QTimer>

#include "rk_studio/domain/session.h"
#include "rk_studio/domain/types.h"
#include "rk_studio/vision_core/vision_types.h"

namespace rkstudio::media {

class SessionWriter;
class VisionEngine;

class MultimodalEngine : public QObject {
  Q_OBJECT

 public:
  explicit MultimodalEngine(QObject* parent = nullptr);
  ~MultimodalEngine() override;

  void LoadBoardConfig(const BoardConfig& board_config);
  void ApplySessionProfile(const SessionProfile& profile);
  void SetVisionEngine(VisionEngine* vision_engine);
  void SetSessionWriter(SessionWriter* session_writer);

  bool SetEnabled(bool enabled, std::string* err);
  bool enabled() const { return enabled_; }

  void SetPromptExtra(const std::string& prompt_extra);
  std::string prompt_extra() const;
  void Stop();

 public slots:
  void OnMediapipeResult(rkstudio::vision::MediapipeResult result);

 signals:
  void MultimodalResultReady(rkstudio::vision::MultimodalResult result);

 private slots:
  void OnProcessFinished(int exit_code, QProcess::ExitStatus exit_status);
  void OnProcessError(QProcess::ProcessError error);
  void OnRequestTimeout();
  void OnCooldownFinished();

 private:
  enum class State {
    kDisabled,
    kArmed,
    kInflight,
    kCooldown,
  };

  const MultimodalConfig* config() const;
  const vision::HandResult* SelectTriggerHand(const vision::MediapipeResult& result) const;
  bool StartRequest(const vision::MediapipeResult& result,
                    const vision::HandResult& hand,
                    std::string* err);
  std::filesystem::path ActiveOutputDir(std::string* err) const;
  bool EnsureInteractionWriter(std::string* err);
  void EmitResult(vision::MultimodalResult result,
                  const std::string& camera_id,
                  uint64_t pts_ns,
                  const std::string& image_path);
  void WriteInteractionLine(const vision::MultimodalResult& result,
                            const std::string& camera_id,
                            uint64_t pts_ns,
                            const std::string& image_path);
  void CleanupPendingImage();
  void BeginCooldown();
  void ResetState(State state);
  vision::MultimodalResult BuildStatusResult(const std::string& status,
                                             const std::string& summary,
                                             float latency_ms = 0.0f) const;
  vision::MultimodalResult BuildErrorResult(const std::string& summary,
                                            const std::string& raw,
                                            float latency_ms) const;
  std::optional<vision::MultimodalResult> ParseProcessOutput(const QByteArray& stdout_data,
                                                             float latency_ms,
                                                             std::string* err) const;
  QByteArray BuildStdinPayload(const vision::MediapipeResult& result,
                               const vision::HandResult& hand,
                               const std::string& image_path) const;

  BoardConfig board_config_;
  SessionProfile session_profile_;
  VisionEngine* vision_engine_ = nullptr;
  SessionWriter* session_writer_ = nullptr;
  QProcess* process_ = nullptr;
  QTimer* request_timeout_timer_ = nullptr;
  QTimer* cooldown_timer_ = nullptr;
  std::string prompt_extra_;
  State state_ = State::kDisabled;
  bool enabled_ = false;
  int stable_pointing_frames_ = 0;
  uint64_t pending_request_started_ns_ = 0;
  std::string pending_camera_id_;
  uint64_t pending_pts_ns_ = 0;
  std::string pending_image_path_;
  bool pending_keep_request_frame_ = false;
  std::unique_ptr<JsonlFileWriter> interaction_writer_;
  std::filesystem::path interaction_writer_path_;
  std::filesystem::path temp_output_dir_;
};

}  // namespace rkstudio::media
