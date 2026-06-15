#include "rk_studio/media_core/multimodal_engine.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <fstream>
#include <filesystem>
#include <limits>
#include <sstream>
#include <system_error>
#include <utility>

#include <QByteArray>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonParseError>
#include <QProcessEnvironment>
#include <QSignalBlocker>

#include "rk_studio/infra/runtime.h"
#include "rk_studio/infra/session_files.h"
#include "rk_studio/media_core/session_writer.h"
#include "rk_studio/media_core/vision_engine.h"

namespace rkstudio::media {
namespace {

constexpr const char* kTransientStatusArmed = "armed";
constexpr const char* kTransientStatusDisabled = "disabled";
constexpr const char* kTransientStatusRequesting = "requesting";
constexpr const char* kTransientStatusMapping = "mapping";
constexpr const char* kStatusMapped = "mapped";

struct Point2d {
  double x = 0.0;
  double y = 0.0;
};

struct Rect2d {
  double x1 = 0.0;
  double y1 = 0.0;
  double x2 = 0.0;
  double y2 = 0.0;
};

std::filesystem::path DefaultTempOutputDir() {
  try {
    return std::filesystem::temp_directory_path() / "rk_studio" /
           ("multimodal-" + rkinfra::NowLocalCompact());
  } catch (const std::exception&) {
    return std::filesystem::path("./tmp") / ("multimodal-" + rkinfra::NowLocalCompact());
  }
}

QJsonArray RoiToJsonArray(const rkstudio::vision::RoiRect& roi) {
  return QJsonArray{roi.x1, roi.y1, roi.x2, roi.y2};
}

QJsonArray LandmarkToJsonArray(const rkstudio::vision::Landmark3f& point) {
  return QJsonArray{point.x, point.y, point.z};
}

QJsonArray Point2dToJsonArray(double x, double y) {
  return QJsonArray{x, y};
}

bool ParseBboxArray(const QJsonValue& value, rkstudio::vision::RoiRect* bbox) {
  if (bbox == nullptr || !value.isArray()) {
    return false;
  }
  const QJsonArray array = value.toArray();
  if (array.size() != 4) {
    return false;
  }
  bbox->x1 = static_cast<int>(std::lround(array.at(0).toDouble()));
  bbox->y1 = static_cast<int>(std::lround(array.at(1).toDouble()));
  bbox->x2 = static_cast<int>(std::lround(array.at(2).toDouble()));
  bbox->y2 = static_cast<int>(std::lround(array.at(3).toDouble()));
  bbox->x1 = std::clamp(bbox->x1, 0, 1000);
  bbox->y1 = std::clamp(bbox->y1, 0, 1000);
  bbox->x2 = std::clamp(bbox->x2, 0, 1000);
  bbox->y2 = std::clamp(bbox->y2, 0, 1000);
  return bbox->x2 > bbox->x1 && bbox->y2 > bbox->y1;
}

Rect2d BboxToFrameRect(const rkstudio::vision::RoiRect& bbox,
                       int frame_width,
                       int frame_height,
                       double expand_ratio) {
  Rect2d rect;
  rect.x1 = static_cast<double>(bbox.x1) * frame_width / 1000.0;
  rect.y1 = static_cast<double>(bbox.y1) * frame_height / 1000.0;
  rect.x2 = static_cast<double>(bbox.x2) * frame_width / 1000.0;
  rect.y2 = static_cast<double>(bbox.y2) * frame_height / 1000.0;
  const double pad_x = (rect.x2 - rect.x1) * expand_ratio;
  const double pad_y = (rect.y2 - rect.y1) * expand_ratio;
  rect.x1 = std::max(0.0, rect.x1 - pad_x);
  rect.y1 = std::max(0.0, rect.y1 - pad_y);
  rect.x2 = std::min(static_cast<double>(frame_width), rect.x2 + pad_x);
  rect.y2 = std::min(static_cast<double>(frame_height), rect.y2 + pad_y);
  return rect;
}

bool ContainsPoint(const Rect2d& rect, const Point2d& point) {
  return point.x >= rect.x1 && point.x <= rect.x2 &&
         point.y >= rect.y1 && point.y <= rect.y2;
}

Point2d RectCenter(const Rect2d& rect) {
  return {(rect.x1 + rect.x2) * 0.5, (rect.y1 + rect.y2) * 0.5};
}

double Distance(const Point2d& a, const Point2d& b) {
  const double dx = a.x - b.x;
  const double dy = a.y - b.y;
  return std::sqrt(dx * dx + dy * dy);
}

bool SegmentIntersectsRect(const Point2d& start,
                           const Point2d& end,
                           const Rect2d& rect,
                           double* out_t) {
  const double dx = end.x - start.x;
  const double dy = end.y - start.y;
  double t_min = 0.0;
  double t_max = 1.0;

  const auto clip = [&](double p, double q) {
    if (std::abs(p) < 1.0e-6) {
      return q >= 0.0;
    }
    const double r = q / p;
    if (p < 0.0) {
      if (r > t_max) return false;
      if (r > t_min) t_min = r;
    } else {
      if (r < t_min) return false;
      if (r < t_max) t_max = r;
    }
    return true;
  };

  if (ContainsPoint(rect, start)) {
    if (out_t) *out_t = 0.0;
    return true;
  }
  if (!clip(-dx, start.x - rect.x1) ||
      !clip(dx, rect.x2 - start.x) ||
      !clip(-dy, start.y - rect.y1) ||
      !clip(dy, rect.y2 - start.y)) {
    return false;
  }
  if (out_t) *out_t = t_min;
  return true;
}

std::vector<std::string> ParseStringList(const QJsonValue& value) {
  std::vector<std::string> items;
  if (!value.isArray()) {
    return items;
  }
  const QJsonArray array = value.toArray();
  items.reserve(static_cast<size_t>(array.size()));
  for (const QJsonValue& entry : array) {
    if (entry.isString()) {
      items.push_back(entry.toString().toStdString());
    }
  }
  return items;
}

std::string JoinSuggestions(const std::vector<std::string>& suggestions) {
  std::ostringstream out;
  for (size_t i = 0; i < suggestions.size(); ++i) {
    if (i > 0) {
      out << " | ";
    }
    out << suggestions[i];
  }
  return out.str();
}

std::string FirstErrorLine(const std::string& text) {
  const size_t start = text.find_first_not_of(" \t\r\n");
  if (start == std::string::npos) {
    return {};
  }
  const size_t end = text.find_first_of("\r\n", start);
  std::string line = text.substr(start, end == std::string::npos ? std::string::npos : end - start);
  constexpr size_t kMaxLine = 240;
  if (line.size() > kMaxLine) {
    line = line.substr(0, kMaxLine - 3) + "...";
  }
  return line;
}

QJsonObject ObjectToJson(const rkstudio::vision::MultimodalObject& object) {
  QJsonObject root;
  root.insert(QStringLiteral("id"), QString::fromStdString(object.id));
  root.insert(QStringLiteral("name"), QString::fromStdString(object.name));
  root.insert(QStringLiteral("bbox"), RoiToJsonArray(object.bbox));
  root.insert(QStringLiteral("confidence"), object.confidence);
  return root;
}

}  // namespace

MultimodalEngine::MultimodalEngine(QObject* parent)
    : QObject(parent),
      process_(new QProcess(this)),
      request_timeout_timer_(new QTimer(this)),
      cooldown_timer_(new QTimer(this)),
      temp_output_dir_(DefaultTempOutputDir()) {
  request_timeout_timer_->setSingleShot(true);
  cooldown_timer_->setSingleShot(true);
  process_->setProcessChannelMode(QProcess::SeparateChannels);

  connect(process_, qOverload<int, QProcess::ExitStatus>(&QProcess::finished),
          this, &MultimodalEngine::OnProcessFinished);
  connect(process_, &QProcess::errorOccurred, this, &MultimodalEngine::OnProcessError);
  connect(request_timeout_timer_, &QTimer::timeout, this, &MultimodalEngine::OnRequestTimeout);
  connect(cooldown_timer_, &QTimer::timeout, this, &MultimodalEngine::OnCooldownFinished);
}

MultimodalEngine::~MultimodalEngine() {
  Stop();
}

void MultimodalEngine::LoadBoardConfig(const BoardConfig& board_config) {
  board_config_ = board_config;
  object_map_.reset();
}

void MultimodalEngine::ApplySessionProfile(const SessionProfile& profile) {
  session_profile_ = profile;
  object_map_.reset();
}

void MultimodalEngine::SetVisionEngine(VisionEngine* vision_engine) {
  vision_engine_ = vision_engine;
}

void MultimodalEngine::SetSessionWriter(SessionWriter* session_writer) {
  session_writer_ = session_writer;
  interaction_writer_.reset();
  interaction_writer_path_.clear();
}

bool MultimodalEngine::SetEnabled(bool enabled, std::string* err) {
  if (enabled == enabled_) {
    return true;
  }

  if (enabled) {
    if (vision_engine_ == nullptr) {
      if (err) *err = "multimodal engine is missing VisionEngine";
      return false;
    }
    if (!board_config_.multimodal.has_value()) {
      if (err) *err = "multimodal config is unavailable";
      return false;
    }
    if (session_profile_.selected_mediapipe_camera.empty()) {
      if (err) *err = "selected_mediapipe_camera is not configured";
      return false;
    }
    enabled_ = true;
    ResetState(State::kArmed);
    EmitResult(BuildStatusResult(kTransientStatusArmed, "scan table objects before pointing"),
               session_profile_.selected_mediapipe_camera, 0, {});
    return true;
  }

  enabled_ = false;
  Stop();
  EmitResult(BuildStatusResult(kTransientStatusDisabled, "multimodal interaction disabled"),
             session_profile_.selected_mediapipe_camera, 0, {});
  return true;
}

bool MultimodalEngine::StartObjectMapScan(std::string* err) {
  if (!enabled_) {
    if (err) *err = "enable multimodal interaction before scanning table objects";
    return false;
  }
  if (state_ == State::kInflight || state_ == State::kMapping) {
    if (err) *err = "multimodal worker is already running";
    return false;
  }
  const MultimodalConfig* multimodal = config();
  if (multimodal == nullptr) {
    if (err) *err = "multimodal config is unavailable";
    return false;
  }
  if (vision_engine_ == nullptr) {
    if (err) *err = "multimodal engine is missing VisionEngine";
    return false;
  }
  if (session_profile_.selected_mediapipe_camera.empty()) {
    if (err) *err = "selected_mediapipe_camera is not configured";
    return false;
  }
  if (!last_mediapipe_result_.has_value()) {
    if (err) *err = "wait for a Mediapipe frame before scanning table objects";
    return false;
  }

  const std::filesystem::path output_dir = ActiveOutputDir(err) / "multimodal_frames";
  std::string snapshot_path;
  if (!vision_engine_->TakeLatestMediapipeSnapshotJpeg(output_dir, multimodal->jpeg_quality,
                                                       &snapshot_path, err)) {
    return false;
  }

  const vision::MediapipeResult* latest = &*last_mediapipe_result_;
  const std::string camera_id = latest->camera_id;
  const uint64_t pts_ns = latest->pts_ns;
  const int frame_width = latest->frame_width;
  const int frame_height = latest->frame_height;
  const QByteArray payload =
      BuildObjectMapPayload(snapshot_path, camera_id, pts_ns, frame_width, frame_height);
  return StartWorkerProcess("table_inventory",
                            snapshot_path,
                            payload,
                            "mapping table objects",
                            State::kMapping,
                            PendingRequestKind::kObjectMap,
                            camera_id,
                            pts_ns,
                            err);
}

void MultimodalEngine::SetPromptExtra(const std::string& prompt_extra) {
  prompt_extra_ = prompt_extra;
}

std::string MultimodalEngine::prompt_extra() const {
  return prompt_extra_;
}

void MultimodalEngine::Stop() {
  cooldown_timer_->stop();
  request_timeout_timer_->stop();
  stable_pointing_frames_ = 0;
  if (process_->state() != QProcess::NotRunning) {
    const QSignalBlocker blocker(process_);
    process_->kill();
    process_->waitForFinished(250);
  }
  CleanupPendingImage();
  process_->close();
  pending_request_started_ns_ = 0;
  pending_camera_id_.clear();
  pending_pts_ns_ = 0;
  pending_request_kind_ = PendingRequestKind::kNone;
  state_ = enabled_ ? State::kArmed : State::kDisabled;
}

void MultimodalEngine::OnMediapipeResult(rkstudio::vision::MediapipeResult result) {
  if (result.ok && result.camera_id == session_profile_.selected_mediapipe_camera) {
    last_mediapipe_result_ = result;
  }
  if (!enabled_ || state_ != State::kArmed) {
    return;
  }
  if (!result.ok || result.camera_id != session_profile_.selected_mediapipe_camera) {
    stable_pointing_frames_ = 0;
    return;
  }

  const vision::HandResult* hand = SelectTriggerHand(result);
  if (hand == nullptr) {
    stable_pointing_frames_ = 0;
    if (!last_emitted_target_id_.empty() && ++missed_target_frames_ >= 3) {
      last_emitted_target_id_.clear();
      stable_target_id_.clear();
      stable_target_frames_ = 0;
      missed_target_frames_ = 0;
      EmitResult(BuildStatusResult("no_target", "未指向物体", 0.0f),
                 result.camera_id, result.pts_ns, {});
    }
    return;
  }

  if (object_map_.has_value() && !object_map_->objects.empty()) {
    EmitLocalHitResult(result, *hand);
    return;
  }

  ++stable_pointing_frames_;
  const int hold_frames = std::max(1, config()->hold_frames);
  if (stable_pointing_frames_ < hold_frames) {
    return;
  }

  stable_pointing_frames_ = 0;
  EmitResult(BuildStatusResult("no_map", "scan table objects first", 0.0f),
             result.camera_id, result.pts_ns, {});
}

void MultimodalEngine::OnProcessFinished(int exit_code, QProcess::ExitStatus exit_status) {
  if (state_ != State::kInflight && state_ != State::kMapping) {
    return;
  }

  request_timeout_timer_->stop();
  const QByteArray stdout_data = process_->readAllStandardOutput();
  const QByteArray stderr_data = process_->readAllStandardError();
  const float latency_ms = pending_request_started_ns_ == 0
      ? 0.0f
      : static_cast<float>(rkinfra::ClockMonotonicNs() - pending_request_started_ns_) / 1'000'000.0f;
  const bool mapping_request = pending_request_kind_ == PendingRequestKind::kObjectMap;

  if (exit_status != QProcess::NormalExit || exit_code != 0) {
    const std::string raw = !stderr_data.trimmed().isEmpty()
        ? stderr_data.toStdString()
        : stdout_data.toStdString();
    std::string summary = "multimodal worker exited with failure";
    const std::string detail = FirstErrorLine(raw);
    if (!detail.empty()) {
      summary += ": " + detail;
    }
    EmitResult(BuildErrorResult(summary, raw, latency_ms),
               pending_camera_id_, pending_pts_ns_, pending_image_path_);
    if (mapping_request) {
      state_ = enabled_ ? State::kArmed : State::kDisabled;
      pending_request_kind_ = PendingRequestKind::kNone;
      CleanupPendingImage();
      process_->close();
    } else {
      BeginCooldown();
    }
    return;
  }

  if (mapping_request) {
    std::string parse_err;
    std::optional<vision::MultimodalObjectMap> parsed =
        ParseObjectMapOutput(stdout_data, pending_image_path_, &parse_err);
    if (!parsed.has_value()) {
      EmitResult(BuildErrorResult(parse_err, stdout_data.toStdString(), latency_ms),
                 pending_camera_id_, pending_pts_ns_, pending_image_path_);
    } else {
      object_map_ = *parsed;
      SaveObjectMap(*object_map_);
      EmitObjectMap(*object_map_);

      vision::MultimodalResult result =
          BuildStatusResult(kStatusMapped,
                            "mapped " + std::to_string(object_map_->objects.size()) + " objects",
                            latency_ms);
      result.scene = "table_inventory";
      result.raw = stdout_data.toStdString();
      EmitResult(result, pending_camera_id_, pending_pts_ns_, pending_image_path_);
    }
    state_ = enabled_ ? State::kArmed : State::kDisabled;
    pending_request_kind_ = PendingRequestKind::kNone;
    CleanupPendingImage();
    process_->close();
    return;
  }

  std::string parse_err;
  std::optional<vision::MultimodalResult> parsed =
      ParseProcessOutput(stdout_data, latency_ms, &parse_err);
  if (!parsed.has_value()) {
    EmitResult(BuildErrorResult(parse_err, stdout_data.toStdString(), latency_ms),
               pending_camera_id_, pending_pts_ns_, pending_image_path_);
    BeginCooldown();
    return;
  }

  EmitResult(*parsed, pending_camera_id_, pending_pts_ns_, pending_image_path_);
  BeginCooldown();
}

void MultimodalEngine::OnProcessError(QProcess::ProcessError error) {
  if (state_ != State::kInflight && state_ != State::kMapping) {
    return;
  }

  std::string summary = "failed to start multimodal worker";
  if (error == QProcess::Timedout) {
    summary = "multimodal worker start timed out";
  } else if (error == QProcess::Crashed) {
    summary = "multimodal worker crashed";
  }
  EmitResult(BuildErrorResult(summary, process_->errorString().toStdString(), 0.0f),
             pending_camera_id_, pending_pts_ns_, pending_image_path_);
  if (pending_request_kind_ == PendingRequestKind::kObjectMap) {
    state_ = enabled_ ? State::kArmed : State::kDisabled;
    pending_request_kind_ = PendingRequestKind::kNone;
    CleanupPendingImage();
    process_->close();
  } else {
    BeginCooldown();
  }
}

void MultimodalEngine::OnRequestTimeout() {
  if (state_ != State::kInflight && state_ != State::kMapping) {
    return;
  }
  if (process_->state() != QProcess::NotRunning) {
    const QSignalBlocker blocker(process_);
    process_->kill();
    process_->waitForFinished(250);
  }
  const float latency_ms = pending_request_started_ns_ == 0
      ? 0.0f
      : static_cast<float>(rkinfra::ClockMonotonicNs() - pending_request_started_ns_) / 1'000'000.0f;
  EmitResult(BuildErrorResult("multimodal request timed out",
                              process_->readAllStandardError().toStdString(),
                              latency_ms),
             pending_camera_id_, pending_pts_ns_, pending_image_path_);
  if (pending_request_kind_ == PendingRequestKind::kObjectMap) {
    state_ = enabled_ ? State::kArmed : State::kDisabled;
    pending_request_kind_ = PendingRequestKind::kNone;
    CleanupPendingImage();
    process_->close();
  } else {
    BeginCooldown();
  }
}

void MultimodalEngine::OnCooldownFinished() {
  state_ = enabled_ ? State::kArmed : State::kDisabled;
}

const MultimodalConfig* MultimodalEngine::config() const {
  return board_config_.multimodal.has_value() ? &*board_config_.multimodal : nullptr;
}

const vision::HandResult* MultimodalEngine::SelectTriggerHand(
    const vision::MediapipeResult& result) const {
  const MultimodalConfig* multimodal = config();
  if (multimodal == nullptr) {
    return nullptr;
  }

  const vision::HandResult* best = nullptr;
  for (const auto& hand : result.hands) {
    if (hand.gesture != "pointing_index" ||
        hand.gesture_score < multimodal->min_gesture_score ||
        hand.motion_norm > multimodal->max_motion_norm ||
        !hand.roi.has_value() ||
        hand.landmarks.size() < 21) {
      continue;
    }
    if (best == nullptr || hand.gesture_score > best->gesture_score) {
      best = &hand;
    }
  }
  return best;
}

bool MultimodalEngine::StartRequest(const vision::MediapipeResult& result,
                                    const vision::HandResult& hand,
                                    std::string* err) {
  const MultimodalConfig* multimodal = config();
  if (multimodal == nullptr) {
    if (err) *err = "multimodal config is unavailable";
    return false;
  }

  std::filesystem::path output_dir;
  try {
    output_dir = ActiveOutputDir(err) / "multimodal_frames";
  } catch (const std::exception& ex) {
    if (err) *err = std::string("failed to prepare multimodal output dir: ") + ex.what();
    return false;
  }

  std::string snapshot_path;
  if (!vision_engine_->TakeLatestMediapipeSnapshotJpeg(output_dir, multimodal->jpeg_quality,
                                                       &snapshot_path, err)) {
    return false;
  }

  const QByteArray payload = BuildStdinPayload(result, hand, snapshot_path);
  return StartWorkerProcess(config() ? config()->scene : "pointing_object",
                            snapshot_path,
                            payload,
                            "analyzing current pointing target",
                            State::kInflight,
                            PendingRequestKind::kPointing,
                            result.camera_id,
                            result.pts_ns,
                            err);
}

bool MultimodalEngine::StartWorkerProcess(const std::string& scene,
                                          const std::string& image_path,
                                          const QByteArray& payload,
                                          const std::string& status_summary,
                                          State inflight_state,
                                          PendingRequestKind request_kind,
                                          const std::string& camera_id,
                                          uint64_t pts_ns,
                                          std::string* err) {
  const MultimodalConfig* multimodal = config();
  if (multimodal == nullptr) {
    if (err) *err = "multimodal config is unavailable";
    return false;
  }

  process_->close();
  process_->setProgram(QString::fromStdString(multimodal->python_exec));
  process_->setArguments({
      QString::fromStdString(multimodal->script_path),
      QStringLiteral("--stdin-json"),
      QStringLiteral("--model"), QString::fromStdString(multimodal->model),
      QStringLiteral("--base-url"), QString::fromStdString(multimodal->base_url),
      QStringLiteral("--api-key-env"), QString::fromStdString(multimodal->api_key_env),
  });
  process_->setProcessEnvironment(QProcessEnvironment::systemEnvironment());
  process_->start();

  const int start_timeout_ms = std::max(200, std::min(multimodal->request_timeout_ms, 1'000));
  if (!process_->waitForStarted(start_timeout_ms)) {
    if (err) {
      *err = "failed to start pointhand.py process: " + process_->errorString().toStdString();
    }
    if (!multimodal->save_request_frames) {
      std::error_code ec;
      std::filesystem::remove(image_path, ec);
    }
    process_->close();
    return false;
  }

  pending_request_started_ns_ = rkinfra::ClockMonotonicNs();
  pending_request_kind_ = request_kind;
  pending_camera_id_ = camera_id;
  pending_pts_ns_ = pts_ns;
  pending_image_path_ = image_path;
  pending_keep_request_frame_ = multimodal->save_request_frames;
  stable_pointing_frames_ = 0;
  state_ = inflight_state;

  process_->write(payload);
  process_->closeWriteChannel();
  request_timeout_timer_->start(multimodal->request_timeout_ms);

  vision::MultimodalResult status =
      BuildStatusResult(inflight_state == State::kMapping ? kTransientStatusMapping
                                                          : kTransientStatusRequesting,
                        status_summary);
  status.scene = scene;
  EmitResult(status, camera_id, pts_ns, image_path);
  return true;
}

std::filesystem::path MultimodalEngine::ActiveOutputDir(std::string* err) const {
  std::filesystem::path output_dir =
      session_writer_ && session_writer_->session_paths()
          ? session_writer_->session_paths()->session_dir
          : temp_output_dir_;
  try {
    std::filesystem::create_directories(output_dir);
  } catch (const std::exception& ex) {
    if (err) *err = std::string("failed to create multimodal output dir: ") + ex.what();
  }
  return output_dir;
}

bool MultimodalEngine::EnsureInteractionWriter(std::string* err) {
  const std::filesystem::path target_path = ActiveOutputDir(err) / "multimodal.interaction.jsonl";
  if (!target_path.empty() && interaction_writer_ && interaction_writer_path_ == target_path) {
    return true;
  }

  interaction_writer_ = std::make_unique<JsonlFileWriter>();
  interaction_writer_path_ = target_path;
  return interaction_writer_->Open(target_path, err);
}

void MultimodalEngine::EmitResult(vision::MultimodalResult result,
                                  const std::string& camera_id,
                                  uint64_t pts_ns,
                                  const std::string& image_path) {
  if (result.summary.empty()) {
    result.summary = result.status;
  }
  if (result.status != kTransientStatusArmed &&
      result.status != kTransientStatusDisabled &&
      result.status != kTransientStatusRequesting &&
      result.status != kTransientStatusMapping) {
    WriteInteractionLine(result, camera_id, pts_ns, image_path);
  }
  emit MultimodalResultReady(result);
}

void MultimodalEngine::WriteInteractionLine(const vision::MultimodalResult& result,
                                            const std::string& camera_id,
                                            uint64_t pts_ns,
                                            const std::string& image_path) {
  std::string err;
  if (!EnsureInteractionWriter(&err)) {
    return;
  }

  QJsonObject root;
  root.insert(QStringLiteral("created_utc"), QString::fromStdString(rkinfra::NowUtcIso8601()));
  root.insert(QStringLiteral("camera_id"), QString::fromStdString(camera_id));
  root.insert(QStringLiteral("pts_ns"), QString::number(pts_ns));
  root.insert(QStringLiteral("scene"), QString::fromStdString(result.scene));
  root.insert(QStringLiteral("status"), QString::fromStdString(result.status));
  root.insert(QStringLiteral("summary"), QString::fromStdString(result.summary));
  root.insert(QStringLiteral("intent"), QString::fromStdString(result.intent));
  root.insert(QStringLiteral("latency_ms"), result.latency_ms);
  root.insert(QStringLiteral("image_path"), QString::fromStdString(image_path));
  root.insert(QStringLiteral("raw"), QString::fromStdString(result.raw));

  QJsonArray suggestions;
  for (const std::string& suggestion : result.suggestions) {
    suggestions.push_back(QString::fromStdString(suggestion));
  }
  root.insert(QStringLiteral("suggestions"), suggestions);

  if (result.target.has_value()) {
    QJsonObject target;
    target.insert(QStringLiteral("name"), QString::fromStdString(result.target->name));
    target.insert(QStringLiteral("confidence"), result.target->confidence);
    target.insert(QStringLiteral("bbox"), RoiToJsonArray(result.target->bbox));
    root.insert(QStringLiteral("target"), target);
  }

  interaction_writer_->WriteLine(QJsonDocument(root).toJson(QJsonDocument::Compact).toStdString());
}

void MultimodalEngine::CleanupPendingImage() {
  if (!pending_image_path_.empty() && !pending_keep_request_frame_) {
    std::error_code ec;
    std::filesystem::remove(pending_image_path_, ec);
  }
  pending_image_path_.clear();
  pending_keep_request_frame_ = false;
}

void MultimodalEngine::BeginCooldown() {
  request_timeout_timer_->stop();
  process_->close();
  CleanupPendingImage();
  pending_request_started_ns_ = 0;
  pending_camera_id_.clear();
  pending_pts_ns_ = 0;

  const MultimodalConfig* multimodal = config();
  const int cooldown_ms = multimodal ? multimodal->cooldown_ms : 0;
  if (!enabled_) {
    state_ = State::kDisabled;
    return;
  }
  if (cooldown_ms <= 0) {
    state_ = State::kArmed;
    return;
  }
  state_ = State::kCooldown;
  cooldown_timer_->start(cooldown_ms);
}

void MultimodalEngine::ResetState(State state) {
  state_ = state;
  stable_pointing_frames_ = 0;
  pending_request_started_ns_ = 0;
  pending_camera_id_.clear();
  pending_pts_ns_ = 0;
  pending_request_kind_ = PendingRequestKind::kNone;
  stable_target_id_.clear();
  stable_target_frames_ = 0;
  missed_target_frames_ = 0;
  CleanupPendingImage();
}

vision::MultimodalResult MultimodalEngine::BuildStatusResult(const std::string& status,
                                                             const std::string& summary,
                                                             float latency_ms) const {
  vision::MultimodalResult result;
  result.scene = config() ? config()->scene : "pointing_object";
  result.status = status;
  result.summary = summary;
  result.latency_ms = latency_ms;
  return result;
}

vision::MultimodalResult MultimodalEngine::BuildErrorResult(const std::string& summary,
                                                            const std::string& raw,
                                                            float latency_ms) const {
  vision::MultimodalResult result = BuildStatusResult("error", summary, latency_ms);
  result.raw = raw;
  return result;
}

std::optional<vision::MultimodalResult> MultimodalEngine::ParseProcessOutput(
    const QByteArray& stdout_data,
    float latency_ms,
    std::string* err) const {
  QJsonParseError parse_error;
  const QJsonDocument doc = QJsonDocument::fromJson(stdout_data, &parse_error);
  if (doc.isNull() || !doc.isObject()) {
    if (err) {
      *err = "failed to parse multimodal json: " + parse_error.errorString().toStdString();
    }
    return std::nullopt;
  }

  const QJsonObject root = doc.object();
  vision::MultimodalResult result;
  result.scene = root.value(QStringLiteral("scene")).toString(
      QString::fromStdString(config() ? config()->scene : "pointing_object")).toStdString();
  result.status = root.value(QStringLiteral("status")).toString().toStdString();
  result.summary = root.value(QStringLiteral("summary")).toString().toStdString();
  result.intent = root.value(QStringLiteral("intent")).toString().toStdString();
  result.suggestions = ParseStringList(root.value(QStringLiteral("suggestions")));
  result.latency_ms = latency_ms;
  result.raw = stdout_data.toStdString();

  QJsonObject target_object;
  if (root.value(QStringLiteral("target")).isObject()) {
    target_object = root.value(QStringLiteral("target")).toObject();
  } else if (root.value(QStringLiteral("pointing_target")).isObject()) {
    target_object = root.value(QStringLiteral("pointing_target")).toObject();
  }

  if (!target_object.isEmpty()) {
    vision::MultimodalTarget target;
    target.name = target_object.value(QStringLiteral("name")).toString().toStdString();
    target.confidence = static_cast<float>(target_object.value(QStringLiteral("confidence")).toDouble());
    if (ParseBboxArray(target_object.value(QStringLiteral("bbox")), &target.bbox)) {
      result.target = target;
    }
  }

  if (result.status.empty()) {
    result.status = result.target.has_value() ? "ok" : "no_target";
  }
  if (result.summary.empty()) {
    if (result.target.has_value() && !result.target->name.empty()) {
      result.summary = "pointing target: " + result.target->name;
    } else if (!result.intent.empty()) {
      result.summary = result.intent;
    } else if (!result.suggestions.empty()) {
      result.summary = JoinSuggestions(result.suggestions);
    } else {
      result.summary = result.status == "ok"
          ? "multimodal pointing analysis completed"
          : "no confident pointing target found";
    }
  }

  return result;
}

std::optional<vision::MultimodalObjectMap> MultimodalEngine::ParseObjectMapOutput(
    const QByteArray& stdout_data,
    const std::string& image_path,
    std::string* err) const {
  QJsonParseError parse_error;
  const QJsonDocument doc = QJsonDocument::fromJson(stdout_data, &parse_error);
  if (doc.isNull() || !doc.isObject()) {
    if (err) {
      *err = "failed to parse object map json: " + parse_error.errorString().toStdString();
    }
    return std::nullopt;
  }

  const QJsonObject root = doc.object();
  QJsonArray objects_array;
  if (root.value(QStringLiteral("objects")).isArray()) {
    objects_array = root.value(QStringLiteral("objects")).toArray();
  } else if (root.value(QStringLiteral("items")).isArray()) {
    objects_array = root.value(QStringLiteral("items")).toArray();
  } else if (root.value(QStringLiteral("detections")).isArray()) {
    objects_array = root.value(QStringLiteral("detections")).toArray();
  }

  vision::MultimodalObjectMap object_map;
  object_map.created_utc = rkinfra::NowUtcIso8601();
  object_map.camera_id = pending_camera_id_;
  object_map.pts_ns = pending_pts_ns_;
  object_map.image_path = image_path;
  object_map.raw = stdout_data.toStdString();
  if (last_mediapipe_result_.has_value()) {
    object_map.frame_width = last_mediapipe_result_->frame_width;
    object_map.frame_height = last_mediapipe_result_->frame_height;
  }
  object_map.frame_width = root.value(QStringLiteral("frame_width")).toInt(object_map.frame_width);
  object_map.frame_height = root.value(QStringLiteral("frame_height")).toInt(object_map.frame_height);

  int next_id = 1;
  for (const QJsonValue& entry : objects_array) {
    if (!entry.isObject()) {
      continue;
    }
    const QJsonObject item = entry.toObject();
    vision::RoiRect bbox;
    if (!ParseBboxArray(item.value(QStringLiteral("bbox")), &bbox)) {
      continue;
    }

    vision::MultimodalObject object;
    object.id = item.value(QStringLiteral("id")).toString(
        QStringLiteral("obj_%1").arg(next_id)).toStdString();
    object.name = item.value(QStringLiteral("name")).toString(
        item.value(QStringLiteral("label")).toString(QStringLiteral("object"))).toStdString();
    object.bbox = bbox;
    object.confidence = static_cast<float>(
        item.value(QStringLiteral("confidence")).toDouble(0.7));
    object_map.objects.push_back(object);
    ++next_id;
  }

  return object_map;
}

void MultimodalEngine::SaveObjectMap(const vision::MultimodalObjectMap& object_map) {
  std::string err;
  const std::filesystem::path target_path = ActiveOutputDir(&err) / "multimodal.object_map.json";
  if (!err.empty()) {
    return;
  }

  QJsonObject root;
  root.insert(QStringLiteral("created_utc"), QString::fromStdString(object_map.created_utc));
  root.insert(QStringLiteral("camera_id"), QString::fromStdString(object_map.camera_id));
  root.insert(QStringLiteral("pts_ns"), QString::number(object_map.pts_ns));
  root.insert(QStringLiteral("frame_width"), object_map.frame_width);
  root.insert(QStringLiteral("frame_height"), object_map.frame_height);
  root.insert(QStringLiteral("image_path"), QString::fromStdString(object_map.image_path));

  QJsonArray objects;
  for (const auto& object : object_map.objects) {
    objects.push_back(ObjectToJson(object));
  }
  root.insert(QStringLiteral("objects"), objects);
  root.insert(QStringLiteral("raw"), QString::fromStdString(object_map.raw));

  try {
    std::filesystem::create_directories(target_path.parent_path());
    std::ofstream file(target_path, std::ios::binary | std::ios::trunc);
    file << QJsonDocument(root).toJson(QJsonDocument::Indented).toStdString();
  } catch (const std::exception&) {
  }
}

void MultimodalEngine::EmitObjectMap(const vision::MultimodalObjectMap& object_map) {
  emit ObjectMapReady(object_map);
}

std::optional<vision::MultimodalTarget> MultimodalEngine::HitTestObjectMap(
    const vision::MediapipeResult& result,
    const vision::HandResult& hand) const {
  if (!object_map_.has_value() || object_map_->objects.empty() ||
      hand.landmarks.size() < 9 || result.frame_width <= 0 || result.frame_height <= 0) {
    return std::nullopt;
  }

  const auto& index_mcp = hand.landmarks[5];
  const auto& index_tip = hand.landmarks[8];
  Point2d tip{index_tip.x, index_tip.y};
  const double dx = static_cast<double>(index_tip.x) - static_cast<double>(index_mcp.x);
  const double dy = static_cast<double>(index_tip.y) - static_cast<double>(index_mcp.y);
  const double norm = std::sqrt(dx * dx + dy * dy);
  if (norm < 4.0) {
    return std::nullopt;
  }
  const double ray_len = std::max(result.frame_width, result.frame_height) * 1.4;
  const Point2d ray_end{tip.x + dx / norm * ray_len, tip.y + dy / norm * ray_len};

  double best_score = -std::numeric_limits<double>::infinity();
  const vision::MultimodalObject* best_object = nullptr;
  for (const auto& object : object_map_->objects) {
    const Rect2d rect = BboxToFrameRect(object.bbox, result.frame_width, result.frame_height, 0.10);
    double score = -std::numeric_limits<double>::infinity();
    const Point2d center = RectCenter(rect);
    const double frame_diag = std::max(
        1.0,
        std::sqrt(static_cast<double>(result.frame_width) * result.frame_width +
                  static_cast<double>(result.frame_height) * result.frame_height));

    if (ContainsPoint(rect, tip)) {
      score = std::max(score, 1.10 + 0.20 * object.confidence -
                                  0.20 * Distance(tip, center) / frame_diag);
    }

    double t = 1.0;
    if (SegmentIntersectsRect(tip, ray_end, rect, &t)) {
      score = std::max(score, 0.78 + 0.32 * (1.0 - t) + 0.20 * object.confidence);
    }

    if (score > best_score) {
      best_score = score;
      best_object = &object;
    }
  }

  if (best_object == nullptr || best_score < 0.78) {
    return std::nullopt;
  }

  vision::MultimodalTarget target;
  target.name = best_object->name;
  target.bbox = best_object->bbox;
  target.confidence = std::clamp(
      static_cast<float>(0.55 + 0.35 * std::min(best_score, 1.2) / 1.2),
      0.0f,
      0.98f);
  return target;
}

void MultimodalEngine::EmitLocalHitResult(const vision::MediapipeResult& result,
                                          const vision::HandResult& hand) {
  const uint64_t started_ns = rkinfra::ClockMonotonicNs();
  std::optional<vision::MultimodalTarget> hit = HitTestObjectMap(result, hand);
  if (!hit.has_value()) {
    stable_target_id_.clear();
    stable_target_frames_ = 0;
    if (!last_emitted_target_id_.empty() && ++missed_target_frames_ >= 3) {
      last_emitted_target_id_.clear();
      missed_target_frames_ = 0;
      EmitResult(BuildStatusResult("no_target", "未指向物体", 0.0f),
                 result.camera_id, result.pts_ns, {});
    }
    return;
  }

  const std::string target_id = hit->name + ":" +
      std::to_string(hit->bbox.x1) + "," + std::to_string(hit->bbox.y1) + "," +
      std::to_string(hit->bbox.x2) + "," + std::to_string(hit->bbox.y2);
  if (target_id == stable_target_id_) {
    ++stable_target_frames_;
  } else {
    stable_target_id_ = target_id;
    stable_target_frames_ = 1;
  }
  missed_target_frames_ = 0;

  if (stable_target_frames_ < 3 || target_id == last_emitted_target_id_) {
    return;
  }

  last_emitted_target_id_ = target_id;
  vision::MultimodalResult local_result;
  local_result.scene = "local_object_map";
  local_result.status = "ok";
  local_result.summary = "指向" + hit->name;
  local_result.intent = "本地指向命中";
  local_result.target = *hit;
  local_result.latency_ms =
      static_cast<float>(rkinfra::ClockMonotonicNs() - started_ns) / 1'000'000.0f;
  EmitResult(local_result, result.camera_id, result.pts_ns, {});
}

QByteArray MultimodalEngine::BuildStdinPayload(const vision::MediapipeResult& result,
                                               const vision::HandResult& hand,
                                               const std::string& image_path) const {
  QJsonObject hand_context;
  hand_context.insert(QStringLiteral("camera_id"), QString::fromStdString(result.camera_id));
  hand_context.insert(QStringLiteral("pts_ns"), QString::number(result.pts_ns));
  hand_context.insert(QStringLiteral("gesture"), QString::fromStdString(hand.gesture));
  hand_context.insert(QStringLiteral("gesture_score"), hand.gesture_score);
  hand_context.insert(QStringLiteral("motion_norm"), hand.motion_norm);
  hand_context.insert(QStringLiteral("frame_width"), result.frame_width);
  hand_context.insert(QStringLiteral("frame_height"), result.frame_height);
  hand_context.insert(QStringLiteral("rotation_deg"), hand.rotation_deg);
  if (hand.roi.has_value()) {
    hand_context.insert(QStringLiteral("roi"), RoiToJsonArray(*hand.roi));
  }

  QJsonArray landmarks;
  for (const auto& point : hand.landmarks) {
    landmarks.push_back(LandmarkToJsonArray(point));
  }
  hand_context.insert(QStringLiteral("landmarks"), landmarks);
  if (hand.landmarks.size() >= 9) {
    const auto& index_mcp = hand.landmarks[5];
    const auto& index_tip = hand.landmarks[8];
    const double dx = static_cast<double>(index_tip.x) - static_cast<double>(index_mcp.x);
    const double dy = static_cast<double>(index_tip.y) - static_cast<double>(index_mcp.y);
    hand_context.insert(QStringLiteral("pointing_vector"), Point2dToJsonArray(dx, dy));

    QJsonArray pointing_ray;
    pointing_ray.push_back(Point2dToJsonArray(index_mcp.x, index_mcp.y));
    pointing_ray.push_back(Point2dToJsonArray(index_tip.x, index_tip.y));
    hand_context.insert(QStringLiteral("pointing_ray"), pointing_ray);
  }

  QJsonObject root;
  root.insert(QStringLiteral("scene"), QString::fromStdString(config() ? config()->scene : "pointing_object"));
  root.insert(QStringLiteral("image_path"), QString::fromStdString(image_path));
  root.insert(QStringLiteral("prompt_extra"), QString::fromStdString(prompt_extra_));
  root.insert(QStringLiteral("hand_context"), hand_context);
  return QJsonDocument(root).toJson(QJsonDocument::Compact);
}

QByteArray MultimodalEngine::BuildObjectMapPayload(const std::string& image_path,
                                                   const std::string& camera_id,
                                                   uint64_t pts_ns,
                                                   int frame_width,
                                                   int frame_height) const {
  QJsonObject root;
  root.insert(QStringLiteral("scene"), QStringLiteral("table_inventory"));
  root.insert(QStringLiteral("image_path"), QString::fromStdString(image_path));
  root.insert(QStringLiteral("prompt_extra"), QString::fromStdString(prompt_extra_));
  root.insert(QStringLiteral("camera_id"), QString::fromStdString(camera_id));
  root.insert(QStringLiteral("pts_ns"), QString::number(pts_ns));
  root.insert(QStringLiteral("frame_width"), frame_width);
  root.insert(QStringLiteral("frame_height"), frame_height);
  return QJsonDocument(root).toJson(QJsonDocument::Compact);
}

}  // namespace rkstudio::media
