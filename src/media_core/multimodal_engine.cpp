#include "rk_studio/media_core/multimodal_engine.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <filesystem>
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
#include "rk_studio/media_core/session_writer.h"
#include "rk_studio/media_core/vision_engine.h"

namespace rkstudio::media {
namespace {

constexpr const char* kTransientStatusArmed = "armed";
constexpr const char* kTransientStatusDisabled = "disabled";
constexpr const char* kTransientStatusRequesting = "requesting";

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
}

void MultimodalEngine::ApplySessionProfile(const SessionProfile& profile) {
  session_profile_ = profile;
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
    EmitResult(BuildStatusResult(kTransientStatusArmed, "waiting for stable pointing gesture"),
               session_profile_.selected_mediapipe_camera, 0, {});
    return true;
  }

  enabled_ = false;
  Stop();
  EmitResult(BuildStatusResult(kTransientStatusDisabled, "multimodal interaction disabled"),
             session_profile_.selected_mediapipe_camera, 0, {});
  return true;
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
  state_ = enabled_ ? State::kArmed : State::kDisabled;
}

void MultimodalEngine::OnMediapipeResult(rkstudio::vision::MediapipeResult result) {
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
    return;
  }

  ++stable_pointing_frames_;
  const int hold_frames = std::max(1, config()->hold_frames);
  if (stable_pointing_frames_ < hold_frames) {
    return;
  }

  stable_pointing_frames_ = 0;
  std::string err;
  if (!StartRequest(result, *hand, &err)) {
    EmitResult(BuildErrorResult(err, {}, 0.0f), result.camera_id, result.pts_ns, {});
    BeginCooldown();
  }
}

void MultimodalEngine::OnProcessFinished(int exit_code, QProcess::ExitStatus exit_status) {
  if (state_ != State::kInflight) {
    return;
  }

  request_timeout_timer_->stop();
  const QByteArray stdout_data = process_->readAllStandardOutput();
  const QByteArray stderr_data = process_->readAllStandardError();
  const float latency_ms = pending_request_started_ns_ == 0
      ? 0.0f
      : static_cast<float>(rkinfra::ClockMonotonicNs() - pending_request_started_ns_) / 1'000'000.0f;

  if (exit_status != QProcess::NormalExit || exit_code != 0) {
    const std::string raw = !stderr_data.trimmed().isEmpty()
        ? stderr_data.toStdString()
        : stdout_data.toStdString();
    EmitResult(BuildErrorResult("multimodal worker exited with failure", raw, latency_ms),
               pending_camera_id_, pending_pts_ns_, pending_image_path_);
    BeginCooldown();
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
  if (state_ != State::kInflight) {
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
  BeginCooldown();
}

void MultimodalEngine::OnRequestTimeout() {
  if (state_ != State::kInflight) {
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
  BeginCooldown();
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
      std::filesystem::remove(snapshot_path, ec);
    }
    process_->close();
    return false;
  }

  pending_request_started_ns_ = rkinfra::ClockMonotonicNs();
  pending_camera_id_ = result.camera_id;
  pending_pts_ns_ = result.pts_ns;
  pending_image_path_ = snapshot_path;
  pending_keep_request_frame_ = multimodal->save_request_frames;
  stable_pointing_frames_ = 0;
  state_ = State::kInflight;

  const QByteArray payload = BuildStdinPayload(result, hand, snapshot_path);
  process_->write(payload);
  process_->closeWriteChannel();
  request_timeout_timer_->start(multimodal->request_timeout_ms);

  EmitResult(BuildStatusResult(kTransientStatusRequesting, "analyzing current pointing target"),
             result.camera_id, result.pts_ns, snapshot_path);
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
      result.status != kTransientStatusRequesting) {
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

}  // namespace rkstudio::media
