#include "rk_studio/ui/main_window.h"

#include <algorithm>
#include <map>

#include <QCoreApplication>
#include <QDir>
#include <QFileInfo>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QLayoutItem>
#include <QMessageBox>
#include <QStringList>
#include <QVBoxLayout>

#include "rk_studio/domain/config.h"

namespace rkstudio::ui {
namespace {

QString ResolveDefaultConfigPath(const QString& file_name) {
  const QStringList candidates{
      QDir::current().filePath(QStringLiteral("config/%1").arg(file_name)),
      QDir(QCoreApplication::applicationDirPath()).filePath(QStringLiteral("../config/%1").arg(file_name)),
      QDir(QCoreApplication::applicationDirPath()).filePath(QStringLiteral("config/%1").arg(file_name)),
  };
  for (const QString& candidate : candidates) {
    const QFileInfo info(candidate);
    if (info.exists() && info.isFile()) {
      return info.canonicalFilePath().isEmpty() ? info.absoluteFilePath() : info.canonicalFilePath();
    }
  }
  return candidates.front();
}

void ClearLayoutWidgets(QWidget* container) {
  if (container == nullptr) {
    return;
  }
  QLayout* layout = container->layout();
  if (layout == nullptr) {
    return;
  }
  while (QLayoutItem* item = layout->takeAt(0)) {
    if (QWidget* widget = item->widget()) {
      widget->setParent(nullptr);
      delete widget;
    }
    delete item;
  }
  delete layout;
}

QString FormatMultimodalResult(const vision::MultimodalResult& result) {
  QStringList lines;
  lines << QString("scene: %1").arg(QString::fromStdString(result.scene));
  lines << QString("status: %1").arg(QString::fromStdString(result.status));
  lines << QString("summary: %1").arg(QString::fromStdString(result.summary));
  if (result.target.has_value()) {
    lines << QString("target: %1 (%2)")
                 .arg(QString::fromStdString(result.target->name))
                 .arg(result.target->confidence, 0, 'f', 2);
  }
  if (!result.intent.empty()) {
    lines << QString("intent: %1").arg(QString::fromStdString(result.intent));
  }
  if (!result.suggestions.empty()) {
    lines << QString("suggestions: %1")
                 .arg(QString::fromStdString(result.suggestions.front()));
  }
  lines << QString("latency_ms: %1").arg(result.latency_ms, 0, 'f', 1);
  return lines.join('\n');
}

QString FormatObjectMap(const vision::MultimodalObjectMap& object_map) {
  QStringList lines;
  lines << QString("Object map: %1 item(s)").arg(static_cast<int>(object_map.objects.size()));
  int shown = 0;
  for (const auto& object : object_map.objects) {
    lines << QString("%1. %2 (%3)")
                 .arg(++shown)
                 .arg(QString::fromStdString(object.name))
                 .arg(object.confidence, 0, 'f', 2);
    if (shown >= 8 && static_cast<size_t>(shown) < object_map.objects.size()) {
      lines << QString("... +%1 more").arg(static_cast<int>(object_map.objects.size()) - shown);
      break;
    }
  }
  return lines.join('\n');
}

}  // namespace

MainWindow::MainWindow(QWidget* parent) : QMainWindow(parent) {
  runtime_manager_ = new runtime::RuntimeManager(this);

  BuildUi();
  board_config_path_ = ResolveDefaultConfigPath(QStringLiteral("board.toml"));
  profile_path_ = ResolveDefaultConfigPath(QStringLiteral("profile.toml"));
  connect(runtime_manager_, &runtime::RuntimeManager::StateChanged, this, &MainWindow::OnStateChanged);
  connect(runtime_manager_, &runtime::RuntimeManager::TelemetryObserved, this, &MainWindow::OnTelemetryObserved);
  connect(runtime_manager_, &runtime::RuntimeManager::PreviewCameraFailed, this, &MainWindow::OnPreviewFailure);
  connect(runtime_manager_, &runtime::RuntimeManager::MediapipeResultReady, this, &MainWindow::OnMediapipeResult);
  connect(runtime_manager_, &runtime::RuntimeManager::YoloResultReady, this, &MainWindow::OnYoloResult);
  connect(runtime_manager_, &runtime::RuntimeManager::MultimodalResultReady,
          this, &MainWindow::OnMultimodalResult);
  connect(runtime_manager_, &runtime::RuntimeManager::ObjectMapReady,
          this, &MainWindow::OnObjectMapReady);

  if (QFileInfo::exists(board_config_path_) && QFileInfo::exists(profile_path_)) {
    LoadConfigFiles();
  } else {
    SetStatus(QStringLiteral("Config files were not found"));
    AppendLog(QStringLiteral("Default board config: %1").arg(board_config_path_));
    AppendLog(QStringLiteral("Default profile config: %1").arg(profile_path_));
  }
}

MainWindow::~MainWindow() = default;

void MainWindow::BuildUi() {
  resize(1440, 900);
  central_ = new QWidget(this);
  setCentralWidget(central_);

  auto* root = new QHBoxLayout(central_);
  root->setContentsMargins(16, 16, 16, 16);
  root->setSpacing(16);

  auto* side_panel = new QWidget(central_);
  side_panel->setFixedWidth(320);
  auto* side_layout = new QVBoxLayout(side_panel);
  side_layout->setSpacing(12);

  auto* load_button = new QPushButton(QStringLiteral("Load Config"), side_panel);
  preview_button_ = new QPushButton(QStringLiteral("Start Preview"), side_panel);
  record_button_ = new QPushButton(QStringLiteral("Start Recording"), side_panel);
  rtsp_button_ = new QPushButton(QStringLiteral("Start RTSP"), side_panel);
  entity_registry_button_ = new QPushButton(QStringLiteral("Register Entity"), side_panel);
  result_publish_button_ = new QPushButton(QStringLiteral("Publish Results"), side_panel);
  mediapipe_toggle_button_ = new QPushButton(QStringLiteral("Start Mediapipe"), side_panel);
  yolo_toggle_button_ = new QPushButton(QStringLiteral("Start YOLO"), side_panel);
  multimodal_toggle_button_ = new QPushButton(QStringLiteral("Enable Multimodal"), side_panel);
  overlay_record_button_ = new QPushButton(QStringLiteral("Start Overlay Recording"), side_panel);
  scan_boxes_toggle_button_ = new QPushButton(QStringLiteral("Show Scan Boxes"), side_panel);
  object_map_scan_button_ = new QPushButton(QStringLiteral("Scan Table Objects"), side_panel);
  record_button_->setEnabled(false);
  rtsp_button_->setEnabled(false);
  entity_registry_button_->setEnabled(false);
  result_publish_button_->setEnabled(false);
  mediapipe_toggle_button_->setEnabled(false);
  yolo_toggle_button_->setEnabled(false);
  multimodal_toggle_button_->setEnabled(false);
  overlay_record_button_->setEnabled(false);
  scan_boxes_toggle_button_->setEnabled(false);
  object_map_scan_button_->setEnabled(false);

  state_label_ = new QLabel(QStringLiteral("State: Idle"), side_panel);
  summary_label_ = new QLabel(QStringLiteral("Waiting for config"), side_panel);
  summary_label_->setWordWrap(true);
  multimodal_prompt_edit_ = new QLineEdit(side_panel);
  multimodal_prompt_edit_->setPlaceholderText(
      QStringLiteral("Optional prompt, e.g. Is this a repair tool?"));
  multimodal_result_label_ = new QLabel(QStringLiteral("Multimodal result: idle"), side_panel);
  multimodal_result_label_->setWordWrap(true);
  multimodal_result_label_->setStyleSheet(
      "QLabel { background: #111; color: #f2f2f2; border: 1px solid #333; "
      "border-radius: 8px; padding: 8px; }");
  log_view_ = new QPlainTextEdit(side_panel);
  log_view_->setReadOnly(true);
  log_view_->setMaximumBlockCount(1000);

  side_layout->addWidget(load_button);
  side_layout->addWidget(preview_button_);
  side_layout->addWidget(record_button_);
  side_layout->addWidget(rtsp_button_);
  side_layout->addWidget(entity_registry_button_);
  side_layout->addWidget(result_publish_button_);
  side_layout->addWidget(mediapipe_toggle_button_);
  side_layout->addWidget(yolo_toggle_button_);
  side_layout->addWidget(multimodal_toggle_button_);
  side_layout->addWidget(overlay_record_button_);
  side_layout->addWidget(scan_boxes_toggle_button_);
  side_layout->addWidget(object_map_scan_button_);
  side_layout->addWidget(multimodal_prompt_edit_);
  side_layout->addWidget(state_label_);
  side_layout->addWidget(summary_label_);
  side_layout->addWidget(multimodal_result_label_);
  side_layout->addWidget(log_view_, 1);

  grid_container_ = new QWidget(central_);
  root->addWidget(side_panel);
  root->addWidget(grid_container_, 1);

  connect(load_button, &QPushButton::clicked, this, &MainWindow::LoadConfigFiles);
  connect(preview_button_, &QPushButton::clicked, this, &MainWindow::TogglePreview);
  connect(record_button_, &QPushButton::clicked, this, &MainWindow::ToggleRecording);
  connect(rtsp_button_, &QPushButton::clicked, this, &MainWindow::ToggleRtsp);
  connect(entity_registry_button_, &QPushButton::clicked, this, &MainWindow::ToggleEntityRegistration);
  connect(result_publish_button_, &QPushButton::clicked, this, &MainWindow::ToggleResultPublishing);
  connect(mediapipe_toggle_button_, &QPushButton::clicked, this, &MainWindow::ToggleMediapipe);
  connect(yolo_toggle_button_, &QPushButton::clicked, this, &MainWindow::ToggleYolo);
  connect(multimodal_toggle_button_, &QPushButton::clicked, this, &MainWindow::ToggleMultimodal);
  connect(overlay_record_button_, &QPushButton::clicked, this, &MainWindow::ToggleOverlayRecording);
  connect(scan_boxes_toggle_button_, &QPushButton::clicked, this, &MainWindow::ToggleScanBoxes);
  connect(object_map_scan_button_, &QPushButton::clicked, this, &MainWindow::ScanTableObjects);
  connect(multimodal_prompt_edit_, &QLineEdit::textChanged, this, [this](const QString& text) {
    runtime_manager_->SetMultimodalPrompt(text.toStdString());
  });
}

void MainWindow::RebuildTiles() {
  ClearLayoutWidgets(grid_container_);
  tiles_.clear();

  const auto& profile = runtime_manager_->session_profile();
  auto* grid = new QGridLayout(grid_container_);
  grid->setContentsMargins(0, 0, 0, 0);
  grid->setSpacing(12);

  const int cols = std::max(1, profile.preview_cols);
  for (size_t i = 0; i < profile.preview_cameras.size(); ++i) {
    const QString camera_id = QString::fromStdString(profile.preview_cameras[i]);
    const int row = static_cast<int>(i / cols);
    const int col = static_cast<int>(i % cols);

    auto* tile = new PreviewTileWidget(camera_id, grid_container_);
    connect(tile, &PreviewTileWidget::WindowRebound, this, &MainWindow::OnTileRebound);
    grid->addWidget(tile, row, col);
    tiles_.insert_or_assign(camera_id, tile);
    runtime_manager_->BindPreviewWindow(profile.preview_cameras[i], tile->sink_window_id());
  }
}

void MainWindow::SetStatus(const QString& text) {
  summary_label_->setText(text);
}

void MainWindow::AppendLog(const QString& line) {
  log_view_->appendPlainText(line);
}

void MainWindow::LoadConfigFiles() {
  BoardConfig board_config;
  SessionProfile profile;
  std::string err;
  if (!LoadBoardConfig(board_config_path_.toStdString(), &board_config, &err) ||
      !LoadSessionProfile(profile_path_.toStdString(), &profile, &err)) {
    QMessageBox::critical(this, QStringLiteral("Config Error"), QString::fromStdString(err));
    return;
  }

  if (runtime_manager_->state() != AppState::kIdle ||
      runtime_manager_->mediapipe_enabled() ||
      runtime_manager_->yolo_enabled() ||
      runtime_manager_->zenoh_enabled() ||
      runtime_manager_->multimodal_enabled()) {
    runtime_manager_->StopAll();
  }
  runtime_manager_->LoadBoardConfig(board_config);
  runtime_manager_->ApplySessionProfile(profile);
  runtime_manager_->SetMultimodalPrompt(multimodal_prompt_edit_->text().toStdString());
  object_map_available_ = false;
  scan_boxes_visible_ = false;
  RebuildTiles();
  OnStateChanged(runtime_manager_->state());
  SetStatus(QString("Loaded %1 camera(s)").arg(profile.preview_cameras.size()));
  multimodal_result_label_->setText(QStringLiteral("Multimodal result: idle"));
}

void MainWindow::TogglePreview() {
  if (runtime_manager_->state() == AppState::kPreviewing) {
    runtime_manager_->StopPreview();
    RebuildTiles();
  } else if (runtime_manager_->state() == AppState::kIdle) {
    std::string err;
    if (!runtime_manager_->StartPreview(&err)) {
      QMessageBox::warning(this, QStringLiteral("Preview Error"), QString::fromStdString(err));
    } else {
      RebuildTiles();
    }
  }
}

void MainWindow::ToggleRecording() {
  if (runtime_manager_->state() == AppState::kRecording) {
    runtime_manager_->StopRecording();
  } else if (runtime_manager_->state() == AppState::kPreviewing ||
             runtime_manager_->state() == AppState::kIdle) {
    std::string err;
    if (!runtime_manager_->StartRecording(&err)) {
      QMessageBox::warning(this, QStringLiteral("Recording Error"), QString::fromStdString(err));
    }
  }
}

void MainWindow::ToggleRtsp() {
  if (runtime_manager_->state() == AppState::kStreaming) {
    runtime_manager_->StopRtsp();
  } else if (runtime_manager_->state() == AppState::kPreviewing ||
             runtime_manager_->state() == AppState::kIdle) {
    std::string err;
    if (!runtime_manager_->StartRtsp(&err)) {
      QMessageBox::warning(this, QStringLiteral("RTSP Error"), QString::fromStdString(err));
    }
  }
}

void MainWindow::ToggleResultPublishing() {
  const bool enabling = !runtime_manager_->result_publishing_enabled();
  std::string err;
  if (!runtime_manager_->ToggleResultPublishing(&err)) {
    QMessageBox::warning(this, QStringLiteral("Publish Error"), QString::fromStdString(err));
    return;
  }
  AppendLog(enabling ? QStringLiteral("[zenoh] publishing enabled")
                     : QStringLiteral("[zenoh] publishing disabled"));
  OnStateChanged(runtime_manager_->state());
}

void MainWindow::ToggleEntityRegistration() {
  const bool registering = !runtime_manager_->entity_registered();
  std::string err;
  if (!runtime_manager_->ToggleEntityRegistration(&err)) {
    QMessageBox::warning(this, QStringLiteral("Entity Error"), QString::fromStdString(err));
    return;
  }
  AppendLog(registering ? QStringLiteral("[zenoh] entity registered")
                        : QStringLiteral("[zenoh] entity unregistered"));
  OnStateChanged(runtime_manager_->state());
}

void MainWindow::OnStateChanged(rkstudio::AppState state) {
  struct StateRow {
    const char* label;
    QString preview_text;
    bool preview_enabled;
    QString record_text;
    bool record_enabled;
    QString rtsp_text;
    bool rtsp_enabled;
    bool registry_enabled;
    bool result_publish_enabled;
    bool mediapipe_enabled;
    bool yolo_enabled;
    bool multimodal_enabled;
    bool overlay_record_enabled;
  };

  static const auto kTable = [] {
    std::map<rkstudio::AppState, StateRow> t;
    t[rkstudio::AppState::kIdle] = {
        "Idle",
        QStringLiteral("Start Preview"), true,
        QStringLiteral("Start Recording"), true,
        QStringLiteral("Start RTSP"), true,
        true,
        true,
        true,
        true,
        true,
        false};
    t[rkstudio::AppState::kPreviewing] = {
        "Previewing",
        QStringLiteral("Stop Preview"), true,
        QStringLiteral("Start Recording"), true,
        QStringLiteral("Start RTSP"), true,
        true,
        true,
        true,
        true,
        true,
        true};
    t[rkstudio::AppState::kRecording] = {
        "Recording",
        {}, false,
        QStringLiteral("Stop Recording"), true,
        {}, false,
        false,
        false,
        false,
        false,
        false,
        false};
    t[rkstudio::AppState::kStreaming] = {
        "Streaming",
        {}, false,
        {}, false,
        QStringLiteral("Stop RTSP"), true,
        true,
        true,
        true,
        true,
        true,
        false};
    t[rkstudio::AppState::kError] = {
        "Error",
        QStringLiteral("Start Preview"), true,
        QStringLiteral("Start Recording"), false,
        QStringLiteral("Start RTSP"), false,
        false,
        false,
        false,
        false,
        false,
        false};
    return t;
  }();

  const auto it = kTable.find(state);
  if (it == kTable.end()) {
    return;
  }
  const auto& row = it->second;

  if (!row.preview_text.isEmpty()) preview_button_->setText(row.preview_text);
  preview_button_->setEnabled(row.preview_enabled);
  if (!row.record_text.isEmpty()) record_button_->setText(row.record_text);
  record_button_->setEnabled(row.record_enabled);
  if (!row.rtsp_text.isEmpty()) rtsp_button_->setText(row.rtsp_text);
  rtsp_button_->setEnabled(row.rtsp_enabled);
  entity_registry_button_->setText(runtime_manager_->entity_registered()
                                       ? QStringLiteral("Unregister Entity")
                                       : QStringLiteral("Register Entity"));
  entity_registry_button_->setEnabled(row.registry_enabled &&
                                      runtime_manager_->board_config().zenoh.has_value());
  result_publish_button_->setText(runtime_manager_->result_publishing_enabled()
                                      ? QStringLiteral("Stop Publishing")
                                      : QStringLiteral("Publish Results"));
  result_publish_button_->setEnabled(
      row.result_publish_enabled &&
      runtime_manager_->board_config().zenoh.has_value() &&
      (runtime_manager_->result_publishing_enabled() ||
       runtime_manager_->mediapipe_enabled() ||
       runtime_manager_->yolo_enabled()));
  mediapipe_toggle_button_->setText(runtime_manager_->mediapipe_enabled()
                                        ? QStringLiteral("Stop Mediapipe")
                                        : QStringLiteral("Start Mediapipe"));
  yolo_toggle_button_->setText(runtime_manager_->yolo_enabled()
                                   ? QStringLiteral("Stop YOLO")
                                   : QStringLiteral("Start YOLO"));
  multimodal_toggle_button_->setText(runtime_manager_->multimodal_enabled()
                                         ? QStringLiteral("Disable Multimodal")
                                         : QStringLiteral("Enable Multimodal"));
  overlay_record_button_->setText(runtime_manager_->overlay_recording()
                                      ? QStringLiteral("Stop Overlay Recording")
                                      : QStringLiteral("Start Overlay Recording"));
  scan_boxes_toggle_button_->setText(scan_boxes_visible_
                                         ? QStringLiteral("Hide Scan Boxes")
                                         : QStringLiteral("Show Scan Boxes"));
  mediapipe_toggle_button_->setEnabled(row.mediapipe_enabled);
  yolo_toggle_button_->setEnabled(row.yolo_enabled);
  multimodal_toggle_button_->setEnabled(
      row.multimodal_enabled &&
      runtime_manager_->mediapipe_enabled() &&
      runtime_manager_->board_config().multimodal.has_value());
  overlay_record_button_->setEnabled(
      (row.overlay_record_enabled && runtime_manager_->mediapipe_enabled()) ||
      runtime_manager_->overlay_recording());
  scan_boxes_toggle_button_->setEnabled(object_map_available_);
  object_map_scan_button_->setEnabled(
      state == rkstudio::AppState::kPreviewing &&
      runtime_manager_->multimodal_enabled() &&
      runtime_manager_->mediapipe_enabled() &&
      runtime_manager_->board_config().multimodal.has_value());
  multimodal_prompt_edit_->setEnabled(multimodal_toggle_button_->isEnabled());
  state_label_->setText(QString("State: %1").arg(row.label));
}

void MainWindow::OnTelemetryObserved(rkstudio::TelemetryEvent event) {
  if (event.status == "ok") {
    if (++telemetry_ok_skip_counter_ % 30 != 0) {
      return;
    }
  }
  AppendLog(QString("[%1] %2/%3 %4 %5")
                .arg(QString::fromStdString(event.category))
                .arg(QString::fromStdString(event.stream_id))
                .arg(QString::fromStdString(event.stage))
                .arg(QString::fromStdString(event.status))
                .arg(QString::fromStdString(event.reason)));
}

void MainWindow::OnPreviewFailure(QString camera_id, QString reason, bool fatal) {
  if (const auto it = tiles_.find(camera_id); it != tiles_.end()) {
    it->second->SetStatusText(fatal ? QStringLiteral("Fatal: %1").arg(reason)
                                    : QStringLiteral("Preview error: %1").arg(reason));
  }
}

void MainWindow::OnTileRebound(QString camera_id, WId window_id) {
  runtime_manager_->BindPreviewWindow(camera_id.toStdString(), window_id);
}

void MainWindow::ToggleMediapipe() {
  const bool enabling = !runtime_manager_->mediapipe_enabled();
  std::string err;
  if (!runtime_manager_->ToggleMediapipe(enabling, &err)) {
    QMessageBox::warning(this, QStringLiteral("Mediapipe Error"), QString::fromStdString(err));
    OnStateChanged(runtime_manager_->state());
    return;
  }

  if (!enabling) {
    object_map_available_ = false;
    scan_boxes_visible_ = false;
    const QString camera_id =
        QString::fromStdString(runtime_manager_->session_profile().selected_mediapipe_camera);
    if (const auto it = tiles_.find(camera_id); it != tiles_.end()) {
      it->second->ClearMediapipeResult();
      it->second->ClearMultimodalResult();
      it->second->ClearObjectMap();
      it->second->SetObjectMapVisible(false);
    }
    multimodal_result_label_->setText(QStringLiteral("Multimodal result: idle"));
  }
  OnStateChanged(runtime_manager_->state());
}

void MainWindow::OnMediapipeResult(rkstudio::vision::MediapipeResult result) {
  if (runtime_manager_->state() != rkstudio::AppState::kPreviewing) {
    return;
  }
  const QString camera_id = QString::fromStdString(result.camera_id);
  if (const auto it = tiles_.find(camera_id); it != tiles_.end()) {
    it->second->SetMediapipeResult(result);
  }
}

void MainWindow::ToggleYolo() {
  const bool enabling = !runtime_manager_->yolo_enabled();
  std::string err;
  if (!runtime_manager_->ToggleYolo(enabling, &err)) {
    QMessageBox::warning(this, QStringLiteral("YOLO Error"), QString::fromStdString(err));
    OnStateChanged(runtime_manager_->state());
    return;
  }

  if (!enabling) {
    const QString camera_id =
        QString::fromStdString(runtime_manager_->session_profile().selected_yolo_camera);
    if (const auto it = tiles_.find(camera_id); it != tiles_.end()) {
      it->second->ClearYoloResult();
    }
  }
  OnStateChanged(runtime_manager_->state());
}

void MainWindow::OnYoloResult(rkstudio::vision::YoloResult result) {
  if (runtime_manager_->state() == rkstudio::AppState::kPreviewing) {
    const QString camera_id = QString::fromStdString(result.camera_id);
    if (const auto it = tiles_.find(camera_id); it != tiles_.end()) {
      it->second->SetYoloResult(result);
    }
  }

  if (!result.ok) {
    AppendLog(QString("[yolo] %1 error: %2")
                  .arg(QString::fromStdString(result.camera_id))
                  .arg(QString::fromStdString(result.error)));
  }
}

void MainWindow::ToggleMultimodal() {
  const bool enabling = !runtime_manager_->multimodal_enabled();
  std::string err;
  if (!runtime_manager_->ToggleMultimodal(enabling, &err)) {
    QMessageBox::warning(this, QStringLiteral("Multimodal Error"), QString::fromStdString(err));
    OnStateChanged(runtime_manager_->state());
    return;
  }

  if (!enabling) {
    object_map_available_ = false;
    scan_boxes_visible_ = false;
    const QString camera_id =
        QString::fromStdString(runtime_manager_->session_profile().selected_mediapipe_camera);
    if (const auto it = tiles_.find(camera_id); it != tiles_.end()) {
      it->second->ClearMultimodalResult();
      it->second->ClearObjectMap();
      it->second->SetObjectMapVisible(false);
    }
  }
  OnStateChanged(runtime_manager_->state());
}

void MainWindow::ToggleScanBoxes() {
  if (!object_map_available_) {
    scan_boxes_visible_ = false;
    OnStateChanged(runtime_manager_->state());
    return;
  }
  scan_boxes_visible_ = !scan_boxes_visible_;
  const QString camera_id =
      QString::fromStdString(runtime_manager_->session_profile().selected_mediapipe_camera);
  if (const auto it = tiles_.find(camera_id); it != tiles_.end()) {
    it->second->SetObjectMapVisible(scan_boxes_visible_);
  }
  AppendLog(scan_boxes_visible_ ? QStringLiteral("[multimodal] scan boxes shown")
                                : QStringLiteral("[multimodal] scan boxes hidden"));
  OnStateChanged(runtime_manager_->state());
}

void MainWindow::ToggleOverlayRecording() {
  const bool starting = !runtime_manager_->overlay_recording();
  std::string err;
  if (!runtime_manager_->ToggleOverlayRecording(&err)) {
    QMessageBox::warning(this, QStringLiteral("Overlay Recording Error"), QString::fromStdString(err));
    OnStateChanged(runtime_manager_->state());
    return;
  }
  AppendLog(starting ? QStringLiteral("[overlay] recording started")
                     : QStringLiteral("[overlay] recording stopped"));
  OnStateChanged(runtime_manager_->state());
}

void MainWindow::ScanTableObjects() {
  std::string err;
  if (!runtime_manager_->ScanMultimodalObjectMap(&err)) {
    QMessageBox::warning(this, QStringLiteral("Object Map Error"), QString::fromStdString(err));
    OnStateChanged(runtime_manager_->state());
    return;
  }
  object_map_available_ = false;
  scan_boxes_visible_ = false;
  const QString camera_id =
      QString::fromStdString(runtime_manager_->session_profile().selected_mediapipe_camera);
  if (const auto it = tiles_.find(camera_id); it != tiles_.end()) {
    it->second->SetObjectMapVisible(false);
  }
  multimodal_result_label_->setText(QStringLiteral("Object map: scanning..."));
  AppendLog(QStringLiteral("[multimodal] mapping table objects"));
  OnStateChanged(runtime_manager_->state());
}

void MainWindow::OnMultimodalResult(rkstudio::vision::MultimodalResult result) {
  multimodal_result_label_->setText(FormatMultimodalResult(result));

  const QString camera_id =
      QString::fromStdString(runtime_manager_->session_profile().selected_mediapipe_camera);
  if (const auto it = tiles_.find(camera_id); it != tiles_.end()) {
    if (runtime_manager_->state() == rkstudio::AppState::kPreviewing &&
        result.status == "ok" &&
        result.target.has_value()) {
      it->second->SetMultimodalResult(result);
    } else {
      it->second->ClearMultimodalResult();
    }
  }

  AppendLog(QString("[multimodal] %1: %2")
                .arg(QString::fromStdString(result.status))
                .arg(QString::fromStdString(result.summary)));
}

void MainWindow::OnObjectMapReady(rkstudio::vision::MultimodalObjectMap object_map) {
  multimodal_result_label_->setText(FormatObjectMap(object_map));
  object_map_available_ = !object_map.objects.empty();
  scan_boxes_visible_ = false;

  const QString camera_id = QString::fromStdString(object_map.camera_id);
  if (const auto it = tiles_.find(camera_id); it != tiles_.end()) {
    it->second->SetObjectMap(object_map);
    it->second->SetObjectMapVisible(false);
  }

  AppendLog(QString("[multimodal] object map: %1 item(s)")
                .arg(static_cast<int>(object_map.objects.size())));
  OnStateChanged(runtime_manager_->state());
}

}  // namespace rkstudio::ui
