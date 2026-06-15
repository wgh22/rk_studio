#pragma once

#include <map>

#include <QLabel>
#include <QLineEdit>
#include <QMainWindow>
#include <QPlainTextEdit>
#include <QPushButton>

#include "rk_studio/runtime/runtime_manager.h"
#include "rk_studio/ui/preview_tile_widget.h"

namespace rkstudio::ui {

class MainWindow : public QMainWindow {
  Q_OBJECT

 public:
  explicit MainWindow(QWidget* parent = nullptr);
  ~MainWindow() override;

 private slots:
  void LoadConfigFiles();
  void TogglePreview();
  void ToggleRecording();
  void ToggleRtsp();
  void ToggleResultPublishing();
  void ToggleEntityRegistration();
  void ToggleMediapipe();
  void ToggleYolo();
  void ToggleMultimodal();
  void ToggleOverlayRecording();
  void ToggleScanBoxes();
  void ScanTableObjects();
  void OnStateChanged(rkstudio::AppState state);
  void OnTelemetryObserved(rkstudio::TelemetryEvent event);
  void OnPreviewFailure(QString camera_id, QString reason, bool fatal);
  void OnTileRebound(QString camera_id, WId window_id);
  void OnMediapipeResult(rkstudio::vision::MediapipeResult result);
  void OnYoloResult(rkstudio::vision::YoloResult result);
  void OnMultimodalResult(rkstudio::vision::MultimodalResult result);
  void OnObjectMapReady(rkstudio::vision::MultimodalObjectMap object_map);

 private:
  void BuildUi();
  void RebuildTiles();
  void SetStatus(const QString& text);
  void AppendLog(const QString& line);

  runtime::RuntimeManager* runtime_manager_ = nullptr;
  QString board_config_path_;
  QString profile_path_;

  QWidget* central_ = nullptr;
  QWidget* grid_container_ = nullptr;
  QLabel* state_label_ = nullptr;
  QLabel* summary_label_ = nullptr;
  QPushButton* preview_button_ = nullptr;
  QPushButton* record_button_ = nullptr;
  QPushButton* rtsp_button_ = nullptr;
  QPushButton* entity_registry_button_ = nullptr;
  QPushButton* result_publish_button_ = nullptr;
  QPushButton* mediapipe_toggle_button_ = nullptr;
  QPushButton* yolo_toggle_button_ = nullptr;
  QPushButton* multimodal_toggle_button_ = nullptr;
  QPushButton* overlay_record_button_ = nullptr;
  QPushButton* scan_boxes_toggle_button_ = nullptr;
  QPushButton* object_map_scan_button_ = nullptr;
  QLineEdit* multimodal_prompt_edit_ = nullptr;
  QLabel* multimodal_result_label_ = nullptr;
  QPlainTextEdit* log_view_ = nullptr;
  std::map<QString, PreviewTileWidget*> tiles_;
  int telemetry_ok_skip_counter_ = 0;
  bool object_map_available_ = false;
  bool scan_boxes_visible_ = false;
};

}  // namespace rkstudio::ui
