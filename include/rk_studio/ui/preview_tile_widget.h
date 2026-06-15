#pragma once

#include <QEvent>
#include <QFrame>
#include <QLabel>
#include <QWidget>

#include "rk_studio/vision_core/vision_types.h"

namespace rkstudio::ui {

class PreviewTileWidget : public QWidget {
  Q_OBJECT

 public:
  explicit PreviewTileWidget(QString camera_id, QWidget* parent = nullptr);
  ~PreviewTileWidget() override;

  QString camera_id() const;
  WId sink_window_id();
  void SetStatusText(const QString& text);
  void SetMediapipeResult(const vision::MediapipeResult& result);
  void ClearMediapipeResult();
  void SetYoloResult(const vision::YoloResult& result);
  void ClearYoloResult();
  void SetMultimodalResult(const vision::MultimodalResult& result);
  void ClearMultimodalResult();
  void SetObjectMap(const vision::MultimodalObjectMap& object_map);
  void ClearObjectMap();
  void SetObjectMapVisible(bool visible);

 signals:
  void WindowRebound(QString camera_id, WId window_id);

 protected:
  bool eventFilter(QObject* watched, QEvent* event) override;

 private:
  void RebindSinkWindow();
  void UpdateVideoGeometry();
  void UpdateOverlayGeometry();

  QString camera_id_;
  QLabel* title_ = nullptr;
  QLabel* status_ = nullptr;
  QWidget* video_container_ = nullptr;
  QFrame* sink_host_ = nullptr;
  QWidget* overlay_ = nullptr;
  QWidget* tracked_window_ = nullptr;
};

}  // namespace rkstudio::ui
