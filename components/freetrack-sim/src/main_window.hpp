#pragma once

#include "scene_viewport.hpp"
#include "telemetry_graph.hpp"
#include <QElapsedTimer>
#include <QMainWindow>
#include <QSet>
#include <QTimer>

class QComboBox;
class QLabel;
class QTableWidget;
class MainWindow : public QMainWindow {
public:
    explicit MainWindow(QString mapping = "FT_SharedMem", QString mutex = "FT_Mutext");
protected:
    bool eventFilter(QObject*, QEvent*) override;
private:
    double now() const { return clock.nsecsElapsed()*1e-9; }
    void tick();
    void center();
    void align();
    AimEngine engine;
    History history;
    Receiver receiver;
    SceneViewport* scene;
    TelemetryGraph* graph;
    QComboBox *source, *drill, *view;
    QLabel *status, *score;
    QTableWidget* telemetry;
    std::optional<PoseSample> latest;
    std::optional<Pose> rawCenter;
    Pose zero{}, simulation{}, signs{1,1,1,1,1,1};
    bool correctTrackerAxes = true;
    double scale = 1, previous = 0, lastUi = -.2;
    bool live = false;
    QSet<int> held;
    QElapsedTimer clock;
    QTimer timer;
};
