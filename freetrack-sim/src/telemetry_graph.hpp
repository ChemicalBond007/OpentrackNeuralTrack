#pragma once

#include "aim_engine.hpp"
#include <QWidget>

inline constexpr const char* axisNames[]{"Yaw","Pitch","Roll","X","Y","Z"};
class TelemetryGraph : public QWidget {
public:
    explicit TelemetryGraph(const History& buffer) : history(buffer) { setMinimumHeight(110); }
    bool angles = true, raw = true;
    double now = 0;
protected:
    void paintEvent(QPaintEvent*) override;
private:
    const History& history;
};
