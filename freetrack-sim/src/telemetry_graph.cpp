#include "telemetry_graph.hpp"
#include <QPainter>
#include <QPainterPath>
#include <algorithm>
#include <cmath>

void TelemetryGraph::paintEvent(QPaintEvent*)
{
    const QRect plot = rect().adjusted(54,22,-14,-22);
    QPainter p(this);
    p.fillRect(rect(),QColor("#101d29"));
    p.setRenderHint(QPainter::Antialiasing);
    const QColor colors[]{QColor("#5ce5d1"),QColor("#ffbc74"),QColor("#9cb7ff")};
    const int base = angles ? 0 : 3;
    const auto unit = angles ? "°" : " mm";
    double extent = angles ? 5 : 15;
    for (const auto& row : history.rows) {
        if (row.time < now-5) continue;
        for (int i=base; i<base+3; ++i) {
            extent = std::max(extent,std::abs(row.sample.mapped[i]));
            if (raw && row.sample.raw) extent = std::max(extent,std::abs((*row.sample.raw)[i]));
        }
    }
    extent = std::ceil(extent/(angles?5:10))*(angles?5:10);
    p.setPen(QColor("#345163"));
    p.drawRect(plot);
    p.drawLine(plot.left(),plot.center().y(),plot.right(),plot.center().y());
    for (int i=0;i<=5;++i) {
        const int x=plot.left()+plot.width()*i/5;
        p.setPen(QColor("#345163"));
        p.drawLine(x,plot.top(),x,plot.bottom());
        p.setPen(QColor("#a7becb"));
        p.drawText(x-12,plot.bottom()+15,i==5 ? "Now" : QString("−%1s").arg(5-i));
    }
    p.drawText(4,plot.top()+4,QString::number(extent)+unit);
    p.drawText(4,plot.center().y()+4,"0");
    p.drawText(4,plot.bottom()+4,QString::number(-extent)+unit);
    for (int axis=0;axis<3;++axis) {
        p.setPen(colors[axis]);
        p.drawText(plot.left()+axis*58,16,axisNames[base+axis]);
    }
    p.setPen(QColor("#a7becb"));
    p.drawText(plot.left()+190,16,raw ? "Mapped solid  /  Raw dashed" : "Mapped solid");
    p.setClipRect(plot);
    for (int axis=0;axis<3;++axis)
        for (int channel=0;channel<(raw ? 2:1);++channel) {
            QPainterPath line;
            bool connected=false;
            double previous=0;
            for (const auto& row : history.rows) {
                if (row.time<now-5 || (channel && !row.sample.raw)) { connected=false; continue; }
                const auto& pose = channel ? *row.sample.raw : row.sample.mapped;
                QPointF at(plot.right()-(now-row.time)*plot.width()/5,
                           plot.center().y()-pose[base+axis]*plot.height()/(2*extent));
                if (connected && row.time-previous < .75) line.lineTo(at);
                else line.moveTo(at);
                previous=row.time;
                connected=true;
            }
            p.setPen(QPen(colors[axis],1.3,channel?Qt::DashLine:Qt::SolidLine));
            p.drawPath(line);
        }
}
