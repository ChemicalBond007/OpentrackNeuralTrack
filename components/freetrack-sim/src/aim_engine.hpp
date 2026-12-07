#pragma once

#include "freetrack_protocol.hpp"
#include <QPointF>
#include <QQuaternion>
#include <QVector3D>
#include <deque>
#include <random>
#include <vector>

struct Camera {
    QVector3D eye;
    QQuaternion rotation;
    QVector3D forward() const { return rotation.rotatedVector({0, 0, -1}); }
};
Camera cameraFor(const Pose& pose, const Pose& center = {}, const Pose& signs = {1,1,1,1,1,1},
                 double scale = 1);

struct Target { QVector3D position; float radius; };
enum class Drill { Calibration, Flick, Moving };
enum class MarkerMode { IR, Lock };
struct MarkerSettings {
    MarkerMode mode = MarkerMode::IR;
    double yaw = 26, pitch = 12;          // Degrees to either side of center.
    double yawPeriod = 6.6, pitchPeriod = 3.9;
    double diameter = 4.7;                // Degrees at the neutral seat.
    int lockMs = 500;
};
double lockHalfSlope(); // Half of the 4° box, expressed on the projection plane.
struct Score {
    int hits = 0, attempts = 0, acquireMs = 0;
    double error = 0, overshoot = 0, tracked = 0, elapsed = 0, integratedError = 0;
};

class AimEngine {
public:
    void reset(Drill mode, double now);
    void update(const Camera& camera, double now, bool live);
    void trigger(const Camera& camera, double now);
    const std::vector<Target>& targets() const { return targets_; }
    bool moving() const { return mode == Drill::Moving; }
    void clearSweep() { previousMarker.reset(); }
    bool lockWindowOpen() const { return lockStarted.has_value(); }
    void cancelLock();
    MarkerSettings marker;
    std::optional<size_t> aimed;
    Score score;
    bool dwell = false;
    int dwellMs = 500, cone = 35;
    double progress = 0, feedbackUntil = 0;
    bool lastHit = false;
private:
    void spawn(double now);
    void evaluate(const Camera& camera, QVector3D lockPoint);
    void record(double now, bool hit);
    Drill mode = Drill::Calibration;
    std::vector<Target> targets_;
    std::mt19937 random{std::random_device{}()};
    std::optional<size_t> holding, latched;
    std::optional<QPointF> previousMarker;
    std::optional<double> lockStarted;
    QVector3D previousLockPoint;
    double previousLockTime = 0;
    double motionTime = 0;
    double since = 0, start = 0, last = 0, currentError = 0, peak = 0;
    QVector3D approach;
    int currentAcquire = -1;
};

struct TimedPose { double time; PoseSample sample; };
class History {
public:
    void add(double now, const PoseSample& sample);
    void clear() { rows.clear(); }
    std::pair<Pose, Pose> stability(double now) const;
    std::deque<TimedPose> rows;
};
