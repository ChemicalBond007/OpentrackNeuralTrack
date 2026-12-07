#include "aim_engine.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace {
constexpr double rad = std::numbers::pi / 180;
QVector3D direction(double yaw, double pitch)
{
    yaw *= rad;
    pitch *= rad;
    return {float(-std::sin(yaw)*std::cos(pitch)), float(std::sin(pitch)),
            float(-std::cos(yaw)*std::cos(pitch))};
}
double angle(QVector3D a, QVector3D b)
{
    return std::atan2(QVector3D::crossProduct(a,b).length(), QVector3D::dotProduct(a,b)) / rad;
}
constexpr float markerDistance = 8;
std::optional<QPointF> projectedMarker(const Camera& camera, QVector3D target, float radius)
{
    const auto local = camera.rotation.conjugated().rotatedVector(target-camera.eye);
    if (local.z() >= -.035f) return {};
    return QPointF(local.x()/radius,local.y()/radius);
}

double closestToCenter(QPointF a, QPointF b)
{
    const auto segment=b-a;
    const auto length2=QPointF::dotProduct(segment,segment);
    const auto fraction=length2 > 0 ? std::clamp(-QPointF::dotProduct(a,segment)/length2,0.,1.) : 0.;
    const auto nearest=a+fraction*segment;
    return std::hypot(nearest.x(),nearest.y());
}

// The marker faces the camera, so at its depth the box is a square in
// the same plane as the marker disk.
double lockGap(QVector3D point, float radius)
{
    const double half = -point.z()*lockHalfSlope();
    return std::hypot(std::max(std::abs(double(point.x()))-half,0.),
                      std::max(std::abs(double(point.y()))-half,0.))-radius;
}

std::optional<double> firstOverlap(QVector3D a, QVector3D b, float radius, double end)
{
    // Interpolate between samples only within the visible depth and time window.
    constexpr double nearDepth = -.035;
    double lo=0, hi=end;
    if (a.z()>nearDepth && b.z()>nearDepth) return {};
    if (a.z()>nearDepth) lo=(nearDepth-a.z())/(b.z()-a.z());
    if (b.z()>nearDepth) hi=std::min(hi,(nearDepth-a.z())/(b.z()-a.z()));
    if (lo>hi) return {};
    auto gap=[&](double t){ return lockGap(a+float(t)*(b-a),radius); };
    if (gap(lo)<=0) return lo;

    // Distance to the changing square is convex along a linear segment.
    double left=lo, right=hi;
    for (int i=0;i<32;++i) {
        const double step=(right-left)/3;
        if (gap(left+step)<gap(right-step)) right-=step;
        else left+=step;
    }
    double hit=(left+right)/2;
    if (gap(hit)>0) {
        if (gap(hi)>0) return {};
        hit=hi;
    }
    for (int i=0;i<24;++i) {
        const double mid=(lo+hit)/2;
        if (gap(mid)<=0) hit=mid;
        else lo=mid;
    }
    return hit;
}
}

Camera cameraFor(const Pose& pose, const Pose& center, const Pose& signs, double scale)
{
    Pose p;
    for (size_t i = 0; i < p.size(); ++i) p[i] = (pose[i] - center[i]) * signs[i];
    auto axis = [&](int i) { return float(std::remainder(p[i], 360.0)); };
    auto translation = [&](int i) { return float(p[i] * scale / 1000); };
    auto q = QQuaternion::fromAxisAndAngle(0,1,0,axis(0)) *
             QQuaternion::fromAxisAndAngle(1,0,0,axis(1)) *
             QQuaternion::fromAxisAndAngle(0,0,1,axis(2));
    return {{translation(3),translation(4),-translation(5)}, q};
}

double lockHalfSlope() { return std::tan(2*rad); }

void AimEngine::cancelLock()
{
    if (!lockStarted) return;
    lockStarted.reset();
    progress = 0;
}

void AimEngine::reset(Drill drill, double now)
{
    cancelLock();
    mode = drill;
    score = {};
    feedbackUntil = 0;
    motionTime = 0;
    clearSweep();
    spawn(now);
    last = now;
}

void AimEngine::spawn(double now)
{
    start = now;
    currentAcquire = -1;
    approach = {};
    peak = progress = 0;
    aimed.reset();
    holding.reset();
    latched.reset();
    targets_.clear();
    if (mode == Drill::Calibration) {
        for (int yaw = -60; yaw <= 60; yaw += 15)
            for (int pitch : {-15, 0, 15})
                targets_.push_back({direction(yaw,pitch)*8, .22f});
    } else if (mode == Drill::Moving) {
        targets_.push_back({{0,0,-markerDistance},float(markerDistance*std::tan(marker.diameter*rad/2))});
    } else {
        std::uniform_real_distribution<double> uniform(0,1);
        const auto alpha = uniform(random)*2*std::numbers::pi;
        const double radius = cone * (.25 + .75*std::sqrt(uniform(random))) * rad;
        targets_.push_back({QVector3D(float(std::sin(radius)*std::cos(alpha)),
                                     float(std::sin(radius)*std::sin(alpha)),float(-std::cos(radius)))*8, .26f});
    }
}

void AimEngine::evaluate(const Camera& camera, QVector3D lockPoint)
{
    aimed.reset();
    const auto dir = camera.forward();
    double nearest = 1e9;
    currentError = 180;
    for (size_t i = 0; i < targets_.size(); ++i) {
        const auto& t = targets_[i];
        const auto offset = t.position - camera.eye;
        currentError = std::min(currentError, angle(dir,offset));
        if (moving()) {
            if (marker.mode==MarkerMode::Lock) {
                if (lockPoint.z()<=-.035f && lockGap(lockPoint,t.radius)<=0) aimed=i;
            } else if (auto point=projectedMarker(camera,t.position,t.radius);
                       point && std::hypot(point->x(),point->y())<=1) aimed=i;
            continue;
        }
        // The rings lie in a plane facing the neutral seat.
        const auto normal = t.position.normalized();
        const float denom = QVector3D::dotProduct(dir,normal);
        if (std::abs(denom) < 1e-6f) continue;
        const auto distance = QVector3D::dotProduct(offset,normal) / denom;
        if (distance <= 0 || distance >= nearest ||
            (dir*distance - offset).lengthSquared() > t.radius*t.radius) continue;
        aimed = i;
        nearest = distance;
    }
    if (aimed) currentError = angle(dir, targets_[*aimed].position - camera.eye);
}

void AimEngine::update(const Camera& camera, double now, bool live)
{
    const auto dt = std::clamp(now - last, 0.0, 0.1);
    last = now;
    if (!live) {
        cancelLock();
        aimed.reset();
        holding.reset();
        latched.reset();
        clearSweep();
        progress = 0;
        start += dt;
        return;
    }
    if (moving()) {
        motionTime+=dt;
        targets_.front().position=direction(marker.yaw*std::sin(2*std::numbers::pi*motionTime/marker.yawPeriod),
                                            marker.pitch*std::sin(2*std::numbers::pi*motionTime/marker.pitchPeriod))
                                  *markerDistance;
    }
    const bool lockMode=moving() && marker.mode==MarkerMode::Lock;
    const auto lockPoint=lockMode ? camera.rotation.conjugated().rotatedVector(
        targets_.front().position-camera.eye) : QVector3D{};
    evaluate(camera,lockPoint);
    if (aimed && currentAcquire < 0) currentAcquire = int((now-start)*1000);
    if (moving()) {
        score.elapsed += dt;
        if (aimed) score.tracked += dt;
        score.integratedError += currentError*dt;
        if (marker.mode == MarkerMode::IR) {
            const auto& target=targets_.front();
            auto point=projectedMarker(camera,target.position,target.radius);
            const bool wasInside=latched.has_value();
            // Also catch a marker crossed entirely between pose updates.
            if (!wasInside && !aimed && previousMarker && point) {
                const auto closest=closestToCenter(*previousMarker,*point);
                if (closest <= 1) {
                    currentError=std::atan2(closest*target.radius,(target.position-camera.eye).length())/rad;
                    currentAcquire=int((now-start)*1000);
                    record(now,true);
                }
            } else if (aimed && !wasInside) {
                currentAcquire=int((now-start)*1000);
                record(now,true);
            }
            latched=aimed;
            previousMarker=point;
        } else if (lockStarted) {
            const double deadline=*lockStarted+marker.lockMs/1000.;
            const double interval=now-previousLockTime;
            const double end=interval>0 ? std::clamp((deadline-previousLockTime)/interval,0.,1.) : 1.;
            auto hit=firstOverlap(previousLockPoint,lockPoint,targets_.front().radius,end);
            if (hit || now>=deadline) {
                const double eventTime=hit ? previousLockTime+*hit*interval : deadline;
                if (hit)
                    currentError=angle({0,0,-1},previousLockPoint+float(*hit)*(lockPoint-previousLockPoint));
                currentAcquire=int(std::lround((eventTime-*lockStarted)*1000));
                record(now,hit.has_value());
                cancelLock();
            } else {
                progress=(now-*lockStarted)*1000/marker.lockMs;
                previousLockPoint=lockPoint;
                previousLockTime=now;
            }
        }
        return;
    } else if (mode == Drill::Flick) {
        const auto target = (targets_.front().position-camera.eye).normalized();
        const auto dir = camera.forward();
        const auto lateral = dir - QVector3D::dotProduct(dir,target)*target;
        if (approach.isNull()) approach = lateral.normalized();
        if (QVector3D::dotProduct(approach,lateral) < 0 && currentError < 90)
            peak = std::max(peak, std::asin(std::clamp(-double(QVector3D::dotProduct(approach,lateral)),0.0,1.0))/rad);
    }
    if (aimed != latched) latched.reset();
    if (holding != aimed) { holding = aimed; since = now; }
    progress = dwell && aimed && aimed != latched ? std::min(1.0,(now-since)*1000/dwellMs) : 0;
    if (progress >= 1) {
        latched = aimed;
        trigger(camera,now);
        progress = 0;
    }
}

void AimEngine::trigger(const Camera& camera, double now)
{
    if (moving() && (marker.mode == MarkerMode::IR || lockStarted)) return;
    const auto lockPoint=moving() ? camera.rotation.conjugated().rotatedVector(
        targets_.front().position-camera.eye) : QVector3D{};
    evaluate(camera,lockPoint);
    if (moving()) {
        currentAcquire=0;
        if (!aimed && marker.lockMs > 0) {
            lockStarted=now;
            previousLockPoint=lockPoint;
            previousLockTime=now;
            feedbackUntil=0;
            return;
        }
    }
    record(now,aimed.has_value());
    if (aimed && mode == Drill::Flick) spawn(now);
}

void AimEngine::record(double now, bool hit)
{
    ++score.attempts;
    lastHit = hit;
    feedbackUntil = now + 1.4;
    score.error = currentError;
    score.overshoot = peak;
    score.acquireMs = currentAcquire >= 0 ? currentAcquire : int((now-start)*1000);
    if (hit) ++score.hits;
}

void History::add(double now, const PoseSample& sample)
{
    rows.push_back({now,sample});
    while (rows.front().time < now - 5) rows.pop_front();
}

std::pair<Pose, Pose> History::stability(double now) const
{
    Pose rms{}, spread{};
    if (rows.empty()) return {rms,spread};
    for (size_t i = 0; i < rms.size(); ++i) {
        double mean = 0, square = 0, lo = 0, hi = 0;
        size_t n = 0;
        for (auto it = rows.rbegin(); it != rows.rend() && it->time >= now-1; ++it) {
            auto v = it->sample.mapped[i]-rows.back().sample.mapped[i];
            if (i < 3) v = std::remainder(v,360.0);
            const auto delta = v-mean;
            mean += delta / ++n;
            square += delta*(v-mean);
            lo = std::min(lo,v);
            hi = std::max(hi,v);
        }
        rms[i] = n ? std::sqrt(std::max(0.0,square/n)) : 0;
        spread[i] = hi-lo;
    }
    return {rms,spread};
}
