#pragma once

#include <QString>
#include <array>
#include <cstdint>
#include <memory>
#include <optional>

// Wire layout: external/opentrack/freetrackclient/fttypes.h.
struct FTData {
    uint32_t id;
    int32_t width, height;
    float yaw, pitch, roll, x, y, z;
    float rawYaw, rawPitch, rawRoll, rawX, rawY, rawZ;
    float points[8];
};
struct FTHeap {
    FTData data;
    int32_t gameId;
    uint8_t table[8];
    int32_t gameId2;
};

// Degrees: yaw left, pitch up, roll left. Millimeters: right, up, forward.
using Pose = std::array<double, 6>;
struct PoseSample {
    uint32_t id;
    Pose mapped;
    std::optional<Pose> raw;
};
std::optional<PoseSample> decode(const FTData& data);

enum class Input { Shared, FreeTrackDll, TrackIRDll, Mouse };
struct Reading {
    QString status;
    std::optional<PoseSample> sample; // Present only for a new valid sample.
    bool live = false;
    double hz = 0;
};
class Receiver {
public:
    explicit Receiver(QString mapping = "FT_SharedMem", QString mutex = "FT_Mutext");
    ~Receiver();
    void select(Input mode, uintptr_t window = 0);
    Reading poll(double now, const Pose& mouse = {});
private:
    struct State;
    std::unique_ptr<State> state;
};
