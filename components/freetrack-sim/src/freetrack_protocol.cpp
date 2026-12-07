#include "freetrack_protocol.hpp"

#include <windows.h>
#include <QDir>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>

static_assert(sizeof(FTData) == 92 && sizeof(FTHeap) == 108);
static_assert(offsetof(FTData, yaw) == 12 && offsetof(FTData, rawYaw) == 36 &&
              offsetof(FTData, points) == 60 && offsetof(FTHeap, gameId) == 92 &&
              offsetof(FTHeap, table) == 96 && offsetof(FTHeap, gameId2) == 104);

namespace {
constexpr double deg = 180 / std::numbers::pi;
bool finite(const Pose& p)
{
    return std::all_of(p.begin(), p.end(), [](double v) { return std::isfinite(v); });
}

struct View {
    HANDLE mapping = nullptr, mutex = nullptr;
    const FTData* data = nullptr;
    ~View() { close(); }
    void close()
    {
        if (data) UnmapViewOfFile(data);
        if (mutex) CloseHandle(mutex);
        if (mapping) CloseHandle(mapping);
        mapping = mutex = nullptr;
        data = nullptr;
    }
    bool open(const QString& name, const QString& lock)
    {
        if (data) return true;
        mapping = OpenFileMappingW(FILE_MAP_READ, FALSE, reinterpret_cast<LPCWSTR>(name.utf16()));
        if (!mapping) return false;
        data = static_cast<const FTData*>(MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, sizeof(FTData)));
        if (!data) { close(); return false; }
        mutex = OpenMutexW(SYNCHRONIZE | MUTEX_MODIFY_STATE, FALSE,
                           reinterpret_cast<LPCWSTR>(lock.utf16()));
        return true;
    }
    std::optional<FTData> read() const
    {
        if (!data) return {};
        if (mutex) {
            const auto result = WaitForSingleObject(mutex, 0);
            if (result != WAIT_OBJECT_0 && result != WAIT_ABANDONED) return {};
        }
        // OpenTrack publishes fields individually and increments DataID last.
        // Check for a completed publish during the copy, even with the mutex.
        const volatile uint32_t* id = &data->id;
        const auto before = *id;
        MemoryBarrier();
        const FTData snapshot = *data;
        MemoryBarrier();
        const auto after = *id;
        if (mutex) ReleaseMutex(mutex);
        if (before != after || before != snapshot.id) return {};
        return snapshot;
    }
};

struct NPData {
    int16_t status;
    uint16_t frame;
    uint32_t checksum;
    float roll, pitch, yaw, x, y, z, padding[9];
};
static_assert(sizeof(NPData) == 68);

QString registeredPath(const wchar_t* key)
{
    wchar_t path[32768]{};
    DWORD bytes = sizeof(path);
    if (RegGetValueW(HKEY_CURRENT_USER, key, L"Path", RRF_RT_REG_SZ | RRF_RT_REG_EXPAND_SZ,
                     nullptr, path, &bytes) != ERROR_SUCCESS) return {};
    return QString::fromWCharArray(path);
}
}

std::optional<PoseSample> decode(const FTData& d)
{
    Pose mapped{d.yaw * deg, d.pitch * deg, d.roll * deg, d.x, d.y, d.z};
    Pose raw{d.rawYaw * deg, -d.rawPitch * deg, d.rawRoll * deg, d.rawX, d.rawY, d.rawZ};
    if (!finite(mapped)) return {};
    return PoseSample{d.id, mapped, finite(raw) ? std::optional(raw) : std::nullopt};
}

struct Receiver::State {
    QString mapping, mutex, details;
    View view;
    Input mode = Input::Shared;
    HWND window = nullptr;
    HMODULE dll = nullptr;
    bool started = false;
    using Call = int (WINAPI*)();
    using FTGet = BOOL (WINAPI*)(FTData*);
    using NPGet = int (WINAPI*)(NPData*);
    FTGet ft = nullptr;
    NPGet np = nullptr;
    double retry = 0, changed = 0, rateAt = 0, hz = 0;
    std::optional<uint32_t> last;
    uint32_t frames = 0, mouseId = 0;
    bool live = false;

    ~State() { unload(); }
    template<class T> T function(const char* name) const
    {
        return reinterpret_cast<T>(GetProcAddress(dll, name));
    }
    void unload()
    {
        if (dll) {
            if (started) {
                if (auto stop = function<Call>("NP_StopDataTransmission")) stop();
                if (auto unreg = function<Call>("NP_UnregisterWindowHandle")) unreg();
            }
            FreeLibrary(dll);
        }
        started = false;
        dll = nullptr;
        ft = nullptr;
        np = nullptr;
    }
    bool load()
    {
        const bool isFt = mode == Input::FreeTrackDll;
        auto path = registeredPath(isFt ? L"Software\\Freetrack\\FreetrackClient" :
            L"Software\\NaturalPoint\\NATURALPOINT\\NPClient Location");
        if (!QDir::isAbsolutePath(path)) {
            details = "No registered DLL path. Start OpenTrack with the selected interface enabled.";
            return false;
        }
        path = QDir::toNativeSeparators(QDir(path).absoluteFilePath(
            isFt ? "freetrackclient64.dll" : "NPClient64.dll"));
        dll = LoadLibraryExW(reinterpret_cast<LPCWSTR>(path.utf16()), nullptr,
                              LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        if (!dll) {
            details = QString("Could not load DLL (Windows error %1).").arg(GetLastError());
            return false;
        }
        if (isFt) {
            using String = const char* (WINAPI*)();
            ft = function<FTGet>("FTGetData");
            auto provider = function<String>("FTProvider");
            auto version = function<String>("FTGetDllVersion");
            if (ft && provider && version) {
                details = QString("%1 %2").arg(QString::fromLatin1(provider()), QString::fromLatin1(version()));
                return true;
            }
        } else {
            auto query = function<int (WINAPI*)(uint16_t*)>("NP_QueryVersion");
            struct Signature { char dll[200], app[200]; };
            auto signature = function<int (WINAPI*)(Signature*)>("NP_GetSignature");
            auto regWindow = function<int (WINAPI*)(HWND)>("NP_RegisterWindowHandle");
            auto profile = function<int (WINAPI*)(uint16_t)>("NP_RegisterProgramProfileID");
            auto request = function<int (WINAPI*)(uint16_t)>("NP_RequestData");
            auto start = function<Call>("NP_StartDataTransmission");
            np = function<NPGet>("NP_GetData");
            uint16_t version = 0;
            Signature sig{};
            if (query && signature && regWindow && profile && request && start && np &&
                query(&version) == 0 && signature(&sig) == 0 && regWindow(window) == 0) {
                // OpenTrack's neutral profile (0) does not request encrypted game packets.
                if (profile(0) == 0 && request(0x77) == 0 && start() == 0) {
                    started = true;
                    details = QString("NPClient %1").arg(version, 4, 16, QChar('0'));
                    return true;
                }
                if (auto unreg = function<Call>("NP_UnregisterWindowHandle")) unreg();
            }
        }
        unload();
        details = "DLL exports or handshake failed.";
        return false;
    }
};

Receiver::Receiver(QString mapping, QString mutex) : state(std::make_unique<State>())
{
    state->mapping = std::move(mapping);
    state->mutex = std::move(mutex);
}
Receiver::~Receiver() = default;

void Receiver::select(Input mode, uintptr_t window)
{
    auto next = std::make_unique<State>();
    next->mapping = state->mapping;
    next->mutex = state->mutex;
    next->mode = mode;
    next->window = reinterpret_cast<HWND>(window);
    state = std::move(next);
}

Reading Receiver::poll(double now, const Pose& mouse)
{
    auto& s = *state;
    std::optional<PoseSample> sample;
    QString source = "FreeTrack shared memory";
    if (s.mode == Input::Mouse) {
        source = "Mouse simulation";
        sample = PoseSample{++s.mouseId, mouse, {}};
    } else {
        if (now >= s.retry && (!s.view.data || (s.mode != Input::Shared && !s.dll))) {
            s.retry = now + 0.25;
            // Open before calling DLLs: these DLLs can create and retain a mapping.
            if (s.view.open(s.mapping, s.mutex) && s.mode != Input::Shared && !s.dll)
                s.load();
        }
        if (s.mode != Input::Shared && !s.dll && !s.details.isEmpty())
            return {s.details, {}, false, 0};
        if (auto frame = s.view.read(); frame && frame->width > 0 && frame->height > 0) {
            sample = decode(*frame);
            if (sample && s.ft && (!s.last || *s.last != sample->id)) {
                FTData d{};
                if (!s.ft(&d) || d.width <= 0 || d.height <= 0) sample.reset();
                else if (auto out = decode(d)) {
                    sample->mapped = out->mapped;
                    sample->raw = out->raw;
                } else sample.reset();
            }
            if (sample && s.np && (!s.last || *s.last != sample->id)) {
                NPData d{};
                const auto result = s.np(&d);
                // OpenTrack returns 1 for a valid centered (all-zero) pose.
                if (result != 0 && !(result == 1 && d.status == 1)) sample.reset();
                else {
                    constexpr double r = 180.0 / 16383, t = 500.0 / 16383;
                    sample->mapped = {d.yaw*r, d.pitch*r, d.roll*r, d.x*t, d.y*t, d.z*t};
                    sample->raw.reset();
                    if (!finite(sample->mapped)) sample.reset();
                }
            }
        }
        if (!s.details.isEmpty()) source = s.details;
    }

    if (sample) {
        if (!s.last) {
            s.last = sample->id;
            s.changed = s.rateAt = now;
            if (s.mode != Input::Mouse) sample.reset(); // Require evidence of publishing.
            else s.live = true;
        } else if (*s.last != sample->id) {
            const uint32_t delta = sample->id - *s.last;
            s.frames += delta <= 4096 ? delta : 1; // Counter reset or wrap.
            s.last = sample->id;
            s.changed = now;
            s.live = true;
            if (now - s.rateAt >= 0.5) {
                s.hz = s.frames / (now - s.rateAt);
                s.rateAt = now;
                s.frames = 0;
            }
        } else sample.reset();
    }
    if (s.last && now - s.changed >= 0.75) {
        s.live = false;
        s.last.reset();
        s.hz = 0;
        s.frames = 0;
        if (s.mode == Input::Shared) s.view.close();
    }
    return {s.live ? source : "Waiting for pose updates: " + source, sample, s.live, s.hz};
}
