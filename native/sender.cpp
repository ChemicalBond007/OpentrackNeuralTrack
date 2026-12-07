// SPDX-License-Identifier: ISC
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>

#include "api/plugin-api.hpp"
#include "compat/check-visible.hpp"

#include <QApplication>
#include <QCloseEvent>
#include <QFormLayout>
#include <QFrame>
#include <QHostAddress>
#include <QIcon>
#include <QImage>
#include <QLabel>
#include <QPixmap>
#include <QLibrary>
#include <QLineEdit>
#include <QMenu>
#include <QMessageBox>
#include <QNetworkInterface>
#include <QProgressBar>
#include <QPushButton>
#include <QSessionManager>
#include <QSettings>
#include <QSpinBox>
#include <QSystemTrayIcon>
#include <QThread>
#include <QTimer>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <exception>
#include <memory>
#include <optional>
#include <utility>

class Sender final : public QWidget
{
public:
    using PrepareModels = bool (*)(ITracker*, void (*)(void*), void*);

    using PoseCallback = void (*)(const double*, bool, void*);
    using SetPoseCallback = void (*)(ITracker*, PoseCallback, void*);

    Sender(ITracker* (*make_tracker)(), ITrackerDialog* (*make_dialog)(), PrepareModels prepare_models,
           SetPoseCallback set_pose_callback, const QString& base)
        : make_tracker(make_tracker), make_dialog(make_dialog), prepare_models(prepare_models),
          set_pose_callback(set_pose_callback), settings(base + "/sender.ini", QSettings::IniFormat)
    {
        setWindowTitle("NeuralTrack UDP Sender");
        auto* layout = new QVBoxLayout(this);
        auto* form = new QFormLayout;
        form->addRow("UDP address", &address);
        form->addRow("UDP port", &port);
        layout->addLayout(form);
        address.setText(settings.value("address", "127.0.0.1").toString());
        port.setRange(1, 65535);
        port.setValue(settings.value("port", 4242).toInt());
        auto* controls = new QHBoxLayout;
        controls->addWidget(&toggle);
        controls->addWidget(&tuning);
        controls->addStretch();
        layout->addLayout(controls);
        preview.setMinimumSize(480, 270);
        preview.setStyleSheet("background: black");
        layout->addWidget(&preview, 1);
        layout->addWidget(&status);
        progress.setRange(0, 0);
        progress.setAccessibleName("Model preparation progress");
        progress.hide();
        layout->addWidget(&progress);
        resize(960, 640);
        timer.setInterval(250);
        connect(&toggle, &QPushButton::clicked, this, [this] { tracker ? stop() : start(); });
        connect(&tuning, &QPushButton::clicked, this, [this] {
            if (!dialog)
            {
                dialog.reset(this->make_dialog());
                if (tracker)
                    dialog->register_tracker(tracker.get());
            }
            dialog->show();
            dialog->raise();
            dialog->activateWindow();
        });
        connect(&timer, &QTimer::timeout, this, &Sender::refresh_udp_status);
        auto* open = tray_menu.addAction("Show");
        tray_menu.setDefaultAction(open);
        connect(open, &QAction::triggered, this, &Sender::show_window);
        tray_toggle = tray_menu.addAction("Start");
        connect(tray_toggle, &QAction::triggered, this, [this] {
            if (startup)
                return;
            if (tracker)
                stop();
            else
            {
                show_window();
                start();
            }
        });
        tray_menu.addSeparator();
        connect(tray_menu.addAction("Exit"), &QAction::triggered, this, [this] {
            if (startup)
            {
                show_window();
                close(); // Keep the model preparation confirmation.
            }
            else
            {
                quit_requested = true;
                close();
            }
        });
        tray.setIcon(QApplication::windowIcon());
        tray.setContextMenu(&tray_menu);
        connect(&tray, &QSystemTrayIcon::activated, this, [this](auto reason) {
            if (reason == QSystemTrayIcon::Trigger || reason == QSystemTrayIcon::DoubleClick)
                show_window();
        });
        if (!tray.icon().isNull())
            tray.show(); // Qt can register the icon if Explorer starts later.
        set_status("Ready");
        connect(qApp, &QGuiApplication::commitDataRequest, this, [this](QSessionManager&) {
            quit_requested = true;
            if (startup)
                startup->requestInterruption();
            QApplication::quit();
        });
    }

    ~Sender() override
    {
        if (startup)
        {
            startup->requestInterruption();
            startup->wait();
        }
        stop();
    }

protected:
    void showEvent(QShowEvent* event) override
    {
        QWidget::showEvent(event);
        sync_preview_visibility();
    }

    void hideEvent(QHideEvent* event) override
    {
        QWidget::hideEvent(event);
        sync_preview_visibility();
    }

    void changeEvent(QEvent* event) override
    {
        QWidget::changeEvent(event);
        if (event->type() == QEvent::WindowStateChange)
            sync_preview_visibility();
    }

    void closeEvent(QCloseEvent* event) override
    {
        if (startup)
        {
            event->ignore();
            if (close_pending || close_prompt)
                return;
            close_prompt = new QMessageBox(QMessageBox::Question, "Close NeuralTrack?",
                "Stop model preparation and close NeuralTrack? Any active compile will be cancelled.",
                QMessageBox::Yes | QMessageBox::No, this);
            close_prompt->setDefaultButton(QMessageBox::No);
            close_prompt->setEscapeButton(QMessageBox::No);
            close_prompt->setAttribute(Qt::WA_DeleteOnClose);
            connect(close_prompt, &QMessageBox::finished, this, [this](int answer) {
                close_prompt = nullptr;
                if (answer == QMessageBox::Yes)
                {
                    close_pending = true;
                    quit_requested = true;
                    set_status("Cancelling model preparation...");
                    startup->requestInterruption();
                }
                // The worker may have finished while the confirmation was open.
                if (startup_finished)
                    finish_start();
            });
            close_prompt->open();
            return;
        }
        if (!quit_requested && tracker && tray.isVisible() && QSystemTrayIcon::isSystemTrayAvailable())
        {
            event->ignore();
            if (dialog)
                dialog->hide();
            hide();
            if (!tray_notified)
            {
                tray_notified = true;
                tray.showMessage("NeuralTrack UDP Sender",
                    "Tracking continues in the background. Use the tray icon to show or exit.");
            }
            return;
        }

        if (dialog)
            dialog->hide();
        tray.hide();
        stop();
        QWidget::closeEvent(event);
        QApplication::quit();
    }

private:
    void sync_preview_visibility()
    {
        force_is_visible(isVisible() && !isMinimized());
    }

    void show_window()
    {
        if (isMinimized())
            showNormal();
        else
            show();
        raise();
        activateWindow();
    }

    void set_status(const QString& text, const QString& tray_status = {})
    {
        if (status.text() != text)
            status.setText(text);
        const auto tooltip = QStringLiteral("NeuralTrack UDP Sender\n") +
                             (tray_status.isEmpty() ? text : tray_status);
        if (tray.toolTip() != tooltip)
            tray.setToolTip(tooltip);
    }

    // Open and bind before tracking starts. Nonblocking sends cannot hold up capture.
    int open_socket()
    {
        const bool ipv6 = destination.protocol() == QAbstractSocket::IPv6Protocol;
        if (ipv6)
        {
            sockaddr_in6 addr{};
            addr.sin6_family = AF_INET6;
            addr.sin6_port = htons(quint16(port.value()));
            const auto bytes = destination.toIPv6Address();
            std::memcpy(&addr.sin6_addr, bytes.c, sizeof(bytes.c));
            const auto scope = destination.scopeId();
            if (!scope.isEmpty())
            {
                bool numeric;
                addr.sin6_scope_id = scope.toUInt(&numeric);
                if (!numeric)
                {
                    const int index = QNetworkInterface::interfaceIndexFromName(scope);
                    if (index <= 0)
                        return WSAEINVAL;
                    addr.sin6_scope_id = index;
                }
            }
            std::memcpy(&peer, &addr, sizeof(addr));
            peer_size = sizeof(addr);
        }
        else
        {
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = htons(quint16(port.value()));
            addr.sin_addr.s_addr = htonl(destination.toIPv4Address());
            std::memcpy(&peer, &addr, sizeof(addr));
            peer_size = sizeof(addr);
        }

        socket = ::socket(ipv6 ? AF_INET6 : AF_INET, SOCK_DGRAM, IPPROTO_UDP);
        if (socket == INVALID_SOCKET)
            return WSAGetLastError();
        sockaddr_storage local{};
        local.ss_family = ipv6 ? AF_INET6 : AF_INET;
        u_long nonblocking = 1;
        if (::bind(socket, reinterpret_cast<const sockaddr*>(&local), peer_size) == 0 &&
            ioctlsocket(socket, FIONBIO, &nonblocking) == 0)
            return 0;

        const int error = WSAGetLastError();
        closesocket(std::exchange(socket, INVALID_SOCKET));
        return error;
    }

    void start()
    {
        if (!destination.setAddress(address.text().trimmed()) || destination.isNull())
        {
            set_status("Enter a numeric IPv4 or IPv6 destination.");
            return;
        }
        if (const int error = open_socket())
        {
            set_status(QString("Cannot open UDP socket (Winsock error %1).").arg(error));
            return;
        }
        toggle.setEnabled(false);
        tray_toggle->setEnabled(false);
        tuning.setEnabled(false);
        address.setEnabled(false);
        port.setEnabled(false);
        if (dialog)
            dialog->hide();
        set_status("Preparing tracking models...");
        progress.show();
        startup_finished = false;
        tracker.reset(make_tracker());
        // Only model preparation runs off-thread. The tracker, camera startup,
        // and preview widgets stay owned by the GUI thread.
        startup.reset(QThread::create([this] {
            try
            {
                if (!prepare_models(tracker.get(), [](void* context) {
                    auto* self = static_cast<Sender*>(context);
                    QMetaObject::invokeMethod(self, [self] {
                        if (self->startup && !self->close_pending)
                            self->set_status("Compiling the pose model for the NPU. This may take several minutes.");
                    }, Qt::QueuedConnection);
                }, this))
                    startup_error = "Couldn't initialize the model.";
            }
            catch (const std::exception& error)
            {
                startup_error = QString::fromUtf8(error.what());
            }
            catch (...)
            {
                startup_error = "Model preparation failed.";
            }
        }));
        connect(startup.get(), &QThread::finished, this, [this] {
            startup_finished = true;
            if (!close_prompt)
                finish_start();
        }, Qt::QueuedConnection);
        startup->start();
    }

    void finish_start()
    {
        startup->wait();
        startup.reset();
        progress.hide();
        if (close_pending)
        {
            close();
            return;
        }
        const auto preparation_error = std::exchange(startup_error, {});
        toggle.setEnabled(true);
        tuning.setEnabled(true);
        if (!preparation_error.isEmpty())
        {
            stop();
            set_status(preparation_error);
            return;
        }
        set_status("Opening camera...");
        set_pose_callback(tracker.get(), [](const double* data, bool valid, void* context) {
            static_cast<Sender*>(context)->send_pose(data, valid);
        }, this);
        const auto result = tracker->start_tracker(&preview);
        if (!result.is_ok())
        {
            stop();
            set_status(result.error + " Open Tracker settings to check the camera.");
            return;
        }
        if (dialog)
            dialog->register_tracker(tracker.get());
        address.setEnabled(false);
        port.setEnabled(false);
        settings.setValue("address", destination.toString());
        settings.setValue("port", port.value());
        settings.sync();
        toggle.setText("Stop");
        tray_toggle->setText("Stop");
        tray_toggle->setEnabled(true);
        refresh_udp_status();
        timer.start();
    }

    void stop()
    {
        timer.stop();
        if (dialog && tracker)
            dialog->unregister_tracker();
        if (tracker)
            set_pose_callback(tracker.get(), nullptr, nullptr);
        tracker.reset();
        if (socket != INVALID_SOCKET)
            closesocket(std::exchange(socket, INVALID_SOCKET));
        last.reset();
        packets = 0;
        udp_state = waiting;
        address.setEnabled(true);
        port.setEnabled(true);
        toggle.setText("Start");
        tray_toggle->setText("Start");
        tray_toggle->setEnabled(true);
        set_status("Stopped");
    }

    void send_pose(const double* data, bool valid)
    {
        static_assert(sizeof(double) == 8 && std::endian::native == std::endian::little);
        std::array<double, 6> pose;
        if (!valid || !std::all_of(data, data + pose.size(), [](double v) { return std::isfinite(v); }))
        {
            last.reset();
            udp_state.store(waiting, std::memory_order_release);
            return;
        }
        std::copy_n(data, pose.size(), pose.begin());
        if (last == pose)
        {
            udp_state.store(sending, std::memory_order_release);
            return;
        }
        constexpr int size = sizeof(pose);
        if (::sendto(socket, reinterpret_cast<const char*>(pose.data()), size, 0,
                     reinterpret_cast<const sockaddr*>(&peer), peer_size) != size)
        {
            udp_state.store(WSAGetLastError(), std::memory_order_release);
            return;
        }
        last = pose;
        packets.fetch_add(1, std::memory_order_relaxed);
        udp_state.store(sending, std::memory_order_release);
    }

    void refresh_udp_status()
    {
        const int state = udp_state.load(std::memory_order_acquire);
        if (state == waiting)
            set_status("Waiting for a tracked face...");
        else if (state == sending)
            set_status(QString("UDP → %1:%2  |  %3 packets sent").arg(destination.toString())
                       .arg(port.value()).arg(packets.load(std::memory_order_relaxed)), "Tracking");
        else
            set_status(QString("UDP send failed (Winsock error %1).").arg(state));
    }

    ITracker* (*make_tracker)();
    ITrackerDialog* (*make_dialog)();
    PrepareModels prepare_models;
    SetPoseCallback set_pose_callback;
    QSettings settings;
    QLineEdit address;
    QSpinBox port;
    QPushButton toggle{"Start"};
    QPushButton tuning{"Tracker settings"};
    QFrame preview;
    QLabel status{"Ready"};
    QProgressBar progress;
    QTimer timer;
    QMenu tray_menu;
    QSystemTrayIcon tray;
    QAction* tray_toggle = nullptr;
    SOCKET socket = INVALID_SOCKET;
    sockaddr_storage peer{};
    int peer_size = 0;
    QHostAddress destination;
    std::unique_ptr<ITracker> tracker;
    std::unique_ptr<ITrackerDialog> dialog;
    std::optional<std::array<double, 6>> last;
    enum { waiting = 0, sending = -1 };
    std::atomic<quint64> packets{0};
    std::atomic<int> udp_state{waiting};
    bool tray_notified = false;
    bool quit_requested = false;
    QString startup_error;
    bool close_pending = false;
    bool startup_finished = false;
    QMessageBox* close_prompt = nullptr;
    std::unique_ptr<QThread> startup;
};

static QIcon load_app_icon()
{
    QIcon icon;
#ifdef _WIN32
    HINSTANCE instance = GetModuleHandleW(nullptr);
    for (int size : {16, 24, 32, 48, 64, 128, 256})
    {
        if (auto handle = static_cast<HICON>(LoadImageW(
                instance, MAKEINTRESOURCEW(1), IMAGE_ICON, size, size, LR_DEFAULTCOLOR)))
        {
            const QImage image = QImage::fromHICON(handle);
            DestroyIcon(handle);
            if (!image.isNull())
                icon.addPixmap(QPixmap::fromImage(image));
        }
    }
#endif
    return icon;
}

int main(int argc, char** argv)
{
    QApplication app(argc, argv);
    app.setQuitOnLastWindowClosed(false);
    WSADATA winsock;
    if (const int error = WSAStartup(MAKEWORD(2, 2), &winsock))
    {
        QMessageBox::critical(nullptr, "NeuralTrack UDP Sender", QString("Winsock startup failed (%1).").arg(error));
        return 1;
    }
    struct WinsockCleanup { ~WinsockCleanup() { WSACleanup(); } } cleanup;
    if (const QIcon icon = load_app_icon(); !icon.isNull())
        app.setWindowIcon(icon);
    const auto base = app.applicationDirPath();
    QLibrary camera(base + "/modules/opentrack-video-opencv.dll");
    camera.setLoadHints(QLibrary::PreventUnloadHint);
    QLibrary tracker(base + "/modules/opentrack-tracker-neuralnet.dll");
    auto make_tracker = reinterpret_cast<ITracker*(*)()>(tracker.resolve("GetConstructor"));
    auto make_dialog = reinterpret_cast<ITrackerDialog*(*)()>(tracker.resolve("GetDialog"));
    auto prepare_models = reinterpret_cast<Sender::PrepareModels>(tracker.resolve("PrepareNeuralNetModels"));
    auto set_pose_callback = reinterpret_cast<Sender::SetPoseCallback>(tracker.resolve("SetNeuralNetPoseCallback"));
    if (!camera.load() || !make_tracker || !make_dialog || !prepare_models || !set_pose_callback)
    {
        QMessageBox::critical(nullptr, "NeuralTrack UDP Sender",
                              !camera.isLoaded() ? camera.errorString() : tracker.errorString());
        return 1;
    }
    Sender sender(make_tracker, make_dialog, prepare_models, set_pose_callback, base);
    sender.show();
    return app.exec();
}
