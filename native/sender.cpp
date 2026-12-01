// SPDX-License-Identifier: ISC
#include "api/plugin-api.hpp"

#include <QApplication>
#include <QCloseEvent>
#include <QFormLayout>
#include <QFrame>
#include <QHostAddress>
#include <QLabel>
#include <QLibrary>
#include <QLineEdit>
#include <QMessageBox>
#include <QProgressBar>
#include <QPushButton>
#include <QSettings>
#include <QSpinBox>
#include <QThread>
#include <QTimer>
#include <QUdpSocket>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <exception>
#include <memory>
#include <optional>
#include <utility>

class Sender final : public QWidget
{
public:
    using PrepareModels = bool (*)(ITracker*, void (*)(void*), void*);

    Sender(ITracker* (*make_tracker)(), ITrackerDialog* (*make_dialog)(), PrepareModels prepare_models,
           const QString& base)
        : make_tracker(make_tracker), make_dialog(make_dialog), prepare_models(prepare_models),
          settings(base + "/sender.ini", QSettings::IniFormat)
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
        timer.setTimerType(Qt::PreciseTimer);
        timer.setInterval(8);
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
        connect(&timer, &QTimer::timeout, this, [this] { send_pose(); });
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
                    status.setText("Cancelling model preparation...");
                    startup->requestInterruption();
                }
                // The worker may have finished while the confirmation was open.
                if (startup_finished)
                    finish_start();
            });
            close_prompt->open();
            return;
        }
        QWidget::closeEvent(event);
    }

private:
    void start()
    {
        if (!destination.setAddress(address.text().trimmed()) || destination.isNull())
        {
            status.setText("Enter a numeric IPv4 or IPv6 destination.");
            return;
        }
        if (!socket.bind(destination.protocol() == QAbstractSocket::IPv6Protocol
                             ? QHostAddress::AnyIPv6 : QHostAddress::AnyIPv4, 0))
        {
            status.setText("Cannot open UDP socket: " + socket.errorString());
            return;
        }
        toggle.setEnabled(false);
        tuning.setEnabled(false);
        address.setEnabled(false);
        port.setEnabled(false);
        if (dialog)
            dialog->hide();
        status.setText("Preparing tracking models...");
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
                            self->status.setText("Compiling the pose model for the NPU. This may take several minutes.");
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
            status.setText(preparation_error);
            return;
        }
        status.setText("Opening camera...");
        const auto result = tracker->start_tracker(&preview);
        if (!result.is_ok())
        {
            stop();
            status.setText(result.error + " Open Tracker settings to check the camera.");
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
        status.setText("Waiting for a tracked face...");
        timer.start();
    }

    void stop()
    {
        timer.stop();
        if (dialog && tracker)
            dialog->unregister_tracker();
        tracker.reset();
        socket.close();
        last.reset();
        packets = 0;
        address.setEnabled(true);
        port.setEnabled(true);
        toggle.setText("Start");
        status.setText("Stopped");
    }

    void send_pose()
    {
        static_assert(sizeof(double) == 8 && std::endian::native == std::endian::little);
        std::array<double, 6> pose{};
        tracker->data(pose.data());
        if (!std::ranges::all_of(pose, [](double v) { return std::isfinite(v); }))
        {
            last.reset();
            status.setText("Waiting for a tracked face...");
            return;
        }
        if (last == pose)
            return;
        constexpr qint64 size = sizeof(pose);
        if (socket.writeDatagram(reinterpret_cast<const char*>(pose.data()), size, destination,
                                 quint16(port.value())) != size)
        {
            status.setText("UDP send failed: " + socket.errorString());
            return;
        }
        last = pose;
        status.setText(QString("UDP → %1:%2  |  %3 packets sent").arg(destination.toString())
                           .arg(port.value()).arg(++packets));
    }

    ITracker* (*make_tracker)();
    ITrackerDialog* (*make_dialog)();
    PrepareModels prepare_models;
    QSettings settings;
    QLineEdit address;
    QSpinBox port;
    QPushButton toggle{"Start"};
    QPushButton tuning{"Tracker settings"};
    QFrame preview;
    QLabel status{"Ready"};
    QProgressBar progress;
    QTimer timer;
    QUdpSocket socket;
    QHostAddress destination;
    std::unique_ptr<ITracker> tracker;
    std::unique_ptr<ITrackerDialog> dialog;
    std::optional<std::array<double, 6>> last;
    quint64 packets = 0;
    QString startup_error;
    bool close_pending = false;
    bool startup_finished = false;
    QMessageBox* close_prompt = nullptr;
    std::unique_ptr<QThread> startup;
};

int main(int argc, char** argv)
{
    QApplication app(argc, argv);
    const auto base = app.applicationDirPath();
    QLibrary camera(base + "/modules/opentrack-video-opencv.dll");
    camera.setLoadHints(QLibrary::PreventUnloadHint);
    QLibrary tracker(base + "/modules/opentrack-tracker-neuralnet.dll");
    auto make_tracker = reinterpret_cast<ITracker*(*)()>(tracker.resolve("GetConstructor"));
    auto make_dialog = reinterpret_cast<ITrackerDialog*(*)()>(tracker.resolve("GetDialog"));
    auto prepare_models = reinterpret_cast<Sender::PrepareModels>(tracker.resolve("PrepareNeuralNetModels"));
    if (!camera.load() || !make_tracker || !make_dialog || !prepare_models)
    {
        QMessageBox::critical(nullptr, "NeuralTrack UDP Sender",
                              !camera.isLoaded() ? camera.errorString() : tracker.errorString());
        return 1;
    }
    Sender sender(make_tracker, make_dialog, prepare_models, base);
    sender.show();
    return app.exec();
}
