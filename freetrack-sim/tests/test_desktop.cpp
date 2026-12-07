#include "main_window.hpp"

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QLabel>
#include <QPushButton>
#include <QSpinBox>
#include <QSurfaceFormat>
#include <QTableWidget>
#include <QTest>
#include <windows.h>
#include <iostream>

struct Publisher {
    HANDLE handle;
    FTHeap* view;
    explicit Publisher(const QString& name) :
        handle(CreateFileMappingW(INVALID_HANDLE_VALUE,nullptr,PAGE_READWRITE,0,sizeof(FTHeap),
                                  reinterpret_cast<LPCWSTR>(name.utf16()))),
        view(handle ? static_cast<FTHeap*>(MapViewOfFile(handle,FILE_MAP_WRITE,0,0,sizeof(FTHeap))) : nullptr)
    {
        if (view) {
            *view={};
            view->data.width=100;
            view->data.height=250;
            view->data.yaw=.20f;
            view->data.pitch=.15f;
            view->data.roll=.10f;
            view->data.x=72.5;
            view->data.y=60;
            view->data.z=45;
            view->data.rawYaw=.20f;
            view->data.rawPitch=-.15f;
            view->data.rawRoll=.10f;
            view->data.rawX=84;
            view->data.rawY=65;
            view->data.rawZ=50;
            view->gameId=456;
        }
    }
    ~Publisher()
    {
        if (view) UnmapViewOfFile(view);
        if (handle) CloseHandle(handle);
    }
};

#define CHECK(expr) do { if (!(expr)) { std::cerr<<#expr<<'\n'; return 1; } } while (false)

int main(int argc,char** argv)
{
    QSurfaceFormat format;
    format.setVersion(3,3);
    format.setProfile(QSurfaceFormat::CoreProfile);
    format.setDepthBufferSize(24);
    QSurfaceFormat::setDefaultFormat(format);
    QApplication app(argc,argv);
    const auto mapping="FT_Sim_Desktop_"+QString::number(GetCurrentProcessId());
    MainWindow window(mapping,mapping+"_Mutex");
    window.show();
    CHECK(QTest::qWaitForWindowExposed(&window));
    auto scene=static_cast<SceneViewport*>(window.centralWidget());
    auto input=window.findChild<QComboBox*>("poseSource");
    auto status=window.findChild<QLabel*>("poseStatus");
    auto score=window.findChild<QLabel*>("alignmentScore");
    auto table=window.findChild<QTableWidget*>();
    CHECK(scene->isValid());
    CHECK(status->text().contains("Waiting"));

    auto publish = [&](Publisher& writer) {
        for (int i=0;i<13;++i) {
            ++writer.view->data.id;
            QTest::qWait(45);
        }
    };
    for (int round=0;round<2;++round) {
        {
            Publisher writer(mapping);
            CHECK(writer.view);
            publish(writer);
            CHECK(QTest::qWaitFor([&]{
                return status->text().startsWith("LIVE") && scene->live &&
                       table->item(3,1)->text()=="72.50" && table->item(3,2)->text()=="84.00";
            },500));
            CHECK(writer.view->gameId==456);
            const auto corrected = [](const Camera& c) {
                const auto gaze = c.forward();
                return gaze.x()<-.15 && gaze.y()<-.1 && c.eye.x()<0 && c.eye.y()>0 && c.eye.z()>0 &&
                       c.rotation.rotatedVector({0,1,0}).x()<-.08;
            };
            CHECK(corrected(scene->camera) && scene->raw && corrected(*scene->raw));
            auto correction=window.findChild<QCheckBox*>("correctTrackerAxes");
            correction->setChecked(false);
            CHECK(QTest::qWaitFor([&]{
                const auto& c = scene->camera;
                return c.forward().x()<-.15 && c.forward().y()>.1 && c.eye.x()>0 &&
                       c.eye.y()>0 && c.eye.z()<0;
            },500));
            correction->setChecked(true);
            CHECK(QTest::qWaitFor([&]{return corrected(scene->camera);},500));
        }
        CHECK(QTest::qWaitFor([&]{return !scene->live && status->text().contains("Waiting");},2000));
    }

    input->setCurrentIndex(3);
    CHECK(QTest::qWaitFor([&]{return scene->live && status->text().contains("Mouse simulation");},2000));
    const auto before=scene->grabFramebuffer();
    CHECK(!before.isNull() && before.pixelColor(2,2).blue()>10);
    const QPoint middle=scene->rect().center();
    // Use the real widget events without moving the user's desktop pointer.
    QMouseEvent down(QEvent::MouseButtonPress,middle,middle,Qt::LeftButton,Qt::LeftButton,Qt::NoModifier);
    QMouseEvent drag(QEvent::MouseMove,middle+QPoint(60,10),middle,Qt::NoButton,Qt::LeftButton,Qt::NoModifier);
    QApplication::sendEvent(scene,&down);
    QApplication::sendEvent(scene,&drag);
    CHECK(QTest::qWaitFor([&]{
        return scene->camera.forward().x()>.15 && table->item(0,1)->text()=="-12.00";
    },2000));
    CHECK(scene->grabFramebuffer()!=before);
    window.findChild<QPushButton*>("recenter")->click();
    CHECK(QTest::qWaitFor([&]{return std::abs(scene->camera.forward().x())<.001;},2000));
    auto view=window.findChild<QComboBox*>("sceneView");
    view->setCurrentIndex(2);
    CHECK(scene->view==2 && !scene->grabFramebuffer().isNull());
    view->setCurrentIndex(1);
    CHECK(scene->view==1);
    view->setCurrentIndex(0);
    CHECK(scene->view==0);
    QTest::mouseClick(scene,Qt::LeftButton,Qt::NoModifier,middle);
    CHECK(QTest::qWaitFor([&]{return score->text().contains("/ 1");},2000));
    auto exercise=window.findChild<QComboBox*>("exercise");
    auto markerMode=window.findChild<QComboBox*>("markerMode");
    auto lockTime=window.findChild<QSpinBox*>("lockTime");
    CHECK(exercise->count()==3 && !markerMode->isVisible());
    exercise->setCurrentIndex(2);
    CHECK(markerMode->isVisible() && lockTime && !lockTime->isVisible());
    window.findChild<QDoubleSpinBox*>("markerYaw")->setValue(0);
    window.findChild<QDoubleSpinBox*>("markerPitch")->setValue(0);
    window.findChild<QDoubleSpinBox*>("markerDiameter")->setValue(6);
    CHECK(QTest::qWaitFor([&]{return score->text().startsWith("IR acquisitions: 1");},2000));
    QTest::mouseClick(scene,Qt::LeftButton,Qt::NoModifier,middle);
    QTest::qWait(200);
    CHECK(score->text().startsWith("IR acquisitions: 1"));
    markerMode->setCurrentIndex(1);
    CHECK(lockTime->isVisible() && lockTime->value()==500);
    CHECK(QTest::qWaitFor([&]{return score->text().startsWith("Locks 0 / 0");},2000));
    CHECK(!scene->grabFramebuffer().isNull());
    QTest::mouseClick(scene,Qt::LeftButton,Qt::NoModifier,middle);
    CHECK(QTest::qWaitFor([&]{return score->text().startsWith("Locks 1 / 1");},2000));
    CHECK(score->text().contains("·  0 ms"));

    auto dragBy=[&](QPoint delta) {
        QMouseEvent move(QEvent::MouseMove,middle+delta,middle,Qt::NoButton,Qt::LeftButton,Qt::NoModifier);
        QMouseEvent release(QEvent::MouseButtonRelease,middle+delta,middle,Qt::LeftButton,Qt::NoButton,Qt::NoModifier);
        QApplication::sendEvent(scene,&down);
        QApplication::sendEvent(scene,&move);
        QApplication::sendEvent(scene,&release);
    };
    dragBy({60,20});
    CHECK(QTest::qWaitFor([&]{return scene->camera.forward().x()>.15;},2000));
    lockTime->setValue(300);
    QTest::mouseClick(scene,Qt::LeftButton,Qt::NoModifier,middle);
    CHECK(QTest::qWaitFor([&]{return score->text().startsWith("Locks 1 / 2");},2000));
    CHECK(score->text().contains("·  300 ms"));

    lockTime->setValue(1500);
    scene->setFocus();
    QTest::keyClick(scene,Qt::Key_Space);
    CHECK(QTest::qWaitFor([&]{return score->text().contains("Lock window open");},1000));
    dragBy({-120,0}); // Both endpoints miss, and the 4° pitch keeps the center outside the box.
    CHECK(QTest::qWaitFor([&]{
        return scene->camera.forward().x()<-.15 && score->text().startsWith("Locks 2 / 3");
    },1000));
    CHECK(!score->text().contains("Lock window open"));
    window.close();
    std::cout<<"Desktop OpenGL, tracker axes, reconnect, views, and IR and Lock controls passed\n";
}
