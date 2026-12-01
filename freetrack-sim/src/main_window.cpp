#include "main_window.hpp"

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QDockWidget>
#include <QDoubleSpinBox>
#include <QFormLayout>
#include <QHeaderView>
#include <QKeyEvent>
#include <QLabel>
#include <QMenuBar>
#include <QPushButton>
#include <QScrollArea>
#include <QShortcut>
#include <QSpinBox>
#include <QTableWidget>
#include <algorithm>

MainWindow::MainWindow(QString mapping, QString mutex) : receiver(std::move(mapping),std::move(mutex))
{
    setWindowTitle("FreeTrack Studio | Head-tracking test");
    resize(1250,820);
    clock.start();
    engine.reset(Drill::Calibration,now());
    scene = new SceneViewport(engine);
    setCentralWidget(scene);
    scene->look = [this](QPoint delta) {
        simulation[0] -= delta.x()*.2;
        simulation[1] = std::clamp(simulation[1]-delta.y()*.2,-89.,89.);
    };
    scene->trigger = [this]{ align(); };

    auto dock = new QDockWidget("Controls & live pose",this);
    auto scroll = new QScrollArea;
    scroll->setWidgetResizable(true);
    auto settings = new QWidget;
    auto form = new QFormLayout(settings);
    scroll->setWidget(settings);
    dock->setWidget(scroll);
    addDockWidget(Qt::RightDockWidgetArea,dock);

    auto combo = [&](const char* label, const QStringList& choices) {
        auto item = new QComboBox;
        item->addItems(choices);
        form->addRow(label,item);
        return item;
    };
    auto flag = [](QFormLayout* layout, const char* label, bool initial, auto setter) {
        auto item = new QCheckBox;
        item->setChecked(initial);
        layout->addRow(label,item);
        QObject::connect(item,&QCheckBox::toggled,item,setter);
    };
    auto spin = [&](const char* label, int min, int max, int start, const char* suffix, auto setter) {
        auto item = new QSpinBox;
        item->setRange(min,max);
        item->setSuffix(suffix);
        item->setValue(start);
        form->addRow(label,item);
        connect(item,&QSpinBox::valueChanged,this,setter);
        return item;
    };

    source = combo("Input",{"FreeTrack shared memory","FreeTrack DLL","TrackIR NPClient DLL","Mouse"});
    source->setObjectName("poseSource");
    status = new QLabel;
    status->setObjectName("poseStatus");
    status->setWordWrap(true);
    form->addRow(status);
    view = combo("View",{"Head aim","External head","Picture-in-picture"});
    view->setObjectName("sceneView");
    drill = combo("Exercise",{"Calibration grid","Precision flick","Moving marker"});
    drill->setObjectName("exercise");
    auto mode = combo("Confirmation",{"Manual · Space / Click","Dwell lock"});
    auto dwellTime=spin("Dwell time",100,2000,500," ms",[this](int v){ engine.dwellMs=v; });
    auto flickCone=spin("Flick cone",5,80,35,"°",[this](int v){
        engine.cone=v;
        if (drill->currentIndex()==1) engine.reset(Drill::Flick,now());
    });
    auto markerMode=combo("Marker mode",{"IR · sweep to acquire","Lock · press inside 4° × 4°"});
    markerMode->setObjectName("markerMode");
    auto lockTime=spin("Lock confirmation",0,5000,engine.marker.lockMs," ms",[this](int v){
        engine.cancelLock();
        engine.marker.lockMs=v;
    });
    lockTime->setObjectName("lockTime");
    lockTime->setSingleStep(50);
    connect(markerMode,&QComboBox::currentIndexChanged,this,[this](int i){
        engine.marker.mode=MarkerMode(i);
        if (engine.moving()) engine.reset(Drill::Moving,now());
    });
    auto markerField = [&](const char* label,const char* name,double MarkerSettings::*field,
                           double min,double max,const char* suffix) {
        auto item=new QDoubleSpinBox;
        item->setObjectName(name);
        item->setDecimals(1);
        item->setRange(min,max);
        item->setSingleStep(.5);
        item->setSuffix(suffix);
        item->setValue(engine.marker.*field);
        form->addRow(label,item);
        connect(item,&QDoubleSpinBox::valueChanged,this,[this,field](double value){
            engine.marker.*field=value;
            if (engine.moving()) engine.reset(Drill::Moving,now());
        });
        return item;
    };
    auto yawRange=markerField("Yaw travel (±)","markerYaw",&MarkerSettings::yaw,0,80,"°");
    auto pitchRange=markerField("Pitch travel (±)","markerPitch",&MarkerSettings::pitch,0,65,"°");
    auto yawPeriod=markerField("Yaw cycle","markerYawPeriod",&MarkerSettings::yawPeriod,.5,60," s");
    auto pitchPeriod=markerField("Pitch cycle","markerPitchPeriod",&MarkerSettings::pitchPeriod,.5,60," s");
    auto diameter=markerField("Marker diameter","markerDiameter",&MarkerSettings::diameter,.5,15,"°");
    auto exerciseControls=[=](int i){
        const bool moving=Drill(i)==Drill::Moving;
        for (auto field : std::array<QWidget*,6>{markerMode,yawRange,pitchRange,yawPeriod,pitchPeriod,diameter})
            form->setRowVisible(field,moving);
        form->setRowVisible(lockTime,moving && markerMode->currentIndex()==int(MarkerMode::Lock));
        form->setRowVisible(mode,!moving);
        form->setRowVisible(dwellTime,!moving);
        form->setRowVisible(flickCone,Drill(i)==Drill::Flick);
    };
    exerciseControls(drill->currentIndex());
    connect(drill,&QComboBox::currentIndexChanged,this,exerciseControls);
    connect(markerMode,&QComboBox::currentIndexChanged,this,[this,exerciseControls](int){
        exerciseControls(drill->currentIndex());
    });
    spin("Vertical FOV",35,110,75,"°",[this](int v){ scene->fov=v; });
    spin("Translation scale",0,400,100,"%",[this](int v){ scale=v/100.; });
    flag(form,"Pitch ladder",true,[this](bool on){ scene->ladder=on; });
    flag(form,"Raw pose ghost",true,[this](bool on){ scene->ghost=on; });

    auto correction = new QCheckBox;
    correction->setObjectName("correctTrackerAxes");
    correction->setChecked(correctTrackerAxes);
    correction->setToolTip("Reverse tracked Pitch, X and Z in the scene. Does not affect Mouse or telemetry.");
    form->addRow("Correct tracker axes",correction);
    connect(correction,&QCheckBox::toggled,this,[this](bool on){ correctTrackerAxes=on; });

    auto flips = new QWidget;
    auto flipLayout = new QHBoxLayout(flips);
    flipLayout->setContentsMargins(0,0,0,0);
    for (int i=0;i<6;++i) {
        auto item = new QCheckBox(axisNames[i]);
        flipLayout->addWidget(item);
        connect(item,&QCheckBox::toggled,this,[this,i](bool on){ signs[i]=on?-1:1; });
    }
    form->addRow("Invert",flips);
    auto recenter = new QPushButton("Recenter  (C / F12)");
    recenter->setObjectName("recenter");
    auto reset = new QPushButton("Reset score");
    form->addRow(recenter,reset);
    score = new QLabel;
    score->setObjectName("alignmentScore");
    score->setWordWrap(true);
    form->addRow(score);
    telemetry = new QTableWidget(6,5);
    telemetry->setHorizontalHeaderLabels({"Axis","Mapped","Raw","RMS 1s","P–P 1s"});
    telemetry->verticalHeader()->hide();
    telemetry->verticalHeader()->setDefaultSectionSize(23);
    telemetry->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);
    telemetry->setEditTriggers(QAbstractItemView::NoEditTriggers);
    telemetry->setSelectionMode(QAbstractItemView::NoSelection);
    telemetry->setFixedHeight(166);
    for (int i=0;i<6;++i) {
        telemetry->setItem(i,0,new QTableWidgetItem(QString("%1 %2").arg(axisNames[i],i<3?"°":"mm")));
        for (int j=1;j<5;++j) telemetry->setItem(i,j,new QTableWidgetItem("—"));
    }
    form->addRow(telemetry);

    auto traces = new QDockWidget("Pose traces · last 5 seconds",this);
    auto panel = new QWidget;
    auto layout = new QVBoxLayout(panel);
    layout->setContentsMargins(6,4,6,4);
    auto switches = new QHBoxLayout;
    auto channels = new QComboBox;
    channels->addItems({"Rotations","Translations"});
    auto raw = new QCheckBox("Show raw");
    raw->setChecked(true);
    switches->addWidget(channels);
    switches->addWidget(raw);
    switches->addStretch();
    layout->addLayout(switches);
    graph = new TelemetryGraph(history);
    layout->addWidget(graph,1);
    traces->setWidget(panel);
    addDockWidget(Qt::BottomDockWidgetArea,traces);
    auto menu = menuBar()->addMenu("&View");
    menu->addAction(dock->toggleViewAction());
    menu->addAction(traces->toggleViewAction());
    auto help = menuBar()->addMenu("&Controls");
    auto guide = help->addAction("Mouse: drag to look · WASD move · R/F lift · Q/E roll");
    guide->setEnabled(false);
    auto shortcut = [&](const QKeySequence& key, auto action) {
        auto item = new QShortcut(key,this);
        item->setAutoRepeat(false);
        connect(item,&QShortcut::activated,this,action);
    };
    shortcut(QKeySequence(Qt::Key_C),[this]{ center(); });
    shortcut(QKeySequence(Qt::Key_F12),[this]{ center(); });
    for (int i=0;i<3;++i) shortcut(QKeySequence(Qt::Key_1+i),[this,i]{ view->setCurrentIndex(i); });
    connect(recenter,&QPushButton::clicked,this,[this]{ center(); });
    connect(reset,&QPushButton::clicked,this,[this]{engine.reset(Drill(drill->currentIndex()),now());});
    connect(view,&QComboBox::currentIndexChanged,this,[this](int i){scene->view=i;});
    connect(drill,&QComboBox::currentIndexChanged,this,[this](int i){engine.reset(Drill(i),now());});
    connect(mode,&QComboBox::currentIndexChanged,this,[this](int i){engine.dwell=i==1;});
    connect(channels,&QComboBox::currentIndexChanged,this,[this](int i){graph->angles=i==0;});
    connect(raw,&QCheckBox::toggled,this,[this](bool on){graph->raw=on;});
    connect(source,&QComboBox::currentIndexChanged,this,[this](int i){
        scene->mouse=Input(i)==Input::Mouse;
        receiver.select(Input(i),winId());
        latest.reset();
        rawCenter.reset();
        simulation=zero={};
        history.clear();
        held.clear();
        live=false;
        engine.reset(Drill(drill->currentIndex()),now());
        scene->setFocus();
        tick();
    });
    qApp->installEventFilter(this);
    tick();
    timer.setTimerType(Qt::PreciseTimer);
    connect(&timer,&QTimer::timeout,this,[this]{tick();});
    timer.start(8);
}

bool MainWindow::eventFilter(QObject* obj,QEvent* event)
{
    if (event->type()==QEvent::WindowDeactivate && obj==this) held.clear();
    if (!isActiveWindow()) return false;
    if (event->type()==QEvent::KeyPress || event->type()==QEvent::KeyRelease) {
        auto e=static_cast<QKeyEvent*>(event);
        const bool pressed=event->type()==QEvent::KeyPress;
        if (e->key()==Qt::Key_Space && (!focusWidget() || focusWidget()==scene)) {
            if (pressed && !e->isAutoRepeat()) align();
            return true;
        }
        if (scene->mouse && e->key()<128 && QString("WASDRFQE").contains(QChar(e->key()))) {
            if (!e->isAutoRepeat()) {
                if (pressed) held.insert(e->key()); else held.remove(e->key());
            }
            return true;
        }
    }
    return false;
}

void MainWindow::center()
{
    if (latest && live) {
        zero=latest->mapped;
        rawCenter=latest->raw;
        engine.clearSweep();
        engine.cancelLock();
    }
}

void MainWindow::align()
{
    if (live && scene->view!=1 && (engine.moving() || !engine.dwell)) engine.trigger(scene->camera,now());
}

void MainWindow::tick()
{
    const auto t=now();
    const auto dt=std::clamp(t-previous,0.,.05);
    previous=t;
    auto key=[&](int positive,int negative){return int(held.contains(positive))-int(held.contains(negative));};
    simulation[2]+=key(Qt::Key_Q,Qt::Key_E)*65*dt;
    simulation[3]=std::clamp(simulation[3]+key(Qt::Key_D,Qt::Key_A)*420*dt,-900.,900.);
    simulation[4]=std::clamp(simulation[4]+key(Qt::Key_R,Qt::Key_F)*420*dt,-900.,900.);
    simulation[5]=std::clamp(simulation[5]+key(Qt::Key_W,Qt::Key_S)*420*dt,-900.,900.);
    const auto reading=receiver.poll(t,simulation);
    if (reading.sample) {
        latest=reading.sample;
        history.add(t,*latest);
    }
    live=reading.live && latest.has_value();
    scene->live=live;
    scene->now=t;
    auto sceneSigns=signs;
    if (correctTrackerAxes && !scene->mouse) {
        constexpr Pose correction{1,-1,1,-1,1,-1}; // Yaw, Pitch, Roll, X, Y, Z
        for (size_t i=0;i<sceneSigns.size();++i) sceneSigns[i]*=correction[i];
    }
    scene->camera=cameraFor(latest ? latest->mapped : Pose{},zero,sceneSigns,scale);
    scene->raw=latest && latest->raw ?
        std::optional(cameraFor(*latest->raw,rawCenter.value_or(Pose{}),sceneSigns,scale)) : std::nullopt;
    engine.update(scene->camera,t,live && scene->view!=1);
    scene->update();
    if (t-lastUi < .10) return;
    lastUi=t;
    status->setStyleSheet(live?"color: #62e6cd":"color: #efbc76");
    status->setText(live ? QString("LIVE  ·  %1  ·  %2 Hz").arg(reading.status).arg(reading.hz,0,'f',1)
                         : reading.status);
    const auto& s=engine.score;
    auto summary=engine.moving() && engine.marker.mode==MarkerMode::IR ?
        QString("IR acquisitions: %1").arg(s.hits) :
        QString(engine.moving() ? "Locks %1 / %2" : "Aligned %1 / %2").arg(s.hits).arg(s.attempts);
    if (s.attempts) summary+=QString("  ·  %1° error  ·  %2 ms").arg(s.error,0,'f',2).arg(s.acquireMs);
    if (s.attempts && Drill(drill->currentIndex())==Drill::Flick)
        summary+=QString("  ·  %1° overshoot").arg(s.overshoot,0,'f',2);
    if (s.elapsed>0) summary+=QString("\nOn marker %1%  ·  Mean error %2°")
        .arg(s.tracked*100/s.elapsed,0,'f',1).arg(s.integratedError/s.elapsed,0,'f',2);
    if (engine.confirmingLock()) summary+="\nConfirming… Keep the marker inside the box.";
    score->setText(summary);
    const auto [rms,spread]=history.stability(t);
    auto number=[](double v){return QString::number(v,'f',2);};
    for (int i=0;i<6;++i) {
        telemetry->item(i,1)->setText(live?number(latest->mapped[i]):"—");
        telemetry->item(i,2)->setText(live&&latest->raw?number((*latest->raw)[i]):"—");
        telemetry->item(i,3)->setText(live?number(rms[i]):"—");
        telemetry->item(i,4)->setText(live?number(spread[i]):"—");
    }
    graph->now=t;
    graph->update();
}
