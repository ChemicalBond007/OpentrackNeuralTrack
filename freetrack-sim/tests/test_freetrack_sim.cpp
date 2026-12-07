#include "aim_engine.hpp"

#include <windows.h>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (false)
bool closeEnough(double a,double b) { return std::abs(a-b)<.001; }

void protocol()
{
    const auto suffix=QString::number(GetCurrentProcessId());
    const auto name="FT_Sim_Test_"+suffix, lock="FT_Sim_Mutex_"+suffix;
    Receiver receiver(name,lock);
    CHECK(!receiver.poll(0).live);
    auto mutex=CreateMutexW(nullptr,FALSE,reinterpret_cast<LPCWSTR>(lock.utf16()));
    CHECK(mutex);
    auto map=CreateFileMappingW(INVALID_HANDLE_VALUE,nullptr,PAGE_READWRITE,0,sizeof(FTHeap),
                                reinterpret_cast<LPCWSTR>(name.utf16()));
    CHECK(map);
    auto heap=static_cast<FTHeap*>(MapViewOfFile(map,FILE_MAP_WRITE,0,0,sizeof(FTHeap)));
    CHECK(heap);
    *heap={};
    heap->gameId=98765;
    auto& d=heap->data;
    d.width=100;
    d.height=250;
    d.id=10;
    d.yaw=.5235987756f;
    d.pitch=-.2617993878f;
    d.roll=.1745329252f;
    d.x=44;
    d.y=-23;
    d.z=87;
    d.rawPitch=.34906585f;
    CHECK(!receiver.poll(.30).live);
    d.id=20;
    auto r=receiver.poll(.55);
    CHECK(r.live && r.sample && r.sample->raw);
    CHECK(closeEnough(r.sample->mapped[0],30) && closeEnough(r.sample->mapped[1],-15) && closeEnough(r.sample->mapped[2],10));
    CHECK(r.sample->mapped[3]==44 && r.sample->mapped[4]==-23 && r.sample->mapped[5]==87);
    CHECK(closeEnough((*r.sample->raw)[1],-20));
    CHECK(heap->gameId==98765);
    CHECK(!receiver.poll(.56).sample);
    d.id=40;
    CHECK(closeEnough(receiver.poll(.8).hz,60));
    d.yaw=std::numeric_limits<float>::quiet_NaN();
    ++d.id;
    CHECK(!receiver.poll(.81).sample);
    UnmapViewOfFile(heap);
    CloseHandle(map);
    CloseHandle(mutex);
    CHECK(!receiver.poll(1.60).live);
    CHECK(!receiver.poll(1.61).live);
    receiver.select(Input::Mouse);
    CHECK(receiver.poll(1.7,{1,2,3,4,5,6}).sample->mapped[5]==6);
    std::cout<<"Protocol ABI, shared memory, rate, stale stream and mouse passed\n";
}

void mathAndDrills()
{
    const auto origin=cameraFor({});
    const auto left=cameraFor({90,0,0,0,0,0});
    CHECK(closeEnough(left.forward().x(),-1) && closeEnough(left.forward().z(),0));
    CHECK(closeEnough(cameraFor({0,90,0,0,0,0}).forward().y(),1));
    CHECK(closeEnough(cameraFor({0,0,90,0,0,0}).rotation.rotatedVector({0,1,0}).x(),-1));
    CHECK(cameraFor({12,0,0,100,200,300},{12,0,0,0,0,0},{1,1,1,-1,1,1},2).eye
          ==QVector3D(-.2f,.4f,-.6f));
    AimEngine engine;
    engine.reset(Drill::Calibration,0);
    engine.dwell=true;
    engine.update(origin,.1,true);
    engine.update(origin,.55,true);
    CHECK(engine.score.hits==0 && engine.progress>.8);
    engine.update(origin,.61,true);
    engine.update(origin,1.3,true);
    CHECK(engine.score.hits==1 && engine.progress==0);
    engine.update(origin,1.4,false);
    CHECK(!engine.aimed);
    engine.reset(Drill::Moving,0);
    engine.update(origin,0,true);
    engine.update(origin,.1,true);
    CHECK(engine.score.elapsed>.09 && engine.score.integratedError>0);
    engine.reset(Drill::Flick,0);
    const auto pos=engine.targets().front().position;
    const Camera focused{{},QQuaternion::rotationTo({0,0,-1},pos.normalized())};
    engine.trigger(focused,.1);
    CHECK(engine.score.hits==1 && engine.targets().front().position!=pos);
    std::cout<<"Camera axes, manual scoring, dwell, flick and moving marker passed\n";
}

void markerModes()
{
    AimEngine engine;
    engine.marker.yaw=engine.marker.pitch=0;
    engine.marker.diameter=2;
    const auto center=cameraFor({});
    const auto left=cameraFor({5,0,0,0,0,0}), right=cameraFor({-5,0,0,0,0,0});
    engine.reset(Drill::Moving,0);
    engine.update(left,0,true);
    engine.trigger(left,.01);
    CHECK(engine.score.attempts==0);
    engine.update(right,.02,true);
    CHECK(engine.score.hits==1 && !engine.aimed); // Both samples missed; path crossed.
    engine.update(center,.04,true);
    engine.update(center,.06,true);
    CHECK(engine.score.hits==2); // No repeat while holding.
    engine.update(left,.08,true);
    engine.update(right,.10,false);
    engine.update(right,.12,true);
    CHECK(engine.score.hits==2); // No sweep across an input gap.
    engine.update(cameraFor({5,4,0,0,0,0}),.14,false);
    engine.update(cameraFor({5,4,0,0,0,0}),.16,true);
    engine.update(cameraFor({-5,4,0,0,0,0}),.18,true);
    CHECK(engine.score.hits==2); // A sweep past the marker but above it.

    engine.marker.mode=MarkerMode::Lock;
    engine.dwell=true;         // Calibration dwell does not apply to Lock.
    engine.reset(Drill::Moving,0);
    engine.update(left,.05,true);
    engine.update(right,.10,true);
    CHECK(engine.score.attempts==0);
    // At 8 units, the square's half-width is about .279 and the disk radius .140.
    const Camera edge{{.38f,0,0},{}}, corner{{.37f,.37f,0},{}}, outside{{.40f,.40f,0},{}};
    engine.trigger(edge,1);
    CHECK(engine.score.hits==1 && !engine.lockWindowOpen() && engine.score.acquireMs==0);
    engine.trigger(corner,1.1);
    CHECK(engine.score.hits==2);
    engine.trigger(outside,2);
    CHECK(engine.lockWindowOpen() && engine.score.attempts==2);
    engine.update(outside,2.25,true);
    CHECK(closeEnough(engine.progress,.5));
    engine.trigger(outside,2.25); // Do not restart an open window.
    engine.update(outside,2.499,true);
    CHECK(engine.lockWindowOpen() && engine.score.attempts==2);
    engine.update(outside,2.5,true);
    CHECK(!engine.lockWindowOpen() && engine.score.attempts==3 && engine.score.acquireMs==500);

    engine.trigger(left,3);
    engine.update(right,3.1,true); // Sweeps entirely across between samples.
    CHECK(engine.score.hits==3 && engine.score.acquireMs>0 && engine.score.acquireMs<100 && !engine.aimed);
    engine.trigger(left,4);
    engine.update(left,4.49,true);
    engine.update(center,4.55,true); // First overlap occurs after expiry.
    CHECK(engine.score.hits==3 && engine.score.attempts==5);
    engine.marker.lockMs=1000;
    engine.trigger(left,5);
    engine.update(left,5.75,true);
    engine.update(edge,5.9,true);
    CHECK(engine.score.hits==4 && !engine.lockWindowOpen());
    engine.trigger(left,6);
    engine.update(center,6.5,false);
    engine.update(center,6.6,true);
    CHECK(!engine.lockWindowOpen() && engine.score.attempts==6);
    engine.marker.lockMs=0;
    engine.trigger(cameraFor({180,0,0,0,0,0}),7);
    CHECK(!engine.lockWindowOpen() && engine.score.hits==4 && engine.score.attempts==7);
    engine.trigger(edge,7.1);
    CHECK(engine.score.hits==5);

    engine.marker.yaw=30;
    engine.marker.yawPeriod=4;
    engine.marker.pitch=20;
    engine.marker.pitchPeriod=2;
    engine.marker.diameter=6;
    engine.reset(Drill::Moving,0);
    for (int i=1;i<=20;++i) {
        engine.update(center,i*.05,true);
        if (i==10) CHECK(closeEnough(engine.targets().front().position.y(),8*std::sin(20*std::acos(-1.)/180)));
    }
    CHECK(closeEnough(engine.targets().front().position.x(),-4));
    CHECK(closeEnough(engine.targets().front().position.y(),0));
    CHECK(closeEnough(engine.targets().front().radius,8*std::tan(3*std::acos(-1.)/180)));
    std::cout<<"IR sweep, Lock rectangle and button, and independent marker motion and size passed\n";
}

void stability()
{
    History trace;
    trace.add(0,{1,{0,0,0,900,0,0},{}});
    trace.add(1,{2,{179,0,0,2,0,0},{}});
    trace.add(1.5,{3,{-179,0,0,6,0,0},{}});
    auto [rms,spread]=trace.stability(1.5);
    CHECK(closeEnough(rms[0],1) && closeEnough(spread[0],2));
    CHECK(closeEnough(rms[3],2) && closeEnough(spread[3],4));
    std::cout<<"Windowed RMS and peak-to-peak, including angle wrap, passed\n";
}

int main()
{
    try { protocol(); mathAndDrills(); markerModes(); stability(); }
    catch (const std::exception& error) { std::cerr<<error.what()<<'\n'; return 1; }
}
