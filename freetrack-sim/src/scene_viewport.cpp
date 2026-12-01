#include "scene_viewport.hpp"

#include <QMatrix4x4>
#include <QMouseEvent>
#include <QPainter>
#include <algorithm>
#include <cmath>
#include <numbers>

namespace {
using Vec = QVector3D;
using Color = QVector4D;
constexpr double rad = std::numbers::pi/180;
const Color grid{.16f,.29f,.37f,1}, bright{.27f,.54f,.65f,1}, teal{.29f,.94f,.83f,1};
struct Vertex { Vec point; Color color; };
struct Mesh {
    std::vector<Vertex> lines, faces;
    void line(Vec a, Vec b, Color c) { lines.insert(lines.end(), {{a,c},{b,c}}); }
    void tri(Vec a, Vec b, Vec c, Color tint) { faces.insert(faces.end(), {{a,tint},{b,tint},{c,tint}}); }
    void wireBox(Vec lo, Vec hi, Color tint)
    {
        Vec v[8];
        for (int i=0;i<8;++i)
            v[i] = {i&1 ? hi.x():lo.x(), i&2 ? hi.y():lo.y(), i&4 ? hi.z():lo.z()};
        for (int i=0;i<8;++i)
            for (int bit : {1,2,4})
                if (!(i&bit)) line(v[i],v[i|bit],tint);
    }
    void head(const Camera& camera, bool ghost)
    {
        const Color color = ghost ? Color{.95f,.62f,.32f,.48f} : teal;
        auto world = [&](Vec p) { return camera.eye + camera.rotation.rotatedVector(p); };
        const Vec v[]{{-.11f,.08f,-.06f},{.11f,.08f,-.06f},{.07f,-.13f,-.05f},
                      {-.07f,-.13f,-.05f},{0,.15f,.03f},{0,-.015f,-.135f},
                      {-.10f,.04f,.09f},{.10f,.04f,.09f},{0,-.10f,.09f}};
        const int faces[][3]{{0,1,5},{1,2,5},{2,3,5},{3,0,5},{0,4,1},{0,6,4},
                             {1,4,7},{4,6,7},{6,8,7},{0,3,6},{1,7,2},{3,8,6},{2,7,8},{2,8,3}};
        for (size_t i=0; i<std::size(faces); ++i) {
            const auto& f = faces[i];
            auto shade = .5f + float(i%5)*.1f;
            tri(world(v[f[0]]),world(v[f[1]]),world(v[f[2]]),
                {color.x()*shade,color.y()*shade,color.z()*shade,color.w()});
            for (int j=0;j<3;++j) line(world(v[f[j]]),world(v[f[(j+1)%3]]),color);
        }
        Vec corners[]{{-.22f,-.15f,-.62f},{.22f,-.15f,-.62f},{.22f,.15f,-.62f},{-.22f,.15f,-.62f}};
        for (int i=0;i<4;++i) {
            line(world(v[5]),world(corners[i]),color);
            line(world(corners[i]),world(corners[(i+1)%4]),color);
        }
        line(world(v[5]), world({0,0,-.69f}),color);
    }
};

QMatrix4x4 viewMatrix(const Camera& cam, float fov, const QRect& rect)
{
    QMatrix4x4 matrix;
    matrix.perspective(fov,float(rect.width())/std::max(1, rect.height()),.035f,100);
    matrix.rotate(cam.rotation.conjugated());
    matrix.translate(-cam.eye);
    return matrix;
}
}

SceneViewport::SceneViewport(const AimEngine& engine) : aim(engine)
{
    setMinimumSize(480,320);
    setFocusPolicy(Qt::ClickFocus);
}
SceneViewport::~SceneViewport()
{
    if (context()) {
        disconnect(context(), nullptr, this, nullptr);
        cleanup();
    }
}
void SceneViewport::cleanup()
{
    makeCurrent();
    vao.destroy();
    buffer.destroy();
    shader.reset();
    ready = false;
    doneCurrent();
}

void SceneViewport::initializeGL()
{
    connect(context(), &QOpenGLContext::aboutToBeDestroyed, this, [this]{ cleanup(); }, Qt::DirectConnection);
    if (!initializeOpenGLFunctions()) return;
    shader = std::make_unique<QOpenGLShaderProgram>();
    ready = shader->addShaderFromSourceCode(QOpenGLShader::Vertex,
                "#version 330 core\nlayout(location=0) in vec3 pos; layout(location=1) in vec4 tint;"
                "uniform mat4 mvp; out vec4 c; void main(){ c=tint; gl_Position=mvp*vec4(pos,1); }") &&
            shader->addShaderFromSourceCode(QOpenGLShader::Fragment,
                "#version 330 core\nin vec4 c; out vec4 pixel; void main(){ pixel=c; }") &&
            shader->link() && vao.create() && buffer.create();
    buffer.setUsagePattern(QOpenGLBuffer::DynamicDraw);
}

void SceneViewport::drawScene(const QRect& rect, bool external)
{
    const auto ratio = devicePixelRatioF();
    const int x = qRound(rect.x()*ratio), y = qRound((height()-rect.y()-rect.height())*ratio);
    const int w = qRound(rect.width()*ratio), h = qRound(rect.height()*ratio);
    glViewport(x,y,w,h);
    glScissor(x,y,w,h);
    glEnable(GL_SCISSOR_TEST);
    glClearColor(.035f,.065f,.091f,1);
    glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LEQUAL);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA,GL_ONE_MINUS_SRC_ALPHA);
    QMatrix4x4 matrix;
    Mesh mesh, overlay;
    if (external) {
        matrix.perspective(40,float(w)/std::max(1,h),.035f,100);
        auto rotate = QQuaternion::fromEulerAngles(-elevation,orbit,0);
        matrix.lookAt(rotate.rotatedVector({0,0,2.9f}),{0,0,0},{0,1,0});
        mesh.wireBox({-.65f,-.50f,-.72f},{.65f,.50f,.65f},grid);
        for (int i=-6;i<=6;++i) {
            float v = i*.1f;
            mesh.line({v,-.5f,-.72f},{v,-.5f,.65f},grid);
            mesh.line({-.65f,-.5f,v},{.65f,-.5f,v},grid);
        }
        mesh.head(camera,false);
        if (ghost && raw) overlay.head(*raw,true);
    } else {
        matrix = viewMatrix(camera,fov,rect);
        for (int i=-22;i<=22;++i) {
            const float v = float(i);
            mesh.line({v,-1.4f,6},{v,-1.4f,-28},i%5 ? grid : bright);
            mesh.line({-22,-1.4f,-v},{22,-1.4f,-v},i%5 ? grid : bright);
        }
        auto sphere = [](int yaw, int pitch) -> Vec {
            return {float(17*std::sin(yaw*rad)*std::cos(pitch*rad)),float(17*std::sin(pitch*rad)),
                    float(-17*std::cos(yaw*rad)*std::cos(pitch*rad))};
        };
        for (int yaw=-180;yaw<180;yaw+=5)
            for (int pitch : {-30,-15,0,15,30})
                mesh.line(sphere(yaw,pitch),sphere(yaw+5,pitch),pitch ? grid : bright);
        for (int yaw=-180;yaw<180;yaw+=15)
            for (int pitch=-30;pitch<30;pitch+=5)
                mesh.line(sphere(yaw,pitch),sphere(yaw,pitch+5),grid);
        for (size_t i=0;i<aim.targets().size();++i) {
            const auto& t = aim.targets()[i];
            const Vec n=t.position.normalized();
            const Vec u=aim.moving() ? camera.rotation.rotatedVector({1,0,0}) :
                                       QVector3D::crossProduct(n,{0,1,0}).normalized();
            const Vec v=aim.moving() ? camera.rotation.rotatedVector({0,1,0}) : QVector3D::crossProduct(u,n);
            const auto accent = aim.aimed == i ? teal : Color{.98f,.65f,.29f,1};
            auto at = [&](int k, float scale) {
                return t.position + t.radius*scale*(u*float(std::cos(k*rad*15))+v*float(std::sin(k*rad*15)));
            };
            for (int k=0;k<24;++k) {
                mesh.tri(t.position,at(k,1),at(k+1,1),{.16f,.22f,.25f,1});
                for (float scale : {1.f,.67f,.32f})
                    mesh.line(at(k,scale),at(k+1,scale),accent);
            }
        }
    }
    shader->bind();
    shader->setUniformValue("mvp",matrix);
    QOpenGLVertexArrayObject::Binder bind(&vao);
    buffer.bind();
    shader->enableAttributeArray(0);
    shader->enableAttributeArray(1);
    shader->setAttributeBuffer(0,GL_FLOAT,offsetof(Vertex,point),3,sizeof(Vertex));
    shader->setAttributeBuffer(1,GL_FLOAT,offsetof(Vertex,color),4,sizeof(Vertex));
    auto draw = [&](const std::vector<Vertex>& vertices, GLenum primitive) {
        if (vertices.empty()) return;
        buffer.allocate(vertices.data(),int(vertices.size()*sizeof(Vertex)));
        glDrawArrays(primitive,0,GLsizei(vertices.size()));
    };
    draw(mesh.faces,GL_TRIANGLES);
    draw(mesh.lines,GL_LINES);
    if (!overlay.faces.empty()) {
        glDepthMask(GL_FALSE);
        draw(overlay.faces,GL_TRIANGLES);
        draw(overlay.lines,GL_LINES);
        glDepthMask(GL_TRUE);
    }
    buffer.release();
    shader->release();
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_DEPTH_TEST);
}

void SceneViewport::paintGL()
{
    if (!ready) {
        QPainter p(this);
        p.fillRect(rect(), QColor("#101d29"));
        p.setPen(Qt::white);
        p.drawText(rect(),Qt::AlignCenter,"OpenGL 3.3 Core is required for the scene.");
        return;
    }
    drawScene(rect(),view==1);
    const QRect inset(width()*2/3-12,14,width()/3,height()/3);
    if (view==2) drawScene(inset,true);
    glViewport(0,0,qRound(width()*devicePixelRatioF()),qRound(height()*devicePixelRatioF()));
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing);
    p.setPen(QColor("#a6c4d1"));
    const bool boxLock=aim.moving() && aim.marker.mode==MarkerMode::Lock;
    p.drawText(18,28,view==1 ? "HEAD POSE   /   DRAG TO ORBIT" :
        boxLock ? (aim.confirmingLock() ? "LOCK   /   KEEP MARKER INSIDE THE BOX" :
                                         "LOCK   /   SPACE OR CLICK INSIDE 4° × 4°") :
        aim.moving() ? "IR   /   SWEEP ACROSS THE MARKER" : "HEAD AIM   /   ALIGN THE RETICLE");
    if (view==2) {
        p.drawRect(inset);
        p.drawText(inset.adjusted(8,5,0,0),Qt::AlignLeft|Qt::AlignTop,"HEAD POSE");
    }
    if (view==1) return;
    const QPointF c(width()/2.,height()/2.);
    p.setPen(QPen(aim.aimed ? QColor("#63f3d3") : QColor("#d3e9f1"),1.5));
    if (boxLock) {
        const auto halfPixels=c.y()*lockHalfSlope()/std::tan(fov*rad/2);
        p.drawRect(QRectF(c-QPointF(halfPixels,halfPixels),c+QPointF(halfPixels,halfPixels)));
    } else {
        for (const QPointF d : {QPointF(1,0),QPointF(-1,0),QPointF(0,1),QPointF(0,-1)})
            p.drawLine(c+7*d,c+19*d);
    }
    p.drawEllipse(c,1.6,1.6);
    p.drawArc(QRectF(c-QPointF(25,25),QSizeF(50,50)),90*16,-int(aim.progress*360*16));
    auto matrix = viewMatrix(camera,fov,rect());
    auto screen = [&](QVector4D clip) -> QPointF {
        return {c.x()*(1+clip.x()/clip.w()),c.y()*(1-clip.y()/clip.w())};
    };
    if (ladder) {
        p.setPen(QColor(142,198,215,150));
        auto forward = camera.forward();
        const auto yaw = std::atan2(-forward.x(),-forward.z());
        for (int pitch=-75;pitch<=75;pitch+=10) {
            const float y = float(std::sin(pitch*rad)), r = float(std::cos(pitch*rad));
            const auto q = matrix * QVector4D(camera.eye+Vec(float(-std::sin(yaw)*r),y,float(-std::cos(yaw)*r))*10,1);
            if (q.w() <= 0) continue;
            auto at = screen(q);
            if ((at-c).manhattanLength() < 38 || !rect().contains(at.toPoint())) continue;
            p.drawLine(at-QPointF(11,0),at+QPointF(11,0));
            p.drawText(at+QPointF(15,4),QString::number(pitch)+"°");
        }
    }
    if (aim.targets().size()==1) {
        auto q = matrix * QVector4D(aim.targets().front().position,1);
        if (q.w()<=0 || std::abs(q.x())>q.w() || std::abs(q.y())>q.w()) {
            QPointF d(q.x(),-q.y());
            if (d.manhattanLength()<.001) d={0,1};
            const auto edge=std::max(std::abs(d.x())/(c.x()-32),std::abs(d.y())/(c.y()-42));
            const auto at=c+d/edge;
            d /= std::hypot(d.x(),d.y());
            QPointF normal(-d.y(),d.x());
            p.setPen(QPen(QColor("#f8ad55"),2));
            p.drawPolyline(QPolygonF{at-11*d+7*normal,at,at-11*d-7*normal});
        }
    }
    if (!live || now < aim.feedbackUntil) {
        p.setPen(live && aim.lastHit ? QColor("#63f3d3") : QColor("#efbc76"));
        p.drawText(rect().adjusted(12,0,-12,-42),Qt::AlignHCenter|Qt::AlignBottom,
                   !live ? "Waiting for OpenTrack • Select Mouse to try the scene" :
                   QString("%1   %2° error   ·   %3 ms").arg(aim.lastHit ?
                       (boxLock ? "Locked" : aim.moving() ? "Acquired" : "Aligned") :
                       (boxLock ? "Outside lock box" : "Miss"))
                       .arg(aim.score.error,0,'f',2).arg(aim.score.acquireMs));
    }
}

void SceneViewport::mousePressEvent(QMouseEvent* e)
{
    if (e->button()==Qt::LeftButton || e->button()==Qt::RightButton) {
        down=previous=e->position().toPoint();
        dragged=false;
    }
}
void SceneViewport::mouseMoveEvent(QMouseEvent* e)
{
    if (!(e->buttons()&(Qt::LeftButton|Qt::RightButton))) return;
    const auto point=e->position().toPoint();
    if (!dragged && (point-down).manhattanLength()<4) return;
    dragged=true;
    const auto delta=point-previous;
    previous=point;
    if (view==1 || (view==2 && down.x()>=width()*2/3-12 && down.y()<=height()/3+14)) {
        orbit=std::remainder(orbit+delta.x()*.45f,360.f);
        elevation=std::clamp(elevation+delta.y()*.45f,-80.f,80.f);
    } else if (mouse && look) look(delta);
    update();
}
void SceneViewport::mouseReleaseEvent(QMouseEvent* e)
{
    if (e->button()==Qt::LeftButton && !dragged && view!=1 && trigger) trigger();
}
