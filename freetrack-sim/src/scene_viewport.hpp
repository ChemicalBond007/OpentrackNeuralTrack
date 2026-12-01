#pragma once

#include "aim_engine.hpp"
#include <QOpenGLBuffer>
#include <QOpenGLFunctions_3_3_Core>
#include <QOpenGLShaderProgram>
#include <QOpenGLVertexArrayObject>
#include <QOpenGLWidget>
#include <functional>

class SceneViewport : public QOpenGLWidget, protected QOpenGLFunctions_3_3_Core {
public:
    explicit SceneViewport(const AimEngine& aim);
    ~SceneViewport() override;
    Camera camera;
    std::optional<Camera> raw;
    bool ghost = true, ladder = true, mouse = false, live = false;
    int view = 0, fov = 75;
    double now = 0;
    std::function<void(QPoint)> look;
    std::function<void()> trigger;
protected:
    void initializeGL() override;
    void paintGL() override;
    void mousePressEvent(QMouseEvent*) override;
    void mouseMoveEvent(QMouseEvent*) override;
    void mouseReleaseEvent(QMouseEvent*) override;
private:
    void drawScene(const QRect& rect, bool external);
    void cleanup();
    const AimEngine& aim;
    std::unique_ptr<QOpenGLShaderProgram> shader;
    QOpenGLBuffer buffer;
    QOpenGLVertexArrayObject vao;
    bool ready = false;
    QPoint down, previous;
    bool dragged = false;
    float orbit = 26, elevation = 16;
};
