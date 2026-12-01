#include "main_window.hpp"

#include <QApplication>
#include <QIcon>
#include <QPalette>
#include <QSurfaceFormat>

int main(int argc,char** argv)
{
    QSurfaceFormat format;
    format.setVersion(3,3);
    format.setProfile(QSurfaceFormat::CoreProfile);
    format.setDepthBufferSize(24);
    QSurfaceFormat::setDefaultFormat(format);
    QApplication app(argc,argv);
    app.setWindowIcon(QIcon(":/freetrack-studio.png"));
    app.setStyle("Fusion");
    QPalette palette;
    palette.setColor(QPalette::Window,QColor("#182734"));
    palette.setColor(QPalette::Base,QColor("#101d29"));
    palette.setColor(QPalette::Button,QColor("#263d4d"));
    palette.setColor(QPalette::Highlight,QColor("#39756e"));
    for (auto role : {QPalette::WindowText,QPalette::Text,QPalette::ButtonText,QPalette::HighlightedText})
        palette.setColor(role,QColor("#dceaf0"));
    app.setPalette(palette);
    MainWindow window;
    window.show();
    return app.exec();
}
