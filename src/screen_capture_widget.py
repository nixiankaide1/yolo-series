"""
屏幕捕获覆盖层组件 — 用于选择屏幕区域进行实时捕获
包含 ScreenCaptureWidget（静态选择）和 ResizableTransparentWindow（可拖拽调整）
"""

from PyQt5.QtWidgets import QWidget, QRubberBand, QApplication, QDesktopWidget
from PyQt5.QtCore import Qt, QRect, QPoint, QSize, pyqtSignal
from PyQt5.QtGui import QPainter, QPen, QColor


class ScreenCaptureWidget(QWidget):
    capture_finished = pyqtSignal(QRect)

    def __init__(self):
        super().__init__()
        self.setWindowFlags(Qt.WindowStaysOnTopHint | Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.rubberband = QRubberBand(QRubberBand.Rectangle, self)
        self.origin = QPoint()
        self.current = QPoint()
        self.screen = QApplication.primaryScreen().grabWindow(QDesktopWidget().winId())
        self.initial_rect = None

    def set_initial_rect(self, rect):
        self.initial_rect = rect
        self.origin = rect.topLeft()
        self.current = rect.bottomRight()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.drawPixmap(self.rect(), self.screen)
        painter.fillRect(self.rect(), QColor(0, 0, 0, 100))
        if self.initial_rect:
            painter.setPen(QPen(Qt.red, 2, Qt.SolidLine))
            painter.drawRect(self.initial_rect)
        elif not self.origin.isNull() and not self.current.isNull():
            painter.setPen(QPen(Qt.red, 2, Qt.SolidLine))
            painter.drawRect(QRect(self.origin, self.current))

    def mousePressEvent(self, event):
        self.origin = event.pos()
        self.current = self.origin
        self.rubberband.setGeometry(QRect(self.origin, self.current))
        self.rubberband.show()
        self.initial_rect = None
        self.update()

    def mouseMoveEvent(self, event):
        self.current = event.pos()
        self.rubberband.setGeometry(QRect(self.origin, self.current).normalized())
        self.update()

    def mouseReleaseEvent(self, event):
        self.rubberband.hide()
        current = event.pos()
        capture_rect = QRect(self.origin, current).normalized()
        if capture_rect.width() > 0 and capture_rect.height() > 0:
            self.capture_finished.emit(capture_rect)
        self.close()


class ResizableTransparentWindow(QWidget):
    capture_updated = pyqtSignal(QRect)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setGeometry(QApplication.primaryScreen().geometry())

        self.rubberband = QRubberBand(QRubberBand.Rectangle, self)
        self.origin = QPoint()
        self.current = QPoint()
        self.dragging = False
        self.resizing = False
        self.initial_selection = True

    def paintEvent(self, event):
        painter = QPainter(self)
        if self.initial_selection:
            painter.fillRect(self.rect(), QColor(0, 0, 0, 100))
        else:
            painter.setPen(QPen(QColor(255, 0, 0), 2, Qt.SolidLine))
            painter.drawRect(self.rect())

    def mousePressEvent(self, event):
        if self.initial_selection:
            self.origin = event.pos()
            self.current = self.origin
            self.rubberband.setGeometry(QRect(self.origin, self.current))
            self.rubberband.show()
        else:
            self.dragging = True
            self.drag_start_position = event.pos()

    def mouseMoveEvent(self, event):
        if self.initial_selection:
            self.current = event.pos()
            self.rubberband.setGeometry(QRect(self.origin, self.current).normalized())
        elif self.dragging:
            delta = event.pos() - self.drag_start_position
            self.move(self.pos() + delta)
            self.capture_updated.emit(self.geometry())

    def mouseReleaseEvent(self, event):
        if self.initial_selection:
            self.rubberband.hide()
            selected_rect = QRect(self.origin, self.current).normalized()
            if selected_rect.width() > 10 and selected_rect.height() > 10:
                self.setGeometry(selected_rect)
                self.initial_selection = False
                self.show()
                self.capture_updated.emit(self.geometry())
            else:
                self.close()
        else:
            self.dragging = False
            self.capture_updated.emit(self.geometry())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not self.initial_selection:
            self.capture_updated.emit(self.geometry())
