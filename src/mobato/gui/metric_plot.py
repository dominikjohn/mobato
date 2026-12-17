"""Every metric's score over a sweep's candidates, each curve scaled to its
own range, with each metric's peak marked. Clicking picks a candidate."""

from __future__ import annotations

import math
from typing import Mapping

from qtpy.QtCore import QPointF, QRectF, Qt, Signal
from qtpy.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF
from qtpy.QtWidgets import QSizePolicy, QToolTip, QWidget

from mobato.gui import style

#: Series colours in fixed order, by metric.
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300",
          "#6250d6", "#e34948")

LEFT, RIGHT, TOP, BOTTOM = 14, 14, 30, 26
LEGEND_GAP = 18


def nice_ticks(low: float, high: float, count: int = 6) -> list[float]:
    """Round tick positions covering [low, high]."""
    if not high > low:
        return [low]
    raw = (high - low) / max(count - 1, 1)
    magnitude = 10 ** math.floor(math.log10(raw))
    step = min((m * magnitude for m in (1, 2, 2.5, 5, 10)
                if m * magnitude >= raw), default=raw)
    first = math.ceil(low / step) * step
    ticks, value = [], first
    while value <= high + 1e-9 * step:
        ticks.append(round(value, 10))
        value += step
    return ticks


class MetricPlot(QWidget):
    """`set_data({value: {metric: score}}, peaks, chosen)`; `picked` emits the
    candidate value nearest a click."""

    picked = Signal(float)

    def __init__(self, unit: str = "px", parent=None):
        super().__init__(parent)
        self.unit = unit
        self.metrics: dict[float, dict[str, float]] = {}
        self.names: list[str] = []
        self.peaks: dict[str, float] = {}
        self.chosen: str | None = None
        self.selected: float | None = None
        self.hidden: set[str] = set()
        self._legend: list[tuple[QRectF, str]] = []
        self.setMinimumHeight(190)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.setMouseTracking(True)

    def set_data(self, metrics: Mapping[float, Mapping[str, float]],
                 peaks: Mapping[str, float] | None = None,
                 chosen: str | None = None) -> None:
        self.metrics = {float(v): dict(s) for v, s in sorted(metrics.items())}
        order: list[str] = []
        for scores in self.metrics.values():
            order.extend(name for name in scores if name not in order)
        self.names = order
        self.peaks = dict(peaks or {})
        self.chosen = chosen
        self.update()

    def set_selected(self, value: float | None) -> None:
        self.selected = value
        self.update()

    def colour(self, name: str) -> QColor:
        index = self.names.index(name) if name in self.names else 0
        return QColor(SERIES[index % len(SERIES)])

    # ------------------------------------------------------------- geometry

    def _area(self) -> QRectF:
        return QRectF(LEFT, TOP, self.width() - LEFT - RIGHT,
                      self.height() - TOP - BOTTOM)

    def _span(self) -> tuple[float, float]:
        values = list(self.metrics)
        low, high = min(values), max(values)
        if high == low:
            low, high = low - 1, high + 1
        pad = (high - low) * 0.03
        return low - pad, high + pad

    def _x(self, value: float) -> float:
        area, (low, high) = self._area(), self._span()
        return area.left() + (value - low) / (high - low) * area.width()

    def _curve(self, name: str) -> list[tuple[float, float]]:
        """(value, score scaled to 0..1) for the candidates scored by `name`."""
        points = [(v, s[name]) for v, s in self.metrics.items()
                  if name in s and math.isfinite(s[name])]
        if not points:
            return []
        scores = [s for _, s in points]
        low, high = min(scores), max(scores)
        spread = high - low
        return [(v, (s - low) / spread if spread > 0 else 0.5)
                for v, s in points]

    # ------------------------------------------------------------- painting

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt's name
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor(style.PANEL))
        font = QFont(self.font())
        font.setPointSizeF(max(font.pointSizeF() - 1, 8))
        painter.setFont(font)
        metrics = painter.fontMetrics()
        area = self._area()

        if not self.metrics:
            painter.setPen(QColor(style.MUTED))
            painter.drawText(area, Qt.AlignCenter,
                             "No scores yet: they appear as candidates finish")
            return

        # Grid and axis.
        grid = QPen(QColor(style.RAISED), 1)
        painter.setPen(grid)
        for fraction in (0.0, 0.5, 1.0):
            y = area.bottom() - fraction * area.height()
            painter.drawLine(QPointF(area.left(), y), QPointF(area.right(), y))
        low, high = self._span()
        painter.setPen(QColor(style.MUTED))
        for tick in nice_ticks(low, high):
            x = self._x(tick)
            painter.drawLine(QPointF(x, area.bottom()), QPointF(x, area.bottom() + 3))
            text = f"{tick:g}"
            painter.drawText(QRectF(x - 40, area.bottom() + 4, 80, BOTTOM - 4),
                             Qt.AlignHCenter | Qt.AlignTop, text)
        painter.drawText(QRectF(area.right() - 60, area.bottom() + 4, 60,
                                BOTTOM - 4), Qt.AlignRight | Qt.AlignTop,
                         self.unit)

        if self.selected is not None:
            pen = QPen(QColor(style.FAINT), 1, Qt.DashLine)
            painter.setPen(pen)
            x = self._x(self.selected)
            painter.drawLine(QPointF(x, area.top()), QPointF(x, area.bottom()))

        # Curves, the chosen metric last and widest.
        drawn = [n for n in self.names if n not in self.hidden]
        drawn.sort(key=lambda n: n == self.chosen)
        for name in drawn:
            colour = self.colour(name)
            points = [QPointF(self._x(v), area.bottom() - y * area.height())
                      for v, y in self._curve(name)]
            if not points:
                continue
            path = QPainterPath(points[0])
            for point in points[1:]:
                path.lineTo(point)
            width = 3.0 if name == self.chosen else 2.0
            painter.setPen(QPen(colour, width, Qt.SolidLine, Qt.RoundCap,
                                Qt.RoundJoin))
            painter.setBrush(Qt.NoBrush)
            painter.drawPath(path)
            painter.setPen(QPen(QColor(style.PANEL), 2))
            painter.setBrush(colour)
            for point in points:
                painter.drawEllipse(point, 4, 4)
            peak = self.peaks.get(name)
            if peak is not None:
                x = self._x(peak)
                painter.setPen(Qt.NoPen)
                painter.setBrush(colour)
                painter.drawPolygon(QPolygonF([
                    QPointF(x - 5, area.top() - 9), QPointF(x + 5, area.top() - 9),
                    QPointF(x, area.top() - 2)]))

        # Legend: swatch, then the name and its peak in text colour.
        self._legend = []
        x = float(LEFT)
        for name in self.names:
            peak = self.peaks.get(name)
            text = name + (f" {peak:+.2f}" if peak is not None else "")
            width = metrics.horizontalAdvance(text) + 22
            rect = QRectF(x, 2, width, 16)
            off = name in self.hidden
            colour = self.colour(name)
            if off:
                colour.setAlpha(60)
            painter.setPen(QPen(colour, 3.0 if name == self.chosen else 2.0,
                                Qt.SolidLine, Qt.RoundCap))
            painter.drawLine(QPointF(x, 10), QPointF(x + 14, 10))
            ink = QColor(style.FAINT if off else style.TEXT)
            painter.setPen(ink)
            painter.drawText(QRectF(x + 18, 2, width, 16),
                             Qt.AlignLeft | Qt.AlignVCenter, text)
            self._legend.append((rect, name))
            x += width + LEGEND_GAP

    # ------------------------------------------------------------- input

    def _nearest(self, x: float) -> float | None:
        if not self.metrics:
            return None
        return min(self.metrics, key=lambda v: abs(self._x(v) - x))

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt's name
        position = event.pos()
        for rect, name in self._legend:
            if rect.contains(QPointF(position)):
                self.hidden ^= {name}
                self.update()
                return
        value = self._nearest(position.x())
        if value is not None and self._area().adjusted(-8, 0, 8, 0).contains(
                QPointF(position)):
            self.picked.emit(value)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt's name
        position = event.pos()
        if not self._area().contains(QPointF(position)):
            QToolTip.hideText()
            return
        value = self._nearest(position.x())
        if value is None:
            return
        scores = self.metrics[value]
        lines = [f"{value:+.2f} {self.unit}"] + [
            f"{name}: {scores[name]:.5g}" for name in self.names if name in scores]
        QToolTip.showText(event.globalPos(), "\n".join(lines), self)


__all__ = ["MetricPlot", "SERIES", "nice_ticks"]
