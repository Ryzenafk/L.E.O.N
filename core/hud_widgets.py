"""
core/hud_widgets.py - the painted widgets behind the glass-HUD front end.

Everything here is drawn with QPainter, in software, with no extra packages:
the same budget the rest of the HUD already lives in. Nothing hard-codes a
colour. Every colour is read from the palette class `C` in ui.py at PAINT time
(bound once through bind_palette), so the accent picker re-tints the whole
interface live, exactly as it did before this module existed.

Widgets
    HudFrame      the window background: bezel outline + corner brackets
    HeaderBezel   the notched title plate across the top
    GlassPanel    a titled, translucent, rounded panel (the building block)
    RingGauge     circular gauge (CPU / MEM / GPU)
    StatChip      small two-line readout with a mini bar (NET / TMP / UP)
    WaveScope     scrolling audio trace driven by the real voice level
    AreaChart     two-series history chart with a filled main series
    BarChart      per-core load bars
    StatusTable   zebra key/value rows
    DockBar       chamfered plate that holds the bottom buttons
    DockButton    glyph + label button (dock buttons and shortcut tiles)
    OrbScene      the centre-piece: sphere, orbit rings, beams, platform
"""
from __future__ import annotations

import math
import random

from PyQt6.QtCore import QLineF, QPointF, QRectF, QSize, Qt, QTimer
from PyQt6.QtGui import (
    QBrush, QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen,
    QPolygonF, QRadialGradient,
)
from PyQt6.QtWidgets import QPushButton, QVBoxLayout, QWidget

# ── palette binding ──────────────────────────────────────────────────────────
_C = None


def bind_palette(c) -> None:
    """Point this module at ui.C. Called once, right after C is defined."""
    global _C
    _C = c


def _pal(name: str) -> str:
    return getattr(_C, name)


def mix(a, b, t: float) -> QColor:
    """Opaque blend of two colours (hex strings or QColors), t=0 -> a, t=1 -> b."""
    ca, cb = QColor(a), QColor(b)
    t = max(0.0, min(1.0, float(t)))
    return QColor(int(ca.red() + (cb.red() - ca.red()) * t),
                  int(ca.green() + (cb.green() - ca.green()) * t),
                  int(ca.blue() + (cb.blue() - ca.blue()) * t))


def col(name: str, a: float = 1.0) -> QColor:
    """Palette colour by name, with alpha 0..1."""
    c = QColor(_pal(name))
    c.setAlpha(int(255 * max(0.0, min(1.0, float(a)))))
    return c


def tint(base, a: float) -> QColor:
    """Any colour with alpha 0..1."""
    c = QColor(base)
    c.setAlpha(int(255 * max(0.0, min(1.0, float(a)))))
    return c


def glass(t: float) -> QColor:
    """The panel body colour: the background lifted toward the accent by t."""
    return mix(_pal("BG"), _pal("PRI"), t)


def load_colour(pct: float, base: str = "PRI") -> QColor:
    """Same thresholds the old MetricBar used: amber past 65 %, red past 85 %."""
    if pct > 85:
        return col("RED")
    if pct > 65:
        return col("ACC")
    return col(base)


# ── fonts ────────────────────────────────────────────────────────────────────
_SANS = ["Bahnschrift", "Segoe UI", "SF Pro Display", "Helvetica Neue",
         "Roboto", "DejaVu Sans", "Arial"]
_MONO = ["Cascadia Mono", "Consolas", "SF Mono", "Menlo", "DejaVu Sans Mono",
         "Courier New"]
_FONTS: dict = {}


def hud_font(pt: float, bold: bool = False, mono: bool = False,
             spacing: float = 0.0) -> QFont:
    key = (float(pt), bool(bold), bool(mono), float(spacing))
    f = _FONTS.get(key)
    if f is None:
        f = QFont()
        f.setFamilies(_MONO if mono else _SANS)
        f.setPointSizeF(float(pt))
        f.setBold(bool(bold))
        if spacing:
            f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, float(spacing))
        _FONTS[key] = f
    return f


def _px_font(px: int, bold: bool = True, spacing: float = 0.0) -> QFont:
    """A font sized in pixels - used where the size follows a radius."""
    f = QFont()
    f.setFamilies(_SANS)
    f.setPixelSize(max(6, int(px)))
    f.setBold(bool(bold))
    if spacing:
        f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, float(spacing))
    return f


_AL = Qt.AlignmentFlag
_LEFT = _AL.AlignLeft | _AL.AlignVCenter
_RIGHT = _AL.AlignRight | _AL.AlignVCenter
_CENTER = _AL.AlignCenter


def _round_pen(color, width: float) -> QPen:
    pen = QPen(color, float(width))
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    return pen


def _alive(w: QWidget) -> bool:
    """True when the widget can actually be seen (not hidden / minimised)."""
    try:
        return w.isVisible() and not w.window().isMinimized()
    except Exception:
        return True


# ═════════════════════════════════════════════════════════════════════════════
#  Frame, header, panel
# ═════════════════════════════════════════════════════════════════════════════
class HudFrame(QWidget):
    """The window background: flat base, a double bezel line, corner brackets."""

    def paintEvent(self, _):
        p = QPainter(self)
        if not p.isActive():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = float(self.width()), float(self.height())
        p.fillRect(QRectF(0.0, 0.0, w, h), QColor(_pal("BG")))

        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(glass(0.30), 1.4))
        p.drawRoundedRect(QRectF(3.0, 3.0, w - 6.0, h - 6.0), 14.0, 14.0)
        p.setPen(QPen(glass(0.13), 1.0))
        p.drawRoundedRect(QRectF(7.0, 7.0, w - 14.0, h - 14.0), 11.0, 11.0)

        arm = 30.0
        p.setPen(_round_pen(col("PRI", 0.85), 2.0))
        for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
            x = 3.0 if sx > 0 else w - 3.0
            y = 3.0 if sy > 0 else h - 3.0
            path = QPainterPath()
            path.moveTo(x, y + sy * arm)
            path.lineTo(x, y + sy * 14.0)
            path.quadTo(x, y, x + sx * 14.0, y)
            path.lineTo(x + sx * arm, y)
            p.drawPath(path)
        p.end()


class HeaderBezel(QWidget):
    """The notched plate across the top. Child labels sit on top of it."""

    def paintEvent(self, _):
        p = QPainter(self)
        if not p.isActive():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = float(self.width()), float(self.height())
        cx = w / 2.0
        top = 14.0                       # the side rails
        low = h - 9.0                    # the line that cups the title
        half = min(250.0, w * 0.26)      # half-width of the cup
        slope = 26.0

        rail = QPainterPath()
        rail.moveTo(18.0, top)
        rail.lineTo(cx - half - slope, top)
        rail.lineTo(cx - half, low)
        rail.lineTo(cx + half, low)
        rail.lineTo(cx + half + slope, top)
        rail.lineTo(w - 18.0, top)

        plate = QPainterPath(rail)
        plate.lineTo(w - 18.0, top - 2.0)
        plate.lineTo(18.0, top - 2.0)
        plate.closeSubpath()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(glass(0.07)))
        cup = QPainterPath()
        cup.moveTo(cx - half - slope, top)
        cup.lineTo(cx - half, low)
        cup.lineTo(cx + half, low)
        cup.lineTo(cx + half + slope, top)
        cup.closeSubpath()
        p.drawPath(cup)

        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(_round_pen(col("PRI", 0.16), 6.0))
        p.drawPath(rail)
        p.setPen(_round_pen(col("PRI", 0.55), 1.6))
        p.drawPath(rail)

        # the light pooled under the title
        p.setPen(Qt.PenStyle.NoPen)
        g = QRadialGradient(cx, low, half * 0.9)
        g.setColorAt(0.0, col("PRI", 0.55))
        g.setColorAt(1.0, col("PRI", 0.0))
        p.setBrush(QBrush(g))
        p.save()
        p.translate(0.0, low)
        p.scale(1.0, 0.09)
        p.translate(0.0, -low)
        p.drawEllipse(QPointF(cx, low), half * 0.9, half * 0.9)
        p.restore()

        # slanted tick marks on the rails
        p.setPen(_round_pen(col("PRI", 0.65), 2.4))
        for k in range(4):
            x = 150.0 + k * 11.0
            p.drawLine(QPointF(x, top + 11.0), QPointF(x + 6.0, top + 4.0))
            x2 = w - 150.0 - k * 11.0
            p.drawLine(QPointF(x2, top + 11.0), QPointF(x2 - 6.0, top + 4.0))
        p.end()


class GlassPanel(QWidget):
    """Titled translucent panel. Put children in `.body` (a QVBoxLayout)."""

    RADIUS = 9.0

    def __init__(self, title: str = "", parent=None,
                 pad: tuple = (12, 34, 12, 12)):
        super().__init__(parent)
        self._title = title
        self._badge = ""
        self._badge_tone = "TEXT_DIM"
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(int(pad[0]), int(pad[1]),
                                     int(pad[2]), int(pad[3]))
        self.body.setSpacing(6)

    def set_title(self, text: str) -> None:
        if text != self._title:
            self._title = text
            self.update()

    def set_badge(self, text: str, tone: str = "TEXT_DIM") -> None:
        if text != self._badge or tone != self._badge_tone:
            self._badge, self._badge_tone = text, tone
            self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        if not p.isActive():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = float(self.width()), float(self.height())
        r = self.RADIUS
        box = QRectF(1.0, 1.0, w - 2.0, h - 2.0)

        g = QLinearGradient(0.0, 0.0, 0.0, h)
        g.setColorAt(0.0, glass(0.17))
        g.setColorAt(1.0, glass(0.07))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(g))
        p.drawRoundedRect(box, r, r)

        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(glass(0.34), 1.0))
        p.drawRoundedRect(box, r, r)

        # the two lit corners: top-left and bottom-right
        arm = 26.0
        p.setPen(_round_pen(col("PRI", 0.28), 4.5))
        for tl in (True, False):
            p.drawPath(self._corner(box, r, arm, tl))
        p.setPen(_round_pen(col("PRI", 0.95), 1.8))
        for tl in (True, False):
            p.drawPath(self._corner(box, r, arm, tl))

        # title row
        p.setFont(hud_font(9.0, True, spacing=0.7))
        p.setPen(QPen(col("WHITE")))
        p.drawText(QRectF(14.0, 5.0, max(10.0, w - 110.0), 22.0), _LEFT,
                   self._title)

        # three dots, top right
        p.setPen(Qt.PenStyle.NoPen)
        for i in range(3):
            p.setBrush(QBrush(col("TEXT_MED", 0.9 - i * 0.22)))
            p.drawEllipse(QPointF(w - 14.0 - i * 7.0, 16.0), 1.6, 1.6)
        if self._badge:
            p.setFont(hud_font(7.0, True, spacing=0.8))
            p.setPen(QPen(col(self._badge_tone)))
            p.drawText(QRectF(w - 130.0, 5.0, 96.0, 22.0), _RIGHT, self._badge)
        p.end()

    @staticmethod
    def _corner(box: QRectF, r: float, arm: float, top_left: bool) -> QPainterPath:
        x, y, w, h = box.x(), box.y(), box.width(), box.height()
        path = QPainterPath()
        if top_left:
            path.moveTo(x, y + r + arm)
            path.lineTo(x, y + r)
            path.arcTo(QRectF(x, y, 2.0 * r, 2.0 * r), 180.0, -90.0)
            path.lineTo(x + r + arm, y)
        else:
            path.moveTo(x + w, y + h - r - arm)
            path.lineTo(x + w, y + h - r)
            path.arcTo(QRectF(x + w - 2.0 * r, y + h - 2.0 * r, 2.0 * r, 2.0 * r),
                       0.0, -90.0)
            path.lineTo(x + w - r - arm, y + h)
        return path


# ═════════════════════════════════════════════════════════════════════════════
#  Gauges and charts
# ═════════════════════════════════════════════════════════════════════════════
class RingGauge(QWidget):
    """A ring that fills clockwise from the top. set_value(pct, text)."""

    def __init__(self, label: str, sub: str = "", base: str = "PRI", parent=None):
        super().__init__(parent)
        self._label, self._sub, self._base = label, sub, base
        self._value, self._text = 0.0, "--"
        self.setMinimumSize(60, 86)

    def set_value(self, pct: float, text: str) -> None:
        v = max(0.0, min(100.0, float(pct)))
        if v == self._value and text == self._text:
            return
        self._value, self._text = v, text
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        if not p.isActive():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = float(self.width()), float(self.height())
        foot = 30.0
        d = max(30.0, min(w - 4.0, h - foot))
        cx, cy = w / 2.0, d / 2.0 + 1.0
        rad = d / 2.0 - 5.0
        box = QRectF(cx - rad, cy - rad, rad * 2.0, rad * 2.0)

        # soft halo, track
        p.setBrush(Qt.BrushStyle.NoBrush)
        halo = QRadialGradient(cx, cy, rad + 6.0)
        halo.setColorAt(0.70, col("PRI", 0.0))
        halo.setColorAt(1.0, col("PRI", 0.10))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(halo))
        p.drawEllipse(QPointF(cx, cy), rad + 6.0, rad + 6.0)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(glass(0.20), 5.0))
        p.drawEllipse(QPointF(cx, cy), rad, rad)

        v = self._value
        na = self._text in ("N/A", "--")
        if v > 0.0 and not na:
            sweep = v * 3.6
            accent = load_colour(v, self._base)
            p.setPen(_round_pen(tint(accent, 0.20), 9.0))
            p.drawArc(box, 90 * 16, int(-sweep * 16))
            dim = mix(_pal("BG"), accent, 0.40)
            segs = 18
            for i in range(segs):
                a0 = sweep * i / segs
                span = sweep / segs + 1.2
                shade = mix(dim, accent, (i + 1) / segs)
                p.setPen(_round_pen(shade, 4.4))
                p.drawArc(box, int((90.0 - a0) * 16), int(-min(span, sweep - a0) * 16))
            tip = math.radians(90.0 - sweep)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(col("WHITE")))
            p.drawEllipse(QPointF(cx + rad * math.cos(tip), cy - rad * math.sin(tip)),
                          2.4, 2.4)

        p.setFont(hud_font(10.5, True))
        p.setPen(QPen(col("TEXT_DIM") if na else col("WHITE")))
        p.drawText(QRectF(cx - rad, cy - rad, rad * 2.0, rad * 2.0), _CENTER,
                   self._text)
        p.setFont(hud_font(7.5, True, spacing=0.9))
        p.setPen(QPen(col("TEXT")))
        p.drawText(QRectF(0.0, d + 1.0, w, 14.0), _CENTER, self._label)
        if self._sub:
            p.setFont(hud_font(6.5))
            p.setPen(QPen(col("TEXT_DIM")))
            p.drawText(QRectF(0.0, d + 13.0, w, 12.0), _CENTER, self._sub)
        p.end()


class StatChip(QWidget):
    """Two-line readout with a hairline meter. set_value(pct, text)."""

    def __init__(self, label: str, base: str = "PRI", parent=None):
        super().__init__(parent)
        self._label, self._base = label, base
        self._value, self._text = 0.0, "--"
        self.setFixedHeight(40)

    def set_value(self, pct: float, text: str) -> None:
        v = max(0.0, min(100.0, float(pct)))
        if v == self._value and text == self._text:
            return
        self._value, self._text = v, text
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        if not p.isActive():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = float(self.width()), float(self.height())
        box = QRectF(1.0, 1.0, w - 2.0, h - 2.0)
        p.setBrush(QBrush(glass(0.15)))
        p.setPen(QPen(glass(0.36), 1.0))
        p.drawRoundedRect(box, 7.0, 7.0)

        accent = load_colour(self._value, self._base)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(accent))
        p.drawEllipse(QPointF(10.0, 11.0), 2.2, 2.2)
        p.setFont(hud_font(6.8, True, spacing=0.8))
        p.setPen(QPen(col("TEXT_MED")))
        p.drawText(QRectF(16.0, 4.0, w - 20.0, 14.0), _LEFT, self._label)
        p.setFont(hud_font(9.0, True))
        na = self._text in ("N/A", "--")
        p.setPen(QPen(col("TEXT_DIM") if na else col("WHITE")))
        p.drawText(QRectF(8.0, 15.0, w - 16.0, 14.0), _LEFT, self._text)

        bx, bw, by = 8.0, w - 16.0, h - 6.0
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(glass(0.22)))
        p.drawRoundedRect(QRectF(bx, by, bw, 2.2), 1.1, 1.1)
        if self._value > 0.0 and not na:
            p.setBrush(QBrush(accent))
            p.drawRoundedRect(QRectF(bx, by, bw * self._value / 100.0, 2.2), 1.1, 1.1)
        p.end()


class WaveScope(QWidget):
    """Scrolling trace of the live audio level.

    `source` is a callable returning (level 0..1, caption). The envelope is the
    real voice/mic level; the per-column jitter only gives it the ragged look of
    an oscilloscope. At silence it settles to a small ripple, not a flat line.
    """

    def __init__(self, source, parent=None):
        super().__init__(parent)
        self._src = source
        self._n = 72
        self._hist = [0.0] * self._n
        self._seed = [random.random() for _ in range(self._n)]
        self._phase = 0.0
        self._tick = 0
        self._cap = "IDLE"
        self.setMinimumHeight(52)
        self._tmr = QTimer(self)
        self._tmr.timeout.connect(self._step)
        self._tmr.start(50)

    def _step(self):
        self._tick += 1
        try:
            lv, cap = self._src()
        except Exception:
            lv, cap = 0.0, "IDLE"
        self._cap = str(cap)
        self._phase += 0.35
        self._hist.pop(0)
        self._hist.append(max(0.0, min(1.0, float(lv))))
        if self._tick % 2 == 0:
            self._seed[random.randrange(self._n)] = random.random()
        busy = max(self._hist[-8:]) > 0.03
        if (busy or self._tick % 4 == 0) and _alive(self):
            self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        if not p.isActive():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = float(self.width()), float(self.height())
        x0, x1 = 6.0, w - 6.0
        y0, y1 = 3.0, h - 14.0
        mid = (y0 + y1) / 2.0
        half = (y1 - y0) / 2.0

        for f in (0.0, 0.5, -0.5):
            p.setPen(QPen(col("PRI", 0.07 if f else 0.16), 1.0))
            yy = mid - f * half * 2.0 * 0.5
            p.drawLine(QPointF(x0, yy), QPointF(x1, yy))

        step = (x1 - x0) / (self._n - 1)
        glow, core, peak = [], [], []
        for i in range(self._n):
            lv = self._hist[i]
            idle = 0.03 + 0.018 * math.sin(self._phase + i * 0.5)
            a = max(idle, lv) * (0.40 + 0.60 * self._seed[i])
            hh = min(half * 0.96, a * half * 1.25)
            x = x0 + i * step
            seg = QLineF(x, mid - hh, x, mid + hh)
            glow.append(seg)
            (peak if a > 0.5 else core).append(seg)
        p.setPen(_round_pen(col("PRI", 0.20), 3.6))
        p.drawLines(glow)
        p.setPen(_round_pen(col("PRI", 0.85), 1.4))
        p.drawLines(core)
        p.setPen(_round_pen(col("WHITE", 0.95), 1.6))
        p.drawLines(peak)

        p.setFont(hud_font(6.5, True, spacing=0.8))
        p.setPen(QPen(col("TEXT_DIM")))
        p.drawText(QRectF(6.0, h - 13.0, w * 0.5, 12.0), _LEFT, self._cap)
        p.drawText(QRectF(w * 0.5, h - 13.0, w * 0.5 - 6.0, 12.0), _RIGHT,
                   f"LEVEL {int(self._hist[-1] * 100):d}%")
        p.end()


class AreaChart(QWidget):
    """History of up to two series (0..100). The first one is filled."""

    def __init__(self, names=("CPU", "MEM"), bases=("PRI", "ACC2"),
                 points: int = 60, parent=None):
        super().__init__(parent)
        self._names, self._bases = list(names), list(bases)
        self._n = int(points)
        self._data = [[0.0] * self._n for _ in self._names]
        self.setMinimumHeight(60)

    def push(self, *vals: float) -> None:
        for k, v in enumerate(vals[:len(self._data)]):
            self._data[k].pop(0)
            self._data[k].append(max(0.0, min(100.0, float(v))))
        self.update()

    def _path(self, series, x0, x1, y0, y1) -> QPainterPath:
        n = len(series)
        pts = [QPointF(x0 + i * (x1 - x0) / (n - 1), y1 - v / 100.0 * (y1 - y0))
               for i, v in enumerate(series)]
        path = QPainterPath()
        path.moveTo(pts[0])
        for i in range(1, n - 1):
            m = QPointF((pts[i].x() + pts[i + 1].x()) / 2.0,
                        (pts[i].y() + pts[i + 1].y()) / 2.0)
            path.quadTo(pts[i], m)
        path.lineTo(pts[-1])
        return path

    def paintEvent(self, _):
        p = QPainter(self)
        if not p.isActive():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = float(self.width()), float(self.height())
        x0, x1 = 26.0, w - 8.0
        y0, y1 = 16.0, h - 5.0

        p.setFont(hud_font(6.0, False, mono=True))
        for lab, f in (("100", 0.0), ("50", 0.5), ("0", 1.0)):
            yy = y0 + f * (y1 - y0)
            p.setPen(QPen(col("PRI", 0.12), 1.0))
            p.drawLine(QPointF(x0, yy), QPointF(x1, yy))
            p.setPen(QPen(col("TEXT_DIM")))
            p.drawText(QRectF(0.0, yy - 6.0, x0 - 4.0, 12.0), _RIGHT, lab)

        for k in range(len(self._data) - 1, -1, -1):
            accent = col(self._bases[k])
            path = self._path(self._data[k], x0, x1, y0, y1)
            if k == 0:
                area = QPainterPath(path)
                area.lineTo(x1, y1)
                area.lineTo(x0, y1)
                area.closeSubpath()
                g = QLinearGradient(0.0, y0, 0.0, y1)
                g.setColorAt(0.0, tint(accent, 0.50))
                g.setColorAt(1.0, tint(accent, 0.02))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QBrush(g))
                p.drawPath(area)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(_round_pen(tint(accent, 0.20), 4.2 if k == 0 else 3.0))
            p.drawPath(path)
            p.setPen(_round_pen(accent, 1.7 if k == 0 else 1.2))
            p.drawPath(path)

        p.setFont(hud_font(6.5, True, spacing=0.6))
        x = w - 8.0
        for k in range(len(self._names) - 1, -1, -1):
            tw = 8.0 + 6.0 * len(self._names[k])
            p.setPen(QPen(col("TEXT_MED")))
            p.drawText(QRectF(x - tw, 1.0, tw, 12.0), _RIGHT, self._names[k])
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(col(self._bases[k])))
            p.drawEllipse(QPointF(x - tw - 5.0, 7.0), 2.2, 2.2)
            x -= tw + 16.0
        p.end()


class BarChart(QWidget):
    """Vertical bars, 0..100. Bars past 65 % / 85 % turn amber / red."""

    def __init__(self, caption: str = "", parent=None):
        super().__init__(parent)
        self._caption = caption
        self._vals: list = []
        self.setMinimumHeight(60)

    def set_values(self, vals) -> None:
        vals = [max(0.0, min(100.0, float(v))) for v in vals]
        if vals != self._vals:
            self._vals = vals
            self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        if not p.isActive():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = float(self.width()), float(self.height())
        x0, x1 = 8.0, w - 8.0
        y0, y1 = 16.0, h - 14.0

        for f in (0.0, 0.5, 1.0):
            yy = y0 + f * (y1 - y0)
            p.setPen(QPen(col("PRI", 0.12 if f < 1.0 else 0.30), 1.0))
            p.drawLine(QPointF(x0, yy), QPointF(x1, yy))

        n = len(self._vals)
        if n:
            gap = 4.0
            bw = max(3.0, (x1 - x0 - gap * (n - 1)) / n)
            p.setFont(hud_font(6.0, False, mono=True))
            for i, v in enumerate(self._vals):
                x = x0 + i * (bw + gap)
                bh = max(2.0, v / 100.0 * (y1 - y0))
                accent = load_colour(v)
                g = QLinearGradient(0.0, y1 - bh, 0.0, y1)
                g.setColorAt(0.0, accent)
                g.setColorAt(1.0, mix(_pal("BG"), accent, 0.30))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QBrush(g))
                p.drawRoundedRect(QRectF(x, y1 - bh, bw, bh), 1.5, 1.5)
                p.setBrush(QBrush(col("WHITE", 0.75)))
                p.drawRect(QRectF(x, y1 - bh, bw, 1.4))
                if bw >= 11.0 or i % 2 == 0:
                    p.setPen(QPen(col("TEXT_DIM")))
                    p.drawText(QRectF(x - 3.0, y1 + 1.0, bw + 6.0, 11.0), _CENTER,
                               str(i))
        p.setFont(hud_font(6.5, True, spacing=0.6))
        p.setPen(QPen(col("TEXT_MED")))
        p.drawText(QRectF(w - 130.0, 1.0, 122.0, 12.0), _RIGHT, self._caption)
        p.end()


class StatusTable(QWidget):
    """Zebra key/value rows. tone: None, 'ok', 'warn', 'bad' or 'dim'."""

    _TONE = {None: "TEXT", "ok": "PRI", "warn": "ACC2", "bad": "MUTED_C",
             "dim": "TEXT_DIM"}

    def __init__(self, keys, parent=None):
        super().__init__(parent)
        self._rows = [[k, "--", None] for k in keys]
        self.setMinimumHeight(18 * len(self._rows))

    def set_row(self, key: str, text: str, tone=None) -> None:
        for row in self._rows:
            if row[0] == key:
                if row[1] != text or row[2] != tone:
                    row[1], row[2] = text, tone
                    self.update()
                return

    def paintEvent(self, _):
        p = QPainter(self)
        if not p.isActive():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = float(self.width()), float(self.height())
        n = max(1, len(self._rows))
        rh = h / n
        for i, (key, text, tone) in enumerate(self._rows):
            y = i * rh
            row = QRectF(0.0, y + 1.0, w, rh - 2.0)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(glass(0.15 if i % 2 == 0 else 0.07)))
            p.drawRoundedRect(row, 4.0, 4.0)
            accent = col(self._TONE.get(tone, "TEXT"))
            p.setBrush(QBrush(accent))
            p.drawEllipse(QPointF(10.0, y + rh / 2.0), 2.0, 2.0)
            p.setFont(hud_font(7.0, True, spacing=0.8))
            p.setPen(QPen(col("TEXT_MED")))
            p.drawText(QRectF(20.0, y, w * 0.5, rh), _LEFT, key)
            p.setFont(hud_font(8.0, True))
            p.setPen(QPen(accent))
            p.drawText(QRectF(w * 0.40, y, w * 0.60 - 10.0, rh), _RIGHT, text)
        p.end()


# ═════════════════════════════════════════════════════════════════════════════
#  Dock + buttons
# ═════════════════════════════════════════════════════════════════════════════
class DockBar(QWidget):
    """Chamfered plate behind the bottom buttons."""

    def paintEvent(self, _):
        p = QPainter(self)
        if not p.isActive():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = float(self.width()), float(self.height())
        c = 22.0
        poly = QPolygonF([QPointF(1.0, h / 2.0), QPointF(c, 3.0),
                          QPointF(w - c, 3.0), QPointF(w - 1.0, h / 2.0),
                          QPointF(w - c, h - 3.0), QPointF(c, h - 3.0)])
        p.setPen(QPen(glass(0.34), 1.3))
        p.setBrush(QBrush(glass(0.06)))
        p.drawPolygon(poly)
        inner = QPolygonF([QPointF(9.0, h / 2.0), QPointF(c + 4.0, 8.0),
                           QPointF(w - c - 4.0, 8.0), QPointF(w - 9.0, h / 2.0),
                           QPointF(w - c - 4.0, h - 8.0), QPointF(c + 4.0, h - 8.0)])
        p.setPen(QPen(glass(0.14), 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPolygon(inner)
        p.end()


def draw_glyph(p: QPainter, kind: str, cx: float, cy: float, s: float, color) -> None:
    """Stroked pictograms, drawn in a square of side s centred on (cx, cy)."""
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(_round_pen(color, max(1.3, s * 0.085)))
    u = s / 2.0
    if kind in ("mic", "mute"):
        p.drawRoundedRect(QRectF(cx - u * 0.32, cy - u * 0.95, u * 0.64, u * 1.1),
                          u * 0.32, u * 0.32)
        path = QPainterPath()
        path.moveTo(cx - u * 0.62, cy - u * 0.1)
        path.arcTo(QRectF(cx - u * 0.62, cy - u * 0.62, u * 1.24, u * 1.24),
                   180.0, 180.0)
        p.drawPath(path)
        p.drawLine(QPointF(cx, cy + u * 0.62), QPointF(cx, cy + u * 0.92))
        p.drawLine(QPointF(cx - u * 0.3, cy + u * 0.92),
                   QPointF(cx + u * 0.3, cy + u * 0.92))
        if kind == "mute":
            p.setPen(_round_pen(color, max(1.6, s * 0.1)))
            p.drawLine(QPointF(cx - u * 0.85, cy - u * 0.85),
                       QPointF(cx + u * 0.85, cy + u * 0.85))
    elif kind == "stop":
        p.drawEllipse(QPointF(cx, cy), u * 0.92, u * 0.92)
        p.setBrush(QBrush(color))
        p.drawRoundedRect(QRectF(cx - u * 0.36, cy - u * 0.36, u * 0.72, u * 0.72),
                          u * 0.12, u * 0.12)
    elif kind == "wake":
        p.setBrush(QBrush(color))
        p.drawEllipse(QPointF(cx - u * 0.55, cy), u * 0.16, u * 0.16)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for k, rr in enumerate((0.5, 0.95, 1.4)):
            box = QRectF(cx - u * 0.55 - u * rr, cy - u * rr, u * rr * 2.0, u * rr * 2.0)
            p.drawArc(box, -45 * 16, 90 * 16)
    elif kind == "ptt":
        p.drawRoundedRect(QRectF(cx - u * 0.95, cy - u * 0.5, u * 1.9, u * 1.0),
                          u * 0.22, u * 0.22)
        p.drawLine(QPointF(cx - u * 0.5, cy + u * 0.16), QPointF(cx + u * 0.5, cy + u * 0.16))
        p.drawLine(QPointF(cx - u * 0.3, cy - u * 0.2), QPointF(cx + u * 0.3, cy - u * 0.2))
    elif kind == "gear":
        p.drawEllipse(QPointF(cx, cy), u * 0.52, u * 0.52)
        p.drawEllipse(QPointF(cx, cy), u * 0.2, u * 0.2)
        for k in range(8):
            a = math.radians(k * 45.0)
            p.drawLine(QPointF(cx + math.cos(a) * u * 0.66, cy + math.sin(a) * u * 0.66),
                       QPointF(cx + math.cos(a) * u * 0.92, cy + math.sin(a) * u * 0.92))
    elif kind == "sliders":
        for k, kn in enumerate((0.3, -0.25, 0.1)):
            x = cx + (k - 1) * u * 0.62
            p.drawLine(QPointF(x, cy - u * 0.85), QPointF(x, cy + u * 0.85))
            p.setBrush(QBrush(QColor(_pal("BG"))))
            p.drawEllipse(QPointF(x, cy + kn * u), u * 0.2, u * 0.2)
            p.setBrush(Qt.BrushStyle.NoBrush)
    elif kind == "chat":
        p.drawRoundedRect(QRectF(cx - u * 0.9, cy - u * 0.75, u * 1.8, u * 1.3),
                          u * 0.3, u * 0.3)
        p.drawLine(QPointF(cx - u * 0.35, cy + u * 0.55), QPointF(cx - u * 0.6, cy + u * 0.95))
        p.drawLine(QPointF(cx - u * 0.55, cy - u * 0.2), QPointF(cx + u * 0.55, cy - u * 0.2))
        p.drawLine(QPointF(cx - u * 0.55, cy + u * 0.15), QPointF(cx + u * 0.2, cy + u * 0.15))
    elif kind == "chip":
        p.drawRoundedRect(QRectF(cx - u * 0.55, cy - u * 0.55, u * 1.1, u * 1.1),
                          u * 0.15, u * 0.15)
        p.drawRect(QRectF(cx - u * 0.22, cy - u * 0.22, u * 0.44, u * 0.44))
        for k in (-0.3, 0.3):
            p.drawLine(QPointF(cx + k * u, cy - u * 0.55), QPointF(cx + k * u, cy - u * 0.9))
            p.drawLine(QPointF(cx + k * u, cy + u * 0.55), QPointF(cx + k * u, cy + u * 0.9))
            p.drawLine(QPointF(cx - u * 0.55, cy + k * u), QPointF(cx - u * 0.9, cy + k * u))
            p.drawLine(QPointF(cx + u * 0.55, cy + k * u), QPointF(cx + u * 0.9, cy + k * u))
    else:  # "orb"
        p.drawEllipse(QPointF(cx, cy), u * 0.85, u * 0.85)
        p.drawEllipse(QPointF(cx, cy), u * 0.3, u * 0.3)


class DockButton(QPushButton):
    """Glyph over label. Used for the dock and for the shortcut tiles.

    tone 'normal' | 'alert' | 'dim' picks the colour family; set_active() adds
    the lit border and the LED. Checkable buttons light up while checked.
    """

    def __init__(self, label: str, glyph: str, compact: bool = False, parent=None):
        super().__init__(parent)
        self._label, self._glyph, self._compact = label, glyph, bool(compact)
        self._active = False
        self._tone = "normal"
        self._hover = False
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setFixedHeight(50 if compact else 60)
        self.setMinimumWidth(52 if compact else 92)

    def sizeHint(self):
        return QSize(60 if self._compact else 112, 50 if self._compact else 60)

    def set_label(self, text: str) -> None:
        if text != self._label:
            self._label = text
            self.update()

    def set_glyph(self, glyph: str) -> None:
        if glyph != self._glyph:
            self._glyph = glyph
            self.update()

    def set_active(self, on: bool) -> None:
        if bool(on) != self._active:
            self._active = bool(on)
            self.update()

    def set_tone(self, tone: str) -> None:
        if tone != self._tone:
            self._tone = tone
            self.update()

    def enterEvent(self, e):
        self._hover = True
        self.update()
        super().enterEvent(e)

    def leaveEvent(self, e):
        self._hover = False
        self.update()
        super().leaveEvent(e)

    def paintEvent(self, _):
        p = QPainter(self)
        if not p.isActive():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = float(self.width()), float(self.height())
        on = self._active or self.isChecked()
        name = {"alert": "MUTED_C", "dim": "TEXT_DIM"}.get(self._tone, "PRI")
        base = QColor(_pal(name))
        lift = (0.07 if self._hover else 0.0) + (0.10 if on else 0.0)
        box = QRectF(1.5, 1.5, w - 3.0, h - 3.0)
        r = 10.0 if not self._compact else 8.0

        g = QLinearGradient(0.0, 0.0, 0.0, h)
        g.setColorAt(0.0, mix(_pal("BG"), base, 0.10 + lift))
        g.setColorAt(1.0, mix(_pal("BG"), base, 0.24 + lift))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(g))
        p.drawRoundedRect(box, r, r)

        p.setBrush(Qt.BrushStyle.NoBrush)
        if on or self._hover:
            p.setPen(QPen(tint(base, 0.22), 4.0))
            p.drawRoundedRect(box, r, r)
        p.setPen(QPen(mix(_pal("BG"), base, 0.95 if on else (0.80 if self._hover else 0.55)), 1.4))
        p.drawRoundedRect(box, r, r)

        gs = 18.0 if self._compact else 22.0
        gcol = QColor(_pal("WHITE")) if (on or self._hover) else mix(_pal("BG"), base, 0.95)
        draw_glyph(p, self._glyph, w / 2.0, h * (0.36 if self._compact else 0.37), gs, gcol)

        p.setFont(hud_font(6.2 if self._compact else 7.6, True,
                           spacing=0.2 if self._compact else 0.6))
        p.setPen(QPen(col("WHITE") if (on or self._hover) else col("TEXT_MED")))
        p.drawText(QRectF(2.0, h - (16.0 if self._compact else 19.0), w - 4.0, 15.0),
                   _CENTER, self._label)
        if self._active:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(col("WHITE")))
            p.drawEllipse(QPointF(w - 9.0, 9.0), 2.0, 2.0)
        p.end()


# ═════════════════════════════════════════════════════════════════════════════
#  The centre-piece
# ═════════════════════════════════════════════════════════════════════════════
class OrbScene:
    """Sphere with orbit rings, rising beams and a glowing platform.

    Pure painter code with no widget of its own: HudCanvas owns the timer and
    state and calls paint() each frame. Everything that moves is tied to
    something real - ring speed to the state, the voice ring and the wave lines
    to the live audio level, the lift of the whole glow to how loud it is.
    """

    def __init__(self):
        rnd = random.Random(7)
        # inside the sphere: (radius 0..1, angle, drift, size-bucket)
        self._core = [(0.28 + 0.72 * (rnd.random() ** 0.55),
                       rnd.random() * 6.2832, rnd.uniform(-0.25, 0.25),
                       rnd.random() < 0.3) for _ in range(190)]
        # loose dust around: normalised (x, y), three twinkle groups
        self._dust = [[(rnd.random(), rnd.random()) for _ in range(46)]
                      for _ in range(3)]
        # points on the dotted outer orbit
        self._orbit = [rnd.random() for _ in range(70)]

    # -- small helpers --------------------------------------------------------
    @staticmethod
    def _ring_box(a: float, b: float) -> QRectF:
        return QRectF(-a, -b, 2.0 * a, 2.0 * b)

    def paint(self, p: QPainter, W: float, H: float, st: dict) -> None:
        amp = float(st.get("amp", 0.0))
        t = float(st.get("t", 0.0))
        muted = bool(st.get("muted", False))
        speaking = bool(st.get("speaking", False))
        state = str(st.get("state", ""))
        thinking = state in ("THINKING", "PROCESSING")
        live = (speaking or amp > 0.04) and not muted

        main = QColor(_pal("MUTED_C")) if muted else QColor(_pal("PRI"))
        if muted:
            acc = main
        elif speaking:
            acc = QColor(_pal("ACC"))
        elif thinking:
            acc = QColor(_pal("ACC2"))
        elif state == "LISTENING":
            acc = QColor(_pal("GREEN"))      # silver, as the old core had it
        else:
            acc = QColor(_pal("PRI_DIM"))
        lift = 1.0 + 0.55 * amp + (0.18 if speaking else 0.0)
        rate = 1.0 + (1.9 if thinking else 0.0) + (1.2 if speaking else 0.0)

        R = max(40.0, min(W * 0.30, (H - 64.0) / 2.6))   # leaves room for the status line
        cx = W / 2.0
        cy = 14.0 + R
        base_y = cy + R * 1.27
        px = min(W * 0.47, R * 1.5)
        ry = px * 0.20

        self._bloom(p, cx, cy, R, main, lift)
        self._dust_layer(p, W, H, t, main)
        self._wave_lines(p, W, cy, R, t, amp, live, main)
        self._platform(p, cx, base_y, px, ry, t, rate, lift, main, acc)
        self._beams(p, cx, cy, base_y, R, lift, main)

        tilt = -12.0 + 2.5 * math.sin(t * 0.35)
        self._orbits(p, cx, cy, R, tilt, t, rate, lift, main, acc, back=True)
        self._sphere(p, cx, cy, R, t, rate, amp, lift, live, main, acc,
                     str(st.get("label", "AI")))
        self._orbits(p, cx, cy, R, tilt, t, rate, lift, main, acc, back=False)

        if W >= 640.0 and H >= 380.0:
            self._callouts(p, W, st, main)

    # -- layers ---------------------------------------------------------------
    def _bloom(self, p, cx, cy, R, main, lift):
        g = QRadialGradient(cx, cy, R * 2.1)
        g.setColorAt(0.0, tint(main, min(0.40, 0.26 * lift)))
        g.setColorAt(0.45, tint(main, min(0.20, 0.10 * lift)))
        g.setColorAt(1.0, tint(main, 0.0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(g))
        p.drawEllipse(QPointF(cx, cy), R * 2.1, R * 2.1)

    def _dust_layer(self, p, W, H, t, main):
        p.setBrush(Qt.BrushStyle.NoBrush)
        for k, group in enumerate(self._dust):
            a = 0.30 + 0.22 * math.sin(t * 1.3 + k * 2.1)
            p.setPen(_round_pen(tint(main, a), 1.5 + 0.4 * k))
            p.drawPoints(QPolygonF([QPointF(x * W, y * H) for x, y in group]))

    def _wave_lines(self, p, W, cy, R, t, amp, live, main):
        """Two ribbons entering from each edge; the voice swells them."""
        p.setBrush(Qt.BrushStyle.NoBrush)
        reach = W / 2.0 - R * 1.55
        if reach < 30.0:
            return
        swell = 5.0 + (amp * 34.0 if live else 0.0)
        for side in (-1, 1):
            for j, (ph, wid, al) in enumerate(((0.0, 1.6, 0.60), (1.7, 1.0, 0.30))):
                path = QPainterPath()
                for i in range(41):
                    f = i / 40.0
                    x = (W / 2.0) + side * (W / 2.0 - f * reach)
                    fade = (1.0 - f) ** 0.8
                    y = cy + R * 0.32 + math.sin(f * 9.0 - t * 2.2 * side + ph) * swell * fade
                    if i == 0:
                        path.moveTo(x, y)
                    else:
                        path.lineTo(x, y)
                p.setPen(_round_pen(tint(main, al * 0.4), wid + 2.6))
                p.drawPath(path)
                p.setPen(_round_pen(tint(main, al), wid))
                p.drawPath(path)

    def _platform(self, p, cx, by, px, ry, t, rate, lift, main, acc):
        p.save()
        p.translate(cx, by)
        # hot spot
        p.save()
        p.scale(1.0, 0.20)
        g = QRadialGradient(0.0, 0.0, px * 0.62)
        g.setColorAt(0.0, tint(QColor(_pal("WHITE")), min(0.95, 0.80 * lift)))
        g.setColorAt(0.25, tint(main, min(0.9, 0.55 * lift)))
        g.setColorAt(1.0, tint(main, 0.0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(g))
        p.drawEllipse(QPointF(0.0, 0.0), px * 0.62, px * 0.62)
        p.restore()

        p.setBrush(Qt.BrushStyle.NoBrush)
        for k, (f, al, wd) in enumerate(((1.00, 0.55, 1.2), (0.90, 0.28, 1.0),
                                         (0.78, 0.70, 1.6), (0.66, 0.30, 1.0),
                                         (0.54, 0.85, 1.8), (0.42, 0.40, 1.0),
                                         (0.30, 0.90, 1.6), (0.18, 0.55, 1.2))):
            p.setPen(QPen(tint(main, min(1.0, al * lift)), wd))
            p.drawEllipse(QPointF(0.0, 0.0), px * f, ry * f)

        ticks = []
        for i in range(96):
            a = math.radians(i * 3.75)
            ca, sa = math.cos(a), math.sin(a)
            inner = 0.955 if i % 4 else 0.93
            ticks.append(QLineF(px * inner * ca, ry * inner * sa,
                                px * 1.0 * ca, ry * 1.0 * sa))
        p.setPen(QPen(tint(main, 0.45), 1.0))
        p.drawLines(ticks)

        # two bright arcs circling the platform
        for k, (f, span, direction) in enumerate(((0.90, 70, 1), (0.66, 46, -1))):
            base = (t * rate * (38 + 18 * k) * direction) % 360.0
            p.setPen(_round_pen(tint(acc, 0.95), 2.4))
            box = QRectF(-px * f, -ry * f, px * f * 2.0, ry * f * 2.0)
            p.drawArc(box, int(base * 16), int(span * 16))
        p.restore()

    def _beams(self, p, cx, cy, by, R, lift, main):
        top = cy + R * 0.92
        g = QLinearGradient(0.0, by, 0.0, top)
        g.setColorAt(0.0, tint(main, min(0.9, 0.55 * lift)))
        g.setColorAt(1.0, tint(main, 0.0))
        brush = QBrush(g)
        p.setPen(Qt.PenStyle.NoPen)
        step = R * 0.085
        for i in range(-7, 8):
            x = cx + i * step
            wd = 1.4 if i % 3 == 0 else 0.9
            p.fillRect(QRectF(x - wd / 2.0, top, wd, by - top), brush)

    def _orbits(self, p, cx, cy, R, tilt, t, rate, lift, main, acc, back: bool):
        p.save()
        p.translate(cx, cy)
        p.rotate(tilt)
        p.setBrush(Qt.BrushStyle.NoBrush)
        start, span = (0, 180) if back else (180, 180)
        k_alpha = 0.30 if back else 0.95
        rings = ((1.58, 0.30, 2.6, 1.00), (1.52, 0.29, 1.2, 0.55),
                 (1.46, 0.28, 1.0, 0.40), (1.38, 0.27, 1.0, 0.30),
                 (1.30, 0.26, 1.4, 0.45))
        for a_f, ratio, wd, al in rings:
            a = R * a_f
            box = self._ring_box(a, a * ratio)
            if a_f == 1.58:
                p.setPen(_round_pen(tint(main, 0.10 * k_alpha * lift), wd + 7.0))
                p.drawArc(box, start * 16, span * 16)
                p.setPen(_round_pen(tint(main, 0.28 * k_alpha * lift), wd + 3.0))
                p.drawArc(box, start * 16, span * 16)
            p.setPen(_round_pen(tint(main, min(1.0, al * k_alpha * lift)), wd))
            p.drawArc(box, start * 16, span * 16)

        # the comet that circles the main ring
        a = R * 1.58
        box = self._ring_box(a, a * 0.30)
        ang = (t * rate * 52.0) % 360.0
        in_front = 180.0 <= ang <= 330.0
        if in_front == (not back):
            p.setPen(_round_pen(tint(QColor(_pal("WHITE")), 0.95), 2.8))
            p.drawArc(box, int(ang * 16), int(30 * 16))
            p.setPen(_round_pen(tint(acc, 0.9), 2.0))
            p.drawArc(box, int((ang - 22.0) * 16), int(22 * 16))

        # dotted outer orbit
        pts = []
        for i, j in enumerate(self._orbit):
            ang2 = math.radians((i * 360.0 / len(self._orbit) + t * 9.0 * rate) % 360.0)
            sy = math.sin(ang2)
            if (sy >= 0.0) == back:
                continue
            pts.append(QPointF(R * 1.66 * math.cos(ang2) + (j - 0.5) * 5.0,
                               R * 0.50 * sy + (j - 0.5) * 6.0))
        if pts:
            p.setPen(_round_pen(tint(main, 0.75 if not back else 0.30), 1.7))
            p.drawPoints(QPolygonF(pts))
        p.restore()

    def _sphere(self, p, cx, cy, R, t, rate, amp, lift, live, main, acc, label):
        # body
        g = QRadialGradient(cx, cy, R)
        g.setColorAt(0.00, tint(QColor(_pal("BG")), 0.95))
        g.setColorAt(0.60, tint(main, min(0.30, 0.10 * lift)))
        g.setColorAt(0.90, tint(main, min(0.50, 0.22 * lift)))
        g.setColorAt(1.00, tint(main, min(0.65, 0.34 * lift)))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(g))
        p.drawEllipse(QPointF(cx, cy), R, R)
        p.setBrush(Qt.BrushStyle.NoBrush)

        # particle texture inside
        lo, hi = [], []
        for rr, ang, drift, big in self._core:
            a = ang + t * (0.12 + drift * 0.3)
            pt = QPointF(cx + math.cos(a) * rr * R * 0.97, cy + math.sin(a) * rr * R * 0.97)
            (hi if big else lo).append(pt)
        p.setPen(_round_pen(tint(main, 0.55), 1.3))
        p.drawPoints(QPolygonF(lo))
        p.setPen(_round_pen(tint(QColor(_pal("WHITE")), 0.80), 1.7))
        p.drawPoints(QPolygonF(hi))

        # sweeping arcs: long spans, speed set by the state
        for k, (rr, span, count, dirn, colr, al, wd) in enumerate((
                (0.90, 62, 2, +1, main, 0.80, 3.4),
                (0.80, 96, 3, -1, main, 0.40, 1.4),
                (0.70, 140, 1, +1, acc, 0.60, 2.0),
                (0.60, 58, 4, -1, main, 0.30, 1.2),
                (0.50, 120, 2, +1, main, 0.34, 1.4))):
            rad = R * rr
            p.setPen(_round_pen(tint(colr, min(1.0, al * lift)), wd))
            box = QRectF(cx - rad, cy - rad, rad * 2.0, rad * 2.0)
            base = (t * rate * (9 + k * 6) * dirn + k * 47) % 360.0
            for s in range(count):
                p.drawArc(box, int((base + s * (360.0 / count)) * 16), int(span * 16))

        # accent graduations, lower left
        p.setPen(QPen(tint(acc, 0.9), 1.6))
        for i in range(9):
            a = math.radians(205.0 + i * 5.5)
            r0, r1 = R * 0.66, R * (0.72 if i % 2 else 0.75)
            p.drawLine(QPointF(cx + math.cos(a) * r0, cy - math.sin(a) * r0),
                       QPointF(cx + math.cos(a) * r1, cy - math.sin(a) * r1))

        # the voice, as a ring of graduations
        n, ring = 60, R * 0.36
        spikes = []
        for i in range(n):
            a = math.radians(i * (360.0 / n))
            ca, sa = math.cos(a), math.sin(a)
            wob = 0.5 + 0.5 * math.sin(t * 2.3 + i * 0.42)
            idle = 0.016 + 0.010 * math.sin(t * 1.2 + i * 0.7)
            hh = R * (idle + (amp * 0.20 * wob if live else 0.0))
            spikes.append(QLineF(cx + ca * ring, cy + sa * ring,
                                 cx + ca * (ring + hh), cy + sa * (ring + hh)))
        p.setPen(QPen(tint(acc if live else main, min(1.0, 0.35 + 0.6 * amp)), 1.5))
        p.drawLines(spikes)

        # centre ring, crosshair, label
        inner = R * 0.285
        p.setPen(QPen(tint(main, 0.95), 1.6))
        p.drawEllipse(QPointF(cx, cy), inner, inner)
        p.setPen(QPen(tint(main, 0.35), 1.0))
        p.drawEllipse(QPointF(cx, cy), inner * 0.86, inner * 0.86)
        p.setPen(QPen(tint(main, 0.55), 1.0))
        for a in (0.0, 90.0, 180.0, 270.0):
            ar = math.radians(a)
            p.drawLine(QPointF(cx + math.cos(ar) * inner * 1.02, cy + math.sin(ar) * inner * 1.02),
                       QPointF(cx + math.cos(ar) * inner * 1.32, cy + math.sin(ar) * inner * 1.32))
        p.setFont(_px_font(int(R * 0.30), True, spacing=1.0))
        p.setPen(QPen(tint(QColor(_pal("WHITE")), min(1.0, 0.85 + 0.15 * amp * 2.0))))
        p.drawText(QRectF(cx - inner, cy - inner, inner * 2.0, inner * 2.0), _CENTER, label)

        # rim: glow, line, two lit arcs
        box = QRectF(cx - R, cy - R, R * 2.0, R * 2.0)
        p.setPen(QPen(tint(main, min(1.0, 0.10 * lift)), 9.0))
        p.drawEllipse(QPointF(cx, cy), R, R)
        p.setPen(QPen(tint(main, min(1.0, 0.26 * lift)), 4.0))
        p.drawEllipse(QPointF(cx, cy), R, R)
        p.setPen(QPen(tint(main, 0.95), 1.3))
        p.drawEllipse(QPointF(cx, cy), R, R)
        p.setPen(_round_pen(tint(QColor(_pal("WHITE")), 0.95), 3.2))
        p.drawArc(box, 112 * 16, 52 * 16)
        p.drawArc(box, 292 * 16, 52 * 16)

    def _callouts(self, p, W, st, main):
        snap = st.get("metrics") or {}
        cpu = float(snap.get("cpu", 0.0))
        mem = float(snap.get("mem", 0.0))
        net = float(snap.get("net", 0.0))
        amp = float(st.get("amp", 0.0))
        cw, chh, gap = min(150.0, W * 0.21), 46.0, 8.0
        left = (("CORE LOAD", f"CPU {cpu:.0f}%", cpu / 100.0, True),
                ("MEMORY", f"{mem:.0f}% in use", mem / 100.0, True),
                ("NETWORK", f"{net:.1f} MB/s", min(1.0, net / 10.0), True))
        right = (("STATE", str(st.get("state", "")), None, True),
                 ("VOICE", f"level {amp * 100:.0f}%", amp, False))
        for i, (a, b, f, warn) in enumerate(left):
            self._card(p, 16.0, 18.0 + i * (chh + gap), cw, chh, a, b, f, main, warn)
        for i, (a, b, f, warn) in enumerate(right):
            self._card(p, W - 16.0 - cw, 18.0 + i * (chh + gap), cw, chh, a, b, f, main, warn)

    def _card(self, p, x, y, w, h, title, text, frac, main, warn=True):
        box = QRectF(x, y, w, h)
        p.setPen(QPen(glass(0.36), 1.0))
        p.setBrush(QBrush(glass(0.15)))
        p.drawRoundedRect(box, 6.0, 6.0)
        p.setFont(hud_font(7.0, True, spacing=0.8))
        p.setPen(QPen(col("WHITE")))
        p.drawText(QRectF(x + 8.0, y + 3.0, w - 16.0, 14.0), _LEFT, title)
        p.setFont(hud_font(6.8))
        p.setPen(QPen(col("TEXT_MED")))
        p.drawText(QRectF(x + 8.0, y + 17.0, w - 16.0, 13.0), _LEFT, text)
        if frac is not None:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(glass(0.24)))
            p.drawRoundedRect(QRectF(x + 8.0, y + h - 9.0, w - 16.0, 3.0), 1.5, 1.5)
            p.setBrush(QBrush(load_colour(frac * 100.0) if warn else col("PRI")))
            p.drawRoundedRect(QRectF(x + 8.0, y + h - 9.0,
                                     (w - 16.0) * max(0.0, min(1.0, frac)), 3.0), 1.5, 1.5)
