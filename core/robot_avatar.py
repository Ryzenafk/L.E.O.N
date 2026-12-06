"""
Robot-head avatar for the HUD - a drop-in alternative to core.avatar.HoloAvatar.

Same public surface as HoloAvatar, so ui.py needs no other change:

    av = RobotAvatar()
    av.SPAN                                           # crown -> bottom of neck, in head-half-heights
    av.step(dt, amp, speaking=..., muted=..., state=..., v_open=..., ...)
    av.paint(painter, cx, cy, r, primary, accent, bg)
    av.glance(dx, dy, hold)

Everything is drawn with QPainter from a handful of polygons - no image files,
no numpy, no GPU. The head is an original stylised design (matte-black armour,
blade eyes with neon bloom, circuit traces, an equaliser voice bar), not a copy of any existing artwork.

Look knobs (class attributes, change freely):
    EYE_RGB          colour of the eyes; set USE_THEME_EYES = True to follow the
                     HUD accent colour (hue wheel) instead.
    MOUTH_RGB        colour of the mouth grille.
    METAL_TINT       how much of the HUD theme colour bleeds into the steel (0..1).
    SCANLINE         moving hologram scan band over the head on/off.
"""

from __future__ import annotations

import math
import random

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import (
    QBrush, QColor, QLinearGradient, QPainter, QPainterPath, QPen, QPolygonF,
    QRadialGradient,
)


# ── small helpers ───────────────────────────────────────────────────────────

def _rate(dt: float, tau: float) -> float:
    """Frame-rate independent exponential approach factor."""
    return 1.0 - math.exp(-dt / tau)


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if v < lo else hi if v > hi else v


def _c(col: QColor, a: float) -> QColor:
    """Copy of `col` at alpha `a` (0-255)."""
    q = QColor(col)
    q.setAlpha(int(_clamp(a, 0.0, 255.0)))
    return q


def _mix(a: QColor, b: QColor, t: float) -> QColor:
    """Opaque colour t of the way from a to b."""
    t = _clamp(t)
    return QColor(int(a.red() + (b.red() - a.red()) * t),
                  int(a.green() + (b.green() - a.green()) * t),
                  int(a.blue() + (b.blue() - a.blue()) * t))


# ── geometry (head-local units: +x viewer's right, +y up, crown 1.0, chin -1.0)

_HEAD_R = [
    (0.00, 1.00), (0.16, 0.99), (0.36, 0.90), (0.50, 0.72), (0.55, 0.48),
    (0.57, 0.22), (0.55, 0.00), (0.50, -0.24), (0.44, -0.48), (0.34, -0.74),
    (0.20, -0.92), (0.00, -1.00),
]
_HEAD = _HEAD_R + [(-x, y) for (x, y) in reversed(_HEAD_R[1:-1])]

# recessed black band the eyes sit in (right half)
_VISOR_R = [(0.00, 0.03), (0.16, 0.10), (0.56, 0.24), (0.56, 0.06),
            (0.40, -0.12), (0.10, -0.12), (0.00, -0.08)]
# the eye: a thin blade, inner end low, outer end high - reads as a glare
_EYE_R = [(0.07, -0.09), (0.19, 0.01), (0.53, 0.21), (0.42, 0.01),
          (0.22, -0.10)]
_EYE_C = (0.30, 0.04)

_BROW_R = [(0.02, 0.26), (0.24, 0.32), (0.54, 0.39), (0.56, 0.29),
           (0.52, 0.24), (0.22, 0.16), (0.04, 0.12)]

_CREST = [(0.00, 1.00), (0.05, 0.84), (0.07, 0.46), (0.00, 0.34),
          (-0.07, 0.46), (-0.05, 0.84)]

_N_CELLS = 15


class RobotAvatar:
    """Animated robot head. One instance per HUD canvas."""

    # Full crown-to-neck-bottom height, in head-half-heights (crown = +1.0,
    # bottom of neck = 1 - SPAN = -1.5). ui.py sizes the head with this.
    SPAN = 2.5

    EYE_RGB = (255, 36, 28)
    MOUTH_RGB = (255, 70, 40)
    USE_THEME_EYES = False
    METAL_TINT = 0.60
    SCANLINE = True

    def __init__(self) -> None:
        self._t = 0.0
        self._glow = 0.0          # speech energy, 0..1
        self._open = 0.0          # mouth opening, 0..1
        self._wide = 0.0          # mouth spread, -1..1
        self._eye_open = 1.0
        self._eye_pow = 0.8
        self._blink_at = 2.5
        self._blink_t = -1.0
        self._gaze = [0.0, 0.0]
        self._gaze_to = [0.0, 0.0]
        self._wander_at = 0.0
        self._glance: tuple[float, float, float] | None = None
        self._scan = 0.0
        self._state = ""
        self._muted = False
        self._asleep = False
        self._phase = [random.uniform(0.0, 6.28) for _ in range(_N_CELLS)]
        self._flicker = 1.0

    # ── animation ───────────────────────────────────────────────────────────

    def glance(self, dx: float, dy: float, hold: float = 1.1) -> None:
        """Look deliberately somewhere for `hold` seconds, then wander again."""
        self._glance = (_clamp(float(dx), -1.0, 1.0),
                        _clamp(float(dy), -1.0, 1.0),
                        self._t + max(0.1, float(hold)))

    def step(self, dt: float, amp: float, speaking: bool = False,
             muted: bool = False, state: str = "",
             v_open: float | None = None, v_wide: float = 0.0,
             v_level: float | None = None,
             v_seq: list | None = None, v_hop: float = 0.02) -> None:
        dt = _clamp(float(dt), 0.0, 0.1)
        self._t += dt
        st = (state or "").upper()
        self._state = st
        self._muted = bool(muted)
        asleep = st in ("SLEEPING", "STANDBY", "OFFLINE")
        thinking = st in ("THINKING", "PROCESSING")
        listening = st == "LISTENING"
        booting = st == "INITIALISING"
        self._asleep = asleep

        level = _clamp(float(amp if v_level is None else v_level))

        # mouth
        if muted or asleep:
            t_open = 0.0
        elif v_open is not None:
            t_open = _clamp(float(v_open))
        elif speaking:
            t_open = _clamp(level * 1.4)
        else:
            t_open = 0.0
        tau = 0.045 if t_open > self._open else 0.09
        self._open += (t_open - self._open) * _rate(dt, tau)
        t_wide = _clamp(float(v_wide or 0.0), -1.0, 1.0) if not asleep else 0.0
        self._wide += (t_wide - self._wide) * _rate(dt, 0.08)

        # overall energy
        if speaking and not muted:
            t_glow = level
        elif listening:
            t_glow = 0.22
        else:
            t_glow = 0.0
        self._glow += (t_glow - self._glow) * _rate(dt, 0.08)

        # eyes: brightness + openness
        if asleep:
            t_pow, t_eye = 0.10, 0.10
        elif thinking:
            t_pow = 0.55 + 0.25 * math.sin(self._t * 5.0)
            t_eye = 0.85
        elif listening:
            t_pow, t_eye = 0.98, 1.0
        elif booting:
            if random.random() < 0.12:
                self._flicker = random.uniform(0.25, 1.0)
            t_pow, t_eye = 0.45 * self._flicker + 0.2, 0.9
        else:
            t_pow, t_eye = 0.74 + 0.26 * self._glow, 1.0
        if muted:
            t_pow *= 0.6
        self._eye_pow += (t_pow - self._eye_pow) * _rate(dt, 0.10)
        self._eye_open += (t_eye - self._eye_open) * _rate(dt, 0.12)

        # blink: the eye shutter drops and rises
        if asleep:
            self._blink_t = -1.0
        elif self._blink_t < 0.0:
            if self._t >= self._blink_at:
                self._blink_t = 0.0
        else:
            self._blink_t += dt
            if self._blink_t >= 0.16:
                self._blink_t = -1.0
                self._blink_at = self._t + random.uniform(2.5, 6.0)

        # gaze
        if self._glance is not None and self._t < self._glance[2]:
            self._gaze_to = [self._glance[0], self._glance[1]]
        else:
            self._glance = None
            if thinking:
                self._gaze_to = [0.55, 0.40]
            elif asleep:
                self._gaze_to = [0.0, -0.3]
            elif self._t >= self._wander_at:
                self._gaze_to = [random.uniform(-0.35, 0.35),
                                 random.uniform(-0.20, 0.20)]
                self._wander_at = self._t + random.uniform(1.5, 3.5)
        k = _rate(dt, 0.12)
        self._gaze[0] += (self._gaze_to[0] - self._gaze[0]) * k
        self._gaze[1] += (self._gaze_to[1] - self._gaze[1]) * k

        self._scan = (self._scan + dt * 0.35) % 1.0

    # ── drawing ─────────────────────────────────────────────────────────────

    def paint(self, p: QPainter, cx: float, cy: float, r: float,
              primary: QColor, accent: QColor, bg: QColor | None = None) -> None:
        """Draw the avatar with its head centre at (cx, cy); `r` = half-height."""
        if bg is None:
            bg = QColor(0, 0, 0)
        p.save()
        try:
            self._paint(p, cx, cy, r, primary, accent, bg)
        finally:
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
            p.restore()

    @staticmethod
    def _bloom(p: QPainter, c: QPointF, rad: float, col: QColor, a: float) -> None:
        """Additive light: a radial glow that brightens whatever is under it."""
        g = QRadialGradient(c, rad)
        g.setColorAt(0.0, _c(col, a))
        g.setColorAt(0.35, _c(col, a * 0.35))
        g.setColorAt(1.0, _c(col, 0))
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(g))
        p.drawEllipse(QRectF(c.x() - rad, c.y() - rad, rad * 2, rad * 2))
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)

    def _paint(self, p, cx, cy, r, primary, accent, bg) -> None:
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        SO = QPainter.CompositionMode.CompositionMode_SourceOver
        PLUS = QPainter.CompositionMode.CompositionMode_Plus

        # idle sway - a machine barely moves
        cx += math.sin(self._t * 0.55) * 0.012 * r
        cy += math.sin(self._t * 0.80) * 0.008 * r

        def pt(x: float, y: float) -> QPointF:
            return QPointF(cx + x * r, cy - y * r)

        def poly(pts, ox: float = 0.0, oy: float = 0.0) -> QPolygonF:
            return QPolygonF([pt(ox + x, oy + y) for (x, y) in pts])

        def both(pts):
            """Right-hand points -> (right, left) lists."""
            return pts, [(-x, y) for (x, y) in pts]

        glow = self._glow
        epow = _clamp(self._eye_pow)
        tint = self.METAL_TINT

        eye = QColor(accent) if self.USE_THEME_EYES else QColor(*self.EYE_RGB)
        hot = _mix(eye, QColor(255, 244, 232), 0.75)
        mouth = QColor(*self.MOUTH_RGB)

        black = _mix(QColor(5, 6, 9), primary, tint * 0.15)
        dark = _mix(QColor(15, 18, 25), primary, tint * 0.35)
        plate = _mix(QColor(33, 39, 51), primary, tint * 0.45)
        sheen = _mix(QColor(92, 104, 126), primary, tint * 0.6)
        w = max(1.0, r * 0.008)

        # ── aura: cold from the theme, a faint hot underglow from the eyes ──
        ar = r * 1.9
        g = QRadialGradient(QPointF(cx, cy), ar)
        g.setColorAt(0.0, _c(primary, 26 + 50 * glow))
        g.setColorAt(0.45, _c(primary, 12 + 26 * glow))
        g.setColorAt(1.0, _c(primary, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(g))
        p.drawEllipse(QRectF(cx - ar, cy - ar, ar * 2, ar * 2))

        y_bot = 1.0 - self.SPAN

        # ── shoulders / neck (fade into the HUD) ────────────────────────────
        sg = QLinearGradient(pt(0, -1.10), pt(0, y_bot))
        sg.setColorAt(0.0, _c(plate, 255))
        sg.setColorAt(1.0, _c(plate, 0))
        p.setBrush(QBrush(sg))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawPolygon(poly([(-0.30, -1.10), (0.30, -1.10), (0.95, -1.30),
                            (1.05, y_bot), (-1.05, y_bot), (-0.95, -1.30)]))
        # shoulder edge light
        for sgn in (1, -1):
            eg = QLinearGradient(pt(0, -1.15), pt(0, y_bot))
            eg.setColorAt(0.0, _c(primary, 190))
            eg.setColorAt(1.0, _c(primary, 0))
            p.setPen(QPen(QBrush(eg), w * 1.4))
            p.drawLine(pt(sgn * 0.30, -1.10), pt(sgn * 0.95, -1.30))
            p.drawLine(pt(sgn * 0.95, -1.30), pt(sgn * 1.05, y_bot))
        # neck column
        ng = QLinearGradient(pt(0, -0.90), pt(0, y_bot))
        ng.setColorAt(0.0, _c(dark, 255))
        ng.setColorAt(1.0, _c(black, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(ng))
        p.drawPolygon(poly([(-0.22, -0.90), (0.22, -0.90), (0.30, y_bot), (-0.30, y_bot)]))
        # glowing cable lines
        for xx in (-0.12, -0.04, 0.04, 0.12):
            cg = QLinearGradient(pt(0, -0.95), pt(0, y_bot))
            cg.setColorAt(0.0, _c(eye, 70 + 120 * epow * 0.5))
            cg.setColorAt(1.0, _c(eye, 0))
            p.setPen(QPen(QBrush(cg), w))
            p.drawLine(pt(xx, -0.95), pt(xx * 1.4, y_bot))

        # ── sharp side blades (swept back from the temples) ─────────────────
        right, left = both([(0.52, 0.60), (0.70, 0.76), (0.60, 0.46)])
        right2, left2 = both([(0.46, -0.32), (0.62, -0.46), (0.44, -0.50)])
        for blade in (right, left, right2, left2):
            bg_ = QLinearGradient(pt(0, 0.9), pt(0, -0.5))
            bg_.setColorAt(0.0, plate)
            bg_.setColorAt(1.0, dark)
            p.setBrush(QBrush(bg_))
            p.setPen(QPen(_c(primary, 120), w))
            p.drawPolygon(poly(blade))

        # ── head shell ──────────────────────────────────────────────────────
        head = poly(_HEAD)
        sh = QLinearGradient(pt(-0.58, 0), pt(0.58, 0))
        sh.setColorAt(0.00, black)
        sh.setColorAt(0.22, dark)
        sh.setColorAt(0.38, plate)
        sh.setColorAt(0.50, dark)
        sh.setColorAt(0.80, black)
        sh.setColorAt(1.00, black)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(sh))
        p.drawPolygon(head)

        # glossy streak across the forehead (light catching curved armour)
        p.setClipPath(self._path(head))
        st = QLinearGradient(pt(-0.5, 0.9), pt(0.1, 0.1))
        st.setColorAt(0.0, _c(sheen, 0))
        st.setColorAt(0.5, _c(sheen, 70))
        st.setColorAt(1.0, _c(sheen, 0))
        p.setBrush(QBrush(st))
        p.drawPolygon(poly([(-0.62, 0.95), (-0.18, 1.0), (0.18, 0.30), (-0.30, 0.34)]))
        # jaw darkening
        jg = QLinearGradient(pt(0, 0.0), pt(0, -1.0))
        jg.setColorAt(0.0, QColor(0, 0, 0, 0))
        jg.setColorAt(1.0, QColor(0, 0, 0, 120))
        p.setBrush(QBrush(jg))
        p.drawRect(QRectF(cx - r, pt(0, 0.0).y(), r * 2, r))
        p.setClipping(False)

        # ── armour seams (dark grooves with a lit lower lip) ────────────────
        def seam(pts):
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(_c(black, 255), w * 1.8))
            p.drawPolyline(poly(pts))
            p.setPen(QPen(_c(sheen, 55), w * 0.8))
            p.drawPolyline(poly(pts, ox=0.006, oy=-0.006))

        for sgn in (1, -1):
            seam([(sgn * 0.18, 0.97), (sgn * 0.22, 0.60), (sgn * 0.14, 0.34)])
            seam([(sgn * 0.38, 0.88), (sgn * 0.44, 0.58), (sgn * 0.54, 0.42)])
            seam([(sgn * 0.50, -0.06), (sgn * 0.43, -0.34), (sgn * 0.26, -0.54)])
            seam([(sgn * 0.20, -0.20), (sgn * 0.24, -0.46)])

        # ── glowing circuit traces ──────────────────────────────────────────
        trace_a = _clamp(60 + 130 * (0.5 * epow + 0.5 * glow), 0, 230)
        traces = [
            [(0.30, 0.80), (0.30, 0.64), (0.38, 0.56), (0.38, 0.40)],
            [(0.10, 0.90), (0.10, 0.70), (0.16, 0.62)],
            [(0.48, 0.30), (0.40, 0.30)],
            [(0.52, -0.12), (0.46, -0.12), (0.42, -0.20)],
        ]
        for sgn in (1, -1):
            for tr in traces:
                pts = [(sgn * x, y) for (x, y) in tr]
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(_c(eye, trace_a * 0.45), w * 2.6))
                p.drawPolyline(poly(pts))
                p.setPen(QPen(_c(hot, trace_a), w * 0.9))
                p.drawPolyline(poly(pts))
                n = pts[-1]
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QBrush(_c(hot, trace_a)))
                p.drawEllipse(pt(n[0], n[1]), w * 1.7, w * 1.7)

        # ── crest: a dark blade down the forehead with a lit seam ──────────
        p.setPen(QPen(_c(primary, 90), w))
        p.setBrush(QBrush(black))
        p.drawPolygon(poly(_CREST))
        p.setPen(QPen(_c(eye, 60 + 140 * epow), w * 1.2))
        p.drawLine(pt(0, 0.96), pt(0, 0.40))

        # ── brow plates: heavy, low, angled ─────────────────────────────────
        for sgn in (1, -1):
            bp = [(sgn * x, y) for (x, y) in _BROW_R]
            bgrad = QLinearGradient(pt(0, 0.34), pt(0, 0.10))
            bgrad.setColorAt(0.0, plate)
            bgrad.setColorAt(1.0, black)
            p.setPen(QPen(_c(black, 255), w))
            p.setBrush(QBrush(bgrad))
            p.drawPolygon(poly(bp))
            p.setPen(QPen(_c(primary, 150), w))
            p.drawLine(pt(sgn * 0.04, 0.27), pt(sgn * 0.56, 0.37))

        # ── visor: a recessed black band, the eyes sit inside it ────────────
        for sgn in (1, -1):
            vz = [(sgn * x, y) for (x, y) in _VISOR_R]
            p.setPen(QPen(_c(primary, 70), w))
            p.setBrush(QBrush(black))
            p.drawPolygon(poly(vz))

        blink = 1.0
        if self._blink_t >= 0.0:
            blink = 1.0 - math.sin(math.pi * _clamp(self._blink_t / 0.16))
        openness = _clamp(self._eye_open * blink, 0.05, 1.0)
        gx, gy = self._gaze
        ec_x, ec_y = _EYE_C
        for sgn in (1, -1):
            pts = [(sgn * (x + gx * 0.012), ec_y + (y - ec_y) * openness + gy * 0.010)
                   for (x, y) in _EYE_R]
            fc = pt(sgn * ec_x + gx * 0.02, ec_y + gy * 0.015)
            # wide, soft bloom spilling onto the armour
            self._bloom(p, fc, r * 0.70, eye, 150 * epow + 70 * glow)
            # the blade itself: dark-red edge, hot core
            p.setPen(QPen(_c(eye, 255 * epow), w * 1.4))
            p.setBrush(QBrush(_mix(black, eye, 0.80 * epow + 0.10)))
            p.drawPolygon(poly(pts))
            p.setPen(QPen(_c(hot, 255 * epow), w * 1.6))
            p.drawLine(pt(sgn * (ec_x - 0.22), ec_y - 0.05 * openness + gy * 0.01),
                       pt(sgn * (ec_x + 0.20), ec_y + 0.09 * openness + gy * 0.01))
            # tight bloom on the core
            self._bloom(p, fc, r * 0.26, hot, 140 * epow)

        # ── centre line down the face ───────────────────────────────────────
        p.setPen(QPen(_c(eye, 40 + 70 * epow), w))
        p.drawLine(pt(0, -0.10), pt(0, -0.52))

        # ── cheek vents ─────────────────────────────────────────────────────
        for sgn in (1, -1):
            for k in range(3):
                y0 = -0.16 - 0.075 * k
                p.setPen(QPen(_c(eye, (40 + 90 * epow) * (1.0 - 0.2 * k)), w * 1.2))
                p.drawLine(pt(sgn * 0.34, y0), pt(sgn * 0.46, y0 - 0.05))

        # ── voice bar ───────────────────────────────────────────────────────
        self._paint_mouth(p, pt, poly, black, plate, primary, mouth, hot, w, r)

        # ── hologram scan band, clipped to the head ─────────────────────────
        if self.SCANLINE:
            p.setClipPath(self._path(head))
            y0 = 1.0 - 2.0 * self._scan
            bgr = QLinearGradient(pt(0, y0 + 0.10), pt(0, y0 - 0.10))
            bgr.setColorAt(0.0, _c(primary, 0))
            bgr.setColorAt(0.5, _c(primary, 40))
            bgr.setColorAt(1.0, _c(primary, 0))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(bgr))
            p.drawRect(QRectF(cx - r, pt(0, y0 + 0.10).y(), r * 2, r * 0.20))
            p.setClipping(False)

        # ── rim light: this is what makes it read as a hologram ─────────────
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(_c(primary, 70 + 80 * glow), max(1.0, r * 0.024)))
        p.drawPolygon(head)
        p.setPen(QPen(_c(primary, 200 + 55 * glow), max(1.0, r * 0.008)))
        p.drawPolygon(head)

    @staticmethod
    def _path(polygon: QPolygonF) -> QPainterPath:
        path = QPainterPath()
        path.addPolygon(polygon)
        path.closeSubpath()
        return path

    def _paint_mouth(self, p, pt, poly, black, plate, primary, mouth, hot,
                     w, r) -> None:
        op = _clamp(self._open)
        if self._asleep:
            mp = 0.10
        elif self._muted:
            mp = 0.22
        else:
            mp = _clamp(0.50 + 0.50 * max(op, self._glow))

        # recessed chin plate
        p.setPen(QPen(_c(primary, 90), w))
        p.setBrush(QBrush(black))
        p.drawPolygon(poly([(-0.30, -0.58), (0.30, -0.58),
                            (0.22, -0.84), (-0.22, -0.84)]))

        n = _N_CELLS
        half_w = 0.20 + 0.04 * _clamp(self._wide, -1.0, 1.0)
        cw = (2.0 * half_w) / n
        mid = (n - 1) / 2.0
        for i in range(n):
            xc = -half_w + (i + 0.5) * cw
            env = 1.0 - abs((i - mid) / mid) ** 1.5          # taller in the middle
            wob = 0.5 + 0.5 * math.sin(self._t * 13.0 + self._phase[i % len(self._phase)] * 1.7)
            if self._asleep:
                h = 0.004
            else:
                h = 0.010 + (0.115 * op * (0.40 + 0.60 * wob)
                             + 0.045 * self._glow * wob) * (0.30 + 0.70 * env)
            col = _mix(mouth, hot, _clamp(op * 0.8 * env))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(_c(col, 255 * mp)))
            p.drawRect(QRectF(pt(xc - cw * 0.30, 0).x(), pt(0, -0.71 + h).y(),
                              cw * 0.60 * r, 2 * h * r))
        if mp > 0.3 and not self._asleep:
            self._bloom(p, pt(0, -0.71), r * 0.34, mouth, 70 * mp * (0.4 + op))
