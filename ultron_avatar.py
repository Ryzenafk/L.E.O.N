"""
UltronAvatar - a real 3D chrome head, driven by the original avatar physics.

What is kept, untouched, from core.avatar.HoloAvatar (via DarkHoloAvatar):
    the head mesh, the jaw rig, lip-sync from the viseme stream, saccades,
    blinking, head sway, nodding, every state expression.

What is new is how the head is drawn. The older avatars filled each triangle
with one flat colour and traced the mesh edges, which is why they looked
faceted and wireframe-y. This one is a small software renderer (numpy only):

    * every pixel of the head is shaded separately from a smoothly interpolated
      surface normal - no facets, no wire lines;
    * the metal is a chrome shader: a studio environment (horizon line, soft
      box, side strips, a red under-light) is reflected off the surface, with
      a Fresnel rim in the HUD theme colour;
    * armour panels, grooves and glowing seams are a texture painted once at
      start-up and mapped onto the head in rest pose, so they follow the jaw
      and the head turn exactly;
    * the sweeping side fins are real geometry (they are shaded, lit and
      occluded like the rest of the head), with a lit seam down the front;
    * the glowing orb eyes, the mouth cavity, the neck, shoulders and HUD
      brackets are painted on top.

Look knobs (class attributes, change them here):
    EYE_RGB          eye / mouth glow colour
    RENDER_SCALE     internal resolution, 0.4 .. 1.0 (lower = faster, softer)
    ADAPTIVE         lower RENDER_SCALE on its own if frames get slow
    HORNS, TORSO, BRACKETS, SCANLINES, PANEL_GLOW    on/off switches
    SHARPEN          how hard the face is sculpted (0 = the original face)
"""

from __future__ import annotations

import math
import random
import time

import numpy as np
from PyQt6.QtCore import QLineF, QPointF, QRectF, Qt
from PyQt6.QtGui import (
    QBrush, QColor, QImage, QPainter, QPen, QPolygonF, QRadialGradient,
)

from core.avatar import _CAM_D, _blend, _c
from core.dark_avatar import (
    DarkHoloAvatar, _HORN, _SEAMS, _gauss, _mixc, _smooth,
)

_TW, _TH = 768, 1140                 # head texture size
_TX0, _TX1 = -0.75, 0.75             # head-local x range the texture covers
_TY0, _TY1 = 1.05, -1.40             # head-local y range (top -> bottom)

# angular rune alphabet: segments (x0, y0, x1, y1) in a 0.6 x 1.6 box
_RUNES = [
    [(0, 0, 0, 1.6), (0, 1.1, 0.6, 1.5), (0, 0.6, 0.6, 1.0)],
    [(0, 0, 0, 1.6), (0, 1.6, 0.6, 0), (0.6, 0, 0.6, 1.6)],
    [(0.3, 0, 0.3, 1.6), (0, 0.4, 0.6, 1.2), (0.6, 0.4, 0, 1.2)],
    [(0, 1.6, 0.6, 1.6), (0.6, 1.6, 0, 0), (0, 0, 0.6, 0)],
    [(0.3, 0, 0.3, 1.2), (0, 1.6, 0.3, 1.0), (0.6, 1.6, 0.3, 1.0)],
    [(0.3, 0, 0.3, 1.6), (0, 1.1, 0.3, 1.6), (0.6, 1.1, 0.3, 1.6)],
    [(0.1, 1.6, 0.5, 1.1), (0.5, 1.1, 0.1, 0.6), (0.1, 0.6, 0.5, 0)],
    [(0, 0, 0, 1.6), (0, 1.6, 0.6, 1.2), (0.6, 1.2, 0, 0.8), (0, 0.8, 0.6, 0)],
    [(0, 0, 0, 1.6), (0, 1.6, 0.5, 1.25), (0.5, 1.25, 0, 0.8), (0, 0.8, 0.5, 0.4), (0.5, 0.4, 0, 0)],
    [(0, 0, 0, 1.6), (0, 1.2, 0.55, 0.9), (0.55, 0.9, 0, 0.6)],
    [(0.3, 1.6, 0.6, 1.1), (0.6, 1.1, 0.3, 0.6), (0.3, 0.6, 0, 1.1), (0, 1.1, 0.3, 1.6),
     (0, 0, 0.3, 0.6), (0.6, 0, 0.3, 0.6)],
    [(0.5, 1.5, 0, 0.8), (0, 0.8, 0.5, 0.1)],
    [(0, 0.2, 0.6, 0.2), (0, 1.4, 0.6, 1.4), (0.3, 0.2, 0.3, 1.4)],
    [(0, 1.6, 0.6, 0.8), (0.6, 0.8, 0, 0), (0.6, 1.6, 0.6, 0)],
]


def _draw_rune(q, x, y, h, ang, g, cap=None):
    """Draw rune `g`, height `h`, centred on (x, y), rotated clockwise by `ang`."""
    ca, sa = math.cos(ang), math.sin(ang)
    sc = h / 1.6
    for (a0, b0, a1, b1) in _RUNES[g % len(_RUNES)]:
        u0, v0 = (a0 - 0.3) * sc, (b0 - 0.8) * sc
        u1, v1 = (a1 - 0.3) * sc, (b1 - 0.8) * sc
        q.drawLine(QPointF(x + u0 * ca + v0 * sa, y + u0 * sa - v0 * ca),
                   QPointF(x + u1 * ca + v1 * sa, y + u1 * sa - v1 * ca))


def _sstep(a, e0, e1):
    t = np.clip((a - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _fbm(h, w, seed, octs=5, base=3):
    """Smooth value noise in 0..1 (numpy only)."""
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octs):
        gh = base * 2 ** o + 2
        gw = int(base * 2 ** o * w / h) + 3
        g = rng.random((gh, gw)).astype(np.float32)
        ys = np.linspace(0, gh - 1.001, h, dtype=np.float32)
        xs = np.linspace(0, gw - 1.001, w, dtype=np.float32)
        y0 = ys.astype(np.int32)
        x0 = xs.astype(np.int32)
        fy = (ys - y0)[:, None]
        fx = (xs - x0)[None, :]
        gy = g[y0]
        a, b = gy[:, x0], gy[:, x0 + 1]
        gy1 = g[y0 + 1]
        c, d = gy1[:, x0], gy1[:, x0 + 1]
        out += ((a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy) * amp
        tot += amp
        amp *= 0.5
    out /= tot
    return (out - out.min()) / max(float(out.max() - out.min()), 1e-6)


def _tex_xy(x, y):
    return ((x - _TX0) / (_TX1 - _TX0) * (_TW - 1),
            (y - _TY0) / (_TY1 - _TY0) * (_TH - 1))


def _gray_to_np(img: QImage) -> np.ndarray:
    ptr = img.constBits()
    ptr.setsize(img.sizeInBytes())
    a = np.frombuffer(ptr, np.uint8).reshape(img.height(), img.bytesPerLine())
    return a[:, :img.width()].astype(np.float32) / 255.0


def _blur3(a: np.ndarray) -> np.ndarray:
    p = np.pad(a, 1, mode="edge")
    return (p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:] + p[1:-1, :-2] + p[1:-1, 1:-1]
            + p[1:-1, 2:] + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]) / 9.0


class UltronAvatar(DarkHoloAvatar):
    """Chrome humanoid head. Same API and physics as HoloAvatar."""

    EYE_RGB = (255, 34, 26)
    RENDER_SCALE = 0.70
    ADAPTIVE = True
    HORNS = True
    TORSO = True
    BRACKETS = True
    SCANLINES = True
    PANEL_GLOW = True
    ARCS = True                # electric arcs in the blown-open cheek panels
    EYE_FILAMENTS = True       # jagged electric glare inside the eyes
    RUNES = True               # glowing runes on the neck pistons
    SHARPEN = 1.15

    def __init__(self) -> None:
        super().__init__()                       # mesh + sharpen + physics
        self._sculpt_humanoid()
        self._renormal()
        self._build_horn_mesh()
        self._build_buffers()
        self._build_textures()
        self._build_cheeks()
        self._scale = float(self.RENDER_SCALE)
        self._ms = 0.0
        self._nframes = 0
        self._skip = 1
        self._tick = 0
        self._last = None
        self._scan_key = None

    # ── geometry ────────────────────────────────────────────────────────────

    def _sculpt_humanoid(self) -> None:
        """Make the face smoother and more machine-like than a human one."""
        v = self._v0
        x, y, z = v[:, 0].copy(), v[:, 1].copy(), v[:, 2].copy()
        ax = np.abs(x)
        front = _smooth(z, 0.0, 0.30)
        k = float(self.SHARPEN)

        # almost no nose: a flat bridge
        nose = _gauss(x, 0.16) * _gauss(y + 0.08, 0.28) * front
        v[:, 2] -= 0.30 * k * nose
        # the mouth and chin become one flat plate (lip bumps make a chrome
        # face look like it is grinning): fit a smooth surface and blend to it
        reg = (ax < 0.40) & (y > -0.86) & (y < -0.30) & (z > 0.05)
        if int(reg.sum()) > 12:
            A = np.stack([np.ones(int(reg.sum())), y[reg], x[reg] ** 2], axis=1)
            coef, *_ = np.linalg.lstsq(A, v[reg, 2], rcond=None)
            fit = coef[0] + coef[1] * y + coef[2] * x ** 2
            wgt = (_smooth(0.40 - ax, 0.0, 0.14) * _smooth(y + 0.86, 0.0, 0.10)
                   * _smooth(-0.30 - y, 0.0, 0.10) * front)
            v[:, 2] = v[:, 2] * (1.0 - 0.88 * wgt) + fit * (0.88 * wgt)
        # taller, rounder cranium
        dome = _smooth(y, 0.25, 0.95) * _gauss(x, 0.62)
        v[:, 1] += 0.035 * k * dome
        # strong cheek planes
        plane = _gauss(y + 0.10, 0.22) * _gauss(ax - 0.50, 0.12) * front
        v[:, 2] += 0.020 * k * plane

    def _build_horn_mesh(self) -> None:
        """Both side fins as a real, shaded, 4-sided blade mesh."""
        c = self._spline(_HORN, per=5).astype(np.float64)           # (n,3)
        c[:, 0] *= 0.90
        n = len(c)
        T = np.gradient(c, axis=0)
        T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
        Wd = np.cross(T, np.array([0.0, 0.0, 1.0]))
        Wd /= np.maximum(np.linalg.norm(Wd, axis=1, keepdims=True), 1e-9)
        Tn = np.cross(T, Wd)
        Tn /= np.maximum(np.linalg.norm(Tn, axis=1, keepdims=True), 1e-9)
        t = np.linspace(0.0, 1.0, n)
        wid = 0.060 + 0.070 * np.sin(np.pi * np.clip(t * 1.05, 0, 1)) ** 0.8 + 0.012 * (1 - t)
        thk = 0.026 + 0.016 * np.sin(np.pi * t)
        th = np.radians([45.0, 135.0, 225.0, 315.0, 405.0])           # 5th repeats the 1st
        bcoord = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
        P, Nn, U = [], [], []
        for i in range(n):
            for j, a in enumerate(th):
                p = c[i] + Wd[i] * wid[i] * math.cos(a) + Tn[i] * thk[i] * math.sin(a)
                nn = Wd[i] * math.cos(a) / wid[i] + Tn[i] * math.sin(a) / thk[i]
                nn /= max(np.linalg.norm(nn), 1e-9)
                P.append(p)
                Nn.append(nn)
                U.append((t[i], bcoord[j]))
        P = np.array(P, np.float32)
        Nn = np.array(Nn, np.float32)
        U = np.array(U, np.float32)
        ring = len(th)
        F = []
        for i in range(n - 1):
            for j in range(ring - 1):
                a = i * ring + j
                b = a + 1
                c2 = a + ring
                d = c2 + 1
                F.append((a, b, c2))
                F.append((b, d, c2))
        F = np.array(F, np.int32)
        # mirror for the left side
        mir = np.array([-1.0, 1.0, 1.0], np.float32)
        nv = len(P)
        self._horn_v = np.concatenate([P, P * mir])
        self._horn_n = np.concatenate([Nn, Nn * mir])
        self._horn_u = np.concatenate([U, U])
        self._horn_f = np.concatenate([F, F + nv])

    def _build_buffers(self) -> None:
        nh = len(self._v0)
        self._nh = nh
        self._F_all = np.concatenate([self._f.astype(np.int32),
                                      self._horn_f + nh]).astype(np.int32)
        self._is_head_tri = np.zeros(len(self._F_all), bool)
        self._is_head_tri[:len(self._f)] = True
        self._U_head = self._v0[:, :2].astype(np.float32)
        self._mat = np.concatenate([np.zeros(nh, np.uint8),
                                    np.ones(len(self._horn_v), np.uint8)])

    def _build_cheeks(self) -> None:
        """3D anchor points of the two open cheek panels (centre + a rim point)."""
        self._cheek3 = []
        for sgn in (1, -1):
            z, _ = self._surface(sgn * 0.47, -0.22)
            c = (sgn * 0.47, -0.22, z + 0.03)
            e = (sgn * 0.47 + 0.14 * 0.85, -0.22, z + 0.03)
            self._cheek3.append(np.array([c, e], np.float32))

    # ── texture: panels, grooves, glowing seams (painted once) ──────────────

    def _build_textures(self) -> None:
        def canvas():
            im = QImage(_TW, _TH, QImage.Format.Format_Grayscale8)
            im.fill(0)
            return im

        shade_im, groove_im, glow_im, cyan_im = canvas(), canvas(), canvas(), canvas()
        shade_im.fill(QColor(200, 200, 200))
        white = QColor(255, 255, 255)

        def P(pts, sgn=1):
            return QPolygonF([QPointF(*_tex_xy(sgn * x, y)) for (x, y) in pts])

        def gray(g):
            return QColor(int(g), int(g), int(g))

        # ── panels (brightness) ───────────────────────────────────────────
        sp = QPainter(shade_im)
        sp.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        sp.setPen(Qt.PenStyle.NoPen)
        panels = [
            (228, [(0.0, 1.02), (0.32, 0.96), (0.52, 0.74), (0.55, 0.46), (0.0, 0.43)]),
            (150, [(0.0, 0.40), (0.22, 0.44), (0.56, 0.40), (0.58, 0.20), (0.04, 0.17), (0.0, 0.17)]),
            (214, [(0.19, 0.02), (0.60, 0.07), (0.64, -0.28), (0.46, -0.55), (0.22, -0.32)]),
            (238, [(0.0, 0.22), (0.07, 0.20), (0.095, -0.12), (0.0, -0.15)]),
            (236, [(0.42, -0.56), (0.34, -0.78), (0.18, -0.95), (0.0, -1.0), (0.0, -0.80), (0.26, -0.74)]),
            (105, [(0.0, -0.40), (0.31, -0.40), (0.36, -0.55), (0.31, -0.70), (0.0, -0.70)]),
            (95, [(0.0, -0.96), (0.45, -0.96), (0.50, -1.40), (0.0, -1.40)]),
        ]
        for g, poly in panels:
            for sgn in (1, -1):
                sp.setBrush(QBrush(gray(g)))
                sp.drawPolygon(P(poly, sgn))
        # the cheek panels are blown open: a dark cavity
        for sgn in (1, -1):
            u0, v0 = _tex_xy(sgn * 0.47 - 0.165 * 0.85, -0.22 + 0.165)
            u1, v1 = _tex_xy(sgn * 0.47 + 0.165 * 0.85, -0.22 - 0.165)
            sp.setBrush(QBrush(gray(26)))
            sp.drawEllipse(QRectF(min(u0, u1), min(v0, v1), abs(u1 - u0), abs(v1 - v0)))
        sp.end()

        gp = QPainter(groove_im)
        gp.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        lp = QPainter(glow_im)
        lp.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        cp = QPainter(cyan_im)
        cp.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        def line(pts, sgn, style, w=2.8):
            poly = P(pts, sgn)
            gp.setPen(QPen(white, w, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                           Qt.PenJoinStyle.RoundJoin))
            gp.setBrush(Qt.BrushStyle.NoBrush)
            gp.drawPolyline(poly)
            if style == "g":
                lp.setPen(QPen(white, w * 0.65, Qt.PenStyle.SolidLine,
                               Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
                lp.drawPolyline(poly)

        # ── plate seams ───────────────────────────────────────────────────
        seams = [
            ("g", [(0.0, 1.0), (0.0, 0.46)]),
            ("d", [(0.065, 0.99), (0.075, 0.62), (0.05, 0.46)]),
            ("d", [(0.15, 0.99), (0.21, 0.80), (0.20, 0.62), (0.13, 0.47)]),
            ("d", [(0.33, 0.94), (0.45, 0.78), (0.53, 0.60), (0.55, 0.46)]),
            ("d", [(0.04, 0.43), (0.24, 0.47), (0.43, 0.45), (0.57, 0.35)]),
            ("d", [(0.06, 0.20), (0.24, 0.255), (0.45, 0.265), (0.585, 0.18)]),
            ("d", [(0.57, 0.62), (0.64, 0.42), (0.63, 0.20)]),
            ("d", [(0.09, 0.20), (0.11, 0.00), (0.13, -0.14)]),
            ("d", [(0.12, -0.07), (0.28, -0.11), (0.46, -0.05)]),
            ("d", [(0.51, 0.04), (0.61, -0.12), (0.58, -0.38), (0.45, -0.54)]),
            ("d", [(0.42, -0.58), (0.34, -0.77), (0.18, -0.93), (0.0, -0.99)]),
            ("d", [(0.30, -0.81), (0.0, -0.85)]),
        ]
        for style, pts in seams:
            for sgn in (1, -1):
                line(pts, sgn, style)

        # ── mouth plate with a lit slit ───────────────────────────────────
        ym = -0.55
        for sgn in (1, -1):
            line([(0.0, ym + 0.15), (0.31, ym + 0.15), (0.36, ym), (0.31, ym - 0.15),
                  (0.0, ym - 0.15)], sgn, "d", w=3.6)
        gp.setPen(QPen(white, 4.0))
        gp.drawLine(QPointF(*_tex_xy(-0.26, ym)), QPointF(*_tex_xy(0.26, ym)))
        lp.setPen(QPen(white, 2.4))
        lp.drawLine(QPointF(*_tex_xy(-0.25, ym)), QPointF(*_tex_xy(0.25, ym)))
        gp.setPen(QPen(white, 2.0))
        for i in range(-6, 7):
            x = i * 0.04
            gp.drawLine(QPointF(*_tex_xy(x, ym + 0.035)), QPointF(*_tex_xy(x, ym + 0.075)))
            gp.drawLine(QPointF(*_tex_xy(x, ym - 0.035)), QPointF(*_tex_xy(x, ym - 0.075)))

        # ── blown-open cheek panels: rim, gears, circuits ─────────────────
        rng = np.random.default_rng(21)
        for sgn in (1, -1):
            cxm, cym = sgn * 0.47, -0.22
            for R, wdt in ((0.165, 4.2), (0.125, 2.4), (0.078, 3.0), (0.030, 2.4)):
                u0, v0 = _tex_xy(cxm - R * 0.85, cym + R)
                u1, v1 = _tex_xy(cxm + R * 0.85, cym - R)
                rect = QRectF(min(u0, u1), min(v0, v1), abs(u1 - u0), abs(v1 - v0))
                gp.setPen(QPen(white, wdt))
                gp.setBrush(Qt.BrushStyle.NoBrush)
                gp.drawEllipse(rect)
                cp.setPen(QPen(white, wdt * 0.55))
                cp.setBrush(Qt.BrushStyle.NoBrush)
                cp.drawEllipse(rect)
            # gear teeth + spokes (lit faintly blue)
            for t in np.linspace(0, 2 * np.pi, 24, endpoint=False):
                a = (cxm + 0.078 * 0.85 * math.cos(t), cym + 0.078 * math.sin(t))
                b = (cxm + 0.125 * 0.85 * math.cos(t), cym + 0.125 * math.sin(t))
                cp.setPen(QPen(white, 1.6))
                cp.drawLine(QPointF(*_tex_xy(*a)), QPointF(*_tex_xy(*b)))
            for t in np.linspace(0, 2 * np.pi, 20, endpoint=False):
                a = (cxm + 0.150 * 0.85 * math.cos(t), cym + 0.150 * math.sin(t))
                b = (cxm + 0.168 * 0.85 * math.cos(t), cym + 0.168 * math.sin(t))
                gp.setPen(QPen(white, 2.4))
                gp.drawLine(QPointF(*_tex_xy(*a)), QPointF(*_tex_xy(*b)))
            # micro circuit traces
            for _ in range(14):
                ang = rng.uniform(0, 2 * np.pi)
                rr = rng.uniform(0.02, 0.07)
                px_, py_ = cxm + 0.85 * rr * math.cos(ang), cym + rr * math.sin(ang)
                pts = [(px_, py_)]
                for _k in range(3):
                    if rng.random() < 0.5:
                        px_ += rng.uniform(-0.03, 0.03) * 0.85
                    else:
                        py_ += rng.uniform(-0.03, 0.03)
                    pts.append((px_, py_))
                cp.setPen(QPen(white, 1.4))
                cp.drawPolyline(QPolygonF([QPointF(*_tex_xy(a, b)) for a, b in pts]))

        # ── eye sockets ────────────────────────────────────────────────────
        for sgn in (1, -1):
            cxm, cym = sgn * 0.29, 0.08
            pts = [(cxm + math.cos(a) * 0.185 * (1.0 if i % 2 == 0 else 0.86),
                    cym + math.sin(a) * 0.150 * (1.0 if i % 2 == 0 else 0.86))
                   for i, a in enumerate(np.linspace(0.4, 0.4 + 2 * np.pi, 8, endpoint=False))]
            poly = QPolygonF([QPointF(*_tex_xy(x, y)) for x, y in pts])
            gp.setPen(QPen(white, 4.0))
            gp.setBrush(QBrush(white))
            gp.drawPolygon(poly)
            lp.setPen(QPen(white, 2.0))
            lp.setBrush(Qt.BrushStyle.NoBrush)
            lp.drawPolygon(poly)

        # ── neck segments ──────────────────────────────────────────────────
        for yy in (-1.04, -1.12, -1.20, -1.28):
            gp.setPen(QPen(white, 4.0))
            gp.drawLine(QPointF(*_tex_xy(-0.6, yy)), QPointF(*_tex_xy(0.6, yy)))

        # ── chin chevrons ──────────────────────────────────────────────────
        for dy in (0.0, 0.075):
            pts = [(-0.105, -0.865 + dy), (0.0, -0.935 + dy), (0.105, -0.865 + dy)]
            poly = QPolygonF([QPointF(*_tex_xy(x, y)) for x, y in pts])
            gp.setPen(QPen(white, 6.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap,
                           Qt.PenJoinStyle.MiterJoin))
            gp.drawPolyline(poly)
            lp.setPen(QPen(white, 4.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap,
                           Qt.PenJoinStyle.MiterJoin))
            lp.drawPolyline(poly)

        # ── etched runes (carved dark, lit red) ────────────────────────────
        rrng = np.random.default_rng(5)
        tex_per_unit = (_TH - 1) / abs(_TY1 - _TY0)

        def runes_along(path, sp_u, size_u, sgn_list=(1, -1), pen_g=4.6, pen_l=2.8):
            for sgn in sgn_list:
                pts = [_tex_xy(sgn * x, y) for (x, y) in path]
                seg = [math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
                       for i in range(len(pts) - 1)]
                total = sum(seg)
                spx = sp_u * tex_per_unit
                n = max(1, int(total / spx))
                for k in range(n):
                    d = (k + 0.5) * total / n
                    acc = 0.0
                    for i, L in enumerate(seg):
                        if acc + L >= d:
                            f = (d - acc) / max(L, 1e-6)
                            x = pts[i][0] + (pts[i + 1][0] - pts[i][0]) * f
                            y = pts[i][1] + (pts[i + 1][1] - pts[i][1]) * f
                            ang = math.atan2(pts[i + 1][1] - pts[i][1], pts[i + 1][0] - pts[i][0])
                            break
                        acc += L
                    gi = int(rrng.integers(0, len(_RUNES)))
                    gp.setPen(QPen(white, pen_g, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                    _draw_rune(gp, x, y, size_u * tex_per_unit, math.atan2(-math.cos(ang), math.sin(ang)), gi)
                    lp.setPen(QPen(white, pen_l, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                    _draw_rune(lp, x, y, size_u * tex_per_unit, math.atan2(-math.cos(ang), math.sin(ang)), gi)

        runes_along([(0.20, 0.93), (0.27, 0.80), (0.30, 0.66)], 0.092, 0.072)
        runes_along([(0.38, 0.88), (0.46, 0.76), (0.51, 0.62)], 0.092, 0.070)
        runes_along([(0.10, 0.84), (0.115, 0.64)], 0.098, 0.064)
        runes_along([(0.615, 0.34), (0.645, 0.14), (0.625, -0.08)], 0.100, 0.066)
        runes_along([(0.54, -0.30), (0.49, -0.44), (0.39, -0.55)], 0.098, 0.064)
        runes_along([(0.44, -0.63), (0.37, -0.74), (0.27, -0.85)], 0.098, 0.064)
        runes_along([(0.33, -1.03), (0.33, -1.37)], 0.100, 0.070)
        runes_along([(0.15, -1.03), (0.15, -1.37)], 0.100, 0.066)

        gp.end()
        lp.end()
        cp.end()

        # ── numpy maps + weathering ────────────────────────────────────────
        panel = _gray_to_np(shade_im)
        groove = _blur3(_gray_to_np(groove_im))
        glow = _blur3(_gray_to_np(glow_im))
        cyan = _blur3(_gray_to_np(cyan_im))

        blot = _fbm(_TH, _TW, 3, octs=5, base=3)
        blot2 = _fbm(_TH, _TW, 11, octs=5, base=5)
        grain = _fbm(_TH, _TW, 17, octs=6, base=24)

        yy_, xx_ = np.mgrid[0:_TH, 0:_TW].astype(np.float32)

        def blob(hx, hy, rad, amt):
            u, v = _tex_xy(hx, hy)
            return amt * np.exp(-(((xx_ - u) ** 2 + (yy_ - v) ** 2) / (2.0 * (rad * tex_per_unit) ** 2)))

        soot = _sstep(blot2 * 0.8 + grain * 0.25, 0.50, 0.72)
        soot = soot + blob(0.40, 0.42, 0.07, 0.9) + blob(-0.30, 0.55, 0.05, 0.7) \
            + blob(0.52, -0.36, 0.06, 0.8) + blob(-0.46, -0.10, 0.05, 0.6)
        soot = np.clip(soot, 0.0, 1.0).astype(np.float32)

        # scratches (light) and pitting (dark)
        scr_im = QImage(_TW, _TH, QImage.Format.Format_Grayscale8)
        scr_im.fill(0)
        qp = QPainter(scr_im)
        qp.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        for _ in range(420):
            x = rng.uniform(0, _TW)
            y = rng.uniform(0, _TH)
            ang = rng.normal(0.35, 0.9)
            L = rng.uniform(8, 70) if rng.random() > 0.08 else rng.uniform(80, 240)
            gv = int(rng.uniform(70, 255))
            qp.setPen(QPen(QColor(gv, gv, gv), 1.0))
            qp.drawLine(QPointF(x, y), QPointF(x + L * math.cos(ang), y + L * math.sin(ang)))
        qp.end()
        scratch = _gray_to_np(scr_im)
        pits = _blur3((rng.random((_TH, _TW)) > 0.9975).astype(np.float32)) * 3.0
        pits = np.clip(pits, 0, 1)

        streak = rng.normal(0.0, 1.0, (_TH, 1)).astype(np.float32)
        streak = (streak + np.roll(streak, 1, 0) + np.roll(streak, -1, 0)) / 3.0
        fine = rng.normal(0.0, 1.0, (_TH, _TW)).astype(np.float32) * 0.35

        shade = (0.30 + 0.50 * panel) * (1.0 + 0.030 * streak + 0.012 * fine)
        shade = shade * (1.0 - 0.62 * soot) * (1.0 - 0.45 * pits) * (0.78 + 0.38 * blot)
        shade = shade + 0.20 * scratch * (1.0 - soot)
        # a blown cheek cavity stays dark whatever the weathering did
        shade = np.where(panel < 0.14, shade * 0.55, shade)

        rough = np.clip(0.42 + 0.55 * _sstep(blot, 0.25, 0.75) + 0.35 * soot, 0.0, 1.0)
        rust = np.clip((_blur3(_blur3(soot)) * 1.8 - soot * 0.8), 0.0, 1.0)
        rust = np.clip(rust + 0.55 * _blur3(groove) * _sstep(blot2, 0.45, 0.7), 0.0, 1.0)

        self._t_shade = np.clip(shade, 0.0, 1.3).astype(np.float32)
        self._t_groove = np.clip(groove * 1.25, 0, 1).astype(np.float32)
        self._t_glow = np.clip(glow * 1.25, 0, 1).astype(np.float32)
        self._t_cyan = np.clip(cyan * 1.2, 0, 1).astype(np.float32)
        self._t_rough = rough.astype(np.float32)
        self._t_rust = rust.astype(np.float32)

    # ── software renderer ───────────────────────────────────────────────────

    @staticmethod
    def _rasterise(X, Y, Z, F, front, W, H):
        """Scanline triangle rasteriser with a depth buffer (numpy only).

        Every triangle is expanded into one span per pixel row it covers, and
        every span into its pixels - so the work done is proportional to the
        area actually covered, not to the triangles' bounding boxes.
        """
        i0, i1, i2 = F[:, 0], F[:, 1], F[:, 2]
        x0, y0, x1, y1, x2, y2 = X[i0], Y[i0], X[i1], Y[i1], X[i2], Y[i2]
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        ymin = np.minimum(np.minimum(y0, y1), y2)
        ymax = np.maximum(np.maximum(y0, y1), y2)
        r0 = np.maximum(np.ceil(ymin - 0.5), 0).astype(np.int32)
        r1 = np.minimum(np.ceil(ymax - 0.5) - 1, H - 1).astype(np.int32)
        nrow = r1 - r0 + 1
        ok = front & (np.abs(area) > 1e-3) & (nrow > 0)
        idx = np.nonzero(ok)[0]
        if idx.size == 0:
            return None
        nr = nrow[idx]
        tri_r = np.repeat(idx, nr)
        offs = np.cumsum(nr) - nr
        row = r0[tri_r] + (np.arange(int(nr.sum()), dtype=np.int32) - np.repeat(offs, nr))
        yc = row.astype(np.float32) + 0.5

        ax, ay = x0[tri_r], y0[tri_r]
        bx, by = x1[tri_r], y1[tri_r]
        cx_, cy_ = x2[tri_r], y2[tri_r]
        inf = np.float32(np.inf)
        lo = np.full(len(row), inf, np.float32)
        hi = np.full(len(row), -inf, np.float32)
        for (xa, ya, xb, yb) in ((ax, ay, bx, by), (bx, by, cx_, cy_), (cx_, cy_, ax, ay)):
            dy = yb - ya
            valid = ((ya <= yc) & (yc < yb)) | ((yb <= yc) & (yc < ya))
            xi = xa + (yc - ya) / np.where(dy == 0, 1.0, dy) * (xb - xa)
            lo = np.where(valid, np.minimum(lo, xi), lo)
            hi = np.where(valid, np.maximum(hi, xi), hi)
        has = np.isfinite(lo) & np.isfinite(hi)
        c0 = np.maximum(np.ceil(np.where(has, lo, 0) - 0.5), 0).astype(np.int32)
        c1 = np.minimum(np.ceil(np.where(has, hi, 0) - 0.5), W).astype(np.int32)
        cnt = np.where(has, np.maximum(c1 - c0, 0), 0).astype(np.int32)
        keep = cnt > 0
        if not keep.any():
            return None
        cnt_k = cnt[keep]
        tri_s = np.repeat(tri_r[keep], cnt_k)
        offs2 = np.cumsum(cnt_k) - cnt_k
        col = np.repeat(c0[keep], cnt_k) + (np.arange(int(cnt_k.sum()), dtype=np.int32)
                                            - np.repeat(offs2, cnt_k))
        rowp = np.repeat(row[keep], cnt_k)
        px = col.astype(np.float32) + 0.5
        py = rowp.astype(np.float32) + 0.5

        X0, Y0 = x0[tri_s], y0[tri_s]
        X1, Y1 = x1[tri_s], y1[tri_s]
        X2, Y2 = x2[tri_s], y2[tri_s]
        inv = 1.0 / area[tri_s]
        w0 = ((X1 - px) * (Y2 - py) - (X2 - px) * (Y1 - py)) * inv
        w1 = ((X2 - px) * (Y0 - py) - (X0 - px) * (Y2 - py)) * inv
        w2 = 1.0 - w0 - w1
        f = F[tri_s]
        z = w0 * Z[f[:, 0]] + w1 * Z[f[:, 1]] + w2 * Z[f[:, 2]]
        pix = rowp.astype(np.int64) * W + col
        zbuf = np.full(W * H, -1e9, np.float32)
        np.maximum.at(zbuf, pix, z)
        win = z >= zbuf[pix] - 1e-6
        return pix[win], tri_s[win], w0[win], w1[win], w2[win]

    def _env_lut(self, primary):
        """Studio environment, tabulated once per theme colour: (N, N, 3)."""
        key = (primary.red(), primary.green(), primary.blue())
        if getattr(self, "_lut_key", None) == key:
            return self._lut
        N = 192
        g = np.linspace(-1.0, 1.0, N, dtype=np.float32)
        Rx, Ry = np.meshgrid(g, g)                       # Ry varies along axis 0
        Ry = Ry
        sky = 0.025 + 0.075 * np.clip((Ry + 0.3) / 1.2, 0, 1)
        horizon = 1.00 * np.exp(-((Ry - 0.10) / 0.050) ** 2)
        softbox = 0.90 * np.exp(-((Ry - 0.74) / 0.15) ** 2) * np.exp(-(Rx / 0.50) ** 2)
        strips = 0.75 * np.exp(-((np.abs(Rx) - 0.80) / 0.065) ** 2) * np.exp(-(Ry / 0.55) ** 2)
        fill = 0.16 * np.exp(-((Rx + 0.35) / 0.30) ** 2) * np.exp(-((Ry + 0.05) / 0.30) ** 2)
        inten = (sky + horizon + softbox + strips + fill).astype(np.float32)
        pr = np.array(key, np.float32) / 255.0
        tint = (0.90 * np.array([0.80, 0.88, 1.00], np.float32) + 0.10 * pr)
        env = inten[..., None] * tint[None, None, :]
        under = np.exp(-((Ry + 0.78) / 0.22) ** 2).astype(np.float32)
        env = env + under[..., None] * np.array([1.0, 0.10, 0.07], np.float32) * 0.22
        self._lut = env.astype(np.float32)
        b = self._lut.copy()
        for _ in range(9):
            for c in range(3):
                b[..., c] = _blur3(b[..., c])
        self._lutb = b
        self._lut_key = key
        return self._lut

    def _shade(self, n, U, mat, primary, amp):
        """Chrome shader for the winning pixels. n: (m,3) unit normals."""
        horn = mat == 1
        nx, ny, nz = n[:, 0], n[:, 1], n[:, 2]
        flip = horn & (nz < 0)
        if flip.any():
            nx = np.where(flip, -nx, nx)
            ny = np.where(flip, -ny, ny)
            nz = np.where(flip, -nz, nz)
        nzc = np.clip(nz, 0.0, 1.0)

        # reflect the view vector (0,0,1) about the normal
        Rx = 2.0 * nzc * nx
        Ry = 2.0 * nzc * ny
        Rz = 2.0 * nzc * nzc - 1.0

        lut = self._env_lut(primary)
        N = lut.shape[0]
        ix = ((Rx + 1.0) * (0.5 * (N - 1))).astype(np.int32)
        iy = ((Ry + 1.0) * (0.5 * (N - 1))).astype(np.int32)
        np.clip(ix, 0, N - 1, out=ix)
        np.clip(iy, 0, N - 1, out=iy)
        env = lut[iy, ix]

        ux = ((U[:, 0] - _TX0) * ((_TW - 1) / (_TX1 - _TX0))).astype(np.int32)
        uy = ((U[:, 1] - _TY0) * ((_TH - 1) / (_TY1 - _TY0))).astype(np.int32)
        np.clip(ux, 0, _TW - 1, out=ux)
        np.clip(uy, 0, _TH - 1, out=uy)
        shade = self._t_shade[uy, ux]
        groove = self._t_groove[uy, ux]
        glow = self._t_glow[uy, ux]
        cyan = self._t_cyan[uy, ux]
        rough = self._t_rough[uy, ux]
        rust = self._t_rust[uy, ux]
        hi = np.nonzero(horn)[0]
        if hi.size:
            a, b = U[hi, 0], U[hi, 1]
            stripe = (np.exp(-((b - 0.625) / 0.055) ** 2)
                      * (0.45 + 0.55 * np.sin(np.pi * np.clip(a, 0, 1))))
            shade[hi] = 0.60
            groove[hi] = 0.0
            glow[hi] = stripe * 0.85
            cyan[hi] = 0.0
            rough[hi] = 0.55
            rust[hi] = 0.0
        # satin patches reflect a blurred environment
        envb = self._lutb[iy, ix]
        env = env + (envb - env) * rough[:, None]

        pr = np.array([primary.red(), primary.green(), primary.blue()], np.float32) / 255.0
        diff = np.clip(nx * -0.42 + ny * 0.55 + nz * 0.72, 0, 1) * 0.93
        s1 = np.clip(Rx * 0.35 + Ry * 0.55 + Rz * 0.76, 0, 1)
        s2 = s1 * s1
        s4 = s2 * s2
        s8 = s4 * s4
        spec = s8 * s8 * s8 * s4 * s2                     # s ** 40 without pow()
        om = 1.0 - nzc
        rim = om * om * om

        col = env * (0.70 * shade)[:, None]
        col += np.array([0.075, 0.088, 0.115], np.float32) * (0.40 + 0.60 * diff)[:, None]
        col += (spec * 0.45)[:, None]
        col += (rim * 0.30)[:, None] * pr[None, :]
        col *= (1.0 - 0.90 * groove)[:, None]
        col = col * (1.0 - 0.55 * rust)[:, None] + (rust * (0.10 + 0.45 * diff))[:, None] * np.array([0.50, 0.22, 0.09], np.float32)
        col += (cyan * 0.80)[:, None] * np.array([0.30, 0.62, 1.00], np.float32)
        gl = (0.60 + 0.55 * amp) if self.PANEL_GLOW else 0.0
        eye = np.array(self.EYE_RGB, np.float32) / 255.0
        col += (glow * (gl * 1.15))[:, None] * eye[None, :]
        np.clip(col, 0.0, 1.0, out=col)
        return col

    def _render_head(self, cx, cy, r, verts, norms, m, primary, amp):
        """Rasterise head + fins into an image. Returns (QImage, ox, oy, w, h)."""
        s = self._scale
        ox, oy = cx - 1.32 * r, cy - 1.14 * r
        Wc, Hc = 2.64 * r, 2.70 * r
        Wb, Hb = max(8, int(Wc * s)), max(8, int(Hc * s))

        if self.HORNS:
            hv = self._horn_v @ m.T
            hn = self._horn_n @ m.T
            allv = np.concatenate([verts, hv]).astype(np.float32)
            alln = np.concatenate([norms, hn]).astype(np.float32)
            F = self._F_all
            U_all = np.concatenate([self._U_head, self._horn_u])
            mat = self._mat
        else:
            nh = self._nh
            allv, alln = verts.astype(np.float32), norms.astype(np.float32)
            F = self._F_all[:len(self._f)]
            U_all, mat = self._U_head, self._mat[:nh]

        self._attr = np.concatenate([alln, U_all], axis=1).astype(np.float32)
        w = np.maximum(_CAM_D - allv[:, 2], 0.35)
        k = (_CAM_D / w) * (r * s)
        X = ((cx - ox) * s + allv[:, 0] * k).astype(np.float32)
        Y = ((cy - oy) * s - allv[:, 1] * k).astype(np.float32)
        Z = allv[:, 2].astype(np.float32)

        # back-face culling by the (outward) vertex normals
        nzm = (alln[F[:, 0], 2] + alln[F[:, 1], 2] + alln[F[:, 2], 2]) * (1.0 / 3.0)
        front = nzm > -0.02

        res = self._rasterise(X, Y, Z, F, front, Wb, Hb)
        buf = np.zeros(Hb * Wb, np.uint32)
        if res is not None:
            pix, tri, b0, b1, b2 = res
            f = F[tri]
            bary = np.stack([b0, b1, b2], axis=1)
            att = np.einsum('mk,mkj->mj', bary, self._attr[f])      # (m, 5): n.xyz, u, v
            n = att[:, :3]
            n /= np.maximum(np.sqrt((n * n).sum(axis=1, keepdims=True)), 1e-6)
            U = att[:, 3:5]
            col = self._shade(n, U, mat[f[:, 0]], primary, amp)
            c8 = (col * 255.0).astype(np.uint32)
            buf[pix] = (np.uint32(0xFF000000) | (c8[:, 0] << 16) | (c8[:, 1] << 8) | c8[:, 2])
        self._keep = buf
        img = QImage(buf.data, Wb, Hb, Wb * 4, QImage.Format.Format_ARGB32)
        return img, ox, oy, Wc, Hc


    # ── live electrical effects ─────────────────────────────────────────────

    def _bolt(self, rnd, x0, y0, x1, y1, jag):
        pts = [(x0, y0)]
        n = 7
        dx, dy = x1 - x0, y1 - y0
        L = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / L, dx / L
        for i in range(1, n):
            f = i / n
            j = rnd.uniform(-jag, jag) * math.sin(math.pi * f) * 1.4
            pts.append((x0 + dx * f + nx * j, y0 + dy * f + ny * j))
        pts.append((x1, y1))
        return QPolygonF([QPointF(a, b) for a, b in pts])

    def _paint_arcs(self, p, m, cx, cy, r, face) -> None:
        if face < 0.30:
            return
        rnd = random.Random(int(self._t * 12) * 13 + 5)
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for pts3 in self._cheek3:
            xs, ys, zs, kk = self._xf(pts3, m, cx, cy, r)
            ccx, ccy = float(xs[0]), float(ys[0])
            R = math.hypot(float(xs[1] - xs[0]), float(ys[1] - ys[0])) / 0.85 * 0.98
            for b in range(3):
                a0 = rnd.uniform(0, 2 * math.pi)
                a1 = a0 + rnd.uniform(-1.2, 1.2)
                rs = R * rnd.uniform(0.0, 0.35)
                re_ = R * rnd.uniform(0.85, 1.25)
                bolt = self._bolt(rnd, ccx + math.cos(a0) * rs, ccy + math.sin(a0) * rs * 0.85,
                                  ccx + math.cos(a1) * re_ * 0.85, ccy + math.sin(a1) * re_, R * 0.22)
                for (wd, col, al) in ((R * 0.16, QColor(60, 130, 255), 55),
                                      (R * 0.055, QColor(110, 190, 255), 170),
                                      (max(1.0, R * 0.02), QColor(235, 245, 255), 255)):
                    p.setPen(QPen(_c(col, al * face), wd, Qt.PenStyle.SolidLine,
                                  Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
                    p.drawPolyline(bolt)
            self._bloom(p, QPointF(ccx, ccy), R * 1.25, QColor(70, 140, 255), 75 * face)
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)

    def _eye_orb(self, p, cxe, cye, W, out, r, eye, hot, hi, bg, amp, face, vis, steel):
        super()._eye_orb(p, cxe, cye, W, out, r, eye, hot, hi, bg, amp, face, vis, steel)
        if not self.EYE_FILAMENTS or vis < 0.35:
            return
        rnd = random.Random(int(self._t * 14) * 7 + (1 if out > 0 else 2))
        R = W * 0.40
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for i in range(10):
            a = rnd.uniform(0, 2 * math.pi)
            L = R * rnd.uniform(0.75, 1.65)
            pts = [QPointF(cxe, cye)]
            for k in range(1, 5):
                f = k / 4.0
                aa = a + rnd.uniform(-0.40, 0.40)
                pts.append(QPointF(cxe + math.cos(aa) * L * f, cye + math.sin(aa) * L * f * 0.9))
            p.setPen(QPen(_c(eye, 90 * face * vis), max(1.5, r * 0.010)))
            p.drawPolyline(QPolygonF(pts))
            p.setPen(QPen(_c(hot, 215 * face * vis), max(1.0, r * 0.004)))
            p.drawPolyline(QPolygonF(pts))
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)

    def _paint_torso(self, p, cx, cy, r, steel, primary, eye, amp) -> None:
        super()._paint_torso(p, cx, cy, r, steel, primary, eye, amp)
        if not self.RUNES:
            return
        ybot = 1.0 - self.SPAN
        rr = random.Random(33)
        hot = _mixc(eye, QColor(255, 244, 232), 0.7)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for sgn in (1, -1):
            for (xc, y0, y1, h, step) in ((0.40, -0.93, ybot * 0.92, 0.105, 0.135),
                                          (0.17, -1.18, ybot * 0.90, 0.085, 0.115)):
                y = y0
                while y > y1:
                    gi = rr.randrange(len(_RUNES))
                    X, Y = cx + sgn * xc * r, cy - y * r
                    p.setPen(QPen(_c(eye, 70 + 70 * amp), max(2.0, r * 0.016),
                                  Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                    _draw_rune(p, X, Y, h * r, 0.0, gi)
                    p.setPen(QPen(_c(hot, 235), max(1.0, r * 0.0065),
                                  Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                    _draw_rune(p, X, Y, h * r, 0.0, gi)
                    y -= step

    # ── drawing ─────────────────────────────────────────────────────────────

    def _paint_dark(self, p, cx, cy, r, primary, bg) -> None:
        t0 = time.perf_counter()
        amp = self._amp_mood()
        verts, norms = self._pose()
        eye = self._eye_rgb()
        steel = _mixc(QColor(*self.STEEL_RGB), primary, 0.12)
        m = self._rot()
        face = max(0.0, math.cos(self._yaw) * math.cos(self._pitch)) ** 2
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        # aura
        ar = r * 2.0
        g = QRadialGradient(QPointF(cx, cy), ar)
        g.setColorAt(0.0, _c(primary, 26 + 52 * amp))
        g.setColorAt(0.40, _c(primary, 14 + 30 * amp))
        g.setColorAt(1.0, _c(primary, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(g))
        p.drawEllipse(QRectF(cx - ar, cy - ar, ar * 2, ar * 2))

        if self.TORSO:
            self._paint_torso(p, cx, cy, r, steel, primary, eye, amp)

        self._tick += 1
        if self._last is None or self._tick % self._skip == 0:
            self._last = self._render_head(cx, cy, r, verts, norms, m, primary, amp)
            self._last_c = (cx, cy)
        img, ox, oy, Wc, Hc = self._last
        # a reused frame is shifted by however far the head has moved on screen
        ox += cx - self._last_c[0]
        oy += cy - self._last_c[1]
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        p.drawImage(QRectF(ox, oy, Wc, Hc), img)

        # projected head vertices (canvas coordinates) for the overlays
        w = np.maximum(_CAM_D - verts[:, 2], 0.35)
        k = (_CAM_D / w) * r
        xs = cx + verts[:, 0] * k
        ys = cy - verts[:, 1] * k
        self._paint_features(p, xs, ys, r, eye, bg, amp, face, steel)
        if self.ARCS:
            self._paint_arcs(p, m, cx, cy, r, face)

        if self.SCANLINES:
            self._paint_scanlines(p, cx, cy, r)
        if self.BRACKETS:
            self._paint_brackets(p, cx, cy, r, eye, amp)

        # keep the frame time bounded on slow machines: first drop resolution,
        # then draw the chrome every other frame (eyes and mouth stay at full rate)
        if self.ADAPTIVE:
            dt = (time.perf_counter() - t0) * 1000.0
            self._ms = dt if self._ms == 0.0 else self._ms * 0.9 + dt * 0.1
            self._nframes += 1
            if self._nframes % 24 == 0:
                if self._ms > 32.0:
                    if self._scale > 0.52:
                        self._scale = max(0.50, self._scale * 0.90)
                    else:
                        self._skip = 2
                elif self._ms < 17.0:
                    if self._skip > 1:
                        self._skip = 1
                    elif self._scale < self.RENDER_SCALE:
                        self._scale = min(self.RENDER_SCALE, self._scale * 1.06)

    def _paint_features(self, p, xs, ys, r, eye, bg, amp, face, steel) -> None:
        """Glowing eyes and the mouth cavity, on top of the shaded head."""
        if face < 0.02:
            return
        lm = self._lm
        vis = 1.0 - self._blink
        hot = _mixc(eye, QColor(255, 244, 232), 0.78)
        hi = _mixc(steel, QColor(215, 224, 238), 0.55)
        fcx = float(np.concatenate([xs[lm["eye_l"]], xs[lm["eye_r"]]]).mean())
        for key in ("eye_l", "eye_r"):
            idx = lm[key]
            ex, ey = xs[idx].astype(float), ys[idx].astype(float)
            mx, my = float(ex.mean()), float(ey.mean())
            W = float(ex.max() - ex.min()) or 1.0
            out = 1.0 if mx > fcx else -1.0
            gx = self._gaze[0] * W * 0.07
            gy = self._gaze[1] * W * 0.05
            self._eye_orb(p, mx + gx, my + gy, W, out, r, eye, hot, hi, bg, amp,
                          face, vis, steel)

        # mouth: a thin glowing slit that opens into a lit cavity
        inner = self._ring(xs, ys, lm["lips_in"])
        outer = self._ring(xs, ys, lm["lips_out"])
        mo = self._mouth
        br = outer.boundingRect()
        mc = br.center()
        slit = 0.30 + 0.70 * mo
        p.setPen(Qt.PenStyle.NoPen)
        if mo > 0.02:
            p.setBrush(QBrush(_blend(bg, QColor(0, 0, 0), 245)))
            p.drawPolygon(inner)
            ib = inner.boundingRect()
            self._bloom(p, ib.center(), max(ib.width(), r * 0.10) * 0.95, eye,
                        (60 + 175 * mo) * face)
        p.setPen(QPen(_c(hot, (90 + 140 * mo) * face), max(1.0, r * 0.007)))
        p.drawLine(QPointF(br.left() + br.width() * 0.04, mc.y()),
                   QPointF(br.right() - br.width() * 0.04, mc.y()))
        self._bloom(p, mc, br.width() * 0.75, eye, (45 + 90 * slit) * face)
        if mo > 0.02:
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(_c(eye, (80 + 120 * mo) * face), max(1.0, r * 0.006)))
            p.drawPolygon(inner)
