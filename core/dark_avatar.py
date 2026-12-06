"""
DarkHoloAvatar - the original HoloAvatar, re-skinned to look dangerous.

Nothing about the motion changes. This subclasses core.avatar.HoloAvatar, so the
real 3D head mesh, the jaw rig, lip-sync from the viseme stream, saccades,
blinking, head sway, nodding on stressed syllables and every state expression
(listening / thinking / asleep ...) are the original, untouched code.

What it changes is only how that mesh looks:

  * the mesh itself is sharpened once at start-up - narrower jaw, longer chin,
    heavier brow ridge, sunken eye sockets, hollow cheeks - so the face stops
    reading as friendly;
  * dark gunmetal shading instead of a glowing cyan skin;
  * narrow, slanted, glowing blade eyes (no friendly round iris);
  * angry-slanted brow lines;
  * a mouth with no teeth: a black cavity that glows from inside while it talks;
  * red additive bloom, target brackets and a faint scanline texture.

Look knobs (class attributes - change them here, no other file needs touching):
    EYE_RGB       eye / mouth glow colour.
    STEEL_RGB     base colour of the armour surface.
    WIRE_RGB      colour of the mesh lines; None follows the HUD theme colour
                  (hue wheel in settings).
    SHARPEN       0..1.5, how hard the face is sharpened. 0 = original face.
    BRACKETS / SCANLINES    HUD decoration on/off.
"""

from __future__ import annotations

import math

import numpy as np
from PyQt6.QtCore import QLineF, QPointF, QRectF, Qt
from PyQt6.QtGui import (
    QBrush, QColor, QLinearGradient, QPainter, QPainterPath, QPen, QPolygonF,
    QRadialGradient, QImage,
)

from core.avatar import HoloAvatar, _CAM_D, _blend, _c
from core.avatar_mesh import JAW_MAX, JAW_PIVOT


def _smooth(x, a: float, b: float):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _gauss(x, s: float):
    return np.exp(-((x / s) ** 2))


def _mixc(a: QColor, b: QColor, t: float) -> QColor:
    t = max(0.0, min(1.0, t))
    return QColor(int(a.red() + (b.red() - a.red()) * t),
                  int(a.green() + (b.green() - a.green()) * t),
                  int(a.blue() + (b.blue() - a.blue()) * t))


# ── armour detail, in head-local (x, y) of the right half; mirrored for the left.
# Each curve is draped over the real mesh surface at start-up, so it follows the
# sharpened face and moves with the head and the jaw.  "g" = lit seam (glows).
_SEAMS = [
    # skull plates
    ("d", [(0.12, 0.99), (0.16, 0.82), (0.15, 0.64), (0.10, 0.46)]),
    ("d", [(0.30, 0.94), (0.40, 0.80), (0.50, 0.64), (0.54, 0.48)]),
    ("g", [(0.04, 0.60), (0.22, 0.64), (0.40, 0.60), (0.52, 0.48)]),
    ("d", [(0.56, 0.62), (0.63, 0.42), (0.61, 0.22)]),
    # brow / nose bridge
    ("d", [(0.05, 0.37), (0.22, 0.41), (0.40, 0.40), (0.53, 0.32)]),
    ("g", [(0.07, 0.22), (0.10, 0.04), (0.12, -0.12)]),
    ("d", [(0.05, 0.14), (0.12, 0.10)]),
    ("d", [(0.05, -0.02), (0.13, -0.05)]),
    # cheek plates
    ("d", [(0.50, 0.08), (0.58, -0.10), (0.55, -0.38), (0.42, -0.54)]),
    ("g", [(0.18, -0.04), (0.28, -0.20), (0.30, -0.40), (0.22, -0.52)]),
    ("d", [(0.30, -0.02), (0.36, 0.10)]),
    # jaw / chin plates
    ("d", [(0.40, -0.56), (0.32, -0.76), (0.18, -0.93), (0.0, -0.99)]),
    ("g", [(0.30, -0.60), (0.24, -0.76), (0.10, -0.86)]),
    ("d", [(0.14, -0.80), (0.0, -0.85)]),
    ("d", [(0.26, -0.50), (0.32, -0.62), (0.24, -0.72), (0.0, -0.75)]),
]

# the big curved fins that sweep out from the temples and round the cheeks
_HORN = [(0.50, 0.42, 0.20), (0.68, 0.52, 0.12), (0.86, 0.34, -0.02),
         (0.94, -0.04, -0.08), (0.90, -0.40, -0.04), (0.76, -0.68, 0.06),
         (0.58, -0.84, 0.16)]


class DarkHoloAvatar(HoloAvatar):
    """HoloAvatar with an Ultron-style armoured re-skin. Same API, same physics."""

    EYE_RGB = (255, 34, 26)
    STEEL_RGB = (86, 97, 120)
    WIRE_RGB = (255, 58, 44)   # None = follow the HUD theme colour (cyan by default)
    SHARPEN = 1.0
    EYE_STYLE = "orb"          # "orb" (round glowing eye in a socket) or "blade"
    HORNS = True               # the big curved fins at the sides of the head
    SEAMS = True               # armour plate seams draped over the face
    CHEEK_DISCS = True         # round vent plates on the cheeks
    TORSO = True               # neck pistons and shoulders under the head
    BRACKETS = True
    SCANLINES = True

    shaded = True

    def __init__(self) -> None:
        super().__init__()
        self._init_mood()
        # The mesh dict is cached and shared: work on a private copy.
        self._v0 = np.array(self._v0, dtype=np.float32, copy=True)
        if self.SHARPEN > 0.0:
            self._sharpen(self.SHARPEN)
            self._renormal()
        if self.TORSO:
            self.SPAN = max(self.SPAN, 2.62)        # room for the shoulders
        self._build_detail()

    # ── one-off mesh sharpening ─────────────────────────────────────────────

    def _sharpen(self, k: float) -> None:
        """Deform every vertex by smooth functions of its position.

        Applied to the whole mesh (face, cranium and neck alike) so the surface
        stays welded together - only continuous fields are used, never per-index
        edits.
        """
        v = self._v0
        x, y, z = v[:, 0].copy(), v[:, 1].copy(), v[:, 2].copy()
        ax = np.abs(x)
        front = _smooth(z, 0.0, 0.30)

        # narrower jaw, tapering to a longer, sharper chin
        jaw = _smooth(-y, 0.05, 0.85)
        v[:, 0] = x * (1.0 - 0.17 * k * jaw)
        chin = _smooth(-y, 0.55, 1.05) * front
        v[:, 1] = y - 0.06 * k * chin
        v[:, 2] = z + 0.05 * k * chin

        # heavy brow ridge that overhangs the eyes
        brow = _gauss(y - 0.27, 0.075) * _smooth(0.62 - ax, 0.0, 0.30) * front
        v[:, 2] += 0.075 * k * brow
        v[:, 1] -= 0.012 * k * brow

        # deep-set eye sockets
        sock = _gauss(y - 0.08, 0.075) * _gauss(ax - 0.29, 0.14) * front
        v[:, 2] -= 0.050 * k * sock

        # hollow cheekbones
        cheek = _gauss(y + 0.28, 0.15) * _gauss(ax - 0.40, 0.13) * front
        v[:, 2] -= 0.055 * k * cheek

        # slightly flatter, harder nose bridge
        bridge = _gauss(x, 0.07) * _gauss(y - 0.0, 0.18) * front
        v[:, 2] += 0.015 * k * bridge

    def _renormal(self) -> None:
        """Rebuild vertex normals for the new shape, keeping the old orientation."""
        v, f = self._v0, self._f
        fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        vn = np.zeros_like(v)
        for j in range(3):
            np.add.at(vn, f[:, j], fn)
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-9)
        sgn = np.sign((vn * self._n0).sum(axis=1))
        sgn[sgn == 0] = 1.0
        self._n0 = (vn * sgn[:, None]).astype(self._n0.dtype)

    # ── armour detail: built once, draped over the real mesh ───────────────

    def _surface(self, x: float, y: float):
        """Front-surface z and jaw weight of the mesh at head-local (x, y)."""
        v = self._v0
        d = (v[:, 0] - x) ** 2 + (v[:, 1] - y) ** 2
        k = np.argsort(d)[:8]
        zmax = float(v[k, 2].max())
        k = k[v[k, 2] >= zmax - 0.10]
        wgt = 1.0 / (d[k] + 1e-4)
        z = float((v[k, 2] * wgt).sum() / wgt.sum())
        jw = float((self._jaw[k] * wgt).sum() / wgt.sum())
        return z, jw

    @staticmethod
    def _dens(pts, step: float = 0.04):
        out = [np.array(pts[0], dtype=float)]
        for a, b in zip(pts[:-1], pts[1:]):
            a, b = np.array(a, dtype=float), np.array(b, dtype=float)
            n = max(1, int(np.hypot(*(b - a)) / step))
            for i in range(1, n + 1):
                out.append(a + (b - a) * (i / n))
        return out

    @staticmethod
    def _spline(P, per: int = 9):
        """Catmull-Rom through 3D control points."""
        P = [np.array(q, dtype=float) for q in P]
        P = [P[0]] + P + [P[-1]]
        out = []
        for i in range(1, len(P) - 2):
            p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
            for j in range(per):
                t = j / per
                out.append(0.5 * ((2 * p1) + (-p0 + p2) * t
                                  + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                                  + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
        out.append(P[-2])
        return np.array(out, dtype=np.float32)

    def _build_detail(self) -> None:
        # seams
        pts3, jaws, spans = [], [], []
        for style, curve in _SEAMS:
            for sgn in (1, -1):
                start = len(pts3)
                for (x, y) in self._dens([(sgn * px, py) for (px, py) in curve]):
                    z, jw = self._surface(float(x), float(y))
                    pts3.append((x, y, z + 0.012))
                    jaws.append(jw)
                spans.append((start, len(pts3), style))
        self._sp3 = np.array(pts3, dtype=np.float32)
        self._sjaw = np.array(jaws, dtype=np.float32)
        self._sspans = spans

        # central forehead crest (a raised strip) - outline sampled on the surface
        left, right = [], []
        for yy in np.linspace(0.99, 0.30, 16):
            w = 0.020 + 0.050 * float(np.clip((yy - 0.30) / 0.69, 0, 1)) ** 0.7
            zl, _ = self._surface(-w, float(yy))
            zr, _ = self._surface(w, float(yy))
            left.append((-w, yy, zl + 0.02))
            right.append((w, yy, zr + 0.02))
        self._crest3 = np.array(left + right[::-1], dtype=np.float32)

        # cheek discs (concentric rings + radial teeth)
        self._discs = []
        for sgn in (1, -1):
            cxm, cym = sgn * 0.47, -0.22
            z, jw = self._surface(cxm, cym)
            c = np.array([cxm, cym, z + 0.02], dtype=float)
            n = np.array([sgn * 0.55, 0.0, 0.85])
            n /= np.linalg.norm(n)
            u = np.array([0.0, 1.0, 0.0])
            vv = np.cross(n, u)
            rings = []
            th = np.linspace(0, 2 * np.pi, 30)
            for R in (0.165, 0.12, 0.072):
                rings.append(np.array([c + R * (np.cos(t) * u + np.sin(t) * vv)
                                       for t in th], dtype=np.float32))
            teeth = []
            for t in np.linspace(0, 2 * np.pi, 16, endpoint=False):
                a = c + 0.125 * (np.cos(t) * u + np.sin(t) * vv)
                b = c + 0.160 * (np.cos(t) * u + np.sin(t) * vv)
                teeth.append(np.array([a, b], dtype=np.float32))
            self._discs.append((rings, np.concatenate(teeth).astype(np.float32), jw))

        # fins
        self._horn3 = self._spline(_HORN)

        # neck rings, measured from the mesh
        v = self._v0
        self._neck = []
        for yy in (-1.00, -1.10, -1.20):
            sel = np.abs(v[:, 1] - yy) < 0.05
            if int(sel.sum()) < 4:
                continue
            rx = float(np.abs(v[sel, 0]).max()) * 0.97
            zc = float(v[sel, 2].mean())
            rz = float((v[sel, 2].max() - v[sel, 2].min()) / 2.0) * 0.97
            th = np.linspace(-1.35, 1.35, 17)
            self._neck.append(np.array(
                [(rx * math.sin(t), yy, zc + rz * math.cos(t)) for t in th],
                dtype=np.float32))

    def _rot(self):
        cy, sy = math.cos(self._yaw), math.sin(self._yaw)
        cp, sp = math.cos(self._pitch), math.sin(self._pitch)
        return np.array([[cy, 0.0, sy],
                         [sp * sy, cp, -sp * cy],
                         [-cp * sy, sp, cp * cy]], dtype=np.float32)

    def _xf(self, pts, m, cx, cy, r, jaw=None):
        """Head-local 3D points -> screen, with the same jaw + head rotation."""
        q = np.array(pts, dtype=np.float32, copy=True)
        if jaw is not None and self._mouth > 0.004:
            px, py, pz = JAW_PIVOT
            ang = jaw * (self._mouth * JAW_MAX)
            ca, sa = np.cos(ang), np.sin(ang)
            dy, dz = q[:, 1] - py, q[:, 2] - pz
            q[:, 1] = py + dy * ca - dz * sa
            q[:, 2] = pz + dy * sa + dz * ca
        q = q @ m.T
        w = np.maximum(_CAM_D - q[:, 2], 0.35)
        k = (_CAM_D / w) * r
        return cx + q[:, 0] * k, cy - q[:, 1] * k, q[:, 2], k

    # ── mood: how the face shows what the emotion engine says ───────────────

    MOOD_FROM_ENGINE = True    # follow memory/emotion_core live (needs no network)

    # pow=eye brightness, lid=upper-lid slant (1 glare .. 0 neutral .. -1 worried),
    # droop=lid lowered, scale=eye size, pitch/yaw=head posture (+pitch = chin down),
    # glow=extra glow, tint/tk=eye colour shift towards `tint` by `tk`.
    MOODS = {
        "calm":       dict(pow=1.00, lid=0.90, droop=0.00, scale=1.00, pitch=0.00, yaw=0.00, glow=0.00, tint=None, tk=0.0),
        "cheerful":   dict(pow=1.10, lid=0.20, droop=0.00, scale=1.06, pitch=-0.02, yaw=0.00, glow=0.10, tint=(255, 150, 45), tk=0.38),
        "excited":    dict(pow=1.25, lid=0.00, droop=0.00, scale=1.16, pitch=-0.03, yaw=0.00, glow=0.28, tint=(255, 185, 120), tk=0.45),
        "proud":      dict(pow=1.10, lid=0.55, droop=0.00, scale=1.04, pitch=-0.05, yaw=0.00, glow=0.12, tint=None, tk=0.0),
        "amused":     dict(pow=1.00, lid=0.35, droop=0.00, scale=1.00, pitch=0.00, yaw=0.05, glow=0.06, tint=(255, 150, 60), tk=0.28),
        "curious":    dict(pow=1.00, lid=0.10, droop=0.00, scale=1.14, pitch=-0.02, yaw=0.07, glow=0.04, tint=None, tk=0.0),
        "concerned":  dict(pow=0.75, lid=-0.85, droop=0.00, scale=1.05, pitch=0.05, yaw=0.00, glow=-0.06, tint=(255, 120, 40), tk=0.30),
        "apologetic": dict(pow=0.60, lid=-1.00, droop=0.10, scale=0.97, pitch=0.08, yaw=0.00, glow=-0.10, tint=(215, 70, 50), tk=0.20),
        "serious":    dict(pow=1.05, lid=1.00, droop=0.00, scale=0.96, pitch=0.00, yaw=0.00, glow=0.05, tint=None, tk=0.0),
        "tired":      dict(pow=0.55, lid=0.20, droop=0.30, scale=0.92, pitch=0.07, yaw=0.00, glow=-0.10, tint=(190, 60, 40), tk=0.20),
    }

    def _mood_params(self, label, intensity):
        calm, tgt = self.MOODS["calm"], self.MOODS.get(label, self.MOODS["calm"])
        w = max(0.0, min(1.0, 0.45 + 0.55 * float(intensity)))
        out = {k: calm[k] + (tgt[k] - calm[k]) * w for k in ("pow", "lid", "droop", "scale", "pitch", "yaw", "glow", "tk")}
        base = self.EYE_RGB
        tint = tgt["tint"] or base
        out["tr"], out["tg"], out["tb"] = float(tint[0]), float(tint[1]), float(tint[2])
        return out

    def _init_mood(self) -> None:
        self._mood_label = "calm"
        self._mk_t = self._mood_params("calm", 0.0)
        self._mk = dict(self._mk_t)
        self._mood_poll = 0.0
        self._yaw_bak = self._pitch_bak = 0.0

    def set_mood(self, label: str, intensity: float = 1.0) -> None:
        """Show a mood on the face: calm, cheerful, excited, proud, amused, curious,
        concerned, apologetic, serious, tired. The face eases into it."""
        self._mood_label = label if label in self.MOODS else "calm"
        self._mk_t = self._mood_params(self._mood_label, intensity)

    def step(self, dt, amp, *args, **kwargs):
        super().step(dt, amp, *args, **kwargs)
        self._mood_tick(dt)

    def _mood_tick(self, dt: float) -> None:
        self._mood_poll -= dt
        if self._mood_poll <= 0.0 and self.MOOD_FROM_ENGINE:
            self._mood_poll = 0.4
            try:
                from memory import emotion_core
                s = emotion_core.snapshot()
                if s["label"] != self._mood_label or abs(s["intensity"] - getattr(self, "_mood_int", -1)) > 0.05:
                    self._mood_int = s["intensity"]
                    self.set_mood(s["label"], s["intensity"])
            except Exception:
                pass                                       # no engine installed: stay calm
        k = 1.0 - math.exp(-max(0.0, min(0.1, dt)) / 0.7)
        for key, tv in self._mk_t.items():
            self._mk[key] += (tv - self._mk[key]) * k

    def _eye_rgb(self) -> QColor:
        base = self.EYE_RGB
        tk = max(0.0, min(1.0, self._mk["tk"]))
        return QColor(int(base[0] + (self._mk["tr"] - base[0]) * tk),
                      int(base[1] + (self._mk["tg"] - base[1]) * tk),
                      int(base[2] + (self._mk["tb"] - base[2]) * tk))

    def _amp_mood(self) -> float:
        return max(0.0, min(1.0, self._glow + self._mk["glow"]))

    @staticmethod
    def _bloom(p: QPainter, c: QPointF, rad: float, col: QColor, a: float) -> None:
        """Additive light: brightens whatever is already under it."""
        if rad <= 0.5 or a <= 1.0:
            return
        g = QRadialGradient(c, rad)
        g.setColorAt(0.0, _c(col, a))
        g.setColorAt(0.40, _c(col, a * 0.34))
        g.setColorAt(1.0, _c(col, 0))
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(g))
        p.drawEllipse(QRectF(c.x() - rad, c.y() - rad, rad * 2, rad * 2))
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)

    # ── drawing ─────────────────────────────────────────────────────────────

    def paint(self, p: QPainter, cx: float, cy: float, r: float,
              primary: QColor, accent: QColor, bg: QColor | None = None) -> None:
        if bg is None:
            bg = QColor(0, 0, 0)
        p.save()
        self._yaw_bak, self._pitch_bak = self._yaw, self._pitch      # mood leans the head a little
        self._yaw += self._mk["yaw"]
        self._pitch += self._mk["pitch"]
        try:
            self._paint_dark(p, cx, cy, r, primary, bg)
        finally:
            self._yaw, self._pitch = self._yaw_bak, self._pitch_bak
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
            p.restore()

    @staticmethod
    def _pl(xs, ys) -> QPolygonF:
        return QPolygonF([QPointF(float(a), float(b)) for a, b in zip(xs, ys)])

    def _paint_dark(self, p, cx, cy, r, primary, bg) -> None:
        amp = self._amp_mood()
        verts, norms = self._pose()
        eye = self._eye_rgb()
        steel = _mixc(QColor(*self.STEEL_RGB), primary, 0.12)
        wire = QColor(*self.WIRE_RGB) if self.WIRE_RGB else primary
        m = self._rot()
        face = max(0.0, math.cos(self._yaw) * math.cos(self._pitch)) ** 2

        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        # cold aura from the theme
        ar = r * 2.0
        g = QRadialGradient(QPointF(cx, cy), ar)
        g.setColorAt(0.0, _c(primary, 26 + 52 * amp))
        g.setColorAt(0.40, _c(primary, 14 + 30 * amp))
        g.setColorAt(1.0, _c(primary, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(g))
        p.drawEllipse(QRectF(cx - ar, cy - ar, ar * 2, ar * 2))

        # same camera as the original
        w = _CAM_D - verts[:, 2]
        np.maximum(w, 0.35, out=w)
        k = (_CAM_D / w) * r
        xs = cx + verts[:, 0] * k
        ys = cy - verts[:, 1] * k

        if self.TORSO:
            self._paint_torso(p, cx, cy, r, steel, primary, eye, amp)

        # the fin on the far side goes behind the head, the near one in front
        horns = []
        if self.HORNS:
            hx, hy, hz, hk = self._xf(self._horn3, m, cx, cy, r)
            mirror = self._horn3 * np.array([-1, 1, 1], dtype=np.float32)
            mx, my, mz, mk = self._xf(mirror, m, cx, cy, r)
            horns = sorted([(float(hz.mean()), (hx, hy, hk)),
                            (float(mz.mean()), (mx, my, mk))], key=lambda t: t[0])
            self._paint_horn(p, horns[0][1], steel, primary, eye, r, face)

        if self.shaded:
            self._paint_surface(p, xs, ys, norms, verts, steel, bg, amp)

        self._paint_crest(p, m, cx, cy, r, steel, primary, eye, face)
        if self.CHEEK_DISCS:
            self._paint_discs(p, m, cx, cy, r, steel, eye, face, amp)
        if self.SEAMS:
            self._paint_seams(p, m, cx, cy, r, steel, eye, face, amp)

        self._paint_wire(p, xs, ys, norms, verts, _mixc(steel, wire, 0.55), bg, amp)
        self._paint_neck(p, m, cx, cy, r, steel, eye, face)

        if horns:
            self._paint_horn(p, horns[1][1], steel, primary, eye, r, face)

        self._paint_menace(p, xs, ys, r, wire, eye, bg, amp, steel)

        if self.SCANLINES:
            self._paint_scanlines(p, cx, cy, r)

        if self.BRACKETS:
            self._paint_brackets(p, cx, cy, r, eye, amp)

    def _paint_scanlines(self, p, cx, cy, r) -> None:
        """Faint CRT lines. Drawn once into a cached image, then just blitted."""
        w, h = int(2.5 * r), int(2.6 * r)
        if getattr(self, "_scan_key", None) != (w, h):
            img = QImage(w, h, QImage.Format.Format_ARGB32_Premultiplied)
            img.fill(Qt.GlobalColor.transparent)
            q = QPainter(img)
            q.setPen(QPen(QColor(0, 0, 0, 34), 1.0))
            for yy in range(0, h, 3):
                q.drawLine(0, yy, w, yy)
            q.end()
            self._scan_img, self._scan_key = img, (w, h)
        p.drawImage(int(cx - w / 2), int(cy - 1.05 * r), self._scan_img)

    # -- body under the head (screen space: the body does not turn with the head)

    def _paint_torso(self, p, cx, cy, r, steel, primary, eye, amp) -> None:
        def Y(u):  # head-units (up positive) -> screen y
            return cy - u * r

        def X(u):
            return cx + u * r

        ybot = 1.0 - self.SPAN
        dark = _mixc(QColor(10, 12, 18), steel, 0.25)
        mid = _mixc(QColor(26, 31, 42), steel, 0.35)
        hi = _mixc(steel, QColor(210, 220, 235), 0.45)

        # shoulders: heavy angular slabs
        fade = QLinearGradient(QPointF(cx, Y(-1.15)), QPointF(cx, Y(ybot)))
        fade.setColorAt(0.0, _c(mid, 255))
        fade.setColorAt(0.65, _c(dark, 235))
        fade.setColorAt(1.0, _c(dark, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(fade))
        p.drawPolygon(QPolygonF([QPointF(X(-0.30), Y(-1.12)), QPointF(X(0.30), Y(-1.12)),
                                 QPointF(X(1.10), Y(-1.22)), QPointF(X(1.62), Y(-1.40)),
                                 QPointF(X(1.70), Y(ybot)), QPointF(X(-1.70), Y(ybot)),
                                 QPointF(X(-1.62), Y(-1.40)), QPointF(X(-1.10), Y(-1.22))]))
        # shoulder edge light + plate seams
        edge = QLinearGradient(QPointF(cx, Y(-1.15)), QPointF(cx, Y(ybot)))
        edge.setColorAt(0.0, _c(primary, 200))
        edge.setColorAt(1.0, _c(primary, 0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        for sgn in (1, -1):
            p.setPen(QPen(QBrush(edge), max(1.0, r * 0.012)))
            p.drawPolyline(QPolygonF([QPointF(X(sgn * 0.30), Y(-1.12)),
                                      QPointF(X(sgn * 1.10), Y(-1.22)),
                                      QPointF(X(sgn * 1.62), Y(-1.40)),
                                      QPointF(X(sgn * 1.70), Y(ybot))]))
            p.setPen(QPen(_c(QColor(0, 0, 0), 210), max(1.0, r * 0.010)))
            p.drawLine(QPointF(X(sgn * 0.60), Y(-1.16)), QPointF(X(sgn * 0.70), Y(ybot)))
            p.drawLine(QPointF(X(sgn * 1.15), Y(-1.24)), QPointF(X(sgn * 1.30), Y(ybot)))

        # neck pistons: two cylinders either side of the throat
        for sgn in (1, -1):
            x0 = sgn * 0.40
            cyl = QLinearGradient(QPointF(X(x0 - 0.07), 0), QPointF(X(x0 + 0.07), 0))
            cyl.setColorAt(0.0, dark)
            cyl.setColorAt(0.45, hi)
            cyl.setColorAt(1.0, dark)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(cyl))
            p.drawRect(QRectF(X(x0 - 0.07), Y(-0.80), 0.14 * r, (-0.80 - ybot) * r))
            p.setPen(QPen(_c(QColor(0, 0, 0), 220), max(1.0, r * 0.01)))
            for yy in (-0.95, -1.10, -1.25, -1.40):
                p.drawLine(QPointF(X(x0 - 0.07), Y(yy)), QPointF(X(x0 + 0.07), Y(yy)))
            p.setPen(QPen(_c(eye, 80 + 100 * amp), max(1.0, r * 0.008)))
            p.drawLine(QPointF(X(x0 + 0.035), Y(-0.85)), QPointF(X(x0 + 0.035), Y(ybot * 0.9)))

    # -- the big curved fins

    def _paint_horn(self, p, scr, steel, primary, eye, r, face) -> None:
        xs, ys, kk = scr
        n = len(xs)
        t = np.linspace(0.0, 1.0, n)
        wid = (0.030 + 0.040 * np.sin(np.pi * np.clip(t * 1.05, 0, 1)) ** 0.8
               + 0.010 * (1 - t)) * kk
        dx, dy = np.gradient(xs), np.gradient(ys)
        ln = np.maximum(np.hypot(dx, dy), 1e-6)
        nx, ny = -dy / ln, dx / ln
        ax, ay = xs + nx * wid, ys + ny * wid
        bx, by = xs - nx * wid, ys - ny * wid
        ribbon = QPolygonF([QPointF(float(a), float(b)) for a, b in zip(ax, ay)] +
                           [QPointF(float(a), float(b)) for a, b in zip(bx[::-1], by[::-1])])
        dark = _mixc(QColor(14, 17, 24), steel, 0.30)
        hi = _mixc(steel, QColor(220, 228, 240), 0.55)
        grad = QLinearGradient(QPointF(float(xs.min()), 0), QPointF(float(xs.max()), 0))
        grad.setColorAt(0.0, dark)
        grad.setColorAt(0.5, steel)
        grad.setColorAt(1.0, dark)
        p.setPen(QPen(_c(QColor(0, 0, 0), 230), max(1.0, r * 0.012)))
        p.setBrush(QBrush(grad))
        p.drawPolygon(ribbon)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(_c(hi, 150 * max(0.4, face)), max(1.0, r * 0.008)))
        p.drawPolyline(self._pl(ax, ay))
        p.setPen(QPen(_c(eye, 120 * max(0.4, face)), max(1.0, r * 0.007)))
        p.drawPolyline(self._pl(xs, ys))

    # -- forehead crest

    def _paint_crest(self, p, m, cx, cy, r, steel, primary, eye, face) -> None:
        xs, ys, zs, kk = self._xf(self._crest3, m, cx, cy, r)
        poly = self._pl(xs, ys)
        lit = _mixc(steel, QColor(210, 220, 236), 0.38)
        g = QLinearGradient(QPointF(0, float(ys.min())), QPointF(0, float(ys.max())))
        g.setColorAt(0.0, _c(lit, 235))
        g.setColorAt(1.0, _c(steel, 220))
        p.setPen(QPen(_c(QColor(0, 0, 0), 230), max(1.0, r * 0.010)))
        p.setBrush(QBrush(g))
        p.drawPolygon(poly)
        mid = len(xs) // 2
        p.setPen(QPen(_c(eye, 70 + 110 * face), max(1.0, r * 0.007)))
        p.drawLine(QPointF(float(xs[:mid].mean() * 0.5 + xs[mid:].mean() * 0.5), float(ys.min())),
                   QPointF(float(xs[:mid].mean() * 0.5 + xs[mid:].mean() * 0.5), float(ys.max())))

    # -- cheek discs

    def _paint_discs(self, p, m, cx, cy, r, steel, eye, face, amp) -> None:
        ringc = _c(_mixc(steel, QColor(220, 228, 240), 0.5), 120 * max(0.4, face))
        for rings, teeth, jw in self._discs:
            n = len(rings[0])
            allp = np.concatenate(rings + [teeth])            # one projection per disc
            xs, ys, zs, kk = self._xf(allp, m, cx, cy, r,
                                      jaw=np.full(len(allp), jw, dtype=np.float32))
            outer = self._pl(xs[:n], ys[:n])
            p.setPen(QPen(_c(QColor(0, 0, 0), 235), max(1.0, r * 0.014)))
            p.setBrush(QBrush(QColor(4, 5, 8, 215)))
            p.drawPolygon(outer)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(ringc, max(1.0, r * 0.007)))
            for i in range(len(rings)):
                p.drawPolyline(self._pl(xs[i * n:(i + 1) * n], ys[i * n:(i + 1) * n]))
            t0 = len(rings) * n
            p.setPen(QPen(_c(eye, 80 + 100 * amp), max(1.0, r * 0.007)))
            p.drawLines([QLineF(float(xs[t0 + j]), float(ys[t0 + j]),
                                float(xs[t0 + j + 1]), float(ys[t0 + j + 1]))
                         for j in range(0, len(xs) - t0, 2)])
            self._bloom(p, QPointF(float(xs[:n].mean()), float(ys[:n].mean())),
                        r * 0.12, eye, 90 + 120 * amp)

    # -- plate seams (batched: three drawLines() calls for the whole network)

    def _paint_seams(self, p, m, cx, cy, r, steel, eye, face, amp) -> None:
        xs, ys, zs, kk = self._xf(self._sp3, m, cx, cy, r, jaw=self._sjaw)
        hi = _mixc(steel, QColor(215, 224, 238), 0.55)
        wd = max(1.0, r * 0.011)
        off = r * 0.006
        groove, light, glow = [], [], []
        for (a, b, style) in self._sspans:
            for i in range(a, b - 1):
                x0, y0, x1, y1 = float(xs[i]), float(ys[i]), float(xs[i + 1]), float(ys[i + 1])
                groove.append(QLineF(x0, y0, x1, y1))
                light.append(QLineF(x0 + off, y0 + off, x1 + off, y1 + off))
                if style == "g":
                    glow.append(groove[-1])
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(_c(QColor(0, 0, 0), 235), wd * 1.7, Qt.PenStyle.SolidLine,
                      Qt.PenCapStyle.RoundCap))
        p.drawLines(groove)
        p.setPen(QPen(_c(hi, 85 * max(0.4, face)), wd * 0.8))
        p.drawLines(light)
        p.setPen(QPen(_c(eye, (95 + 100 * amp) * max(0.4, face)), wd * 0.8))
        p.drawLines(glow)

    # -- neck bands

    def _paint_neck(self, p, m, cx, cy, r, steel, eye, face) -> None:
        p.setBrush(Qt.BrushStyle.NoBrush)
        hi = _mixc(steel, QColor(215, 224, 238), 0.5)
        for ring in self._neck:
            xs, ys, zs, kk = self._xf(ring, m, cx, cy, r)
            p.setPen(QPen(_c(QColor(0, 0, 0), 225), max(1.5, r * 0.018)))
            p.drawPolyline(self._pl(xs, ys))
            p.setPen(QPen(_c(hi, 95), max(1.0, r * 0.007)))
            p.drawPolyline(self._pl(xs, ys + r * 0.012))

    def _paint_brackets(self, p, cx, cy, r, eye, amp) -> None:
        face = max(0.0, math.cos(self._yaw) * math.cos(self._pitch)) ** 2
        a = (70 + 70 * amp) * max(0.3, face)
        x0, x1 = cx - 1.20 * r, cx + 1.20 * r
        y0, y1 = cy - 1.06 * r, cy + 1.12 * r
        L = 0.17 * r
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(_c(eye, a), max(1.0, r * 0.008)))
        for (x, y, sx, sy) in ((x0, y0, 1, 1), (x1, y0, -1, 1),
                               (x0, y1, 1, -1), (x1, y1, -1, -1)):
            p.drawLine(QPointF(x, y), QPointF(x + sx * L, y))
            p.drawLine(QPointF(x, y), QPointF(x, y + sy * L))
        t = 0.04 * r
        p.drawLine(QPointF(cx, y0), QPointF(cx, y0 + t))
        p.drawLine(QPointF(cx, y1), QPointF(cx, y1 - t))

    # -- eyes, brows, mouth

    def _paint_menace(self, p, xs, ys, r, wire, eye, bg, amp, steel) -> None:
        face = max(0.0, math.cos(self._yaw) * math.cos(self._pitch)) ** 2
        if face < 0.02:
            return
        lm = self._lm
        vis = 1.0 - self._blink
        hot = _mixc(eye, QColor(255, 244, 232), 0.78)
        hi = _mixc(steel, QColor(215, 224, 238), 0.55)
        fcx = float(np.concatenate([xs[lm["eye_l"]], xs[lm["eye_r"]]]).mean())

        # ── brow plates: a thick angled band over each eye ─────────────────
        for key in ("brow_l", "brow_r"):
            idx = lm[key]
            bx, by = xs[idx].astype(float), ys[idx].astype(float)
            span = float(bx.max() - bx.min()) or 1.0
            lx = np.linspace(float(bx.min()), float(bx.max()), 9)
            by = np.polyval(np.polyfit(bx, by, 2), lx)     # smooth centre-line
            bx = lx
            out = 1.0 if float(bx.mean()) > fcx else -1.0
            inner = 1.0 - np.clip(((bx - bx.min()) if out > 0 else (bx.max() - bx)) / span, 0, 1)
            lo = by + inner * r * 0.050 + r * 0.012
            up = lo - r * 0.052
            band = QPolygonF([QPointF(float(a), float(b)) for a, b in zip(bx, up)] +
                             [QPointF(float(a), float(b)) for a, b in zip(bx[::-1], lo[::-1])])
            p.setPen(QPen(_c(QColor(0, 0, 0), 235), max(1.0, r * 0.012)))
            p.setBrush(QBrush(_c(_mixc(steel, QColor(0, 0, 0), 0.35), 245 * face)))
            p.drawPolygon(band)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(_c(hi, 150 * face), max(1.0, r * 0.007)))
            p.drawPolyline(self._pl(bx, up))
            p.setPen(QPen(_c(eye, 130 * face), max(1.0, r * 0.006)))
            p.drawPolyline(self._pl(bx, lo))

        # ── eyes ───────────────────────────────────────────────────────────
        for key in ("eye_l", "eye_r"):
            idx = lm[key]
            ex, ey = xs[idx].astype(float), ys[idx].astype(float)
            mx, my = float(ex.mean()), float(ey.mean())
            W = float(ex.max() - ex.min()) or 1.0
            out = 1.0 if mx > fcx else -1.0
            gx = self._gaze[0] * W * 0.07
            gy = self._gaze[1] * W * 0.05
            if self.EYE_STYLE == "orb":
                self._eye_orb(p, mx + gx, my + gy, W, out, r, eye, hot, hi, bg,
                              amp, face, vis, steel)
            else:
                self._eye_blade(p, ex, ey, mx, my, W, out, gx, gy, r, eye, hot, bg,
                                amp, face, vis)

        # ── mouth: a sealed plate with a seam; opens to a glowing cavity ────
        outer = self._ring(xs, ys, lm["lips_out"])
        inner = self._ring(xs, ys, lm["lips_in"])
        orect = outer.boundingRect()
        mc = orect.center()
        m = self._mouth
        plate = QRectF(mc.x() - orect.width() * 0.64, mc.y() - orect.height() * 0.95,
                       orect.width() * 1.28, orect.height() * 1.90)
        p.setPen(QPen(_c(QColor(0, 0, 0), 200 * face), max(1.0, r * 0.010)))
        p.setBrush(QBrush(_c(_mixc(steel, QColor(0, 0, 0), 0.45), 120 * face)))
        p.drawRoundedRect(plate, r * 0.04, r * 0.04)
        if m < 0.12:
            p.setPen(QPen(_c(QColor(0, 0, 0), 230 * face), max(1.0, r * 0.009)))
            nt = 11
            for i in range(nt):
                tx = orect.left() + orect.width() * (i + 0.5) / nt
                p.drawLine(QPointF(tx, mc.y() - orect.height() * 0.30),
                           QPointF(tx, mc.y() + orect.height() * 0.30))
        if m > 0.02:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(_blend(bg, QColor(0, 0, 0), 245)))
            p.drawPolygon(inner)
            br = inner.boundingRect()
            self._bloom(p, br.center(), max(br.width(), r * 0.10) * 0.9, eye,
                        (60 + 170 * m) * face)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(_c(eye, (80 + 120 * m) * face), max(1.0, r * 0.006)))
        p.drawPolygon(inner)
        p.setPen(QPen(_c(wire, 70 * face), 1.0))
        p.drawPolygon(outer)

    def _eye_orb(self, p, cxe, cye, W, out, r, eye, hot, hi, bg, amp, face, vis, steel):
        mk = self._mk
        R = W * 0.40 * mk["scale"]
        pw = mk["pow"]
        fp = face * min(1.0, 0.25 + 0.75 * pw)           # a dim mood dims the eye itself
        # angular socket with a lit rim
        pts = []
        for i in range(8):
            a = math.pi / 8 + i * math.pi / 4
            rr = W * (0.72 if i % 2 == 0 else 0.62)
            pts.append(QPointF(cxe + math.cos(a) * rr * 1.10, cye + math.sin(a) * rr * 0.92))
        sock = QPolygonF(pts)
        p.setPen(QPen(_c(hi, 150 * face), max(1.0, r * 0.009)))
        p.setBrush(QBrush(QColor(3, 3, 5, int(250 * face))))
        p.drawPolygon(sock)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(_c(eye, 140 * fp), max(1.0, r * 0.006)))
        p.drawPolygon(QPolygonF([QPointF(cxe + (q.x() - cxe) * 0.80, cye + (q.y() - cye) * 0.80)
                                 for q in pts]))

        sq = max(0.07, vis)
        self._bloom(p, QPointF(cxe, cye), W * 2.3, eye, (150 + 80 * amp) * face * vis * pw)
        g = QRadialGradient(QPointF(cxe, cye), R)
        g.setColorAt(0.0, QColor(255, 250, 240, int(255 * fp)))
        g.setColorAt(0.30, _c(hot, 255 * fp))
        g.setColorAt(0.65, _c(eye, 255 * fp))
        g.setColorAt(1.0, _c(_mixc(eye, QColor(0, 0, 0), 0.65), 255 * fp))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(g))
        p.drawEllipse(QPointF(cxe, cye), R, R * sq)
        # upper lid. lid=1: slanted glare. 0: level. <0: inner end raised (worried). droop: lowered
        L, droop = mk["lid"], mk["droop"]
        inner_d = 0.55 - 0.50 * L - droop
        outer_d = 0.55 + 0.25 * L - droop
        k = R * 1.3
        lid = QPolygonF([QPointF(cxe - out * k, cye - R * inner_d),
                         QPointF(cxe + out * k, cye - R * outer_d),
                         QPointF(cxe + out * k, cye - R * 1.9),
                         QPointF(cxe - out * k, cye - R * 1.9)])
        orb = QPainterPath()
        orb.addEllipse(QPointF(cxe, cye), R * 1.02, R * 1.02 * sq)
        lp = QPainterPath()
        lp.addPolygon(lid)
        lp.closeSubpath()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(QColor(3, 3, 5, int(250 * face))))
        p.drawPath(orb.intersected(lp))
        f1, f2 = 0.115, 0.885                              # where the lid edge crosses the orb's rim
        p.setPen(QPen(_c(hi, 110 * face), max(1.0, r * 0.006)))
        p.drawLine(QPointF(cxe - out * R, cye - R * (inner_d + (outer_d - inner_d) * f1)),
                   QPointF(cxe + out * R, cye - R * (inner_d + (outer_d - inner_d) * f2)))
        self._bloom(p, QPointF(cxe, cye), R * 1.0, hot, 120 * face * vis * pw)

    def _eye_blade(self, p, ex, ey, mx, my, W, out, gx, gy, r, eye, hot, bg, amp, face, vis):
        sq = 0.78 * max(0.06, vis)
        ex2 = mx + (ex - mx) * 1.45
        ey2 = my + (ey - my) * sq
        tt = ((ex2 - mx) * out) / (W * 0.73)
        ey2 = ey2 - tt * W * 0.22
        ex2 = ex2 + gx
        ey2 = ey2 + gy
        poly = self._pl(ex2, ey2)
        cpt = QPointF(mx + gx, my + gy)
        sock = QPolygonF([QPointF(mx + (a - mx) * 1.25, my + (b - my) * 1.9)
                          for a, b in zip(ex2, ey2)])
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(_blend(bg, QColor(0, 0, 0), 235)))
        p.drawPolygon(sock)
        self._bloom(p, cpt, W * 2.4, eye, (170 + 70 * amp) * face * vis)
        p.setPen(QPen(_c(hot, 235 * face), max(1.0, r * 0.006)))
        p.setBrush(QBrush(_c(eye, 235 * face * (0.35 + 0.65 * vis))))
        p.drawPolygon(poly)
        if vis > 0.2:
            i0 = int(np.argmin(ex2 * out))
            i1 = int(np.argmax(ex2 * out))
            p.setPen(QPen(_c(hot, 250 * face * vis), max(1.2, r * 0.010)))
            p.drawLine(QPointF(float(ex2[i0]), float(my + gy + W * 0.02)),
                       QPointF(float(ex2[i1]), float(my + gy - W * 0.10)))
            self._bloom(p, cpt, W * 0.8, hot, 110 * face * vis)
