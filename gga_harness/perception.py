"""Pixel-level perception: game-area crop, change measurement, screenshots for the model, and a compact
text description of the scene (colours, blobs, motion, the player) - the GGA analogue of the ARC-AGI-3
winners' segmentation / frame-difference tools.  Nothing here knows any particular game."""
from __future__ import annotations

import hashlib
import math
from collections import deque

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ------------------------------------------------------------------------------------------------
# frames and change
# ------------------------------------------------------------------------------------------------

def small_gray(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("L").resize((96, 54), Image.BILINEAR), dtype=np.float32) / 255.0


def screen_key(small: np.ndarray) -> str:
    """Coarse hash of a screen, robust to small HUD/timer changes."""
    q = (small[::6, ::6] * 7).astype(np.uint8)
    return hashlib.md5(q.tobytes()).hexdigest()[:12]


def changed_frac(a: np.ndarray | None, b: np.ndarray | None, thr: float = 0.08) -> float:
    """Share of thumbnail pixels that changed by more than ``thr`` (0..1). Unlike the mean change, a menu or
    game-over text drawn over the same background scores high here (run 2: Off Line's title screen changed the
    mean by 0.03 but 14% of the pixels; Cavebots' defeat screen 0.18 vs 90%)."""
    if a is None or b is None or a.shape != b.shape:
        return 1.0
    return float((np.abs(a - b) > thr).mean())


def mean_change(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None or a.shape != b.shape:
        return 1.0
    return float(np.abs(a - b).mean())


# ------------------------------------------------------------------------------------------------
# game-area crop: many web games draw a fixed canvas in the middle of a flat page
# ------------------------------------------------------------------------------------------------
CROP_TOL = 20
CROP_MIN_CUT = 0.15
CROP_MIN_SIDE = 0.2
CROP_MARGIN = 0.03


def content_box(frame: Image.Image):
    """Bounding box (frame px) of everything that differs from a flat page colour, or None when the
    frame's border is not one flat colour (the game reaches the page edge)."""
    fw, fh = frame.size
    k = 4 if min(fw, fh) >= 400 else 1
    a = np.asarray(frame.reduce(k) if k > 1 else frame, dtype=np.int16)
    h, w, _ = a.shape
    ring = np.concatenate([a[:2].reshape(-1, 3), a[-2:].reshape(-1, 3),
                           a[:, :2].reshape(-1, 3), a[:, -2:].reshape(-1, 3)])
    bg = np.median(ring, axis=0)
    if (np.abs(ring - bg).max(1) > CROP_TOL).mean() > 0.03:
        return None
    mask = np.abs(a - bg).max(2) > CROP_TOL
    rows = np.flatnonzero(mask.sum(1) >= 2)
    cols = np.flatnonzero(mask.sum(0) >= 2)
    if rows.size == 0 or cols.size == 0:
        return (fw * 0.5, fh * 0.5, fw * 0.5, fh * 0.5)
    sx, sy = fw / w, fh / h
    return (cols[0] * sx, rows[0] * sy, (cols[-1] + 1) * sx, (rows[-1] + 1) * sy)


class Cropper:
    """Keeps the union of content boxes over a game; gives the frame box and the action-space box."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.reset()

    def reset(self) -> None:
        self.union = None
        self.full = not self.enabled
        self.fbox = None   # frame pixels
        self.box = None    # action (viewport) pixels

    def update(self, frame: Image.Image, W: int, H: int) -> None:
        if self.full:
            self.fbox = self.box = None
            return
        b = content_box(frame)
        if b is None:
            self.full, self.fbox, self.box = True, None, None
            return
        u = self.union
        self.union = b if u is None else (min(u[0], b[0]), min(u[1], b[1]), max(u[2], b[2]), max(u[3], b[3]))
        fw, fh = frame.size
        x0, y0, x1, y1 = self.union
        x0, y0 = max(0.0, x0 - CROP_MARGIN * fw), max(0.0, y0 - CROP_MARGIN * fh)
        x1, y1 = min(float(fw), x1 + CROP_MARGIN * fw), min(float(fh), y1 + CROP_MARGIN * fh)
        if (x1 - x0 < CROP_MIN_SIDE * fw or y1 - y0 < CROP_MIN_SIDE * fh
                or (x1 - x0) * (y1 - y0) > (1 - CROP_MIN_CUT) * fw * fh):
            self.fbox = self.box = None
            return
        self.fbox = tuple(int(round(v)) for v in (x0, y0, x1, y1))
        sx, sy = W / fw, H / fh
        self.box = (int(round(x0 * sx)), int(round(y0 * sy)), int(round(x1 * sx)), int(round(y1 * sy)))


# ------------------------------------------------------------------------------------------------
# screenshots for the model
# ------------------------------------------------------------------------------------------------
_GRID_CACHE: dict = {}


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except Exception:  # older Pillow
        return ImageFont.load_default()


def grid_overlay(img: Image.Image) -> Image.Image:
    """Faint magenta lines every 100 units of the 0-999 action grid, labelled at the edges."""
    im = img.convert("RGBA")
    w, h = im.size
    layer = _GRID_CACHE.get((w, h))
    if layer is None:
        if len(_GRID_CACHE) >= 8:
            _GRID_CACHE.pop(next(iter(_GRID_CACHE)))
        layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        fs = max(10, min(w, h) // 45)
        font = _font(fs)
        for v in range(100, 1000, 100):
            x = round(v * (w - 1) / 999)
            y = round(v * (h - 1) / 999)
            d.line([(x, 0), (x, h)], fill=(255, 0, 255, 46), width=1)
            d.line([(0, y), (w, y)], fill=(255, 0, 255, 46), width=1)
            for tx, ty in ((x + 2, 1), (1, y + 1)):
                d.rectangle([tx - 1, ty - 1, tx + 3 * fs * 0.62, ty + fs + 1], fill=(0, 0, 0, 120))
                d.text((tx, ty), str(v), fill=(255, 255, 255, 220), font=font)
        _GRID_CACHE[(w, h)] = layer
    return Image.alpha_composite(im, layer).convert("RGB")


def model_view(frame: Image.Image, fbox, img_side: int = 1024, upscale_to: int = 448,
               grid: bool = True) -> Image.Image:
    im = frame.crop(fbox) if fbox else frame.copy()
    side = max(im.size)
    if side < upscale_to:
        k = min(3, -(-upscale_to // side))
        im = im.resize((im.size[0] * k, im.size[1] * k), Image.NEAREST)
    im.thumbnail((img_side, img_side))
    return grid_overlay(im) if grid else im


def diff_image(prev: Image.Image, cur: Image.Image, eps: int = 24, min_share: float = 0.0005):
    """Changed pixels in their own colour on dark grey; None when (almost) nothing changed."""
    a = np.asarray(prev.convert("RGB"), dtype=np.int16)
    b = np.asarray(cur.convert("RGB"), dtype=np.int16)
    if a.shape != b.shape:
        return None
    mask = np.abs(a - b).max(axis=2) > eps
    if mask.mean() < min_share:
        return None
    out = (b.mean(axis=2, keepdims=True).repeat(3, axis=2) * 0.18 + 12).astype(np.uint8)
    out[mask] = b[mask].astype(np.uint8)
    return Image.fromarray(out)


# ------------------------------------------------------------------------------------------------
# the controller's view: a small RGB array of the game area, 0-999 grid coordinates
# ------------------------------------------------------------------------------------------------
CTL_SIDE = 256
CTL_CELL = 4
CTL_TOL = 30


def effect_view(frame: Image.Image, fbox=None, width: int = 192) -> np.ndarray:
    """Plain area-averaged grey view of the game area for measuring what an input did (shifts need
    a smooth image; ctl_view keeps outlier pixels, which breaks phase correlation)."""
    im = frame.crop(fbox) if fbox else frame
    w, h = im.size
    nh = max(16, int(round(h * width / max(1, w))))
    return np.asarray(im.convert("L").resize((width, nh), Image.BOX), dtype=np.float32)


def ctl_view(frame: Image.Image, fbox=None) -> np.ndarray:
    """Downsample the game area keeping, per block, the pixel most distinct from the background
    (so thin bullets and small sprites survive the reduction)."""
    im = frame.crop(fbox) if fbox else frame
    px = np.asarray(im.convert("RGB"))
    h, w, _ = px.shape
    k = max(1, min(h, w, -(-max(w, h) // CTL_SIDE)))
    if k == 1:
        return px.astype(np.int16)
    H2, W2 = (h // k) * k, (w // k) * k
    px = px[:H2, :W2]
    sample = px[::2 * k, ::2 * k].reshape(-1, 3).astype(np.int16)
    q = sample >> 4
    code = (q[:, 0] << 8) | (q[:, 1] << 4) | q[:, 2]
    vals, counts = np.unique(code, return_counts=True)
    bg = sample[code == vals[counts.argmax()]].mean(0).astype(np.int16)
    dist = np.abs(px.astype(np.int16) - bg).max(-1)
    blocks = dist.reshape(H2 // k, k, W2 // k, k).transpose(0, 2, 1, 3).reshape(H2 // k, W2 // k, k * k)
    by, bx = np.divmod(blocks.argmax(-1), k)
    yy = np.arange(H2 // k)[:, None] * k + by
    xx = np.arange(W2 // k)[None, :] * k + bx
    return px[yy, xx].astype(np.int16)


class Blob:
    """A connected patch of pixels; x, y = centre, w, h = size, x0..y1 = box (0-999 grid); n = pixels."""
    __slots__ = ("x", "y", "w", "h", "n", "x0", "y0", "x1", "y1", "r", "g", "b", "static")

    def __init__(self, x, y, w, h, n, x0, y0, x1, y1, r=0, g=0, b=0, static=False):
        self.x, self.y, self.w, self.h, self.n = x, y, w, h, n
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1
        self.r, self.g, self.b = r, g, b
        self.static = static

    @property
    def rgb(self):
        return (self.r, self.g, self.b)

    def __repr__(self) -> str:
        return f"({self.x},{self.y} {self.w}x{self.h}{' static' if self.static else ''})"

    def __getitem__(self, k):
        if isinstance(k, str):
            if k not in Blob.__slots__ and k != "rgb":
                raise KeyError(k)
            return getattr(self, k)
        return (self.x, self.y, self.w, self.h)[k]

    def __iter__(self):
        return iter((self.x, self.y))


def point(x, y, w=1, h=1) -> Blob:
    ix, iy = int(round(float(x))), int(round(float(y)))
    iw, ih = max(1, int(round(float(w)))), max(1, int(round(float(h))))
    return Blob(ix, iy, iw, ih, 1, ix, iy, ix + iw - 1, iy + ih - 1)


def blobs(mask: np.ndarray, limit: int = 40, min_n: int = 1, img: np.ndarray | None = None,
          static: np.ndarray | None = None) -> list[Blob]:
    """Blobs of a boolean mask, largest first (8-connected CTL_CELL-px cells)."""
    h, w = mask.shape
    C = CTL_CELL
    H2, W2 = -(-h // C) * C, -(-w // C) * C
    m = np.zeros((H2, W2), bool)
    m[:h, :w] = mask
    cm = m.reshape(H2 // C, C, W2 // C, C).any(axis=(1, 3))
    ys, xs = np.nonzero(cm)
    if len(ys) == 0:
        return []
    on = set(zip(ys.tolist(), xs.tolist()))
    lab = np.zeros(cm.shape, np.int32)
    n = 0
    for cell in list(on):
        if cell not in on:
            continue
        n += 1
        on.discard(cell)
        stack = [cell]
        while stack:
            cy, cx = stack.pop()
            lab[cy, cx] = n
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    nb = (cy + dy, cx + dx)
                    if nb in on:
                        on.discard(nb)
                        stack.append(nb)
    plab = np.repeat(np.repeat(lab, C, 0), C, 1)[:h, :w]
    plab = np.where(mask, plab, 0).ravel()
    cnt = np.bincount(plab, minlength=n + 1)
    order = [int(i) for i in np.argsort(-cnt[1:], kind="stable") + 1 if cnt[i] >= min_n][:limit]
    if not order:
        return []
    X = np.tile(np.arange(w), h)
    Y = np.repeat(np.arange(h), w)
    sx = np.bincount(plab, weights=X, minlength=n + 1)
    sy = np.bincount(plab, weights=Y, minlength=n + 1)
    sel = plab > 0
    lb, xb, yb = plab[sel], X[sel], Y[sel]
    x0 = np.full(n + 1, w)
    y0 = np.full(n + 1, h)
    x1 = np.zeros(n + 1, int)
    y1 = np.zeros(n + 1, int)
    np.minimum.at(x0, lb, xb)
    np.minimum.at(y0, lb, yb)
    np.maximum.at(x1, lb, xb)
    np.maximum.at(y1, lb, yb)
    col = None
    if img is not None and img.shape[:2] == (h, w):
        pxs = img.reshape(-1, 3)[sel]
        col = [np.bincount(lb, weights=pxs[:, j], minlength=n + 1) for j in range(3)]
    stc = None
    if static is not None and static.shape == (h, w):
        stc = np.bincount(lb, weights=static.ravel()[sel].astype(np.float64), minlength=n + 1)
    gx, gy = 1000.0 / w, 1000.0 / h
    out = []
    for i in order:
        c = cnt[i]
        rgb = (int(col[0][i] / c), int(col[1][i] / c), int(col[2][i] / c)) if col is not None else (0, 0, 0)
        out.append(Blob(int((sx[i] / c + 0.5) * gx), int((sy[i] / c + 0.5) * gy),
                        max(1, int((x1[i] - x0[i] + 1) * gx)), max(1, int((y1[i] - y0[i] + 1) * gy)), int(c),
                        int(x0[i] * gx), int(y0[i] * gy), int((x1[i] + 1) * gx) - 1, int((y1[i] + 1) * gy) - 1,
                        *rgb, static=bool(stc is not None and stc[i] >= 0.9 * c)))
    return out


def motion_mask(cur: np.ndarray, prev: np.ndarray, tol: int = CTL_TOL) -> np.ndarray:
    return np.abs(cur - prev).max(-1) > tol


def still(cur, prev, tol: int = CTL_TOL, min_px: int = 4) -> bool:
    if cur is None or prev is None or cur.shape != prev.shape:
        return False
    return int(motion_mask(cur, prev, tol).sum()) < min_px


# ------------------------------------------------------------------------------------------------
# object tracker: finds the player as the object whose motion follows the movement keys
# ------------------------------------------------------------------------------------------------
_DIRS = {"a": (-1, 0), "arrowleft": (-1, 0), "left": (-1, 0), "d": (1, 0), "arrowright": (1, 0),
         "right": (1, 0), "w": (0, -1), "arrowup": (0, -1), "up": (0, -1), "s": (0, 1),
         "arrowdown": (0, 1), "down": (0, 1)}


def keys_dir(cmd: str | None):
    """Unit direction of the movement keys in a command line ('hold d+w' -> (0.71, -0.71)), or None."""
    if not cmd:
        return None
    import re
    dirs = {_DIRS[t] for t in re.split(r"[\s;+,]+", str(cmd).lower()) if t in _DIRS}
    ux, uy = sum(d[0] for d in dirs), sum(d[1] for d in dirs)
    if ux == 0 and uy == 0:
        return None
    m = math.hypot(ux, uy)
    return (ux / m, uy / m)


def _near_rgb(a, b, tol=48) -> bool:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]), abs(a[2] - b[2])) <= tol


class Tracker:
    """Follows objects (blobs of each quantised colour) between observations.  An object is called the
    player when its motion correlates with the held movement keys over several key changes.  Pixels
    unchanged for ``static_s`` seconds are static (HUD, labels, walls)."""

    def __init__(self, static_s: float = 5.0, track_r: float = 120.0):
        self.static_s, self.track_r = static_s, track_r
        self.reset()

    def reset(self) -> None:
        self.view = self.prev = None
        self.changed_t = None
        self.t = 0.0
        self.tracks: list[dict] = []
        self.moves = 0
        self._me = (None, None)

    def static_mask(self):
        if self.changed_t is None:
            return None
        return (self.t - self.changed_t) >= self.static_s

    def update(self, view: np.ndarray | None, t: float, cmd: str | None = None, scene_change: bool = False):
        if view is None:
            return
        if self.view is not None and view.shape != self.view.shape:
            self.reset()
        self.prev, self.view, self.t = self.view, view, float(t)
        if self.changed_t is None:
            self.changed_t = np.full(view.shape[:2], self.t, np.float32)
        elif self.prev is not None:
            self.changed_t[motion_mask(view, self.prev)] = self.t
        if scene_change:
            self.tracks = []
        u = keys_dir(cmd) or (0.0, 0.0)
        self.moves += u != (0.0, 0.0)
        self._match(self._objects(view), u)

    def _objects(self, view: np.ndarray) -> list[Blob]:
        h, w, _ = view.shape
        q = (view >> 5).astype(np.int32)
        code = (q[..., 0] << 6) | (q[..., 1] << 3) | q[..., 2]
        counts = np.bincount(code.ravel(), minlength=512)
        total = float(h * w)
        out, static = [], self.static_mask()
        for c in np.argsort(-counts, kind="stable")[:24]:
            nc = counts[c]
            if nc < 3:
                break
            if nc > 0.2 * total:
                continue
            out.extend(b for b in blobs(code == c, limit=12, min_n=2, img=view, static=static)
                       if b.n <= 0.04 * total and b.w <= 300 and b.h <= 300)
            if len(out) >= 80:
                break
        return out

    def _match(self, objs: list[Blob], u) -> None:
        t = self.t
        pairs = []
        for i, tr in enumerate(self.tracks):
            for j, b in enumerate(objs):
                r = b.n / max(1, tr["n"])
                if 0.5 <= r <= 2.0 and _near_rgb(b.rgb, tr["rgb"]):
                    d = math.hypot(b.x - tr["x"], b.y - tr["y"])
                    if d <= self.track_r:
                        pairs.append((d, i, j))
        pairs.sort()
        ti, oj = set(), set()
        for d, i, j in pairs:
            if i in ti or j in oj:
                continue
            ti.add(i)
            oj.add(j)
            tr, b = self.tracks[i], objs[j]
            dt = t - tr["seen"]
            if 0.08 <= dt <= 0.85:
                v = ((b.x - tr["x"]) / dt, (b.y - tr["y"]) / dt)
                lv = tr.get("v")
                tr["v"] = v if lv is None else tuple((2 * a + c) / 3 for a, c in zip(v, lv))
            tr["hist"].append((u[0], u[1], b.x - tr["x"], b.y - tr["y"]))
            tr.update(x=b.x, y=b.y, n=b.n, rgb=b.rgb, blob=b, seen=t)
        for j, b in enumerate(objs):
            if j not in oj:
                self.tracks.append({"x": b.x, "y": b.y, "n": b.n, "rgb": b.rgb, "blob": b, "seen": t,
                                    "hist": deque(maxlen=24)})
        self.tracks = [tr for tr in self.tracks if t - tr["seen"] <= 1.0][-150:]

    @staticmethod
    def _fit(h) -> tuple[float, int]:
        """Correlation of a track's moves with the held keys, and how often the keys changed."""
        h = list(h)
        n = len(h)
        if n < 6:
            return 0.0, 0
        events = sum(1 for p, q in zip(h, h[1:]) if (p[0], p[1]) != (q[0], q[1]))
        mu = [sum(s[k] for s in h) / n for k in range(4)]
        cov = vu = vd = 0.0
        for s in h:
            ax, ay, bx, by = s[0] - mu[0], s[1] - mu[1], s[2] - mu[2], s[3] - mu[3]
            cov += ax * bx + ay * by
            vu += ax * ax + ay * ay
            vd += bx * bx + by * by
        if vu < 0.5 or vd < 1e-6:
            return 0.0, events
        return cov / math.sqrt(vu * vd), events

    def me_track(self):
        if self._me[0] == self.t:
            return self._me[1]
        best, best_r = None, 0.0
        for tr in self.tracks:
            b = tr["blob"]
            if tr["seen"] != self.t or b.static or max(b.w, b.h) > 3.5 * min(b.w, b.h) + 1:
                continue
            r, ev = self._fit(tr["hist"])
            if ev >= 3 and r >= 0.7 and r > best_r:
                best, best_r = tr, r
        self._me = (self.t, best)
        return best

    def me(self):
        tr = self.me_track()
        return tr["blob"] if tr is not None else None

    def velocity(self, blob: Blob):
        for tr in self.tracks:
            if tr["seen"] == self.t and tr["blob"] is blob:
                return tr.get("v")
        return None

    def motion_text(self, camera_v=None, limit: int = 6) -> str:
        """Which way things move: tracks grouped by colour and size, median velocity on the 0-999 grid per
        second, on screen and relative to the scene when the camera moves (camera_v = screen shift of the
        scene per second)."""
        cvx, cvy = camera_v or (0.0, 0.0)
        cam = (cvx * cvx + cvy * cvy) ** 0.5
        groups: dict = {}
        for tr in self.tracks:
            b, v = tr["blob"], tr.get("v")
            if tr["seen"] != self.t or v is None or b.static:
                continue
            size = max(b.w, b.h)
            key = (tuple(int(c) >> 6 for c in b.rgb), 0 if size < 25 else 1 if size < 70 else 2)
            groups.setdefault(key, []).append((v, b))
        if not groups and cam < 20:
            return ""

        def way(vx, vy):
            sp = (vx * vx + vy * vy) ** 0.5
            if sp < 15:
                return "still"
            dirs = []
            if abs(vy) >= 0.4 * sp:
                dirs.append("down" if vy > 0 else "up")
            if abs(vx) >= 0.4 * sp:
                dirs.append("right" if vx > 0 else "left")
            return f"{'-'.join(dirs)} ~{sp:.0f}/s"

        lines = []
        for key, items in sorted(groups.items(), key=lambda kv: -len(kv[1]))[:limit]:
            vs = np.array([v for v, _ in items], dtype=np.float32)
            mx, my = float(np.median(vs[:, 0])), float(np.median(vs[:, 1]))
            spread = float(np.median(np.hypot(vs[:, 0] - mx, vs[:, 1] - my)))
            b = items[0][1]
            same = " (all the same way)" if len(items) >= 2 and spread < 0.3 * max(30.0, (mx * mx + my * my) ** 0.5) else ""
            rel = ""
            if cam >= 20:
                rel = f"; relative to the scene: {way(mx - cvx, my - cvy)}"
            lines.append(f"  rgb({b.r},{b.g},{b.b}) ~{int(b.w)}x{int(b.h)} ({len(items)} seen): "
                         f"on screen {way(mx, my)}{same}{rel}")
        head = (f"  camera/scene: shifting {way(cvx, cvy)} on screen" if cam >= 20 else "  camera/scene: still")
        return "MOTION (how things move now; 0-999 grid units per second):\n" + head + ("\n" + "\n".join(lines) if lines else "")

    def describe(self) -> str:
        b = self.me()
        if b is not None:
            return f"  player (moved with your movement keys): {b!r} rgb({b.r},{b.g},{b.b}) = s.me()"
        if self.moves < 8:
            return "  player: not identified yet (s.me() is None until movement keys have moved it)"
        return "  player: no object followed the movement keys (s.me() is None; find it by colour)"


def palette_text(cur: np.ndarray, prev: np.ndarray | None = None, k: int = 9, tracker: Tracker | None = None) -> str:
    """For the coach: main colours of the game area with their largest blobs, what moved, the player."""
    h, w, _ = cur.shape
    static = tracker.static_mask() if tracker is not None else None
    q = (cur >> 5).astype(np.int32)
    code = (q[..., 0] << 6) | (q[..., 1] << 3) | q[..., 2]
    counts = np.bincount(code.ravel(), minlength=512)
    total = float(h * w)
    lines, shown, bg = [], 0, None
    for c in np.argsort(-counts, kind="stable"):
        nc = counts[c]
        if nc < max(4, total * 0.0002) or shown >= k:
            break
        mask = code == c
        r, g, b = (int(v) for v in cur[mask].mean(0))
        share = nc / total
        if not lines and share >= 0.25:
            lines.append(f"  background ({r},{g},{b}) {share:.0%}")
            bg = (r, g, b)
            continue
        if bg is not None and max(abs(r - bg[0]), abs(g - bg[1]), abs(b - bg[2])) < CTL_TOL:
            continue
        bl = blobs(mask, limit=999, min_n=2, static=static)
        if not bl:
            continue
        shown += 1
        more = f" (+{len(bl) - 6} more)" if len(bl) > 6 else ""
        lines.append(f"  ({r},{g},{b}) {100 * share:.1f}%: " + " ".join(map(repr, bl[:6])) + more)
    if prev is not None and prev.shape == cur.shape:
        mv = blobs(motion_mask(cur, prev), limit=6, min_n=2)
        lines.append("  moving now: " + (" ".join(map(repr, mv)) if mv else "nothing"))
    if tracker is not None:
        lines.append(tracker.describe())
    return "\n".join(lines)
