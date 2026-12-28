"""Pure-NumPy PenGPT "pick up a new hand" engine.

Implements:
1. Word bounding-box detection on a handwritten page (adapted from PenGPT inference/hand.py).
2. Stroke standardization (x-height scaling, baseline estimation, Catmull-Rom resampling).
3. Exact ScribeTokenizer encoding (8-direction grid walk + BPE merges).
4. Exact PenTransformer forward + analytic backward pass w.r.t. the writer style vector v,
   with Adam optimization and PenGPT temperature calibration — zero PyTorch required.
5. Handwriting generation via PenGPT's inference/pen.py runtime.
"""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

ROOT_DIR = Path(__file__).resolve().parent
PENGPT_RUNTIME = ROOT_DIR / "pengpt_runtime"
PENGPT_INFERENCE = ROOT_DIR / "vendor" / "pengpt" / "inference"
for _p in (PENGPT_RUNTIME, PENGPT_INFERENCE):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pen as mini  # noqa: E402

DIRECTIONS = np.array(
    [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)],
    dtype=np.int64,
)
_DIR_LOOKUP = np.full((3, 3), -1, dtype=np.int64)
for _i, (_dx, _dy) in enumerate(DIRECTIONS):
    _DIR_LOOKUP[_dx + 1, _dy + 1] = _i

DOWN, UP = 8, 9
IGNORE_INDEX = -100
EPS = float(np.finfo(np.float32).eps)

X_HEIGHT = 0.123
INK_HEIGHT = 0.22
SPACING = 0.01
SHORT_LETTERS = set("acemnorsuvwxz")


# ---------------------------------------------------------------------------
# 1. Page image word detection (from PenGPT inference/hand.py & tracing.py)
# ---------------------------------------------------------------------------

def _flatten(rgb: Image.Image) -> np.ndarray:
    red = np.asarray(rgb.convert("RGB"))[..., 0].astype(float)
    return (red / np.maximum(ndimage.grey_closing(red, size=(31, 31)), 1.0)).clip(0.0, 1.0)


def _ink_mask(norm: np.ndarray, weak: float = 0.80, strong: float = 0.55) -> np.ndarray:
    labels, _ = ndimage.label(norm < weak)
    return np.isin(labels, np.unique(labels[norm < strong])) & (labels > 0)


def detect_word_boxes(image_bytes: bytes, max_boxes: int = 40) -> dict:
    """Detect candidate word bounding boxes in original image pixel coordinates."""
    img = Image.open(io.BytesIO(image_bytes))
    plain = ImageOps.exif_transpose(img).convert("RGB")
    orig_w, orig_h = plain.size

    # Work at <= 2000px longest side just like PenGPT load_photo
    work = plain.copy()
    work.thumbnail((2000, 2000), Image.LANCZOS)
    scale_x = orig_w / work.width
    scale_y = orig_h / work.height

    gray = ImageOps.autocontrast(work.convert("L"), cutoff=1)
    if np.median(gray) < 100:
        gray = ImageOps.invert(gray)
    norm = _flatten(gray)
    mask = _ink_mask(norm)
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    if n < 3:
        return {"width": orig_w, "height": orig_h, "boxes": []}

    area = ndimage.sum(mask, lab, np.arange(1, n + 1))
    med_area = np.median(area)
    heights = [
        b[0].stop - b[0].start
        for b, a in zip(ndimage.find_objects(lab), area)
        if b is not None and a >= med_area
    ]
    if not heights:
        return {"width": orig_w, "height": orig_h, "boxes": []}
    h = float(np.median(heights))
    if h < 4:
        return {"width": orig_w, "height": orig_h, "boxes": []}

    dil_v = ndimage.binary_dilation(mask, structure=np.ones((max(1, int(0.6 * h)), 1)))
    edges = np.diff(np.pad(dil_v, ((0, 0), (1, 1))).astype(np.int8), axis=1)
    gap_parts = []
    for r in edges[::4]:
        starts = np.flatnonzero(r == 1)[1:]
        ends = np.flatnonzero(r == -1)[:-1]
        m = min(len(starts), len(ends))
        if m > 0:
            gap_parts.append(starts[:m] - ends[:m])
    gaps = np.concatenate(gap_parts) if gap_parts else np.array([], dtype=np.int64)
    gaps = gaps[(gaps > 0.1 * h) & (gaps < 4 * h)]
    if len(gaps):
        lg = np.log(gaps.astype(float))
        lo, hi = np.percentile(lg, [25, 90])
        if hi > lo:
            for _ in range(20):
                near = np.abs(lg - lo) < np.abs(lg - hi)
                if near.any() and (~near).any():
                    lo, hi = lg[near].mean(), lg[~near].mean()
            gap = float(np.clip(np.exp((lo + hi) / 2), 0.3 * h, 1.5 * h))
        else:
            gap = 0.5 * h
    else:
        gap = 0.5 * h

    blob, _ = ndimage.label(
        ndimage.binary_dilation(
            mask,
            structure=np.ones((max(1, int(0.12 * h)), max(3, int(gap)))),
        )
    )
    pad = int(0.2 * h)
    raw_boxes = []
    for k, b in enumerate(ndimage.find_objects(blob), 1):
        if b is None:
            continue
        ys, xs = np.nonzero((blob[b] == k) & mask[b])
        if not len(ys):
            continue
        y0 = b[0].start + int(ys.min())
        y1 = b[0].start + int(ys.max()) + 1
        x0 = b[1].start + int(xs.min())
        x1 = b[1].start + int(xs.max()) + 1
        if min(y0, x0) <= 1 or y1 >= mask.shape[0] - 1 or x1 >= mask.shape[1] - 1:
            continue
        if not (0.45 * h <= y1 - y0 <= 3.5 * h) or (x1 - x0) < 1.2 * h:
            continue
        bx0 = max(0, x0 - pad)
        by0 = max(0, y0 - pad)
        bx1 = min(work.width, x1 + pad)
        by1 = min(work.height, y1 + pad)
        raw_boxes.append({
            "x": round(bx0 * scale_x, 1),
            "y": round(by0 * scale_y, 1),
            "w": round((bx1 - bx0) * scale_x, 1),
            "h": round((by1 - by0) * scale_y, 1),
            "_cy": (by0 + by1) / 2.0,
            "_cx": (bx0 + bx1) / 2.0,
        })

    # Sort in reading order: cluster into lines by y-center, then left-to-right
    line_tol = max(h * 0.85, 10.0)
    raw_boxes.sort(key=lambda b: b["_cy"])
    lines: list[list[dict]] = []
    for box in raw_boxes:
        if not lines or abs(box["_cy"] - np.mean([b["_cy"] for b in lines[-1]])) > line_tol:
            lines.append([box])
        else:
            lines[-1].append(box)
    ordered = []
    for line in lines:
        line.sort(key=lambda b: b["_cx"])
        for b in line:
            ordered.append({"x": b["x"], "y": b["y"], "w": b["w"], "h": b["h"]})
            if len(ordered) >= max_boxes:
                break
        if len(ordered) >= max_boxes:
            break

    return {"width": orig_w, "height": orig_h, "boxes": ordered}


# ---------------------------------------------------------------------------
# 2. Stroke standardization (from PenGPT inference/tracing.py)
# ---------------------------------------------------------------------------

def _catmull_rom(p: np.ndarray, per: int = 16) -> np.ndarray:
    p = np.asarray(p, float)
    if len(p) < 2:
        return p
    keep = np.r_[True, np.hypot(*np.diff(p, axis=0).T) > 1e-9]
    p = p[keep]
    if len(p) < 3:
        return p
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    p0, p1, p2, p3 = q[:-3], q[1:-2], q[2:-1], q[3:]
    t1 = np.maximum(np.hypot(*(p1 - p0).T) ** 0.5, 1e-6)
    t2 = t1 + np.maximum(np.hypot(*(p2 - p1).T) ** 0.5, 1e-6)
    t3 = t2 + np.maximum(np.hypot(*(p3 - p2).T) ** 0.5, 1e-6)
    t = t1[:, None] + (t2 - t1)[:, None] * np.linspace(0, 1, per, endpoint=False)

    def lerp(pa, pb, ta, tb):
        denom = np.maximum((tb - ta)[:, None, None], 1e-9)
        return ((tb[:, None, None] - t[..., None]) * pa[:, None] + (t[..., None] - ta[:, None, None]) * pb[:, None]) / denom

    zero = np.zeros_like(t1)
    a1 = lerp(p0, p1, zero, t1)
    a2 = lerp(p1, p2, t1, t2)
    a3 = lerp(p2, p3, t2, t3)
    b1 = ((t2[:, None] - t)[..., None] * a1 + (t - zero[:, None])[..., None] * a2) / np.maximum(t2[:, None, None], 1e-9)
    b2 = ((t3[:, None] - t)[..., None] * a2 + (t - t1[:, None])[..., None] * a3) / np.maximum((t3 - t1)[:, None, None], 1e-9)
    c = ((t2[:, None] - t)[..., None] * b1 + (t - t1[:, None])[..., None] * b2) / np.maximum((t2 - t1)[:, None, None], 1e-9)
    return np.vstack([c.reshape(-1, 2), p[-1:]])


def _resample_stroke(p: np.ndarray, spacing: float = SPACING) -> np.ndarray:
    p = np.asarray(p, float)
    if len(p) < 2:
        return p
    dense = _catmull_rom(p)
    if len(dense) < 2:
        return dense[:1]
    cum = np.r_[0.0, np.cumsum(np.hypot(*np.diff(dense, axis=0).T))]
    if cum[-1] <= 1e-9:
        return dense[:1]
    s = np.linspace(0.0, cum[-1], max(1, int(round(cum[-1] / spacing))) + 1)
    return np.column_stack([np.interp(s, cum, dense[:, 0]), np.interp(s, cum, dense[:, 1])])


def _densify(strokes: list[np.ndarray], step: float) -> np.ndarray:
    out = []
    for s in strokes:
        s = np.asarray(s, float)
        if len(s) < 2:
            out.append(s)
            continue
        seg = np.diff(s, axis=0)
        n = np.maximum(1, (np.hypot(*seg.T) / max(step, 1e-6)).astype(int))
        parts = [s[i] + seg[i] * np.linspace(0, 1, n[i], endpoint=False)[:, None] for i in range(len(seg))]
        parts.append(s[-1:])
        out.append(np.concatenate(parts))
    return np.concatenate(out)


def _core_band(strokes: list[np.ndarray], bins: int = 40, frac: float = 0.5) -> tuple[float, float]:
    y = np.concatenate(strokes)[:, 1]
    y = _densify(strokes, max(float(np.ptp(y)), 1e-6) / 200.0)[:, 1]
    hist, edges = np.histogram(y, bins=bins)
    hist = np.convolve(hist, np.ones(3) / 3.0, "same")
    lo = hi = int(hist.argmax())
    peak = hist[lo]
    while hi + 1 < bins and hist[hi + 1] >= frac * peak:
        hi += 1
    while lo > 0 and hist[lo - 1] >= frac * peak:
        lo -= 1
    return float(edges[lo]), float(edges[hi + 1])


def _estimate_baseline(strokes: list[np.ndarray], text: str, xh: float) -> float:
    tall = xh * (1.0 if any(c.islower() for c in text) else 2.0)
    y = np.sort(_densify(strokes, max(xh / 20.0, 1e-6))[:, 1])
    step = max(xh / 40.0, 1e-6)
    bottom = np.arange(y[0], y[-1] + step, step)
    if not len(bottom):
        return float(np.quantile(y, 0.95))
    ink = np.searchsorted(y, bottom, "right") - np.searchsorted(y, bottom - tall, "left")
    low = bottom[np.flatnonzero(ink >= 0.95 * ink.max())[-1]]
    band = y[(y >= low - tall) & (y <= low)]
    return float(np.quantile(band if len(band) else y, 0.95))


def _group_xheight(group: list[dict]) -> tuple[float | None, str]:
    short_words = [
        float(np.ptp(np.quantile(np.concatenate(s["strokes"])[:, 1], [0.02, 0.98])))
        for s in group
        if len(s["text"]) >= 2 and set(s["text"]) <= SHORT_LETTERS
    ]
    if len(short_words) >= 5:
        return float(np.median(short_words)), "words"
    bands = [
        float(np.subtract(*_core_band(s["strokes"], frac=0.25)[::-1]))
        for s in group
        if any(c.islower() for c in s["text"])
    ]
    if len(bands) >= 3:
        val = float(np.median(bands))
        if val > 1e-6:
            return val, "band"
    return None, "none"


def standardize_words(words: list[dict]) -> list[dict]:
    """Standardize traced words to PenGPT coordinate space (x-height=0.123, y down, baseline=0).

    Each input dict has:
      - text: str (nonempty English word)
      - strokes: list of strokes, each a list of [x, y] pairs in consistent page/crop units
      - baseline: optional float in the same y units as strokes
    Returns list of dicts with:
      - text: str
      - strokes: standardized strokes
      - points: np.ndarray of shape (N, 3) with [x, y, pen_down]
    """
    cleaned = []
    for w in words:
        text = str(w.get("text", "")).strip()
        raw_strokes = [np.asarray(s, dtype=float).reshape(-1, 2) for s in w.get("strokes", []) if len(s)]
        raw_strokes = [s[np.isfinite(s).all(1)] for s in raw_strokes]
        raw_strokes = [s for s in raw_strokes if len(s)]
        if not text or not raw_strokes:
            continue
        cleaned.append({
            "text": text,
            "strokes": raw_strokes,
            "baseline": w.get("baseline"),
        })
    if not cleaned:
        raise ValueError("No valid traced words to standardize")

    xh, how = _group_xheight(cleaned)
    if xh and xh > 1e-6:
        k = X_HEIGHT / xh
        if how == "words":
            trial = [
                [_resample_stroke(np.column_stack([st[:, 0] * k, st[:, 1] * k])) for st in s["strokes"]]
                for s in cleaned
                if set(s["text"]) <= SHORT_LETTERS and len(s["text"]) >= 2
            ]
            got = float(np.median([np.ptp(np.quantile(np.concatenate(t)[:, 1], [0.02, 0.98])) for t in trial]))
            if got > 1e-6:
                k *= X_HEIGHT / got
    else:
        heights = [
            float(np.ptp(np.quantile(np.concatenate(s["strokes"])[:, 1], [0.05, 0.95])))
            for s in cleaned
        ]
        k = INK_HEIGHT / max(float(np.median(heights)), 1e-6)

    out = []
    for s in cleaned:
        x0 = float(s["strokes"][0][0, 0])
        y0 = float(s["baseline"]) if s["baseline"] is not None else _estimate_baseline(s["strokes"], s["text"], X_HEIGHT / k)
        std_strokes = [
            _resample_stroke(np.column_stack([(st[:, 0] - x0) * k, (st[:, 1] - y0) * k])).round(5)
            for st in s["strokes"]
        ]
        pts = np.concatenate([
            np.r_[np.c_[st, np.ones(len(st))], [[st[-1, 0], st[-1, 1], 0.0]]]
            for st in std_strokes
        ])
        out.append({
            "text": s["text"],
            "strokes": [st.tolist() for st in std_strokes],
            "points": pts,
        })
    return out


# ---------------------------------------------------------------------------
# 3. Exact ScribeTokenizer (from PenGPT pengpt.py)
# ---------------------------------------------------------------------------

def encode_base_tokens(points: np.ndarray, grid: float) -> np.ndarray:
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    down = pts[:, 2] == 1
    if not down.any():
        return np.zeros(0, dtype=np.int64)
    pen_was_up = ~np.concatenate([[False], down[:-1]])
    hop = (down & pen_was_up)[down]
    hop[0] = True
    cell = np.rint(pts[down, :2] / grid).astype(np.int64)
    prev = np.vstack([np.zeros((1, 2), dtype=np.int64), cell[:-1]])
    d = cell - prev
    last = np.concatenate([hop[1:], [True]])
    n = np.abs(d).max(1)
    size = n + hop + last
    off = np.cumsum(size) - size
    out = np.empty(int(size.sum()), dtype=np.int64)
    seg = np.repeat(np.arange(len(d)), n)
    if len(seg):
        i = np.arange(len(seg)) - (np.cumsum(n) - n)[seg]
        long_s = n[seg]
        short_s = np.abs(d).min(1)[seg]
        minor = lambda k: -((long_s - 2 * k * short_s) // (2 * long_s))
        along = np.abs(d[seg]) == long_s[:, None]
        unit = np.sign(d[seg]) * np.where(along, 1, (minor(i + 1) - minor(i))[:, None])
        out[off[seg] + i] = _DIR_LOOKUP[tuple((unit + 1).T)]
    out[off[hop] + n[hop]] = DOWN
    out[off[last] + n[last] + hop[last]] = UP
    return out


def apply_merges(tokens: np.ndarray, merges: list[list[int]]) -> np.ndarray:
    out = np.asarray(tokens, dtype=np.int64).copy()
    for a, b, merged in merges:
        if len(out) < 2:
            break
        matches = np.flatnonzero((out[:-1] == a) & (out[1:] == b))
        if not matches.size:
            continue
        if matches.size > 1 and (np.diff(matches) == 1).any():
            starts = np.r_[True, np.diff(matches) != 1]
            run_start = np.flatnonzero(starts)[np.cumsum(starts) - 1]
            matches = matches[(np.arange(matches.size) - run_start) % 2 == 0]
        out[matches] = merged
        remove = np.ones(len(out), dtype=bool)
        remove[matches + 1] = False
        out = out[remove]
    return out


def encode_word_tokens(pen: mini.Pen, points: np.ndarray) -> np.ndarray:
    return apply_merges(encode_base_tokens(points, pen.grid), pen.merges)


def encode_text_ids(pen: mini.Pen, text: str) -> np.ndarray:
    length = pen.max_text_length + int(pen.text_end)
    raw = [b + 1 for b in text.encode("utf-8")][: pen.max_text_length]
    if pen.text_end:
        raw.append(257)
    arr = np.zeros(length, dtype=np.int64)
    arr[: len(raw)] = raw
    return arr


# ---------------------------------------------------------------------------
# 4. Exact Pure-NumPy PenTransformer Forward + Backward w.r.t. Style Vector v
# ---------------------------------------------------------------------------

def _rms_fwd(x: np.ndarray):
    ms = np.mean(x * x, axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(ms + EPS)
    xh = x * inv
    return xh, inv


def _rms_bwd(dy: np.ndarray, xh: np.ndarray, inv: np.ndarray) -> np.ndarray:
    return inv * (dy - xh * np.mean(dy * xh, axis=-1, keepdims=True))


def _apply_rotary(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return np.concatenate([x1 * cos + x2 * sin, x2 * cos - x1 * sin], axis=-1)


def _apply_rotary_bwd(dy: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    d = dy.shape[-1] // 2
    dy1, dy2 = dy[..., :d], dy[..., d:]
    return np.concatenate([dy1 * cos - dy2 * sin, dy1 * sin + dy2 * cos], axis=-1)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=axis, keepdims=True)


def _prepare_batch(pen: mini.Pen, texts: list[str], points_list: list[np.ndarray]):
    block = pen.max_seq_length
    B = len(texts)
    X = np.full((B, block), pen.PAD, dtype=np.int64)
    Y = np.full((B, block), IGNORE_INDEX, dtype=np.int64)
    C_list = []
    for b, (pts, text) in enumerate(zip(points_list, texts)):
        toks = encode_word_tokens(pen, pts)
        n = min(len(toks), block - 2)
        X[b, 0] = pen.BOS
        X[b, 1 : n + 1] = toks[:n]
        X[b, n + 1] = pen.END
        Y[b, : n + 1] = X[b, 1 : n + 2]
        if len(toks) > n:
            Y[b, n] = IGNORE_INDEX
        C_list.append(encode_text_ids(pen, text))

    T = int((X != pen.PAD).sum(1).max())
    X = X[:, :T]
    Y = Y[:, :T]
    C = np.stack(C_list, axis=0)  # (B, L_ctx)

    # Precompute constant stroke embeddings x0: (B, T, E)
    w = pen.w
    xy = np.cumsum(pen.deltas[X], axis=1)  # (B, T, 2)
    x_raw = w["tok_emb.weight"][X].astype(np.float32)
    if pen.bands > 0:
        angles = xy[..., None].astype(np.float32) * pen.freq  # (B, T, 2, bands)
        feats = np.concatenate([np.sin(angles), np.cos(angles)], axis=-1).reshape(B, T, -1)
        x_raw = x_raw + feats @ w["pen_pos_proj.weight"].T
    x0, _ = _rms_fwd(x_raw)

    # Precompute constant text context c_text: (B, L_ctx, E) and ctx_mask: (B, 1, 1, 1 + L_ctx)
    L_ctx = C.shape[1]
    c_raw = w["ctx_emb.weight"][C] + w["ctx_pos_emb.weight"][:L_ctx]
    c_text, _ = _rms_fwd(c_raw.astype(np.float32))
    text_mask = C != 0  # (B, L_ctx)
    full_mask = np.concatenate([np.ones((B, 1), dtype=bool), text_mask], axis=1)
    # Trim trailing all-False columns across batch for speed
    last_active = int(np.flatnonzero(full_mask.any(axis=0))[-1]) + 1
    c_text = c_text[:, : last_active - 1, :]
    full_mask = full_mask[:, :last_active]

    cos = pen.cos[:T][None, None, :, :]  # (1, 1, T, hd/2)
    sin = pen.sin[:T][None, None, :, :]
    causal_mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)[None, None, :, :]

    return x0, c_text, full_mask, Y, cos, sin, causal_mask


def forward_and_grad_v(
    pen: mini.Pen,
    v: np.ndarray,
    x0: np.ndarray,
    c_text: np.ndarray,
    full_mask: np.ndarray,
    Y: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
    causal_mask: np.ndarray,
    need_grad: bool = True,
):
    """Exact forward pass and (optional) analytic gradient dL/dv."""
    w = pen.w
    B, T, E = x0.shape
    H, hd = pen.n_head, pen.hd
    scale = float(hd ** -0.5)

    v_hat, v_inv = _rms_fwd(v.astype(np.float32))  # (E,)
    c0 = np.broadcast_to(v_hat[None, None, :], (B, 1, E))
    c = np.concatenate([c0, c_text], axis=1)  # (B, S, E)
    S = c.shape[1]
    ctx_bias = np.where(full_mask[:, None, None, :], 0.0, -1e9).astype(np.float32)

    # Pre-split heads helper: (B, L, E) -> (B, H, L, hd)
    def split_h(u):
        return u.reshape(B, -1, H, hd).transpose(0, 2, 1, 3)

    def merge_h(u):
        return u.transpose(0, 2, 1, 3).reshape(B, -1, E)

    caches = []
    x = x0
    for i, L in enumerate(pen.layers):
        rs = float(w["resid_scale"][i])
        xs = float(w["x0_scale"][i])
        x_in = rs * x + xs * x0

        # --- 1. Causal self-attention ---
        a1, a1_inv = _rms_fwd(x_in)
        q_raw = split_h(a1 @ L["attn.q"].T)
        kv_raw = a1 @ L["attn.kv"].T
        k_raw = split_h(kv_raw[..., :E])
        v_sa = split_h(kv_raw[..., E:])

        qh, q_inv = _rms_fwd(q_raw)
        kh, k_inv = _rms_fwd(k_raw)
        q_n = qh * L["attn.q_norm"]
        k_n = kh * L["attn.k_norm"]
        q_rot = _apply_rotary(q_n, cos, sin)
        k_rot = _apply_rotary(k_n, cos, sin)

        sa_scores = np.matmul(q_rot, k_rot.swapaxes(-2, -1)) * scale + causal_mask
        sa_attn = _softmax(sa_scores, axis=-1)
        sa_ctx = np.matmul(sa_attn, v_sa)
        x_mid = x_in + merge_h(sa_ctx) @ L["attn.proj"].T

        # --- 2. Cross-attention ---
        a2, a2_inv = _rms_fwd(x_mid)
        cq_raw = split_h(a2 @ L["cross_attn.q"].T)
        ckv_raw = c @ L["cross_attn.kv"].T
        ck_raw = split_h(ckv_raw[..., :E])
        cv = split_h(ckv_raw[..., E:])

        cqh, cq_inv = _rms_fwd(cq_raw)
        ckh, ck_inv = _rms_fwd(ck_raw)
        cq_n = cqh * L["cross_attn.q_norm"]
        ck_n = ckh * L["cross_attn.k_norm"]

        ca_scores = np.matmul(cq_n, ck_n.swapaxes(-2, -1)) * scale + ctx_bias
        ca_attn = _softmax(ca_scores, axis=-1)
        ca_ctx = np.matmul(ca_attn, cv)
        x_post = x_mid + merge_h(ca_ctx) @ L["cross_attn.proj"].T

        # --- 3. MLP: relu(x @ W_fc.T)^2 @ W_out.T ---
        a3, a3_inv = _rms_fwd(x_post)
        h_pre = a3 @ L["fc"].T
        h_relu = np.maximum(h_pre, 0.0)
        x_next = x_post + (h_relu * h_relu) @ L["fc_out"].T

        if need_grad:
            caches.append((
                rs,
                a1, a1_inv, qh, q_inv, kh, k_inv, q_rot, k_rot, v_sa, sa_attn,
                a2, a2_inv, cqh, cq_inv, ckh, ck_inv, cq_n, ck_n, cv, ca_attn,
                a3, a3_inv, h_relu,
            ))
        x = x_next

    # Head + logit softcap
    x_fin, x_fin_inv = _rms_fwd(x)
    s_lin = x_fin @ w["head.weight"].T  # (B, T, V)
    th = np.tanh(s_lin / 15.0)
    logits = 15.0 * th

    # Cross-entropy loss over valid positions
    valid = Y != IGNORE_INDEX
    n_valid = int(valid.sum())
    l_valid = logits[valid]  # (N, V)
    y_valid = Y[valid]  # (N,)
    l_max = l_valid.max(axis=-1, keepdims=True)
    log_sum_exp = l_max + np.log(np.exp(l_valid - l_max).sum(axis=-1, keepdims=True))
    logp = l_valid - log_sum_exp
    loss = float(-logp[np.arange(n_valid), y_valid].mean())

    if not need_grad:
        return loss, None, logits

    # Backward through cross-entropy + softcap + head
    probs = np.exp(logp)
    probs[np.arange(n_valid), y_valid] -= 1.0
    probs /= float(n_valid)

    dlogits = np.zeros_like(logits)
    dlogits[valid] = probs
    ds_lin = dlogits * (1.0 - th * th)
    dx_fin = ds_lin @ w["head.weight"]
    dx = _rms_bwd(dx_fin, x_fin, x_fin_inv)

    dc0_total = np.zeros((E,), dtype=np.float32)

    for i in range(len(pen.layers) - 1, -1, -1):
        L = pen.layers[i]
        (
            rs,
            a1, a1_inv, qh, q_inv, kh, k_inv, q_rot, k_rot, v_sa, sa_attn,
            a2, a2_inv, cqh, cq_inv, ckh, ck_inv, cq_n, ck_n, cv, ca_attn,
            a3, a3_inv, h_relu,
        ) = caches[i]

        # --- 3. Backward MLP ---
        dh_sq = dx @ L["fc_out"]
        dh_pre = dh_sq * (2.0 * h_relu)
        da3 = dh_pre @ L["fc"]
        dx_post = dx + _rms_bwd(da3, a3, a3_inv)

        # --- 2. Backward Cross-Attention ---
        dca_out = dx_post @ L["cross_attn.proj"]
        dca_ctx = split_h(dca_out)
        dca_attn = np.matmul(dca_ctx, cv.swapaxes(-2, -1))
        dcv = np.matmul(ca_attn.swapaxes(-2, -1), dca_ctx)
        dot_ca = (dca_attn * ca_attn).sum(axis=-1, keepdims=True)
        dca_scores = ca_attn * (dca_attn - dot_ca)

        dcq_n = np.matmul(dca_scores, ck_n) * scale
        dck_n = np.matmul(dca_scores.swapaxes(-2, -1), cq_n) * scale

        dcq_raw = _rms_bwd(dcq_n * L["cross_attn.q_norm"], cqh, cq_inv)
        dck_raw = _rms_bwd(dck_n * L["cross_attn.k_norm"], ckh, ck_inv)

        da2 = merge_h(dcq_raw) @ L["cross_attn.q"]
        dx_mid = dx_post + _rms_bwd(da2, a2, a2_inv)

        # Accumulate gradient ONLY for slot 0 of c (v_hat)
        dck0 = dck_raw[:, :, 0, :].reshape(B, E)
        dcv0 = dcv[:, :, 0, :].reshape(B, E)
        dckv0 = np.concatenate([dck0, dcv0], axis=-1)  # (B, 2E)
        dc0_total += (dckv0 @ L["cross_attn.kv"]).sum(axis=0)

        # --- 1. Backward Causal Self-Attention ---
        dsa_out = dx_mid @ L["attn.proj"]
        dsa_ctx = split_h(dsa_out)
        dsa_attn = np.matmul(dsa_ctx, v_sa.swapaxes(-2, -1))
        dv_sa = np.matmul(sa_attn.swapaxes(-2, -1), dsa_ctx)
        dot_sa = (dsa_attn * sa_attn).sum(axis=-1, keepdims=True)
        dsa_scores = sa_attn * (dsa_attn - dot_sa)

        dq_rot = np.matmul(dsa_scores, k_rot) * scale
        dk_rot = np.matmul(dsa_scores.swapaxes(-2, -1), q_rot) * scale

        dq_n = _apply_rotary_bwd(dq_rot, cos, sin)
        dk_n = _apply_rotary_bwd(dk_rot, cos, sin)

        dq_raw = _rms_bwd(dq_n * L["attn.q_norm"], qh, q_inv)
        dk_raw = _rms_bwd(dk_n * L["attn.k_norm"], kh, k_inv)

        dkv_raw = np.concatenate([merge_h(dk_raw), merge_h(dv_sa)], axis=-1)
        da1 = merge_h(dq_raw) @ L["attn.q"] + dkv_raw @ L["attn.kv"]
        dx_in = dx_mid + _rms_bwd(da1, a1, a1_inv)

        dx = rs * dx_in

    dv = _rms_bwd(dc0_total, v_hat, v_inv)
    return loss, dv, logits


def fit_style_numpy(
    pen: mini.Pen,
    texts: list[str],
    points_list: list[np.ndarray],
    steps: int = 30,
    lr: float = 0.3,
    progress_cb: Callable[[int, int, float], None] | None = None,
) -> tuple[np.ndarray, float, list[float]]:
    """Fit a PenGPT writer style vector v via Adam on the frozen transformer."""
    x0, c_text, full_mask, Y, cos, sin, causal_mask = _prepare_batch(pen, texts, points_list)
    v = pen.w["writer_emb.weight"][0].astype(np.float32).copy()

    # Adam state (matches PyTorch torch.optim.Adam defaults)
    m = np.zeros_like(v)
    s = np.zeros_like(v)
    beta1, beta2, adam_eps = 0.9, 0.999, 1e-8
    losses = []

    for step in range(steps + 1):
        need_grad = step < steps
        loss, dv, logits = forward_and_grad_v(
            pen, v, x0, c_text, full_mask, Y, cos, sin, causal_mask, need_grad=need_grad
        )
        losses.append(round(loss, 4))
        if progress_cb:
            progress_cb(step, steps, loss)
        if need_grad:
            t = step + 1
            m = beta1 * m + (1.0 - beta1) * dv
            s = beta2 * s + (1.0 - beta2) * (dv * dv)
            m_hat = m / (1.0 - beta1 ** t)
            s_hat = s / (1.0 - beta2 ** t)
            v = v - lr * m_hat / (np.sqrt(s_hat) + adam_eps)

    # Calibrate sampling temperature identically to PenGPT inference/hand.py lines 128-131
    valid = Y != IGNORE_INDEX
    l_valid = logits[valid].astype(np.float64)
    y_valid = Y[valid]
    l_max = l_valid.max(axis=-1, keepdims=True)
    logp = l_valid - (l_max + np.log(np.exp(l_valid - l_max).sum(axis=-1, keepdims=True)))
    real = float(-logp[np.arange(len(y_valid)), y_valid].mean())

    temps = np.linspace(0.05, 1.5, 59)
    entropies = []
    for temp in temps:
        scaled = l_valid / temp
        sm = scaled - scaled.max(axis=-1, keepdims=True)
        p = np.exp(sm)
        p /= p.sum(axis=-1, keepdims=True)
        entropies.append(float(-(p * logp).sum(axis=1).mean()))
    temperature = float(np.interp(real, entropies, temps))
    return v.astype(np.float32), temperature, losses


# ---------------------------------------------------------------------------
# 5. Handwriting generation & SVG serialization
# ---------------------------------------------------------------------------

def points_to_strokes_list(words_points: list[np.ndarray]) -> list[list[list[float]]]:
    """Convert PenGPT laid-out (N, 3) arrays into JSON-serializable stroke polylines."""
    strokes_out = []
    for p in words_points:
        if not len(p):
            continue
        for a, b in mini.strokes(p):
            seg = p[a:b, :2]
            if len(seg) == 1:
                seg = np.vstack([seg, seg + 0.002])
            strokes_out.append([[round(float(x), 4), round(float(y), 4)] for x, y in seg])
    return strokes_out


def strokes_to_svg(
    words_points: list[np.ndarray],
    scale: float = 160.0,
    pad: float = 0.3,
    stroke_width: float = 2.2,
    color: str = "#1a237e",
    paper_bg: str = "white",
) -> str:
    non_empty = [p for p in words_points if len(p)]
    if not non_empty:
        return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 80" width="200" height="80"></svg>'
    pts = np.concatenate(non_empty)
    lo = pts[:, :2].min(0) - pad
    hi = pts[:, :2].max(0) + pad
    lines = []
    for p in non_empty:
        for a, b in mini.strokes(p):
            xy = (p[a:b, :2] - lo) * scale
            if b - a == 1:
                xy = np.concatenate([xy, xy + 0.01])
            lines.append('<path d="M' + " L".join(f"{u:.1f} {v:.1f}" for u, v in xy) + '"/>')
    w, h = (hi - lo) * scale
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:.0f} {h:.0f}" width="{w:.0f}" height="{h:.0f}">'
        f'<rect width="100%" height="100%" fill="{paper_bg}"/>'
        f'<g fill="none" stroke="{color}" stroke-width="{stroke_width}" stroke-linecap="round" stroke-linejoin="round">'
        + "".join(lines)
        + "</g></svg>"
    )


def generate_text(
    pen: mini.Pen,
    text: str,
    writer,
    temperature: float = 0.4,
    top_k: int | None = 5,
    seed: int = 0,
    line_width: float = 7.5,
    line_height: float = 0.55,
    space: float = 0.16,
    color: str = "#1a237e",
    stroke_width: float = 2.2,
) -> dict:
    """Generate handwritten text using PenGPT and return strokes + SVG."""
    lines_in = [ln.strip() for ln in text.replace("\r\n", "\n").split("\n")]
    placed_all: list[np.ndarray] = []
    y_offset = 0.0

    for line_idx, line_text in enumerate(lines_in):
        if not line_text:
            y_offset += line_height
            continue
        raw_words = pen.write(
            line_text,
            writer=writer,
            temperature=temperature,
            top_k=top_k,
            seed=seed + line_idx * 97,
        )
        laid = mini.layout(raw_words, line_width=line_width, line_height=line_height, space=space)
        if laid:
            max_y_line = max(float(w[:, 1].max()) for w in laid if len(w))
            for w_pts in laid:
                placed_all.append(w_pts + np.array([0.0, y_offset, 0.0]))
            # Advance y_offset past however many wrapped lines mini.layout produced
            y_offset += max(line_height, round(max_y_line / line_height) * line_height + line_height)
        else:
            y_offset += line_height

    strokes_list = points_to_strokes_list(placed_all)
    svg_str = strokes_to_svg(placed_all, color=color, stroke_width=stroke_width)
    bounds = None
    if placed_all:
        pts = np.concatenate([p for p in placed_all if len(p)])
        lo = pts[:, :2].min(0)
        hi = pts[:, :2].max(0)
        bounds = {
            "minX": round(float(lo[0]), 4),
            "minY": round(float(lo[1]), 4),
            "maxX": round(float(hi[0]), 4),
            "maxY": round(float(hi[1]), 4),
        }
    return {
        "strokes": strokes_list,
        "svg": svg_str,
        "bounds": bounds,
        "wordCount": len(text.split()),
    }
