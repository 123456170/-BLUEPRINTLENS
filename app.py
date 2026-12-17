"""BlueprintLens AI — Architectural Drawing → Visual Space Interpreter.

Single-file, fully offline Streamlit prototype (CPU only, no API keys).
Auto-boots a seeded synthetic scenario, runs a live 7-stage CV pipeline,
and exposes every parameter, layer, correction and export in the UI.

Pipeline: upload -> cleanup -> symbol/line detection -> OCR -> room topology
          -> scale calibration -> 2D/3D visualization.

Safety rails enforced in code (not only UI):
  Rule 1  Not construction-ready (every export is stamped, cannot be stripped).
  Rule 2  Scale required for metric areas (px-only fallback + refusal path).
  Rule 3  Manual correction / human review required before VERIFIED status.

Run:  streamlit run app.py
"""
from __future__ import annotations

import copy
import hashlib
import html as html_lib
import json
import math
import random
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ----------------------------------------------------------------------------
# Constants (no global mutable state; all mutable state lives in session_state)
# ----------------------------------------------------------------------------
PIPELINE_VERSION = "1.0.1"
W, H = 1100, 800
PAPER, INK, WALL_T = 244, 40, 10
REQUIREMENTS_TEXT = "streamlit\nnumpy\npandas\nopencv-python-headless\nplotly\n"
DISCLAIMER = (
    "SIMULATED SYNTHETIC DATA · ESTIMATED GEOMETRY · NOT FOR CONSTRUCTION, "
    "PERMITTING, COSTING OR SAFETY DECISIONS. HUMAN REVIEW REQUIRED."
)
RULE1_MSG = "Rule 1 — Not construction-ready: the disclaimer stamp cannot be removed from any output."
RULE2_MSG = ("Rule 2 — Scale required for areas: no calibration found, so metric (m²) values are "
             "refused. Pixel units are shown instead. Calibrate in Measurements to unlock m².")
RULE3_MSG = ("Rule 3 — Manual correction: attestation of human review is required before a result "
             "can be approved as VERIFIED.")
LEXICON = ["LIVING", "KITCHEN", "BEDROOM", "BATH", "HALL", "UNIT", "RIVERSIDE"]
PALETTE = ["#38BDF8", "#F59E0B", "#4ADE80", "#F0ABFC", "#F87171", "#A3E635", "#22D3EE", "#FDE047"]
SCENARIOS = {
    "demo": "🏠 Riverside Loft — fix-it demo",
    "normal": "📄 Clean scan (normal)",
    "skew": "📐 Skewed scan (+6°)",
    "dashed": "➖ Dashed partition wall",
    "no_scale": "🚫 Missing scale bar",
    "noisy": "🌫️ Noisy fax + lighting gradient",
    "faded": "🌗 Faded low-contrast ink",
    "upload": "📤 Uploaded drawing",
}
ROLES = ["Viewer", "Analyst", "Approver", "Admin"]
PERMS = {
    "Viewer": {"view", "export"},
    "Analyst": {"view", "export", "correct", "calibrate", "batch"},
    "Approver": {"view", "export", "correct", "calibrate", "batch", "approve"},
    "Admin": {"view", "export", "correct", "calibrate", "batch", "approve", "tamper", "selfcheck"},
}
DEFAULTS: dict[str, Any] = {
    "k_scenario": "demo", "k_seed": 7, "k_role": "Analyst", "k_preset": "Balanced",
    "k_minlen": 45, "k_gapmax": 130, "k_learned": True, "k_light": True,
    "k_denoise": 1, "k_deskew": True, "k_dash": 12, "k_block": 31, "k_adac": 10,
    "k_ocrmin": 0.45, "k_review": 0.55, "k_budget": 2000,
    "k_height": 2.7, "k_wop": 0.92, "k_labels3d": True, "k_cam": "Iso",
    "k_manual": 0.0100, "k_reviewed": False,
}
GT_ROOMS = [("LIVING", (120, 110, 560, 450)), ("KITCHEN", (560, 110, 980, 330)),
            ("BEDROOM", (560, 330, 980, 690)), ("BATH", (120, 450, 340, 690)),
            ("HALL", (340, 450, 560, 690))]
GT_WALLS = [("h", 110, 120, 220), ("h", 110, 330, 680), ("h", 110, 790, 980),
            ("h", 690, 120, 430), ("h", 690, 510, 980), ("v", 120, 110, 690),
            ("v", 980, 110, 430), ("v", 980, 540, 690), ("v", 560, 110, 180),
            ("v", 560, 260, 690), ("h", 330, 560, 620), ("h", 330, 700, 980),
            ("h", 450, 120, 400), ("h", 450, 480, 560), ("v", 340, 450, 520),
            ("v", 340, 600, 690)]
GT_DOORS = [("h", 450, 400, 480, "a", 1), ("v", 560, 180, 260, "a", 1),
            ("h", 330, 620, 700, "b", 1), ("v", 340, 520, 600, "b", -1),
            ("h", 690, 430, 510, "a", -1)]
GT_WINDOWS = [("h", 110, 220, 330), ("h", 110, 680, 790), ("v", 980, 430, 540)]
LABEL_POS = {"LIVING": (270, 290), "KITCHEN": (700, 225), "BEDROOM": (700, 515),
             "BATH": (170, 560), "HALL": (405, 575)}


class GuardError(RuntimeError):
    """Raised when a safety rule or role boundary refuses an action."""


class InputError(ValueError):
    """Raised when an uploaded image fails validation."""


# ----------------------------------------------------------------------------
# Small pure helpers
# ----------------------------------------------------------------------------
def sha256_bytes(b: bytes) -> str:
    """Hex sha256 of bytes.

    >>> sha256_bytes(b"abc")[:8]
    'ba7816bf'
    """
    return hashlib.sha256(b).hexdigest()


def clampi(v: float, lo: int, hi: int) -> int:
    """Clamp to int range [lo, hi].

    >>> clampi(-5, 0, 10), clampi(99, 0, 10)
    (0, 10)
    """
    return int(max(lo, min(hi, v)))


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance (small strings).

    >>> edit_distance("LIV1NG", "LIVING")
    1
    """
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, dp[0] = dp[0], i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (ca != cb))
            prev = cur
    return dp[-1]


def esc(s: Any) -> str:
    """HTML-escape any value for safe embedding."""
    return html_lib.escape(str(s))


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def can(role: str, action: str) -> bool:
    """Role permission check enforced in the service layer.

    >>> can("Viewer", "correct"), can("Analyst", "correct")
    (False, True)
    """
    return action in PERMS.get(role, set())


def guard_correct(role: str) -> None:
    if not can(role, "correct"):
        raise GuardError(f"Role '{role}' may not modify results. Switch to Analyst or higher.")


def guard_approve(role: str, reviewed: bool) -> None:
    if not can(role, "approve"):
        raise GuardError(f"Role '{role}' may not approve. Approver or Admin required.")
    if not reviewed:
        raise GuardError(RULE3_MSG)


def measurement_value(area_px: float, m_per_px: float | None, want: str) -> tuple[float, str]:
    """Single choke point for units. Refuses m² without calibration (Rule 2).

    >>> measurement_value(10000, 0.01, "m2")
    (1.0, 'm²')
    >>> measurement_value(10000, None, "px")
    (10000.0, 'px²')
    """
    if want == "m2":
        if m_per_px is None:
            raise GuardError(RULE2_MSG)
        return float(area_px) * m_per_px * m_per_px, "m²"
    return float(area_px), "px²"


# ----------------------------------------------------------------------------
# Audit hash chain (append-only)
# ----------------------------------------------------------------------------
def audit_append(chain: list[dict], action: str, detail: str, role: str) -> None:
    """Append an entry whose hash chains to the previous entry."""
    prev = chain[-1]["hash"] if chain else "GENESIS"
    core = {"seq": len(chain) + 1, "ts": now_iso(), "role": role, "action": action, "detail": detail}
    h = sha256_bytes((prev + json.dumps(core, sort_keys=True)).encode())
    chain.append({**core, "prev": prev, "hash": h})


def audit_verify(chain: list[dict]) -> tuple[bool, int | None]:
    """Recompute the chain. Returns (ok, first_bad_seq).

    >>> c=[]; audit_append(c,"run","x","Admin"); audit_verify(c)
    (True, None)
    """
    prev = "GENESIS"
    for e in chain:
        core = {k: e[k] for k in ("seq", "ts", "role", "action", "detail")}
        if e["prev"] != prev or sha256_bytes((prev + json.dumps(core, sort_keys=True)).encode()) != e["hash"]:
            return False, int(e["seq"])
        prev = e["hash"]
    return True, None


# ----------------------------------------------------------------------------
# Synthetic generator (seeded, deterministic, ground truth included)
# ----------------------------------------------------------------------------
def _draw_wall(img: np.ndarray, orient: str, pos: int, a: int, b: int,
               t: int = WALL_T, dashed: bool = False, val: int = INK) -> None:
    spans = [(s, min(s + 14, b)) for s in range(a, b, 24)] if dashed else [(a, b)]
    hh, ww = img.shape
    for s, e in spans:
        if orient == "h":
            img[clampi(pos - t // 2, 0, hh):clampi(pos + t // 2 + 1, 0, hh), s:e] = val
        else:
            img[s:e, clampi(pos - t // 2, 0, ww):clampi(pos + t // 2 + 1, 0, ww)] = val


def _draw_door_symbol(img: np.ndarray, orient: str, pos: int, a: int, b: int,
                      hinge: str, side: int) -> None:
    gw = b - a
    hx, hy = (a, pos) if hinge == "a" else (b, pos)
    jx, jy = (b, pos) if hinge == "a" else (a, pos)
    if orient == "h":
        tx, ty = hx, hy + side * gw
    else:
        tx, ty = hx + side * gw, hy
    cv2.line(img, (hx, hy), (tx, ty), INK, 2, cv2.LINE_8)
    a_tip = math.degrees(math.atan2(ty - hy, tx - hx)) % 360
    a_jam = math.degrees(math.atan2(jy - hy, jx - hx)) % 360
    s, e = sorted((a_tip, a_jam))
    if e - s > 180:
        s, e = e, s + 360
    cv2.ellipse(img, (hx, hy), (gw, gw), 0, int(s), int(e), INK, 2, cv2.LINE_8)


def _gen_sample(scenario: str, seed: int, noise_sigma: float | None = None) -> tuple[np.ndarray, dict]:
    """Render one synthetic plan + ground truth. Same seed ⇒ identical bytes."""
    rng = np.random.default_rng(seed)
    img = np.full((H, W), PAPER, np.uint8)
    dashed = scenario == "dashed"
    for o, p, a, b in GT_WALLS:
        _draw_wall(img, o, p, a, b, dashed=(dashed and o == "v" and p == 340))
    for o, p, a, b in GT_WINDOWS:
        for off in (-3, 0, 3):
            if o == "h":
                cv2.line(img, (a, p + off), (b, p + off), INK, 2, cv2.LINE_8)
            else:
                cv2.line(img, (p + off, a), (p + off, b), INK, 2, cv2.LINE_8)
    for o, p, a, b, hinge, side in GT_DOORS:
        if scenario == "demo" and p == 690:
            continue  # deliberate defect: entry door gap without swing symbol
        _draw_door_symbol(img, o, p, a, b, hinge, side)
    for name, org in LABEL_POS.items():
        cv2.putText(img, name, org, cv2.FONT_HERSHEY_SIMPLEX, 0.9, INK, 2, cv2.LINE_8)
    cv2.putText(img, "UNIT A-04 RIVERSIDE", (120, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, INK, 2, cv2.LINE_8)
    has_scale = scenario != "no_scale"
    if has_scale:
        img[737:744, 140:340] = INK
        for x in (140, 240, 340):
            cv2.line(img, (x, 730), (x, 750), INK, 2, cv2.LINE_8)
        cv2.putText(img, "2.0 M", (355, 748), cv2.FONT_HERSHEY_SIMPLEX, 0.8, INK, 2, cv2.LINE_8)
    skew = 6.0 if scenario == "skew" else 0.0
    if skew:
        m = cv2.getRotationMatrix2D((W / 2, H / 2), skew, 1.0)
        img = cv2.warpAffine(img, m, (W, H), flags=cv2.INTER_LINEAR, borderValue=PAPER)
    f = img.astype(np.float32)
    if scenario == "faded":
        f = PAPER - (PAPER - f) * 0.45 + rng.normal(0, 8, (H, W))
    elif scenario == "noisy":
        f = f * np.linspace(0.72, 1.06, W)[None, :] + rng.normal(0, 14, (H, W))
        f = np.clip(f, 0, 255).astype(np.uint8)
        f = cv2.GaussianBlur(f, (5, 5), 0).astype(np.float32)
        ok, buf = cv2.imencode(".jpg", f.astype(np.uint8), [int(cv2.IMWRITE_JPEG_QUALITY), 55])
        if not ok:
            raise ValueError("JPEG defect injection failed to encode")
        f = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    else:
        f = f + rng.normal(0, 2.0, (H, W))
    if noise_sigma is not None:
        f = f + rng.normal(0, noise_sigma, (H, W))
    img = np.clip(f, 0, 255).astype(np.uint8)
    s = 0.01 if has_scale else None
    rooms = []
    for name, (x0, y0, x1, y1) in GT_ROOMS:
        ax0, ay0, ax1, ay1 = x0 + 5, y0 + 5, x1 - 5, y1 - 5
        apx = (ax1 - ax0) * (ay1 - ay0)
        rooms.append({"name": name, "rect": [ax0, ay0, ax1, ay1], "area_px": apx,
                      "area_m2": apx * s * s if s else None})
    gt = {"scenario": scenario, "seed": seed, "rooms": rooms, "doors": len(GT_DOORS),
          "windows": len(GT_WINDOWS), "m_per_px": s, "skew": skew,
          "gaps_gt": [{"kind": "door", "orient": o, "pos": p, "a": a} for o, p, a, b, _, _ in GT_DOORS]
          + [{"kind": "window", "orient": o, "pos": p, "a": a} for o, p, a, b in GT_WINDOWS],
          "sha256": sha256_bytes(img.tobytes())}
    return img, gt


gen_sample = st.cache_data(show_spinner=False)(_gen_sample)


def validate_upload(data: bytes, name: str) -> np.ndarray:
    """Validate + decode an uploaded raster. Never executes content."""
    if len(data) > 8 * 1024 * 1024:
        raise InputError("Upload rejected: file exceeds the 8 MB size limit.")
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if arr is None:
        raise InputError("Upload rejected: not a decodable PNG/JPEG raster.")
    h, w = arr.shape
    if not (200 <= w <= 6000 and 200 <= h <= 6000):
        raise InputError(f"Upload rejected: dimensions {w}×{h} outside 200–6000 px.")
    if max(w, h) > 1400:
        k = 1400 / max(w, h)
        arr = cv2.resize(arr, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
    return arr


# ----------------------------------------------------------------------------
# Learned symbol refiner (Level 2): tiny softmax model, numpy-only, seeded
# ----------------------------------------------------------------------------
def _train_refiner() -> dict:
    rng = np.random.default_rng(11)
    xs, ys = [], []
    for cls in range(3):
        for _ in range(120):
            if cls == 0:  # door
                x = [rng.normal(80, 6) / 130, rng.uniform(0, .12), 0.0,
                     rng.uniform(.5, 1), rng.uniform(0, .08), rng.uniform(0, 1), .5]
                if rng.random() < .5:
                    x[3], x[4] = x[4], x[3]
            elif cls == 1:  # window
                x = [rng.normal(110, 8) / 130, rng.uniform(.75, 1), 1.0,
                     rng.uniform(0, .05), rng.uniform(0, .05), 1.0, .5]
            else:  # opening
                x = [rng.normal(80, 10) / 130, rng.uniform(0, .1), rng.uniform(0, .3),
                     rng.uniform(0, .1), rng.uniform(0, .1), rng.uniform(0, 1), .5]
            xs.append(x); ys.append(cls)
    X, Y = np.asarray(xs, np.float64), np.eye(3)[ys]
    Wm, b = np.zeros((7, 3)), np.zeros(3)
    for _ in range(400):
        z = X @ Wm + b
        p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        g = (p - Y) / len(X)
        Wm -= 0.8 * (X.T @ g); b -= 0.8 * g.sum(0)
    return {"W": Wm, "b": b, "classes": ["door", "window", "opening"],
            "checksum": sha256_bytes(Wm.tobytes())[:16],
            "registry": {"name": "symbol-refiner-softmax", "version": "1.0",
                         "purpose": "Reclassify ambiguous wall openings from 7 geometric features",
                         "training": "360 seeded synthetic feature vectors, 400 GD steps, CPU <1 s",
                         "limitations": "Synthetic feature distributions only; falls back to rules"}}


@st.cache_resource(show_spinner=False)
def get_refiner() -> dict | None:
    try:
        return _train_refiner()
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as e:
        st.session_state.setdefault("model_fallback", f"Level 2 unavailable ({e}); using Level 1 rules.")
        return None


def refiner_probs(model: dict, feat: list[float]) -> np.ndarray:
    z = np.asarray(feat, np.float64) @ model["W"] + model["b"]
    p = np.exp(z - z.max()); return p / p.sum()


# ----------------------------------------------------------------------------
# OCR glyph templates (offline, drafting-font template matching)
# ----------------------------------------------------------------------------
def _norm_glyph(crop: np.ndarray) -> np.ndarray:
    h, w = crop.shape
    side = max(h, w) + 4
    pad = np.zeros((side, side), np.float32)
    y0, x0 = (side - h) // 2, (side - w) // 2
    pad[y0:y0 + h, x0:x0 + w] = crop.astype(np.float32) / 255.0
    v = cv2.resize(pad, (28, 28), interpolation=cv2.INTER_AREA).ravel()
    v = v - v.mean()
    return v / (np.linalg.norm(v) + 1e-9)


@st.cache_resource(show_spinner=False)
def glyph_templates() -> tuple[str, np.ndarray]:
    chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-"
    rows = []
    for ch in chars:
        c = np.zeros((64, 64), np.uint8)
        cv2.putText(c, ch, (8, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 255, 2, cv2.LINE_8)
        x, y, w, h = cv2.boundingRect(c)
        rows.append(_norm_glyph(c[y:y + h, x:x + w]))
    return chars, np.stack(rows)


# ----------------------------------------------------------------------------
# Pipeline stages
# ----------------------------------------------------------------------------
def _binarize(gray: np.ndarray, block: int, c: int) -> np.ndarray:
    m = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                              cv2.THRESH_BINARY_INV, block | 1, c)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))


def _stage_cleanup(gray: np.ndarray, p: dict) -> dict:
    t0 = time.perf_counter()
    warns: list[str] = []
    g = gray
    if p["lighting_norm"]:
        bg = cv2.GaussianBlur(g, (0, 0), 31)
        g = np.clip(g.astype(np.float32) / (bg.astype(np.float32) + 1e-6) * 200, 0, 255).astype(np.uint8)
    for _ in range(int(p["denoise"])):
        g = cv2.medianBlur(g, 3)
    mask = _binarize(g, p["block"], p["adac"])
    angle = 0.0
    if p["deskew"]:
        lines = cv2.HoughLines(mask, 1, np.pi / 720, 220)
        if lines is not None and len(lines):
            angs = [((math.degrees(float(th)) - 90 + 45) % 90) - 45 for _, th in lines[:24, 0]]
            med = float(np.median(angs))
            if abs(med) > 0.25:
                er = cv2.erode(mask, np.ones((3, 3), np.uint8))
                eh, ew = er.shape
                def energy(a: float) -> float:
                    m = cv2.getRotationMatrix2D((ew / 2, eh / 2), a, 1.0)
                    r = cv2.warpAffine(er, m, (ew, eh), flags=cv2.INTER_NEAREST, borderValue=0)
                    cs = r.sum(0, dtype=np.float64); rs = r.sum(1, dtype=np.float64)
                    return float((cs * cs).sum() + (rs * rs).sum())
                cands = sorted({0.0, med, -med, med - .4, med - .2, med + .2, med + .4})
                best = max(cands, key=energy)
                if best != 0.0 and energy(best) > energy(0.0) * 1.02:
                    hh, ww = g.shape
                    m = cv2.getRotationMatrix2D((ww / 2, hh / 2), best, 1.0)
                    g = cv2.warpAffine(g, m, (ww, hh), flags=cv2.INTER_LINEAR, borderValue=PAPER)
                    mask = _binarize(g, p["block"], p["adac"])
                    angle = best
                    warns.append(f"Scanned skew corrected: rotated {best:+.2f}° before detection/OCR.")
    wm = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    if p["dash_gap"] > 0:
        k = 2 * int(p["dash_gap"]) + 1
        wm = cv2.morphologyEx(wm, cv2.MORPH_CLOSE, np.ones((1, k), np.uint8))
        wm = cv2.morphologyEx(wm, cv2.MORPH_CLOSE, np.ones((k, 1), np.uint8))
    frac = float(mask.mean() / 255)
    conf = float(np.clip(1 - max(0, frac - .25) * 2 - max(0, .015 - frac) * 20, .3, .98))
    status = "ok" if .01 <= frac <= .3 else "needs_review"
    if status != "ok":
        warns.append(f"Ink coverage {frac:.3f} outside expected 0.01–0.30 — verify scan quality.")
    return {"gray": g, "mask": mask, "wm": wm, "angle": angle,
            "stage": {"key": "cleanup", "name": "Image cleanup", "status": status, "confidence": conf,
                      "ms": (time.perf_counter() - t0) * 1000, "warnings": warns,
                      "evidence": {"ink_fraction": round(frac, 4), "deskew_deg": round(angle, 2),
                                   "adaptive_block": p["block"], "adaptive_C": p["adac"],
                                   "dash_bridge_px": p["dash_gap"]}}}


def _segments(wm: np.ndarray, min_len: int) -> tuple[list[dict], np.ndarray, tuple[int, int, int, int], int]:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(wm, 8)
    if n <= 1:
        return [], np.zeros_like(wm), (0, 0, wm.shape[1], wm.shape[0]), 0
    areas = stats[1:, cv2.CC_STAT_AREA]
    big = int(areas.max())
    keep = np.zeros_like(wm)
    frags = 0
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a >= 0.05 * big:
            keep[lab == i] = 255
        elif 6 <= max(w, h) < min_len and min(w, h) >= 4:
            frags += 1
    ys, xs = np.where(keep > 0)
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())) if len(xs) else (0, 0, wm.shape[1], wm.shape[0])
    segs: list[dict] = []
    for orient, kern, is_h in (("h", (min_len, 1), True), ("v", (1, min_len), False)):
        op = cv2.morphologyEx(keep, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_RECT, kern))
        nn, _, ss, _ = cv2.connectedComponentsWithStats(op, 8)
        for i in range(1, nn):
            x, y, w, h, _a = ss[i]
            if is_h and w >= min_len and 3 <= h <= 30:
                segs.append({"orient": "h", "pos": float(y + h / 2), "a": float(x), "b": float(x + w), "t": float(h)})
            if not is_h and h >= min_len and 3 <= w <= 30:
                segs.append({"orient": "v", "pos": float(x + w / 2), "a": float(y), "b": float(y + h), "t": float(w)})
    merged: list[dict] = []
    for s in sorted(segs, key=lambda d: (d["orient"], d["pos"], d["a"])):
        if merged and merged[-1]["orient"] == s["orient"] and abs(merged[-1]["pos"] - s["pos"]) <= 4 \
                and s["a"] <= merged[-1]["b"] + 3:
            merged[-1]["b"] = max(merged[-1]["b"], s["b"])
            merged[-1]["t"] = max(merged[-1]["t"], s["t"])
        else:
            merged.append(dict(s))
    return merged, keep, bbox, frags


def _gap_features(thin: np.ndarray, orient: str, pos: int, a: int, b: int, t: int) -> dict:
    gw = b - a
    hh = t // 2 + 3
    hh_img, ww_img = thin.shape
    if orient == "h":
        y0, y1 = clampi(pos - hh, 0, hh_img), clampi(pos + hh + 1, 0, hh_img)
        inside = thin[y0:y1, a:b]
        cov = float((inside.max(0) > 0).mean()) if inside.size else 0.0
        nlines = int(((inside.sum(1) / 255) >= 0.3 * gw).sum()) if inside.size else 0
        ratios, hinges = {}, {}
        for s in (-1, 1):
            r0, r1 = sorted((clampi(pos + s * hh, 0, hh_img), clampi(pos + s * (gw + hh), 0, hh_img)))
            reg = thin[r0:r1, clampi(a - 4, 0, ww_img):clampi(b + 4, 0, ww_img)]
            ratios[s] = float(cv2.countNonZero(reg)) / (2.6 * gw + 1e-9)
            ca = cv2.countNonZero(thin[r0:r1, clampi(a - 2, 0, ww_img):clampi(a + 7, 0, ww_img)])
            cb = cv2.countNonZero(thin[r0:r1, clampi(b - 7, 0, ww_img):clampi(b + 2, 0, ww_img)])
            hinges[s] = (ca, cb)
    else:
        x0, x1 = clampi(pos - hh, 0, ww_img), clampi(pos + hh + 1, 0, ww_img)
        inside = thin[a:b, x0:x1]
        cov = float((inside.max(1) > 0).mean()) if inside.size else 0.0
        nlines = int(((inside.sum(0) / 255) >= 0.3 * gw).sum()) if inside.size else 0
        ratios, hinges = {}, {}
        for s in (-1, 1):
            r0, r1 = sorted((clampi(pos + s * hh, 0, ww_img), clampi(pos + s * (gw + hh), 0, ww_img)))
            reg = thin[clampi(a - 4, 0, hh_img):clampi(b + 4, 0, hh_img), r0:r1]
            ratios[s] = float(cv2.countNonZero(reg)) / (2.6 * gw + 1e-9)
            ca = cv2.countNonZero(thin[clampi(a - 2, 0, hh_img):clampi(a + 7, 0, hh_img), r0:r1])
            cb = cv2.countNonZero(thin[clampi(b - 7, 0, hh_img):clampi(b + 2, 0, hh_img), r0:r1])
            hinges[s] = (ca, cb)
    side = max(ratios, key=ratios.get)
    ca, cb = hinges[side]
    return {"coverage": round(cov, 3), "n_lines": nlines, "arc_ratio": round(max(ratios.values()), 3),
            "side": side, "hinge": "a" if ca >= cb else "b", "gap_w": gw}


def _stage_detect(clean: dict, p: dict, model: dict | None) -> dict:
    t0 = time.perf_counter()
    warns: list[str] = []
    segs, kept, bbox, frags = _segments(clean["wm"], int(p["min_len"]))
    ih, iw = clean["mask"].shape
    thin = cv2.bitwise_and(clean["mask"], cv2.bitwise_not(cv2.dilate(clean["wm"], np.ones((3, 3), np.uint8))))
    gaps: list[dict] = []
    for orient in ("h", "v"):
        grp = sorted([s for s in segs if s["orient"] == orient], key=lambda d: (d["pos"], d["a"]))
        for s1, s2 in zip(grp, grp[1:]):
            if abs(s1["pos"] - s2["pos"]) > 4:
                continue
            gw = int(s2["a"] - s1["b"])
            if not (30 <= gw <= int(p["gap_max"])):
                continue
            pos, a, b = int((s1["pos"] + s2["pos"]) / 2), int(s1["b"]), int(s2["a"])
            t = int((s1["t"] + s2["t"]) / 2)
            f = _gap_features(thin, orient, pos, a, b, t)
            rules: list[str] = []
            if f["n_lines"] >= 2 and f["coverage"] >= 0.55:
                kind, conf = "window", min(.97, .55 + .45 * f["coverage"])
                rules.append(f"parallel lines={f['n_lines']}, coverage={f['coverage']:.2f} → window")
            elif f["arc_ratio"] >= 0.30:
                kind, conf = "door", min(.96, .5 + .5 * min(1, f["arc_ratio"] * 1.2))
                rules.append(f"swing-arc pixel ratio={f['arc_ratio']:.2f} → door")
            elif f["arc_ratio"] >= 0.10:
                kind, conf = "opening", .40
                rules.append(f"weak arc evidence ({f['arc_ratio']:.2f}) → ambiguous opening")
            else:
                kind, conf = "opening", .30
                rules.append("gap without door/window symbol → unclassified opening")
            if model is not None and p["learned"] and conf < 0.6:
                pr = refiner_probs(model, [f["gap_w"] / 130, f["coverage"], f["n_lines"] / 3,
                                           f["arc_ratio"] if f["side"] == -1 else 0.02,
                                           f["arc_ratio"] if f["side"] == 1 else 0.02,
                                           1.0 if kind == "window" else 0.3, t / 20])
                k = int(pr.argmax())
                if pr[k] >= 0.7:
                    kind = model["classes"][k]
                    conf = min(.95, .45 + .5 * float(pr[k]))
                    rules.append(f"learned refiner → {kind} (p={pr[k]:.2f})")
            gaps.append({"orient": orient, "pos": pos, "a": a, "b": b, "t": t, "kind": kind,
                         "conf": float(conf), "side": f["side"], "hinge": f["hinge"],
                         "features": f, "rules": rules, "manual": False,
                         "needs_review": kind == "opening" or conf < float(p["review_thr"])})
    dc = wc = oc = 0
    for g in gaps:
        if g["kind"] == "door":
            dc += 1; g["id"] = f"DR{dc}"
        elif g["kind"] == "window":
            wc += 1; g["id"] = f"WIN{wc}"
        else:
            oc += 1; g["id"] = f"OP{oc}"
    for i, s in enumerate(segs, 1):
        s["id"] = f"W{i}"; s["conf"] = 0.95
    if frags >= 6:
        warns.append(f"{frags} short wall fragments detected — possible dashed linework. "
                     "Increase 'Dash bridge' if rooms merge.")
    cmap = np.zeros((ih, iw), np.uint8)
    cmap[kept > 0] = 185
    for g in gaps:
        v = int(g["conf"] * 255)
        if g["orient"] == "h":
            cmap[clampi(g["pos"] - 9, 0, ih):clampi(g["pos"] + 10, 0, ih), g["a"]:g["b"]] = v
        else:
            cmap[g["a"]:g["b"], clampi(g["pos"] - 9, 0, iw):clampi(g["pos"] + 10, 0, iw)] = v
    conf_map = cv2.cvtColor(cv2.applyColorMap(cmap, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)
    conf = float(np.mean([g["conf"] for g in gaps])) if gaps else 0.4
    status = "needs_review" if any(g["needs_review"] for g in gaps) or not segs else "ok"
    if not segs:
        warns.append("No wall network found — is this an axis-aligned floor plan?")
    return {"walls": segs, "gaps": gaps, "kept": kept, "bbox": bbox, "frags": frags, "conf_map": conf_map,
            "stage": {"key": "detect", "name": "Symbol & line detection", "status": status,
                      "confidence": conf, "ms": (time.perf_counter() - t0) * 1000, "warnings": warns,
                      "evidence": {"wall_segments": len(segs), "doors": dc, "windows": wc,
                                   "unclassified_openings": oc, "fragments": frags,
                                   "level": "L2 learned+rules" if (model and p["learned"]) else "L1 rules"}}}


def _stage_ocr(clean: dict, det: dict, p: dict) -> dict:
    t0 = time.perf_counter()
    warns: list[str] = []
    ih, iw = clean["mask"].shape
    x0, y0, x1, y1 = det["bbox"]
    roi = np.zeros((ih, iw), np.uint8)
    roi[y0 + 2:y1 - 1, x0 + 2:x1 - 1] = 255
    roi[cv2.dilate(det["kept"], np.ones((7, 7), np.uint8)) > 0] = 0
    for g in det["gaps"]:
        if g["orient"] == "h":
            roi[clampi(g["pos"] - 12, 0, ih):clampi(g["pos"] + 13, 0, ih), max(0, g["a"] - 4):g["b"] + 4] = 0
        else:
            roi[max(0, g["a"] - 4):g["b"] + 4, clampi(g["pos"] - 12, 0, iw):clampi(g["pos"] + 13, 0, iw)] = 0
    roi[min(ih, y1 + 8):ih, x0:x1] = 255  # scale strip
    ink = cv2.bitwise_and(clean["mask"], roi)
    chars, T = glyph_templates()
    n, lab, stats, cen = cv2.connectedComponentsWithStats(ink, 8)
    comps = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if not (3 <= h <= 42 and 2 <= w <= 46 and a >= 6):
            continue
        if w <= 3 and h >= 12:
            continue  # scale-bar tick
        v = _norm_glyph((lab[y:y + h, x:x + w] == i).astype(np.uint8) * 255)
        scores = T @ v
        k = int(scores.argmax())
        ch = chars[k] if scores[k] >= 0.42 else "?"
        comps.append({"x": int(x), "y": int(y), "w": int(w), "h": int(h),
                      "cx": float(cen[i][0]), "cy": float(cen[i][1]), "ch": ch, "conf": float(scores[k])})
    comps.sort(key=lambda c: (round(c["cy"] / 14), c["x"]))
    words: list[dict] = []
    cur: dict | None = None
    for c in comps:
        if cur and abs(c["cy"] - cur["cy"]) <= 12 and c["x"] - cur["x1"] <= 22:
            if c["x"] - cur["x1"] > 10:
                cur["text"] += " "
            cur["text"] += c["ch"]; cur["confs"].append(c["conf"])
            cur["x1"] = c["x"] + c["w"]; cur["cy"] = (cur["cy"] + c["cy"]) / 2
        else:
            if cur:
                words.append(cur)
            cur = {"text": c["ch"], "confs": [c["conf"]], "x0": c["x"], "x1": c["x"] + c["w"],
                   "y0": c["y"], "y1": c["y"] + c["h"], "cx": c["cx"], "cy": c["cy"]}
    if cur:
        words.append(cur)
    out = []
    for wd in words:
        raw = wd["text"]
        conf = float(np.mean(wd["confs"]))
        snapped = False
        core = raw.replace(" ", "")
        if core.isalpha() and len(core) >= 4 and core not in LEXICON:
            best = min(LEXICON, key=lambda L: edit_distance(core, L))
            if edit_distance(core, best) <= 1 and conf >= 0.4:
                wd["text"] = best; snapped = True
        region = "plan" if wd["cy"] < y1 else "scale"
        out.append({"text": wd["text"], "raw": raw, "conf": round(conf, 3), "snapped": snapped,
                    "box": [wd["x0"], wd["y0"], wd["x1"], wd["y1"]],
                    "cx": round(wd["cx"], 1), "cy": round(wd["cy"], 1), "region": region})
        if region == "plan" and conf < float(p["ocr_min"]):
            warns.append(f"Low-confidence label '{wd['text']}' ({conf:.2f}) — verify manually.")
    scale_text = None
    joined = " ".join(w["text"] for w in out if w["region"] == "scale")
    m = re.search(r"(\d+(?:\.\d+)?)\s*M", joined)
    if m and 0.2 <= float(m.group(1)) <= 20:
        scale_text = {"value": float(m.group(1)), "conf": float(np.mean(
            [w["conf"] for w in out if w["region"] == "scale"]))}
    status = "needs_review" if warns or not out else "ok"
    ev = {"words": len(out), "scale_text": joined or "—",
          "deskew_applied_deg": round(clean["angle"], 2),
          "method": "template matching (drafting font) + lexicon post-correction"}
    return {"words": out, "scale_text": scale_text,
            "stage": {"key": "ocr", "name": "OCR (room labels)", "status": status,
                      "confidence": float(np.mean([w["conf"] for w in out])) if out else 0.3,
                      "ms": (time.perf_counter() - t0) * 1000, "warnings": warns, "evidence": ev}}


def _stage_topology(clean: dict, det: dict, ocr: dict, p: dict) -> dict:
    t0 = time.perf_counter()
    warns: list[str] = []
    barrier = det["kept"].copy()
    ih, iw = barrier.shape
    for g in det["gaps"]:
        if g["orient"] == "h":
            cv2.line(barrier, (g["a"], g["pos"]), (g["b"], g["pos"]), 255, g["t"])
        else:
            cv2.line(barrier, (g["pos"], g["a"]), (g["pos"], g["b"]), 255, g["t"])
    free = (barrier == 0).astype(np.uint8)
    if free[0, 0]:
        ff = np.zeros((ih + 2, iw + 2), np.uint8)
        cv2.floodFill(free, ff, (0, 0), 0)
    n, lab, stats, cen = cv2.connectedComponentsWithStats(free, 4)
    rmap = np.zeros((ih, iw), np.int16)
    rooms = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if not (3000 <= a <= 0.5 * ih * iw):
            continue
        rid = len(rooms) + 1
        comp = (lab == i).astype(np.uint8)
        rmap[comp > 0] = rid
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        poly = cv2.approxPolyDP(max(cnts, key=cv2.contourArea), 3, True).reshape(-1, 2).tolist()
        words = [wd for wd in ocr["words"] if wd["region"] == "plan"
                 and rmap[clampi(wd["cy"], 0, ih - 1), clampi(wd["cx"], 0, iw - 1)] == rid]
        words.sort(key=lambda wd: (wd["text"] in LEXICON, wd["conf"]), reverse=True)
        if words:
            name, lconf, src = words[0]["text"], words[0]["conf"], ("lexicon" if words[0]["snapped"] else "ocr")
        else:
            name, lconf, src = f"ROOM {rid}", 0.0, "unassigned"
            warns.append(f"Room R{rid} has no OCR label — assign one manually.")
        rooms.append({"id": f"R{rid}", "name": name, "label_source": src, "label_conf": float(lconf),
                      "poly": poly, "bbox": [int(x), int(y), int(x + w), int(y + h)],
                      "centroid": [float(cen[i][0]), float(cen[i][1])], "area_px": int(a),
                      "conf": float(0.55 + 0.45 * lconf) if words else 0.35,
                      "doors": [], "windows": [], "manual": False})
    edges = []
    for g in det["gaps"]:
        mid = (g["a"] + g["b"]) / 2
        pts = [(mid, g["pos"] - 14), (mid, g["pos"] + 14)] if g["orient"] == "h" \
            else [(g["pos"] - 14, mid), (g["pos"] + 14, mid)]
        rids = []
        for px, py in pts:
            r = int(rmap[clampi(py, 0, ih - 1), clampi(px, 0, iw - 1)])
            rids.append(rooms[r - 1]["id"] if r else "EXT")
        for r in set(rids):
            if r != "EXT":
                rm = next(rm for rm in rooms if rm["id"] == r)
                (rm["doors"] if g["kind"] == "door" else rm["windows"]).append(g["id"])
        if g["kind"] == "door":
            edges.append({"a": rids[0], "b": rids[1], "via": g["id"]})
    if det["frags"] >= 6 and len(rooms) < 5:
        warns.append("Rooms appear merged across dashed linework — raise 'Dash bridge' in the sidebar.")
    status = "needs_review" if warns or len(rooms) < 2 else "ok"
    return {"rooms": rooms, "edges": edges, "rmap": rmap,
            "stage": {"key": "topology", "name": "Room topology", "status": status,
                      "confidence": float(np.mean([r["conf"] for r in rooms])) if rooms else 0.3,
                      "ms": (time.perf_counter() - t0) * 1000, "warnings": warns,
                      "evidence": {"rooms": len(rooms), "adjacency_edges": len(edges),
                                   "method": "barrier flood-fill + door-gap graph"}}}


def _stage_calibration(clean: dict, det: dict, ocr: dict) -> dict:
    t0 = time.perf_counter()
    warns: list[str] = []
    x0, y0, x1, y1 = det["bbox"]
    n, lab, stats, _ = cv2.connectedComponentsWithStats(clean["wm"], 8)
    bar = None
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if w > 4 * h and 120 <= w <= 400 and 3 <= h <= 14 and y > y1 + 4:
            if bar is None or w > bar[2]:
                bar = (int(x), int(y), int(w), int(h))
    scale: dict[str, Any] = {"m_per_px": None, "rel_unc": None, "source": None, "bar": None}
    if bar and ocr["scale_text"]:
        val = ocr["scale_text"]["value"]
        s = val / bar[2]
        rel = math.sqrt((2 / bar[2]) ** 2 + 0.02 ** 2)
        scale = {"m_per_px": float(s), "rel_unc": float(rel), "source": "scale-bar + OCR",
                 "bar": list(bar), "text_value_m": val}
        conf = min(.98, .7 + .3 * ocr["scale_text"]["conf"])
        status = "ok"
    else:
        conf = 0.35
        status = "needs_review"
        warns.append(RULE2_MSG)
    return {"scale": scale,
            "stage": {"key": "calibration", "name": "Scale calibration", "status": status,
                      "confidence": float(conf), "ms": (time.perf_counter() - t0) * 1000,
                      "warnings": warns,
                      "evidence": {"bar_bbox": bar, "ocr_value_m": ocr["scale_text"]["value"] if ocr["scale_text"] else None,
                                   "m_per_px": scale["m_per_px"], "rel_uncertainty": scale["rel_unc"]}}}


def compute_measurements(rooms: list[dict], scale: dict, review_thr: float) -> tuple[list[dict], dict]:
    """Pure measurement builder. Units strictly gated by calibration (Rule 2)."""
    s = scale.get("m_per_px")
    want = "m2" if s is not None else "px"
    rows = []
    for r in rooms:
        area, unit = measurement_value(r["area_px"], s, want)
        x0, y0, x1, y1 = r["bbox"]
        perim_px = 2 * ((x1 - x0) + (y1 - y0))
        rel_b = perim_px / max(r["area_px"], 1)
        rel = math.sqrt((2 * scale["rel_unc"]) ** 2 + rel_b ** 2) if s is not None else rel_b
        perim = perim_px * s if s is not None else float(perim_px)
        ok = r["conf"] >= review_thr and rel <= 0.08 and r["label_source"] != "unassigned"
        rows.append({"id": r["id"], "Room": r["name"], "Area": round(area, 2), "Unit": unit,
                     "±": round(area * rel, 2), "±%": round(rel * 100, 1),
                     "Perimeter": round(perim, 2), "Doors": len(r["doors"]), "Windows": len(r["windows"]),
                     "Label source": r["label_source"], "Confidence": round(r["conf"], 2),
                     "Status": "Verified" if r["manual"] else "Estimated",
                     "Check": "PASS" if ok else "REVIEW", "_rel": rel})
    total = sum(r["Area"] for r in rows)
    tot_unc = math.sqrt(sum((r["±"]) ** 2 for r in rows)) if rows else 0.0
    return rows, {"total": round(total, 2), "unit": unit, "total_unc": round(tot_unc, 2),
                  "n_rooms": len(rows)}


def _pipeline(img: np.ndarray, p: dict) -> dict:
    """Pure, idempotent pipeline. Same input + params ⇒ identical outputs."""
    t0 = time.perf_counter()
    up = {"key": "upload", "name": "Drawing upload", "status": "ok", "confidence": 0.99,
          "ms": 0.0, "warnings": [],
          "evidence": {"width": int(img.shape[1]), "height": int(img.shape[0]),
                       "sha256": sha256_bytes(img.tobytes())[:16], "encoding": "uint8 grayscale"}}
    clean = _stage_cleanup(img, p)
    model = get_refiner() if p["learned"] else None
    det = _stage_detect(clean, p, model)
    ocr = _stage_ocr(clean, det, p)
    topo = _stage_topology(clean, det, ocr, p)
    cal = _stage_calibration(clean, det, ocr)
    rows, totals = compute_measurements(topo["rooms"], cal["scale"], float(p["review_thr"]))
    viz = {"key": "viz", "name": "2D/3D visualization", "status": "ok",
           "confidence": float(np.mean([det["stage"]["confidence"], topo["stage"]["confidence"],
                                        cal["stage"]["confidence"]])),
           "ms": 0.0, "warnings": [],
           "evidence": {"gross_area": totals["total"], "unit": totals["unit"],
                        "render": "SVG lens overlay + extruded Mesh3D"}}
    stages = [up, clean["stage"], det["stage"], ocr["stage"], topo["stage"], cal["stage"], viz]
    tv = time.perf_counter()
    stages[0]["ms"] = 1.0
    stages[-1]["ms"] = 2.0
    total_ms = (tv - t0) * 1000
    statuses = [s["status"] for s in stages]
    overall = "needs_review" if "needs_review" in statuses else "ok"
    return {"run_id": uuid.uuid4().hex[:8], "version": PIPELINE_VERSION, "params": dict(p),
            "dims": (int(img.shape[1]), int(img.shape[0])),
            "original": img, "gray": clean["gray"], "conf_map": det["conf_map"],
            "bbox": det["bbox"], "walls": det["walls"], "gaps": det["gaps"],
            "rooms": topo["rooms"], "edges": topo["edges"], "words": ocr["words"],
            "scale": cal["scale"], "stages": stages, "status": overall,
            "confidence": float(np.mean([s["confidence"] for s in stages])),
            "total_ms": total_ms, "deskew": clean["angle"]}


run_pipeline = st.cache_data(show_spinner=False)(_pipeline)


# ----------------------------------------------------------------------------
# Corrections layer (manual overrides applied on top of cached pipeline output)
# ----------------------------------------------------------------------------
def derive(result: dict, corrections: list[dict], role: str, approved: bool) -> dict:
    vm = {**result, "gaps": [dict(g) for g in result["gaps"]],
          "rooms": [dict(r) for r in result["rooms"]], "walls": [dict(w) for w in result["walls"]],
          "scale": dict(result["scale"])}
    for c in corrections:
        if c["type"] == "gap":
            g = next((g for g in vm["gaps"] if g["id"] == c["id"]), None)
            if g:
                g.update(kind=c["kind"], conf=0.99, manual=True, needs_review=False)
                g["rules"] = g["rules"] + [f"manual override → {c['kind']} by {c['role']}"]
        elif c["type"] == "room":
            r = next((r for r in vm["rooms"] if r["id"] == c["id"]), None)
            if r:
                r.update(name=c["name"], label_source="manual", label_conf=1.0, conf=0.99, manual=True)
        elif c["type"] == "scale":
            vm["scale"] = {"m_per_px": c["m_per_px"], "rel_unc": c["rel_unc"], "source": c["source"],
                           "bar": vm["scale"].get("bar"), "manual": True}
    for g in vm["gaps"]:
        if g["kind"] == "wall":
            vm["walls"].append({"id": g["id"] + "s", "orient": g["orient"], "pos": float(g["pos"]),
                                "a": float(g["a"]), "b": float(g["b"]), "t": float(g["t"]),
                                "conf": 0.99, "sealed": True})
    # Recompute door/window attachment + adjacency from current gap kinds so a
    # manual reclassification (e.g. OP1 -> door) updates counts, edges and areas.
    for r in vm["rooms"]:
        r["doors"] = []; r["windows"] = []
    edges: list[dict] = []
    for g in vm["gaps"]:
        if g["kind"] == "wall":
            continue
        mid = (g["a"] + g["b"]) / 2
        pts = [(mid, g["pos"] - 14), (mid, g["pos"] + 14)] if g["orient"] == "h" \
            else [(g["pos"] - 14, mid), (g["pos"] + 14, mid)]
        rids = []
        for px, py in pts:
            hit = "EXT"
            for r in vm["rooms"]:
                rx0, ry0, rx1, ry1 = r["bbox"]
                if rx0 - 2 <= px <= rx1 + 2 and ry0 - 2 <= py <= ry1 + 2:
                    hit = r["id"]; break
            rids.append(hit)
        for rid in set(rids):
            if rid != "EXT":
                rm = next(r for r in vm["rooms"] if r["id"] == rid)
                (rm["doors"] if g["kind"] == "door" else rm["windows"]).append(g["id"])
        if g["kind"] == "door":
            edges.append({"a": rids[0], "b": rids[1], "via": g["id"]})
    vm["edges"] = edges
    rows, totals = compute_measurements(vm["rooms"], vm["scale"], float(vm["params"]["review_thr"]))
    issues = []
    for g in vm["gaps"]:
        if g["needs_review"]:
            issues.append({"sev": "warn", "msg": f"{g['id']}: unclassified opening (conf {g['conf']:.2f}) — "
                                                 f"reclassify it in the Inspector correction panel."})
    for r in vm["rooms"]:
        if r["label_source"] == "unassigned":
            issues.append({"sev": "warn", "msg": f"{r['id']}: room has no label — assign one manually."})
    if vm["scale"]["m_per_px"] is None:
        issues.append({"sev": "warn", "msg": "No scale calibration — areas locked to px² (Rule 2). "
                                             "Calibrate in Measurements."})
    for s in vm["stages"]:
        for w in s["warnings"]:
            if "dashed" in w.lower() or "fragments" in w.lower():
                issues.append({"sev": "warn", "msg": w})
    vm.update(measure_rows=rows, totals=totals, issues=issues, approved=approved,
              overall="needs_review" if issues else "ok",
              verdict="VERIFIED (human-reviewed)" if approved else "ESTIMATED", role=role)
    return vm


# ----------------------------------------------------------------------------
# SVG "lens" scene (animated, layered, hover evidence)
# ----------------------------------------------------------------------------
SVG_CSS = """
.bl-svg{width:100%;height:auto;display:block;border-radius:12px}
.bl-svg text{font-family:'Cascadia Code',Consolas,Menlo,monospace}
@keyframes blDraw{to{stroke-dashoffset:0}}
@keyframes blPulse{0%,100%{opacity:.35}50%{opacity:1}}
@keyframes blAnts{to{stroke-dashoffset:-24}}
.bl-draw{stroke-dasharray:1;stroke-dashoffset:1;animation:blDraw .7s ease forwards}
.bl-pulse{animation:blPulse 1.6s ease-in-out infinite}
.bl-ants{stroke-dasharray:6 6;animation:blAnts 1.2s linear infinite}
@media (prefers-reduced-motion: reduce){.bl-draw,.bl-pulse,.bl-ants{animation:none;stroke-dashoffset:0}}
"""


def build_svg(vm: dict, layers: dict, focus: str, animate: bool, prefix: str = "insp") -> str:
    s = vm["scale"]["m_per_px"]
    iw, ih = vm.get("dims", (W, H))
    P: list[str] = []
    P.append(f'<svg class="bl-svg" viewBox="0 0 {iw} {ih}" xmlns="http://www.w3.org/2000/svg" role="img" '
             f'aria-label="Annotated floor plan"><style>{SVG_CSS}</style>')
    P.append(f'<defs><pattern id="{prefix}g" width="50" height="50" patternUnits="userSpaceOnUse">'
             f'<path d="M50 0H0V50" fill="none" stroke="#12233B" stroke-width="1"/></pattern>'
             f'<radialGradient id="{prefix}bg" cx="35%" cy="25%" r="90%">'
             f'<stop offset="0%" stop-color="#0D2036"/><stop offset="100%" stop-color="#060F1D"/></radialGradient>'
             f'<linearGradient id="{prefix}beam" x1="0" y1="0" x2="1" y2="0">'
             f'<stop offset="0%" stop-color="#22D3EE" stop-opacity="0"/>'
             f'<stop offset="80%" stop-color="#22D3EE" stop-opacity=".28"/>'
             f'<stop offset="100%" stop-color="#A5F3FC" stop-opacity=".85"/></linearGradient>'
             f'<filter id="{prefix}glow" x="-40%" y="-40%" width="180%" height="180%">'
             f'<feGaussianBlur stdDeviation="3" result="b"/><feMerge><feMergeNode in="b"/>'
             f'<feMergeNode in="SourceGraphic"/></feMerge></filter></defs>')
    P.append(f'<rect width="{iw}" height="{ih}" fill="url(#{prefix}bg)"/>')
    if layers.get("grid"):
        P.append(f'<rect width="{iw}" height="{ih}" fill="url(#{prefix}g)"/>')
    for i, r in enumerate(vm["rooms"]):
        pts = " ".join(f"{x},{y}" for x, y in r["poly"])
        col = PALETTE[i % len(PALETTE)]
        P.append(f'<polygon points="{pts}" fill="{col}" fill-opacity="0.07" stroke="{col}" '
                 f'stroke-opacity="0.35" stroke-width="1.5"><title>{esc(r["id"])} · {esc(r["name"])} · '
                 f'{r["area_px"]:,} px²</title></polygon>')
    if layers.get("walls"):
        for i, wseg in enumerate(vm["walls"]):
            o, pos, a, b, t = wseg["orient"], wseg["pos"], wseg["a"], wseg["b"], wseg["t"]
            x1, y1, x2, y2 = (a, pos, b, pos) if o == "h" else (pos, a, pos, b)
            cls = ' class="bl-draw"' if animate else ""
            delay = f' style="animation-delay:{i * 45}ms"' if animate else ""
            col = "#F0ABFC" if wseg.get("sealed") else "#67E8F9"
            P.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{col}" stroke-width="{t}"'
                     f' pathLength="1"{cls}{delay} filter="url(#{prefix}glow)">'
                     f'<title>{esc(wseg["id"])} · wall · conf {wseg["conf"]:.2f}</title></line>')
    for i, g in enumerate(vm["gaps"]):
        o, pos, a, b, gw = g["orient"], g["pos"], g["a"], g["b"], g["b"] - g["a"]
        delay = f' style="animation-delay:{350 + i * 80}ms"' if animate else ""
        cls = ' class="bl-draw"' if animate else ""
        tip = f'{esc(g["id"])} · {esc(g["kind"])} · conf {g["conf"]:.2f} · gap {gw}px'
        if s:
            tip += f' ({gw * s:.2f} m)'
        if g["kind"] == "door":
            hx, hy = (a, pos) if g["hinge"] == "a" else (b, pos)
            jx, jy = (b, pos) if g["hinge"] == "a" else (a, pos)
            tx, ty = (hx, hy + g["side"] * gw) if o == "h" else (hx + g["side"] * gw, hy)
            z = (tx - hx) * (jy - hy) - (ty - hy) * (jx - hx)
            sweep = 1 if z > 0 else 0
            P.append(f'<g><title>{tip}</title>'
                     f'<line x1="{hx}" y1="{hy}" x2="{tx}" y2="{ty}" stroke="#FBBF24" stroke-width="2.5"/>'
                     f'<path d="M{tx},{ty} A{gw},{gw} 0 0 {sweep} {jx},{jy}" fill="none" stroke="#FBBF24"'
                     f' stroke-width="2.5" pathLength="1"{cls}{delay}/>'
                     f'<text x="{(a + b) / 2}" y="{pos - 12}" fill="#FBBF24" font-size="11" '
                     f'text-anchor="middle">{esc(g["id"])}</text></g>')
        elif g["kind"] == "window":
            lines = []
            for off in (-3, 0, 3):
                if o == "h":
                    lines.append(f'<line x1="{a}" y1="{pos + off}" x2="{b}" y2="{pos + off}" '
                                 f'stroke="#4ADE80" stroke-width="2" pathLength="1"{cls}{delay}/>')
                else:
                    lines.append(f'<line x1="{pos + off}" y1="{a}" x2="{pos + off}" y2="{b}" '
                                 f'stroke="#4ADE80" stroke-width="2" pathLength="1"{cls}{delay}/>')
            P.append(f'<g><title>{tip}</title>{"".join(lines)}'
                     f'<text x="{(a + b) / 2 if o == "h" else pos + 16}" y="{pos - 12 if o == "h" else (a + b) / 2}"'
                     f' fill="#4ADE80" font-size="11" text-anchor="middle">{esc(g["id"])}</text></g>')
        elif g["kind"] == "opening":
            if o == "h":
                rect = f'<rect x="{a}" y="{pos - 8}" width="{gw}" height="16"'
                cx, cy = (a + b) / 2, pos - 22
            else:
                rect = f'<rect x="{pos - 8}" y="{a}" width="16" height="{gw}"'
                cx, cy = pos + 22, (a + b) / 2
            P.append(f'<g><title>{tip} — needs manual classification</title>{rect} fill="#F0ABFC" '
                     f'fill-opacity="0.12" stroke="#F0ABFC" stroke-width="2" stroke-dasharray="5 4" '
                     f'class="bl-pulse"/>'
                     f'<circle cx="{cx}" cy="{cy}" r="10" fill="#F0ABFC" class="bl-pulse"/>'
                     f'<text x="{cx}" y="{cy + 4}" fill="#0A1526" font-size="12" font-weight="bold" '
                     f'text-anchor="middle">?</text>'
                     f'<text x="{cx}" y="{cy - 16}" fill="#F0ABFC" font-size="11" '
                     f'text-anchor="middle">{esc(g["id"])}</text></g>')
    if layers.get("labels"):
        for i, r in enumerate(vm["rooms"]):
            cx, cy = r["centroid"]
            area, un = measurement_value(r["area_px"], s, "m2" if s else "px")
            at = f"{area:,.2f} {un}" if s else f"{int(area):,} px²"
            wpx = max(len(r["name"]) * 10 + 16, 96)
            P.append(f'<g><rect x="{cx - wpx / 2}" y="{cy - 26}" width="{wpx}" height="40" rx="5" '
                     f'fill="#0E2036" fill-opacity="0.88" stroke="#1E4A73"/>'
                     f'<text x="{cx}" y="{cy - 9}" fill="#E8F1FF" font-size="15" font-weight="bold" '
                     f'text-anchor="middle">{esc(r["name"])}</text>'
                     f'<text x="{cx}" y="{cy + 8}" fill="#7DD3FC" font-size="11" text-anchor="middle">'
                     f'{at} · c{r["conf"]:.2f}</text></g>')
    if layers.get("dims"):
        x0, y0, x1, y1 = vm["bbox"]
        if s:
            wm_, hm_ = (x1 - x0) * s, (y1 - y0) * s
            P.append(f'<line x1="{x0}" y1="{y0 - 22}" x2="{x1}" y2="{y0 - 22}" stroke="#94A3B8" '
                     f'stroke-width="1" stroke-dasharray="4 3"/>'
                     f'<text x="{(x0 + x1) / 2}" y="{y0 - 30}" fill="#B6C6DE" font-size="13" '
                     f'text-anchor="middle">{wm_:.2f} m</text>'
                     f'<text x="{x0 - 14}" y="{(y0 + y1) / 2}" fill="#B6C6DE" font-size="13" '
                     f'text-anchor="middle" transform="rotate(-90 {x0 - 14} {(y0 + y1) / 2})">{hm_:.2f} m</text>')
            bar = vm["scale"].get("bar")
            if bar:
                bx, by, bw, bh = bar
                P.append(f'<rect x="{bx - 4}" y="{by - 6}" width="{bw + 8}" height="{bh + 12}" fill="none" '
                         f'stroke="#FDE047" stroke-width="1.5" stroke-dasharray="4 3"/>'
                         f'<text x="{bx}" y="{by + bh + 22}" fill="#FDE047" font-size="12">'
                         f'scale ref · 1 px = {s * 1000:.1f} mm · {esc(vm["scale"]["source"])}</text>')
        else:
            P.append(f'<text x="{x0}" y="{y0 - 28}" fill="#F59E0B" font-size="13">'
                     f'⚠ uncalibrated — dimensions in px only (Rule 2)</text>')
    if focus and focus != "(auto)":
        g = next((g for g in vm["gaps"] if g["id"] == focus), None)
        r = next((r for r in vm["rooms"] if r["id"] == focus), None)
        if g:
            if g["orient"] == "h":
                P.append(f'<rect x="{g["a"] - 6}" y="{g["pos"] - 26}" width="{g["b"] - g["a"] + 12}" '
                         f'height="52" fill="none" stroke="#FFFFFF" stroke-width="2" class="bl-ants"/>')
            else:
                P.append(f'<rect x="{g["pos"] - 26}" y="{g["a"] - 6}" width="52" '
                         f'height="{g["b"] - g["a"] + 12}" fill="none" stroke="#FFFFFF" stroke-width="2" '
                         f'class="bl-ants"/>')
        elif r:
            pts = " ".join(f"{x},{y}" for x, y in r["poly"])
            P.append(f'<polygon points="{pts}" fill="none" stroke="#FFFFFF" stroke-width="2" class="bl-ants"/>')
    leg = [("Walls", "#67E8F9"), ("Doors", "#FBBF24"), ("Windows", "#4ADE80"), ("Uncertain", "#F0ABFC")]
    for i, (name, col) in enumerate(leg):
        lx = iw - 150
        ly = ih - 96 + i * 22
        P.append(f'<rect x="{lx}" y="{ly - 9}" width="14" height="10" fill="{col}"/>'
                 f'<text x="{lx + 22}" y="{ly}" fill="#B6C6DE" font-size="12">{name}</text>')
    if animate:
        P.append(f'<g><rect x="-60" y="0" width="52" height="{ih}" fill="url(#{prefix}beam)">'
                 f'<animateTransform attributeName="transform" type="translate" from="0 0" '
                 f'to="{iw + 120} 0" dur="2.3s" repeatCount="1" fill="freeze"/></rect></g>')
    P.append("</svg>")
    return "".join(P)


# ----------------------------------------------------------------------------
# 3D scene (plotly Mesh3d, drag-orbit + wheel-zoom + 360° turntable frames)
# ----------------------------------------------------------------------------
def _box(buf: dict, x0: float, y0: float, x1: float, y1: float, z0: float, z1: float) -> None:
    """Append an axis-aligned box (8 verts / 12 tris) to a merged mesh buffer.

    >>> b={"x":[],"y":[],"z":[],"i":[],"j":[],"k":[]}; _box(b,0,0,1,1,0,1); len(b["x"])
    8
    """
    x0, x1 = min(x0, x1), max(x0, x1)
    y0, y1 = min(y0, y1), max(y0, y1)
    base = len(buf["x"])
    v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
         (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    for x, y, z in v:
        buf["x"].append(x); buf["y"].append(y); buf["z"].append(z)
    I = [0, 0, 4, 4, 0, 0, 1, 1, 2, 2, 3, 3]
    J = [2, 3, 5, 6, 1, 5, 2, 6, 3, 7, 0, 4]
    K = [1, 2, 6, 7, 5, 4, 6, 5, 7, 6, 4, 7]
    buf["i"] += [base + t for t in I]; buf["j"] += [base + t for t in J]; buf["k"] += [base + t for t in K]


def _mesh(buf: dict, color: str, opacity: float, name: str) -> go.Mesh3d:
    return go.Mesh3d(x=buf["x"], y=buf["y"], z=buf["z"], i=buf["i"], j=buf["j"], k=buf["k"],
                     color=color, opacity=opacity, flatshading=True, name=name, hoverinfo="name",
                     lighting=dict(ambient=0.55, diffuse=0.9, specular=0.35, roughness=0.6, fresnel=0.15),
                     lightposition=dict(x=1200, y=-1600, z=2400), showlegend=False)


CAM_EYES = {"Iso": dict(x=1.55, y=-1.75, z=1.05), "Top": dict(x=0.01, y=-0.01, z=2.6),
            "Front": dict(x=0.0, y=-2.4, z=0.55), "Corner": dict(x=-1.9, y=-1.4, z=0.8)}


def build_3d(vm: dict, height_m: float, wall_op: float, show_labels: bool, cam: str) -> go.Figure:
    s = vm["scale"]["m_per_px"]
    u = s if s is not None else 1.0
    unit = "m" if s is not None else "px"
    hpx = height_m / s if s is not None else height_m * 100
    h = hpx * u
    T = lambda x, y: (x * u, -y * u)
    traces: list[Any] = []
    x0, y0, x1, y1 = vm["bbox"]
    gbuf: dict = {"x": [], "y": [], "z": [], "i": [], "j": [], "k": []}
    gx0, gy0 = T(x0 - 50, y1 + 50); gx1, gy1 = T(x1 + 50, y0 - 50)
    _box(gbuf, gx0, gy0, gx1, gy1, -0.06 * h, -0.01 * h)
    traces.append(_mesh(gbuf, "#0B1830", 1.0, "ground"))
    for i, r in enumerate(vm["rooms"]):
        rx0, ry0, rx1, ry1 = r["bbox"]
        fx0, fy0 = T(rx0, ry1); fx1, fy1 = T(rx1, ry0)
        area, un = measurement_value(r["area_px"], s, "m2" if s else "px")
        fb: dict = {"x": [], "y": [], "z": [], "i": [], "j": [], "k": []}
        _box(fb, fx0, fy0, fx1, fy1, 0, 0.012 * h)
        m = _mesh(fb, PALETTE[i % len(PALETTE)], 0.9, f"{r['name']} · {area:,.2f} {un}")
        m.hoverinfo = "name"; traces.append(m)
    wb: dict = {"x": [], "y": [], "z": [], "i": [], "j": [], "k": []}
    for wseg in vm["walls"]:
        o, pos, a, b, t = wseg["orient"], wseg["pos"], wseg["a"], wseg["b"], wseg["t"]
        if o == "h":
            bx0, by0 = T(a, pos + t / 2); bx1, by1 = T(b, pos - t / 2)
        else:
            bx0, by0 = T(pos - t / 2, b); bx1, by1 = T(pos + t / 2, a)
        _box(wb, bx0, by0, bx1, by1, 0, h)
    traces.append(_mesh(wb, "#67E8F9", wall_op, "walls"))
    nb: dict = {"x": [], "y": [], "z": [], "i": [], "j": [], "k": []}
    sill, head = (0.9 / s * u, min(2.1 / s * u, h * 0.92)) if s else (h * 0.33, h * 0.78)
    dx, dy, dz, ox, oy, oz = [], [], [], [], [], []
    for g in vm["gaps"]:
        o, pos, a, b, gw = g["orient"], g["pos"], g["a"], g["b"], g["b"] - g["a"]
        if g["kind"] == "window":
            if o == "h":
                bx0, by0 = T(a, pos + 2); bx1, by1 = T(b, pos - 2)
            else:
                bx0, by0 = T(pos - 2, b); bx1, by1 = T(pos + 2, a)
            _box(nb, bx0, by0, bx1, by1, sill, head)
        elif g["kind"] == "door":
            hx, hy = (a, pos) if g["hinge"] == "a" else (b, pos)
            jx, jy = (b, pos) if g["hinge"] == "a" else (a, pos)
            tx, ty = (hx, hy + g["side"] * gw) if o == "h" else (hx + g["side"] * gw, hy)
            a0 = math.atan2(ty - hy, tx - hx); a1 = math.atan2(jy - hy, jx - hx)
            da = (a1 - a0) % (2 * math.pi)
            if da > math.pi:
                a0, da = a1, (2 * math.pi - da)
            for k in range(13):
                ang = a0 + da * k / 12
                px, py = hx + gw * math.cos(ang), hy + gw * math.sin(ang)
                X, Y = T(px, py); dx.append(X); dy.append(Y); dz.append(0.02 * h)
            X, Y = T(hx, hy); dx += [X, None]; dy += [Y, None]; dz += [0.02 * h, None]
            X, Y = T(tx, ty); dx += [X, None]; dy += [Y, None]; dz += [0.02 * h, None]
        elif g["kind"] == "opening":
            for ex, ey in ((a, pos), (b, pos)):
                X, Y = T(ex, ey)
                ox += [X, X, None]; oy += [Y, Y, None]; oz += [0, h, None]
    if nb["x"]:
        traces.append(_mesh(nb, "#4ADE80", 0.45, "windows"))
    if dx:
        traces.append(go.Scatter3d(x=dx, y=dy, z=dz, mode="lines", name="door swings",
                                   line=dict(color="#FBBF24", width=5), hoverinfo="name", showlegend=False))
    if ox:
        traces.append(go.Scatter3d(x=ox, y=oy, z=oz, mode="lines", name="unclassified openings",
                                   line=dict(color="#F0ABFC", width=6, dash="dash"),
                                   hoverinfo="name", showlegend=False))
    if show_labels:
        lx, ly, lz, lt = [], [], [], []
        for r in vm["rooms"]:
            area, un = measurement_value(r["area_px"], s, "m2" if s else "px")
            X, Y = T(*r["centroid"])
            lx.append(X); ly.append(Y); lz.append(h * 1.08)
            lt.append(f"{r['name']}<br>{area:,.2f} {un}")
        traces.append(go.Scatter3d(x=lx, y=ly, z=lz, mode="text", text=lt, showlegend=False,
                                   textfont=dict(size=13, color="#E8F1FF",
                                                 family="Cascadia Code, Consolas, monospace"),
                                   hoverinfo="skip"))
    # Plotly 6 removed `titlefont` on scene axes; use title={text, font} instead.
    ax = dict(showbackground=True, backgroundcolor="#0A1526", gridcolor="#16304A",
              zerolinecolor="#16304A", color="#8FA6C4")
    tfont = dict(size=11, family="Consolas, monospace")
    fig = go.Figure(data=traces)
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Consolas, monospace", color="#C9D8EE"),
        margin=dict(l=0, r=0, t=10, b=0), height=560,
        uirevision=f"{vm['run_id']}-{cam}",
        scene=dict(xaxis=dict(title=dict(text=f"x ({unit})", font=tfont), **ax),
                   yaxis=dict(title=dict(text=f"y ({unit})", font=tfont), **ax),
                   zaxis=dict(title=dict(text=f"z ({unit})", font=tfont), range=[0, h * 1.5], **ax),
                   aspectmode="manual", aspectratio=dict(x=1, y=0.72, z=0.38),
                   camera=dict(eye=CAM_EYES[cam], up=dict(x=0, y=0, z=1))),
    )
    frames = []
    for k in range(36):
        th = 2 * math.pi * k / 36
        frames.append(go.Frame(layout=dict(scene=dict(camera=dict(
            eye=dict(x=2.2 * math.cos(th), y=2.2 * math.sin(th), z=0.95 + 0.18 * math.sin(2 * th)))))))
    fig.frames = frames
    btn = dict(bgcolor="#0E2A47", bordercolor="#1E4A73", font=dict(color="#7DD3FC", size=12))
    fig.update_layout(updatemenus=[dict(type="buttons", direction="left", x=0.01, y=1.02,
                                        showactive=False, **btn, buttons=[
        dict(label="▶ Orbit 360°", method="animate",
             args=[None, dict(mode="immediate", fromcurrent=True,
                              frame=dict(duration=90, redraw=True), transition=dict(duration=0))]),
        dict(label="⏸ Stop", method="animate",
             args=[[None], dict(mode="immediate", frame=dict(duration=0, redraw=False),
                                transition=dict(duration=0))])])])
    return fig


# ----------------------------------------------------------------------------
# Charts
# ----------------------------------------------------------------------------
def _tpl() -> go.layout.Template:
    ax = dict(gridcolor="#16304A", zerolinecolor="#16304A", linecolor="#1E4A73")
    return go.layout.Template(layout=dict(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Consolas, monospace", color="#C9D8EE", size=12),
        colorway=PALETTE, xaxis=ax, yaxis=ax,
        legend=dict(bgcolor="rgba(0,0,0,0)"), margin=dict(l=40, r=20, t=44, b=36)))


PLOT_CFG = {"displaylogo": False, "scrollZoom": True,
            "toImageButtonOptions": {"format": "png", "filename": "blueprintlens_chart", "scale": 2}}


def chart_fig(title: str, height: int = 320) -> go.Figure:
    f = go.Figure()
    f.update_layout(template=_tpl(), title=dict(text=title, font=dict(size=14)), height=height)
    return f


# ----------------------------------------------------------------------------
# Evaluation helpers
# ----------------------------------------------------------------------------
def _iou(rect: list[int], poly: list[list[int]]) -> float:
    a = np.zeros((H, W), np.uint8); b = np.zeros((H, W), np.uint8)
    x0, y0, x1, y1 = rect
    a[y0:y1, x0:x1] = 1
    cv2.fillPoly(b, [np.asarray(poly, np.int32)], 1)
    inter = int(np.logical_and(a, b).sum()); union = int(np.logical_or(a, b).sum())
    return inter / union if union else 0.0


def _eval_sample(scenario: str, seed: int, p: dict) -> dict:
    img, gt = gen_sample(scenario, seed)
    r = _pipeline(img, p)
    ious, label_hits, area_errs = [], 0, []
    used: set[int] = set()
    for gr in gt["rooms"]:
        best, bi = 0.0, -1
        for i, dr in enumerate(r["rooms"]):
            if i in used:
                continue
            v = _iou(gr["rect"], dr["poly"])
            if v > best:
                best, bi = v, i
        ious.append(best)
        if bi >= 0:
            used.add(bi)
            dr = r["rooms"][bi]
            if dr["name"] == gr["name"]:
                label_hits += 1
            s = r["scale"]["m_per_px"] or gt["m_per_px"]
            if s:
                det = dr["area_px"] * s * s
                ref = gr["area_m2"] if gr["area_m2"] else gr["area_px"] * s * s
                area_errs.append(abs(det - ref) / ref * 100)
    gap_records = []
    for g in r["gaps"]:
        match = next((t for t in gt["gaps_gt"] if t["orient"] == g["orient"]
                      and abs(t["pos"] - g["pos"]) <= 6 and abs(t["a"] - g["a"]) <= 8), None)
        gap_records.append({"conf": g["conf"], "correct": bool(match and match["kind"] == g["kind"])})
    return {"sample": f"{scenario}#{seed}", "scenario": scenario, "seed": seed,
            "status": r["status"], "conf": round(r["confidence"], 3),
            "iou": round(float(np.mean(ious)), 3) if ious else 0.0,
            "label_acc": round(label_hits / len(gt["rooms"]), 3),
            "area_err": round(float(np.mean(area_errs)), 2) if area_errs else None,
            "rooms": len(r["rooms"]), "ms": round(r["total_ms"], 0),
            "issues": sum(1 for g in r["gaps"] if g["needs_review"]),
            "gaps": gap_records}


eval_sample = st.cache_data(show_spinner=False)(_eval_sample)

BATCH_PLAN = [("demo", 1), ("normal", 2), ("normal", 3), ("normal", 4), ("skew", 5),
              ("skew", 6), ("dashed", 7), ("no_scale", 8), ("noisy", 9), ("faded", 10)]


def _abl_combo(p: dict, learned: bool, light: bool) -> dict:
    subset = [("normal", 2), ("skew", 5), ("dashed", 7), ("no_scale", 8), ("noisy", 9), ("faded", 10)]
    rows = []
    for sc, sd in subset:
        q = {**p, "learned": learned, "lighting_norm": light}
        rows.append(_eval_sample(sc, sd, q))
    return {"learned": learned, "light": light,
            "iou": round(float(np.mean([r["iou"] for r in rows])), 3),
            "label": round(float(np.mean([r["label_acc"] for r in rows])), 3),
            "area": round(float(np.mean([r["area_err"] for r in rows if r["area_err"] is not None])), 2)}


abl_combo = st.cache_data(show_spinner=False)(_abl_combo)


def _robust_sweep(p: dict) -> list[dict]:
    out = []
    for sig in (0, 6, 12, 20, 30):
        img, gt = _gen_sample("normal", 2, noise_sigma=float(sig))
        r = _pipeline(img, p)
        ious = [max((_iou(gr["rect"], dr["poly"]) for dr in r["rooms"]), default=0.0) for gr in gt["rooms"]]
        hits = sum(1 for gr in gt["rooms"] if any(dr["name"] == gr["name"] for dr in r["rooms"]))
        out.append({"sigma": sig, "iou": round(float(np.mean(ious)), 3),
                    "label_acc": round(hits / 5, 3)})
    return out


robust_sweep = st.cache_data(show_spinner=False)(_robust_sweep)


def naive_iou() -> float:
    """Trivial baseline: one big room covering the whole plan."""
    bx = (125, 115, 975, 685)
    vals = []
    for _, (x0, y0, x1, y1) in GT_ROOMS:
        ra = (x1 - x0 - 10) * (y1 - y0 - 10)
        vals.append(ra / ((bx[2] - bx[0]) * (bx[3] - bx[1])))
    return round(float(np.mean(vals)), 3)


def bootstrap_ci(vals: list[float], n: int = 400) -> tuple[float, float]:
    if not vals:
        return (0.0, 0.0)
    rng = np.random.default_rng(42)
    a = np.asarray(vals)
    means = [float(rng.choice(a, len(a), replace=True).mean()) for _ in range(n)]
    return (round(float(np.percentile(means, 2.5)), 3), round(float(np.percentile(means, 97.5)), 3))


# ----------------------------------------------------------------------------
# Exports (Rule 1 stamp cannot be stripped; Rule 2 units already gated upstream)
# ----------------------------------------------------------------------------
def build_report(vm: dict, strip_disclaimer: bool = False) -> dict:
    if strip_disclaimer:
        raise GuardError(RULE1_MSG)
    return {"disclaimer": DISCLAIMER, "pipeline_version": vm["version"], "run_id": vm["run_id"],
            "generated_at": now_iso(), "verdict": vm["verdict"], "role": vm["role"],
            "data_label": "SIMULATED (synthetic)", "params": vm["params"],
            "scale": {k: v for k, v in vm["scale"].items()},
            "measurements": [{k: v for k, v in r.items() if not k.startswith("_")} for r in vm["measure_rows"]],
            "totals": vm["totals"],
            "detections": [{"id": g["id"], "kind": g["kind"], "conf": g["conf"],
                            "orient": g["orient"], "pos": g["pos"], "a": g["a"], "b": g["b"],
                            "manual": g["manual"], "rules": g["rules"]} for g in vm["gaps"]],
            "stages": vm["stages"],
            "limitations": ["Synthetic validation only — real scans need a domain-gap study.",
                            "Axis-aligned plans; arbitrary geometry unsupported.",
                            "OCR tuned to drafting font; production needs a real OCR engine.",
                            "Door-prior scale carries ~±12% uncertainty."]}


REPORT_CSS = """
body{font-family:Consolas,Menlo,monospace;background:#fff;color:#111;margin:24px;max-width:1000px}
h1{font-size:20px;letter-spacing:2px} h2{font-size:15px;margin-top:26px;border-bottom:2px solid #111}
.stamp{background:#FFF3CD;border:2px solid #B45309;padding:10px;font-weight:bold;font-size:12px}
table{border-collapse:collapse;width:100%;font-size:12px;margin-top:8px}
th,td{border:1px solid #999;padding:5px 8px;text-align:left} th{background:#EEE}
.meta{font-size:12px;color:#444} svg{max-width:100%;border:1px solid #333;margin-top:10px}
@media print{.noprint{display:none}}
"""


def build_html_report(vm: dict) -> str:
    rep = build_report(vm)
    rows = "".join("<tr>" + "".join(f"<td>{esc(r[k])}</td>" for k in
                   ("Room", "Area", "Unit", "±", "Doors", "Windows", "Label source", "Confidence", "Status", "Check"))
                   + "</tr>" for r in rep["measurements"])
    dets = "".join(f"<tr><td>{esc(d['id'])}</td><td>{esc(d['kind'])}</td><td>{d['conf']:.2f}</td>"
                   f"<td>{esc('; '.join(d['rules']))}</td></tr>" for d in rep["detections"])
    svg = build_svg(vm, {"grid": True, "walls": True, "labels": True, "dims": True},
                    "(auto)", False, prefix="rep")
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>BlueprintLens report</title>"
            f"<style>{REPORT_CSS}</style></head><body>"
            f"<h1>📐 BLUEPRINTLENS AI — INSPECTION REPORT</h1>"
            f"<div class='stamp'>{esc(DISCLAIMER)}</div>"
            f"<p class='meta'>run {esc(rep['run_id'])} · v{esc(rep['pipeline_version'])} · "
            f"{esc(rep['generated_at'])} · verdict: {esc(rep['verdict'])} · data: {esc(rep['data_label'])}</p>"
            f"<h2>Measurements (gross {rep['totals']['total']:,.2f} {esc(rep['totals']['unit'])} "
            f"± {rep['totals']['total_unc']:,.2f})</h2>"
            f"<table><tr><th>Room</th><th>Area</th><th>Unit</th><th>±</th><th>Doors</th><th>Windows</th>"
            f"<th>Label src</th><th>Conf</th><th>Status</th><th>Check</th></tr>{rows}</table>"
            f"<h2>Detections & evidence</h2><table><tr><th>ID</th><th>Kind</th><th>Conf</th>"
            f"<th>Rules fired</th></tr>{dets}</table>"
            f"<h2>Annotated plan</h2>{svg}"
            f"<h2>Limitations</h2><ul>" + "".join(f"<li>{esc(l)}</li>" for l in rep["limitations"]) +
            f"</ul><p class='noprint'>Print with Ctrl+P → Save as PDF.</p></body></html>")


# ----------------------------------------------------------------------------
# CSS art direction (blueprint drafting-table identity, offline system fonts)
# ----------------------------------------------------------------------------
APP_CSS = """
:root{--bg:#070F1D;--surface:#0A1526;--panel:#0E2036;--line:#1E4A73;--cyan:#22D3EE;
--sky:#7DD3FC;--amber:#F59E0B;--green:#4ADE80;--magenta:#F0ABFC;--red:#F87171;
--text:#E8F1FF;--muted:#8FA6C4;--mono:'Cascadia Code',Consolas,'SF Mono',Menlo,monospace}
html,body,[class*="css"]{font-family:'Segoe UI Variable','Segoe UI',system-ui,sans-serif}
.stApp{background:
 radial-gradient(900px 500px at 8% -5%, rgba(34,211,238,.10), transparent 60%),
 radial-gradient(800px 500px at 95% 0%, rgba(240,171,252,.07), transparent 60%),
 repeating-linear-gradient(0deg, rgba(30,74,115,.10) 0 1px, transparent 1px 48px),
 repeating-linear-gradient(90deg, rgba(30,74,115,.10) 0 1px, transparent 1px 48px),
 var(--bg); color:var(--text)}
.stApp::after{content:"";position:fixed;inset:0;pointer-events:none;opacity:.05;z-index:0;
 background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='120' height='120'%3E%3Cfilter id='n'%3E%3CfeTurbulence baseFrequency='0.9' numOctaves='2'/%3E%3C/filter%3E%3Crect width='120' height='120' filter='url(%23n)' opacity='0.5'/%3E%3C/svg%3E")}
.block-container{position:relative;z-index:1;max-width:1500px;padding-top:1rem;padding-bottom:3rem}
[data-testid="stHeader"]{background:transparent;height:0}
#MainMenu,footer{visibility:hidden}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0A1526,#081120);border-right:1px solid var(--line)}
[data-testid="stSidebar"] *{scrollbar-color:#1E4A73 #0A1526}
::-webkit-scrollbar{width:10px;height:10px}
::-webkit-scrollbar-track{background:#0A1526}
::-webkit-scrollbar-thumb{background:linear-gradient(180deg,#22D3EE,#1E4A73);border-radius:6px;border:2px solid #0A1526}
::-webkit-scrollbar-thumb:hover{background:#22D3EE}
*{scrollbar-width:thin;scrollbar-color:#1E4A73 #0A1526}
h1,h2,h3,.bl-mono{font-family:var(--mono)!important}
h2,h3{color:var(--sky);letter-spacing:1.5px}
.bl-header{position:sticky;top:0;z-index:50;display:flex;align-items:center;gap:14px;flex-wrap:wrap;
 padding:10px 16px;margin:-8px -8px 14px;background:rgba(8,17,32,.88);backdrop-filter:blur(8px);
 border:1px solid var(--line);border-radius:12px;box-shadow:0 4px 24px rgba(34,211,238,.08)}
.bl-brand{font-family:var(--mono);font-weight:700;font-size:19px;letter-spacing:3px;color:var(--text)}
.bl-brand b{color:var(--cyan)}
.bl-sub{font-size:10px;letter-spacing:2px;color:var(--muted);font-family:var(--mono)}
.bl-chip{font-family:var(--mono);font-size:11px;padding:3px 10px;border-radius:20px;border:1px solid var(--line);
 color:var(--sky);background:#0E2A47;white-space:nowrap}
.bl-chip.warn{color:#FDE68A;border-color:#B45309;background:rgba(180,83,9,.18)}
.bl-chip.ok{color:#BBF7D0;border-color:#166534;background:rgba(22,101,52,.2)}
.bl-chip.err{color:#FECACA;border-color:#991B1B;background:rgba(153,27,27,.2)}
.bl-chip.live{color:var(--cyan);border-color:var(--cyan)}
@keyframes blLed{0%,100%{opacity:1}50%{opacity:.3}}
.bl-led{display:inline-block;width:8px;height:8px;border-radius:50%;background:var(--green);
 margin-right:6px;animation:blLed 1.6s infinite;box-shadow:0 0 8px var(--green)}
.bl-led.warn{background:var(--amber);box-shadow:0 0 8px var(--amber)}
.bl-kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:6px 0 16px}
.bl-kpi{background:linear-gradient(160deg,#0E2036,#0A1729);border:1px solid var(--line);
 border-left:3px solid var(--cyan);border-radius:10px;padding:12px 14px;transition:transform .15s,box-shadow .15s}
.bl-kpi:hover{transform:translateY(-2px);box-shadow:0 6px 20px rgba(34,211,238,.15)}
.bl-kpi .l{font-family:var(--mono);font-size:10px;letter-spacing:2px;color:var(--muted);text-transform:uppercase}
.bl-kpi .v{font-family:var(--mono);font-size:24px;font-weight:700;color:var(--text);margin-top:2px}
.bl-kpi .d{font-size:11px;color:var(--sky);margin-top:2px}
.bl-kpi.warn{border-left-color:var(--amber)} .bl-kpi.ok{border-left-color:var(--green)}
.bl-kpi.mag{border-left-color:var(--magenta)}
.bl-bar{height:5px;background:#122A44;border-radius:3px;margin-top:6px;overflow:hidden}
.bl-bar i{display:block;height:100%;background:linear-gradient(90deg,#22D3EE,#4ADE80);border-radius:3px}
.bl-stages{display:flex;gap:8px;flex-wrap:wrap;margin:4px 0 14px}
.bl-stage{flex:1;min-width:148px;background:#0C1B30;border:1px solid var(--line);border-radius:9px;padding:8px 10px}
.bl-stage .n{font-family:var(--mono);font-size:11px;color:var(--text)}
.bl-stage .m{font-family:var(--mono);font-size:10px;color:var(--muted);margin-top:2px}
.bl-dot{display:inline-block;width:7px;height:7px;border-radius:50%;margin-right:5px}
.bl-dot.ok{background:var(--green);box-shadow:0 0 6px var(--green)}
.bl-dot.needs_review{background:var(--amber);box-shadow:0 0 6px var(--amber);animation:blLed 1.4s infinite}
.bl-dot.failed{background:var(--red)}
.bl-banner{display:flex;gap:10px;align-items:flex-start;border-radius:10px;padding:10px 14px;margin:8px 0;
 font-size:13px;border:1px solid}
.bl-banner.warn{background:rgba(180,83,9,.14);border-color:#B45309;color:#FDE68A}
.bl-banner.ok{background:rgba(22,101,52,.16);border-color:#166534;color:#BBF7D0}
.bl-banner.err{background:rgba(153,27,27,.18);border-color:#991B1B;color:#FECACA}
.bl-card{background:#0C1B30;border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin:8px 0;font-size:13px}
.bl-card h4{font-family:var(--mono);color:var(--sky);margin:0 0 8px;font-size:12px;letter-spacing:1.5px}
.bl-ev{font-family:var(--mono);font-size:11px;color:var(--muted);line-height:1.7}
.bl-ev b{color:var(--sky)}
.bl-notdo{border:1px dashed #B45309;border-radius:10px;padding:10px 12px;background:rgba(180,83,9,.08);
 font-size:11.5px;color:#FDE68A;line-height:1.6}
button[data-testid="stBaseButton-secondary"],button[data-testid="baseButton-secondary"],
[data-testid="stDownloadButton"] button,.stButton>button{
 font-family:var(--mono)!important;background:linear-gradient(135deg,#0E2A47,#123B63)!important;
 border:1px solid var(--line)!important;color:#BFE3FF!important;border-radius:8px!important;transition:all .15s}
.stButton>button:hover,[data-testid="stDownloadButton"] button:hover{border-color:var(--cyan)!important;
 box-shadow:0 0 14px rgba(34,211,238,.25);color:#fff!important}
.stButton>button:active{transform:translateY(1px)}
button[kind="primary"],button[data-testid="stBaseButton-primary"]{
 background:linear-gradient(135deg,#0891B2,#22D3EE)!important;color:#04121F!important;font-weight:700!important;
 border-color:#22D3EE!important}
[data-baseweb="tab"]{font-family:var(--mono)!important;letter-spacing:1px;font-size:13px;color:var(--muted)}
[aria-selected="true"][data-baseweb="tab"]{color:var(--cyan)!important}
[data-baseweb="tab-highlight"]{background:var(--cyan)!important}
[data-baseweb="tab-border"]{background:var(--line)!important}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:10px}
[data-baseweb="select"]>div,[data-baseweb="input"]{background:#0B1B30!important;border-color:var(--line)!important;color:var(--text)!important}
input[type="checkbox"],input[type="radio"]{accent-color:var(--cyan)}
[data-testid="stSlider"] [role="slider"]{background:var(--cyan)!important;box-shadow:0 0 8px rgba(34,211,238,.6)}
[data-testid="stProgress"] div[role="progressbar"]>div{background:linear-gradient(90deg,#0891B2,#22D3EE,#4ADE80)!important}
[data-testid="stStatusWidget"],[data-testid="stStatus"]{background:#0C1B30;border:1px solid var(--line);border-radius:10px}
.stExpander{border:1px solid var(--line);border-radius:10px;background:#0B1728}
[data-testid="stExpander"] summary{font-family:var(--mono);color:var(--sky)}
.stCodeBlock,pre{background:#081324!important;border:1px solid var(--line);border-radius:8px}
code{color:#A5F3FC!important}
[data-testid="stAlert"]{border-radius:10px;border:1px solid var(--line)}
.stCaption,small{color:var(--muted)!important}
hr{border-color:var(--line)!important}
.bl-empty{border:1px dashed var(--line);border-radius:12px;padding:28px;text-align:center;color:var(--muted);
 background:rgba(14,32,54,.5)}
.bl-empty .big{font-size:34px}
.bl-foot{font-family:var(--mono);font-size:10.5px;color:var(--muted);letter-spacing:1px;margin-top:22px;
 border-top:1px solid var(--line);padding-top:10px}
a{color:var(--cyan)}
@media (prefers-reduced-motion: reduce){*{animation:none!important;transition:none!important}}
"""


# ----------------------------------------------------------------------------
# Session / UI helpers
# ----------------------------------------------------------------------------
def ensure_state() -> None:
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(k, v)
    st.session_state.setdefault("corrections", [])
    st.session_state.setdefault("audit", [])
    st.session_state.setdefault("approved", False)
    st.session_state.setdefault("booted", False)
    st.session_state.setdefault("batch", None)
    st.session_state.setdefault("runlog", [])
    if not st.session_state["audit"]:
        audit_append(st.session_state["audit"], "session_start", "BlueprintLens session opened",
                     st.session_state["k_role"])


def log_event(level: str, event: str, ctx: dict) -> None:
    red = {k: ("[redacted]" if any(t in k.lower() for t in ("name", "path", "user")) else v)
           for k, v in ctx.items()}
    st.session_state["runlog"].append({"ts": now_iso(), "level": level, "event": event, "ctx": red,
                                       "run": st.session_state.get("last_run", "—")})


def apply_preset() -> None:
    presets = {
        "Balanced": dict(k_minlen=45, k_gapmax=130, k_dash=12, k_ocrmin=0.45, k_review=0.55,
                         k_denoise=1, k_learned=True, k_light=True),
        "Forgiving": dict(k_minlen=40, k_gapmax=150, k_dash=20, k_ocrmin=0.40, k_review=0.45,
                          k_denoise=2, k_learned=True, k_light=True),
        "Strict": dict(k_minlen=50, k_gapmax=120, k_dash=8, k_ocrmin=0.60, k_review=0.70,
                       k_denoise=1, k_learned=True, k_light=True),
        "Fast (L1 only)": dict(k_minlen=45, k_gapmax=130, k_dash=12, k_ocrmin=0.45, k_review=0.55,
                               k_denoise=0, k_learned=False, k_light=True),
    }
    for k, v in presets[st.session_state["k_preset"]].items():
        st.session_state[k] = v


def on_context_change() -> None:
    st.session_state["corrections"] = []
    st.session_state["approved"] = False
    st.session_state["k_reviewed"] = False
    st.session_state["scan"] = True
    audit_append(st.session_state["audit"], "context_switch",
                 f"scenario={st.session_state['k_scenario']} seed={st.session_state['k_seed']}",
                 st.session_state["k_role"])


def cb_replay() -> None:
    st.session_state["booted"] = False
    st.session_state["scan"] = True


def cb_randomize() -> None:
    st.session_state["k_seed"] = random.randint(1, 9999)
    on_context_change()


def cb_reset() -> None:
    st.session_state["corrections"] = []
    st.session_state["approved"] = False
    st.session_state["k_reviewed"] = False
    st.session_state["booted"] = False
    st.session_state["scan"] = True
    audit_append(st.session_state["audit"], "reset", "Corrections and approval reset",
                 st.session_state["k_role"])


def on_upload() -> None:
    f = st.session_state.get("k_upload")
    st.session_state.pop("upload_error", None)
    if f is None:
        return
    try:
        arr = validate_upload(f.getvalue(), re.sub(r"[^A-Za-z0-9_.-]", "_", f.name)[:60])
        st.session_state["uploaded_img"] = arr
        st.session_state["k_scenario"] = "upload"
        on_context_change()
    except InputError as e:
        st.session_state["upload_error"] = str(e)


def params_from_state() -> dict:
    k = st.session_state
    return {"min_len": k["k_minlen"], "gap_max": k["k_gapmax"], "learned": k["k_learned"],
            "lighting_norm": k["k_light"], "denoise": k["k_denoise"], "deskew": k["k_deskew"],
            "dash_gap": k["k_dash"], "block": k["k_block"], "adac": k["k_adac"],
            "ocr_min": k["k_ocrmin"], "review_thr": k["k_review"], "budget_ms": k["k_budget"]}


def banner(kind: str, html: str) -> None:
    icon = {"warn": "⚠️", "ok": "✅", "err": "⛔"}[kind]
    st.markdown(f'<div class="bl-banner {kind}"><span>{icon}</span><div>{html}</div></div>',
                unsafe_allow_html=True)


def conf_bar(v: float) -> str:
    return f'<div class="bl-bar"><i style="width:{int(v * 100)}%"></i></div>'


# ----------------------------------------------------------------------------
# Self-check harness (in-app, honest, runnable)
# ----------------------------------------------------------------------------
def run_selfchecks(vm: dict, img: np.ndarray, p: dict) -> list[dict]:
    out: list[dict] = []

    def add(name: str, fn) -> None:
        try:
            ok, detail = fn()
        except Exception as e:  # surfaced, never swallowed
            ok, detail = False, repr(e)
        out.append({"Check": name, "Result": "PASS" if ok else "FAIL", "Detail": detail})

    def chain_ok():
        ok, bad = audit_verify(st.session_state["audit"])
        return ok, f"chain len={len(st.session_state['audit'])}, first_bad={bad}"

    def tamper_ok():
        c = copy.deepcopy(st.session_state["audit"])
        if not c:
            audit_append(c, "x", "x", "Admin")
        c[len(c) // 2]["detail"] += " [tampered]"
        ok, bad = audit_verify(c)
        return (not ok), f"tamper detected at seq {bad}"

    def rule1():
        try:
            build_report(vm, strip_disclaimer=True)
            return False, "disclaimer was stripped!"
        except GuardError as e:
            return True, str(e)[:80]

    def rule2():
        try:
            measurement_value(10000, None, "m2")
            return False, "metric value emitted without scale!"
        except GuardError as e:
            return True, str(e)[:80]

    def rule3():
        try:
            guard_approve("Approver", False)
            return False, "approved without review!"
        except GuardError as e:
            return True, str(e)[:80]

    def role_boundary():
        try:
            guard_correct("Viewer")
            return False, "viewer edited results!"
        except GuardError as e:
            return True, str(e)[:80]

    def determinism():
        a, _ = _gen_sample("normal", 7)
        b, _ = _gen_sample("normal", 7)
        return sha256_bytes(a.tobytes()) == sha256_bytes(b.tobytes()), "seed 7 → identical sha256"

    def idempotence():
        r1, r2 = _pipeline(img, p), _pipeline(img, p)
        d1 = json.dumps([{k: g[k] for k in ("id", "kind", "a", "b")} for g in r1["gaps"]], sort_keys=True)
        d2 = json.dumps([{k: g[k] for k in ("id", "kind", "a", "b")} for g in r2["gaps"]], sort_keys=True)
        return d1 == d2, "two fresh runs → identical detections"

    def ocr_sanity():
        im, _ = _gen_sample("normal", 2)
        r = _pipeline(im, p)
        names = {x["name"] for x in r["rooms"]}
        want = {"LIVING", "KITCHEN", "BEDROOM", "BATH", "HALL"}
        return want.issubset(names), f"labels found: {sorted(names)}"

    def latency():
        slow = [s["name"] for s in vm["stages"] if s["ms"] > p["budget_ms"]]
        return not slow, f"budget {p['budget_ms']} ms/stage; slow={slow or 'none'}"

    add("Audit chain verifies", chain_ok)
    add("Tamper detection (single entry)", tamper_ok)
    add("test_rule_1_cannot_be_bypassed", rule1)
    add("test_rule_2_cannot_be_bypassed", rule2)
    add("test_rule_3_cannot_be_bypassed", rule3)
    add("Role boundary: Viewer cannot edit", role_boundary)
    add("Generator determinism", determinism)
    add("Pipeline idempotence", idempotence)
    add("OCR sanity (5 room labels)", ocr_sanity)
    add("Per-stage latency budget", latency)
    return out


# ----------------------------------------------------------------------------
# Sidebar (permanent live control region)
# ----------------------------------------------------------------------------
def sidebar() -> dict:
    with st.sidebar:
        st.markdown('<div class="bl-brand">📐 BLUEPRINT<b>LENS</b></div>'
                    '<div class="bl-sub">DRAWING → SPACE · OFFLINE · CPU</div>', unsafe_allow_html=True)
        st.divider()
        st.selectbox("Scenario", list(SCENARIOS.keys()), format_func=lambda k: SCENARIOS[k],
                     key="k_scenario", on_change=on_context_change,
                     help="Synthetic scenarios encode specific edge cases with ground truth.")
        st.number_input("Seed", 0, 9999, key="k_seed", step=1, on_change=on_context_change,
                        help="Same seed ⇒ byte-identical drawing (deterministic generator).")
        st.file_uploader("Or upload a plan (PNG/JPG ≤ 8 MB)", type=["png", "jpg", "jpeg"],
                         key="k_upload", on_change=on_upload,
                         help="Validated, size-limited, never executed. Axis-aligned plans work best.")
        st.selectbox("Role (RBAC)", ROLES, key="k_role",
                     help="Viewer: read/export · Analyst: +correct · Approver: +approve · Admin: +diagnostics.")
        st.selectbox("Parameter preset", ["Balanced", "Forgiving", "Strict", "Fast (L1 only)"],
                     key="k_preset", on_change=apply_preset, help="Applies a tuned parameter bundle instantly.")
        st.markdown("##### 🔍 DETECTION")
        st.slider("Min wall length (px)", 30, 120, key="k_minlen",
                  help="Shorter wall runs are ignored. Lower it to catch stubs; raise it to reject furniture.")
        st.slider("Max opening width (px)", 90, 160, key="k_gapmax",
                  help="Gaps wider than this are not treated as doors/windows. 110 px windows need ≥110.")
        st.checkbox("Learned refiner (Level 2)", key="k_learned",
                    help="Tiny softmax model reclassifies ambiguous openings; auto-falls back to rules (Level 1).")
        st.markdown("##### 🧹 CLEANUP")
        st.checkbox("Lighting normalization", key="k_light",
                    help="Divide by a blurred background estimate to flatten illumination gradients.")
        st.slider("Denoise passes (quality)", 0, 2, key="k_denoise",
                  help="Median-filter passes: 0 = draft/fast, 2 = fine/noisy scans.")
        st.checkbox("Auto-deskew", key="k_deskew",
                    help="Hough angle estimate + axis-energy refinement; fixes scanned skew before OCR.")
        st.slider("Dash bridge (px)", 0, 30, key="k_dash",
                  help="Directional closing that reconnects dashed walls. 0 leaves dashes broken (rooms may merge).")
        st.slider("Adaptive block", 15, 51, key="k_block", step=2,
                  help="Local threshold window size (odd).")
        st.slider("Adaptive C", 4, 20, key="k_adac", help="Threshold margin below local mean.")
        st.markdown("##### 🔤 OCR & REVIEW")
        st.slider("OCR min confidence", 0.30, 0.80, key="k_ocrmin", step=0.05,
                  help="Words below this raise a needs-review warning.")
        st.slider("Abstain threshold", 0.40, 0.90, key="k_review", step=0.05,
                  help="Detections below this confidence route to manual review (abstain).")
        st.number_input("Latency budget (ms/stage)", 500, 4000, key="k_budget", step=100,
                        help="Self-check asserts every stage stays under this budget.")
        st.markdown("##### 🧊 3D SPACE")
        st.slider("Wall height (m)", 1.8, 3.6, key="k_height", step=0.1,
                  help="Extrusion height. Without calibration, relative units are used.")
        st.slider("Wall opacity (ghost)", 0.20, 1.0, key="k_wop", step=0.02,
                  help="Lower to ghost the walls and see room floors through them.")
        st.checkbox("Room labels in 3D", key="k_labels3d")
        st.divider()
        c1, c2 = st.columns(2)
        c1.button("▶ Replay live run", on_click=cb_replay, type="primary", use_container_width=True)
        c2.button("🎲 Randomize", on_click=cb_randomize, use_container_width=True)
        st.button("♻ Reset corrections & approval", on_click=cb_reset, use_container_width=True)
        st.markdown(
            '<div class="bl-notdo"><b>WHAT THIS SYSTEM WILL NOT DO</b><br>'
            '🚫 Not construction-ready — never build from these numbers.<br>'
            '🚫 No m² areas without scale calibration (px only).<br>'
            '🚫 No VERIFIED status without human review.<br>'
            '🚫 No claims about real scans — synthetic validation only.</div>',
            unsafe_allow_html=True)
        with st.expander("📋 Setup files — copy / download"):
            st.caption("requirements.txt (copy button ↗, no pinned versions):")
            st.code(REQUIREMENTS_TEXT, language="text")
            try:
                src = Path(__file__).read_text(encoding="utf-8")
                st.download_button("⬇ Download app.py (this running file)", src.encode("utf-8"),
                                   "app.py", "text/x-python")
            except OSError as e:
                st.caption(f"Source read unavailable: {e}")
            st.caption("Fully self-contained · no keys · no network at runtime.")
    return params_from_state()


# ----------------------------------------------------------------------------
# Main app
# ----------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="BlueprintLens AI", page_icon="📐", layout="wide",
                       initial_sidebar_state="expanded")
    st.markdown(f"<style>{APP_CSS}</style>", unsafe_allow_html=True)
    ensure_state()
    p = sidebar()
    role = st.session_state["k_role"]
    scen, seed = st.session_state["k_scenario"], int(st.session_state["k_seed"])

    if st.session_state.get("upload_error"):
        banner("err", esc(st.session_state["upload_error"]) + " — falling back to the synthetic demo.")
    try:
        if scen == "upload" and "uploaded_img" in st.session_state:
            img = st.session_state["uploaded_img"]
        else:
            if scen == "upload":
                st.session_state["k_scenario"] = scen = "demo"
            img, _gt = gen_sample(scen, seed)

        # ---- live boot simulation (first load / replay) ----
        if not st.session_state["booted"]:
            with st.status("📡 BlueprintLens live run — synthetic scenario auto-loaded", expanded=True) as status:
                st.write(f"📥 Stage 1/7 · Drawing upload — {SCENARIOS[scen]} · seed {seed} · "
                         f"{img.shape[1]}×{img.shape[0]} px")
                result = run_pipeline(img, p)
                prog = st.progress(0.0)
                for i, s in enumerate(result["stages"]):
                    dot = "🟢" if s["status"] == "ok" else "🟡"
                    st.write(f"{dot} {s['name']} — {s['status']} · conf {s['confidence']:.2f} · {s['ms']:.0f} ms")
                    prog.progress((i + 1) / 7)
                    time.sleep(0.26)
                st.write("📊 Warming batch analytics — 10 seeded drawings vs ground truth…")
                bp = st.progress(0.0)
                batch = []
                for j, (sc, sd) in enumerate(BATCH_PLAN):
                    batch.append(eval_sample(sc, sd, p))
                    bp.progress((j + 1) / len(BATCH_PLAN))
                st.session_state["batch"] = batch
                status.update(label=f"✅ Live run complete — 7/7 stages · {result['total_ms']:.0f} ms compute "
                                    f"· batch warm (10 samples)", state="complete", expanded=False)
            st.session_state["booted"] = True
            st.session_state["scan"] = True
            audit_append(st.session_state["audit"], "pipeline_run",
                         f"run={result['run_id']} scenario={scen} seed={seed}", role)
            log_event("info", "pipeline_run", {"scenario": scen, "seed": seed, "ms": result["total_ms"]})
        else:
            result = run_pipeline(img, p)
            if st.session_state["batch"] is None:
                st.session_state["batch"] = [eval_sample(sc, sd, p) for sc, sd in BATCH_PLAN]
        st.session_state["last_run"] = result["run_id"]
    except (InputError, GuardError, cv2.error, ValueError) as e:
        log_event("error", "pipeline_failure", {"error": str(e)})
        banner("err", f"<b>Pipeline halted safely.</b> {esc(e)}<br>Use ♻ Reset in the sidebar or pick "
                      f"another scenario. No stack trace is exposed; context is in the run log (Reports tab).")
        st.stop()

    vm = derive(result, st.session_state["corrections"], role, st.session_state["approved"])
    s = vm["scale"]["m_per_px"]

    # ---- header ----
    led = "warn" if vm["overall"] != "ok" else ""
    verdict_chip = "ok" if vm["approved"] else "warn"
    st.markdown(
        f'<div class="bl-header"><div><div class="bl-brand">📐 BLUEPRINT<b>LENS</b> AI</div>'
        f'<div class="bl-sub">ARCHITECTURAL DRAWING → VISUAL SPACE INTERPRETER</div></div>'
        f'<span class="bl-chip live"><span class="bl-led {led}"></span>LIVE</span>'
        f'<span class="bl-chip">RUN {esc(vm["run_id"])}</span>'
        f'<span class="bl-chip">v{esc(vm["version"])}</span>'
        f'<span class="bl-chip">{esc(SCENARIOS[scen])}</span>'
        f'<span class="bl-chip {verdict_chip}">{esc(vm["verdict"])}</span>'
        f'<span class="bl-chip">ROLE {esc(role)}</span>'
        f'<span style="flex:1"></span><span class="bl-chip warn">SIMULATED · NOT FOR CONSTRUCTION</span></div>',
        unsafe_allow_html=True)
    if vm["issues"]:
        banner("warn", "<b>Needs review:</b><br>" + "<br>".join("• " + esc(i["msg"]) for i in vm["issues"]))
    elif vm["approved"]:
        banner("ok", "All checks clear — human-reviewed and approved. Outputs stamped VERIFIED (still not construction-ready).")
    else:
        banner("ok", "All automated checks clear. Approve in Reports after visual review to stamp VERIFIED (Rule 3).")

    # ---- KPIs ----
    t = vm["totals"]
    nrev = sum(1 for g in vm["gaps"] if g["needs_review"])
    area_txt = f"{t['total']:,.2f} {t['unit']}" if s else f"{int(t['total']):,} px²"
    st.markdown(
        f'<div class="bl-kpis">'
        f'<div class="bl-kpi"><div class="l">Rooms detected</div><div class="v">{t["n_rooms"]}</div>'
        f'<div class="d">{len(vm["edges"])} door adjacencies</div></div>'
        f'<div class="bl-kpi {"ok" if s else "warn"}"><div class="l">Gross area</div><div class="v">{area_txt}</div>'
        f'<div class="d">± {t["total_unc"]:,.2f} {t["unit"]} propagated</div></div>'
        f'<div class="bl-kpi {"mag" if nrev else "ok"}"><div class="l">Openings to review</div>'
        f'<div class="v">{nrev}</div><div class="d">{sum(1 for g in vm["gaps"] if g["kind"]=="door")} doors · '
        f'{sum(1 for g in vm["gaps"] if g["kind"]=="window")} windows</div></div>'
        f'<div class="bl-kpi"><div class="l">Mean confidence</div><div class="v">{vm["confidence"]:.2f}</div>'
        f'{conf_bar(vm["confidence"])}</div>'
        f'<div class="bl-kpi"><div class="l">Pipeline latency</div><div class="v">{vm["total_ms"]:.0f} ms</div>'
        f'<div class="d">7 stages · CPU only</div></div></div>', unsafe_allow_html=True)

    # ---- stage strip ----
    cards = []
    for i, sg in enumerate(vm["stages"], 1):
        ev = esc(json.dumps(sg["evidence"]))
        cards.append(f'<div class="bl-stage" title="{ev}"><div class="n"><span class="bl-dot {sg["status"]}">'
                     f'</span>{i}/7 {esc(sg["name"])}</div><div class="m">{sg["status"]} · {sg["ms"]:.0f} ms</div>'
                     f'{conf_bar(sg["confidence"])}</div>')
    st.markdown(f'<div class="bl-stages">{"".join(cards)}</div>', unsafe_allow_html=True)

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["🔎 Inspector", "🧊 3D Space", "📏 Measurements", "📊 Batch & Eval", "📑 Reports & Audit"])

    # ================= INSPECTOR =================
    with tab1:
        c1, c2 = st.columns([2.1, 1])
        with c1:
            view = st.radio("View", ["Annotated lens", "Original scan", "Confidence map"],
                            horizontal=True, label_visibility="collapsed")
            lc = st.columns(7)
            layers = {"grid": lc[0].checkbox("Grid", True), "walls": lc[1].checkbox("Walls", True),
                      "doors": lc[2].checkbox("Doors", True), "windows": lc[3].checkbox("Windows", True),
                      "labels": lc[4].checkbox("Labels", True), "dims": lc[5].checkbox("Dims", True)}
            replay_scan = lc[6].button("🔦 Re-scan")
            animate = bool(st.session_state.pop("scan", False)) or replay_scan
            focus_opts = ["(auto)"] + [g["id"] for g in vm["gaps"]] + [r["id"] for r in vm["rooms"]]
            if view == "Annotated lens":
                focus = st.session_state.get("k_focus", "(auto)")
                svg_gaps = [g for g in vm["gaps"]
                            if (g["kind"] != "door" or layers["doors"])
                            and (g["kind"] != "window" or layers["windows"])
                            and g["kind"] != "wall"]
                svg_vm = {**vm, "gaps": svg_gaps}
                st.markdown(build_svg(svg_vm, layers, focus, animate), unsafe_allow_html=True)
                st.caption("Hover any object for its evidence tooltip · white marching-ants = focused object · "
                           "amber arcs = door swings · magenta pulsing = unclassified opening.")
            elif view == "Original scan":
                st.image(vm["original"], caption=f"Raw synthetic scan · sha {sha256_bytes(vm['original'].tobytes())[:12]}…",
                         use_container_width=True)
            else:
                st.image(vm["conf_map"], caption="Per-object confidence heat (viridis: dark=low, yellow=high). "
                                                 "Walls fixed at 0.95.", use_container_width=True)
            if vm["deskew"]:
                st.caption(f"📐 Deskew applied: {vm['deskew']:+.2f}° — detection & OCR ran on the corrected frame.")
        with c2:
            st.markdown('<div class="bl-card"><h4>FOCUS & EVIDENCE</h4></div>', unsafe_allow_html=True)
            auto = next((g["id"] for g in vm["gaps"] if g["needs_review"]),
                        vm["rooms"][0]["id"] if vm["rooms"] else "(auto)")
            focus = st.selectbox("Focus object", focus_opts, key="k_focus",
                                 index=focus_opts.index(auto) if auto in focus_opts else 0,
                                 help="Select any detection or room to inspect its evidence and correct it.")
            g = next((g for g in vm["gaps"] if g["id"] == focus), None)
            r = next((r for r in vm["rooms"] if r["id"] == focus), None)
            allowed = can(role, "correct")
            if g:
                gw = g["b"] - g["a"]
                size_txt = f"{gw} px" + (f" = {gw * s:.2f} m" if s else " (uncalibrated)")
                st.markdown(
                    f'<div class="bl-card"><h4>{esc(g["id"])} · {esc(g["kind"]).upper()}'
                    f'{" · MANUAL ✓" if g["manual"] else ""}</h4>'
                    f'<div class="bl-ev">confidence <b>{g["conf"]:.2f}</b>{conf_bar(g["conf"])}<br>'
                    f'gap width <b>{size_txt}</b><br>orientation <b>{esc(g["orient"])}</b> · '
                    f'swing side <b>{g["side"]:+d}</b> · hinge <b>{esc(g["hinge"])}</b><br>'
                    f'coverage <b>{g["features"]["coverage"]}</b> · parallel lines <b>{g["features"]["n_lines"]}</b> · '
                    f'arc ratio <b>{g["features"]["arc_ratio"]}</b><br><br><b>Rules fired:</b><br>'
                    + "<br>".join("→ " + esc(x) for x in g["rules"]) +
                    f'<br><br>pipeline v{esc(vm["version"])} · run {esc(vm["run_id"])}</div></div>',
                    unsafe_allow_html=True)
                nk = st.radio("Reclassify as", ["door", "window", "opening", "wall"],
                              index=["door", "window", "opening", "wall"].index(g["kind"]),
                              horizontal=True, help="'wall' seals the gap solid in 2D/3D.")
                if st.button(f"🛠 Apply correction to {g['id']}", disabled=not allowed,
                             help=None if allowed else "Viewer role cannot edit — switch to Analyst."):
                    try:
                        guard_correct(role)
                        st.session_state["corrections"].append(
                            {"type": "gap", "id": g["id"], "kind": nk, "role": role})
                        audit_append(st.session_state["audit"], "manual_correction",
                                     f"{g['id']} → {nk}", role)
                        st.toast(f"{g['id']} reclassified as {nk} — 2D/3D & measurements updated.", icon="🛠")
                        st.rerun()
                    except GuardError as e:
                        st.error(str(e))
            elif r:
                area, un = measurement_value(r["area_px"], s, "m2" if s else "px")
                conn = [f'{e["via"]}: {e["a"]} ↔ {e["b"]}' for e in vm["edges"]
                        if r["id"] in (e["a"], e["b"])]
                st.markdown(
                    f'<div class="bl-card"><h4>{esc(r["id"])} · {esc(r["name"])}</h4>'
                    f'<div class="bl-ev">area <b>{area:,.2f} {un}</b> · confidence <b>{r["conf"]:.2f}</b>'
                    f'{conf_bar(r["conf"])}<br>label source <b>{esc(r["label_source"])}</b> · '
                    f'doors <b>{len(r["doors"])}</b> · windows <b>{len(r["windows"])}</b><br>'
                    f'adjacency: <b>{esc("; ".join(conn) or "—")}</b></div></div>', unsafe_allow_html=True)
                nn = st.text_input("Rename room label", value=r["name"],
                                   help="Manual label override — propagates to tables, 2D and 3D.")
                if st.button(f"🛠 Apply label to {r['id']}", disabled=not allowed):
                    try:
                        guard_correct(role)
                        st.session_state["corrections"].append(
                            {"type": "room", "id": r["id"], "name": nn.strip().upper()[:20] or r["name"],
                             "role": role})
                        audit_append(st.session_state["audit"], "manual_label", f'{r["id"]} → {nn}', role)
                        st.toast(f'{r["id"]} label updated.', icon="🏷")
                        st.rerun()
                    except GuardError as e:
                        st.error(str(e))
            hist = st.session_state["corrections"]
            if hist:
                st.caption("Correction history: " + " · ".join(
                    f'{c["type"]}:{c.get("id","scale")}' for c in hist[-5:]))
                if st.button("↩ Undo last correction", disabled=not allowed):
                    c = st.session_state["corrections"].pop()
                    audit_append(st.session_state["audit"], "undo", json.dumps(c, default=str), role)
                    st.toast("Correction undone.", icon="↩")
                    st.rerun()
            with st.expander("🧾 Stage evidence (JSON)"):
                st.json(vm["stages"])

    # ================= 3D =================
    with tab2:
        cc = st.columns([1, 3])
        cam = cc[0].radio("Camera", list(CAM_EYES.keys()), key="k_cam", horizontal=False,
                          help="Presets re-aim the camera; drag to orbit freely, wheel to zoom.")
        cc[1].markdown(
            '<div class="bl-card"><h4>EXTRUDED SPACE — LIVE FROM DETECTIONS</h4>'
            '<div class="bl-ev">Drag to orbit · wheel to zoom · ▶ Orbit 360° plays a turntable simulation. '
            'Door gaps are cut from walls, amber floor arcs show swings, green translucent panes are windows, '
            'magenta dashed frames are unclassified openings. Fix the opening in the Inspector and watch it '
            'become a real door here. Wall height & ghosting are live in the sidebar.</div></div>',
            unsafe_allow_html=True)
        fig = build_3d(vm, st.session_state["k_height"], st.session_state["k_wop"],
                       st.session_state["k_labels3d"], cam)
        st.plotly_chart(fig, use_container_width=True, config=PLOT_CFG)
        if s is None:
            banner("warn", "Scene axes are in <b>pixels</b> — no calibration (Rule 2). Calibrate in Measurements "
                           "for a metric walkthrough.")
        st.caption(f"Scene: {len(vm['walls'])} wall runs · {len(vm['rooms'])} floors · "
                   f"{sum(1 for g in vm['gaps'] if g['kind']=='door')} door swings · "
                   f"height {st.session_state['k_height']:.1f} {'m' if s else '(relative)'} · "
                   "chart toolbar ⤓ exports PNG.")

    # ================= MEASUREMENTS =================
    with tab3:
        if s is None:
            banner("warn", esc(RULE2_MSG))
        df = pd.DataFrame([{k: v for k, v in row.items() if not k.startswith("_")}
                           for row in vm["measure_rows"]])
        st.dataframe(df, hide_index=True, use_container_width=True, height=260,
                     column_config={"Confidence": st.column_config.ProgressColumn(
                         min_value=0.0, max_value=1.0, format="%.2f")})
        st.caption("Click any column header to sort · ± propagates scale + boundary uncertainty · "
                   "PASS requires confidence ≥ abstain threshold and relative uncertainty ≤ 8%.")
        mc1, mc2 = st.columns([1.2, 1])
        with mc1:
            f = chart_fig(f"Room areas ({vm['totals']['unit']}) — estimated, not construction-ready")
            f.add_trace(go.Bar(x=df["Room"], y=df["Area"], marker_color=PALETTE[:len(df)],
                               error_y=dict(type="data", array=df["±"], color="#8FA6C4"),
                               text=[f"{v:,.1f}" for v in df["Area"]], textposition="outside"))
            f.update_layout(showlegend=False, yaxis_title=vm["totals"]["unit"])
            st.plotly_chart(f, use_container_width=True, config=PLOT_CFG)
        with mc2:
            st.markdown('<div class="bl-card"><h4>SCALE CALIBRATION (RULE 2 GATE)</h4></div>',
                        unsafe_allow_html=True)
            src = vm["scale"].get("source") or "none"
            cur = f'{s:.4f} m/px' if s else '— (locked)'
            unc = f'{vm["scale"]["rel_unc"]*100:.1f}%' if vm["scale"].get("rel_unc") else "—"
            st.markdown(f'<div class="bl-ev">current: <b>{cur}</b> · source <b>{esc(src)}</b> · '
                        f'rel. uncertainty <b>{unc}</b></div>', unsafe_allow_html=True)
            st.number_input("Manual m/px", 0.001, 0.10, key="k_manual", step=0.0005, format="%.4f",
                            help="Enter a known metres-per-pixel value (e.g. from a measured wall).")
            cal_ok = can(role, "calibrate")
            b1, b2 = st.columns(2)
            if b1.button("📐 Apply manual scale", disabled=not cal_ok):
                try:
                    guard_correct(role)
                    st.session_state["corrections"].append(
                        {"type": "scale", "m_per_px": float(st.session_state["k_manual"]),
                         "rel_unc": 0.005, "source": "manual (verified)", "role": role})
                    audit_append(st.session_state["audit"], "calibration",
                                 f'manual {st.session_state["k_manual"]:.4f} m/px', role)
                    st.toast("Manual scale applied — metric areas unlocked.", icon="📐")
                    st.rerun()
                except GuardError as e:
                    st.error(str(e))
            if b2.button("🚪 Assume 0.90 m door", disabled=not cal_ok,
                         help="Estimates scale from the median detected door gap. Coarse: ~±12%."):
                try:
                    guard_correct(role)
                    widths = [g["b"] - g["a"] for g in vm["gaps"] if g["kind"] == "door"]
                    if not widths:
                        raise GuardError("No detected doors to use as a reference — classify a door first.")
                    est = 0.90 / float(np.median(widths))
                    st.session_state["corrections"].append(
                        {"type": "scale", "m_per_px": est, "rel_unc": 0.12,
                         "source": "door-prior (estimated ±12%)", "role": role})
                    audit_append(st.session_state["audit"], "calibration", f"door-prior {est:.4f} m/px", role)
                    st.toast(f"Door-prior scale ≈ {est:.4f} m/px (estimated, ±12%).", icon="🚪")
                    st.rerun()
                except GuardError as e:
                    st.error(str(e))
        d1, d2 = st.columns(2)
        csv = df.to_csv(index=False).encode()
        d1.download_button("⬇ Measurements CSV", csv, f"blueprintlens_{vm['run_id']}.csv", "text/csv")
        d2.download_button("⬇ Full result JSON",
                           json.dumps(build_report(vm), indent=2, default=str).encode(),
                           f"blueprintlens_{vm['run_id']}.json", "application/json")

    # ================= BATCH & EVAL =================
    with tab4:
        batch = st.session_state["batch"]
        if not batch:
            st.markdown('<div class="bl-empty"><div class="big">📊</div>Batch not warm yet.</div>',
                        unsafe_allow_html=True)
            if st.button("Run batch (10 drawings)"):
                st.session_state["batch"] = [eval_sample(sc, sd, p) for sc, sd in BATCH_PLAN]
                st.rerun()
        else:
            if st.button("🔄 Re-run batch with current sidebar parameters"):
                with st.spinner("Re-evaluating 10 drawings…"):
                    st.session_state["batch"] = [eval_sample(sc, sd, p) for sc, sd in BATCH_PLAN]
                st.rerun()
            bdf = pd.DataFrame([{k: v for k, v in b.items() if k != "gaps"} for b in batch])
            normal = bdf[bdf["scenario"].isin(["normal", "demo"])]
            iou_m = float(normal["iou"].mean())
            lab_m = float(normal["label_acc"].mean())
            area_m = float(normal["area_err"].dropna().mean())
            ci = bootstrap_ci(list(normal["iou"]))
            checks = [("Room IoU ≥ 0.85", iou_m >= 0.85, f"{iou_m:.3f} (95% CI {ci[0]}–{ci[1]})"),
                      ("Label OCR ≥ 0.90", lab_m >= 0.90, f"{lab_m:.3f}"),
                      ("Area error ≤ 5%", area_m <= 5.0, f"{area_m:.2f}%")]
            chips = " ".join(f'<span class="bl-chip {"ok" if ok else "err"}">{"PASS" if ok else "FAIL"} · '
                             f'{esc(n)} · {esc(v)}</span>' for n, ok, v in checks)
            all_ok = all(ok for _, ok, _ in checks)
            st.markdown(f'<div style="margin:6px 0 10px">{chips}</div>', unsafe_allow_html=True)
            banner("ok" if all_ok else "warn",
                   f"<b>EVALUATION {'PASS — all thresholds met on the normal split' if all_ok else 'REVIEW — a threshold is missed'}</b> "
                   f"· locked synthetic split · bootstrap 95% CI · naive one-room baseline IoU = {naive_iou():.3f} "
                   f"→ lift <b>+{iou_m - naive_iou():.3f}</b>.")
            st.dataframe(bdf, hide_index=True, use_container_width=True, height=250)
            g1, g2 = st.columns(2)
            with g1:
                f = chart_fig("Mean confidence by sample (control chart)")
                mu, sd_ = float(bdf["conf"].mean()), float(bdf["conf"].std() or 0.01)
                f.add_trace(go.Scatter(x=bdf["sample"], y=bdf["conf"], mode="lines+markers+text",
                                       text=[f"{v:.2f}" for v in bdf["conf"]], textposition="top center",
                                       line=dict(color="#22D3EE", width=2), marker=dict(size=8)))
                f.add_hline(y=mu, line_dash="dot", line_color="#4ADE80", annotation_text=f"μ={mu:.2f}")
                f.add_hline(y=min(1, mu + 3 * sd_), line_dash="dash", line_color="#F59E0B", annotation_text="UCL")
                f.add_hline(y=max(0, mu - 3 * sd_), line_dash="dash", line_color="#F59E0B", annotation_text="LCL")
                f.update_layout(showlegend=False, xaxis_tickangle=-35)
                st.plotly_chart(f, use_container_width=True, config=PLOT_CFG)
            with g2:
                f = chart_fig("Room IoU by scenario (degradation & edge cases)")
                f.add_trace(go.Bar(x=bdf["sample"], y=bdf["iou"],
                                   marker_color=[PALETTE[i % 8] for i in range(len(bdf))],
                                   text=[f"{v:.2f}" for v in bdf["iou"]], textposition="outside"))
                f.add_hline(y=0.85, line_dash="dash", line_color="#F87171", annotation_text="target 0.85")
                f.update_layout(showlegend=False, xaxis_tickangle=-35, yaxis_range=[0, 1.1])
                st.plotly_chart(f, use_container_width=True, config=PLOT_CFG)
            g3, g4 = st.columns(2)
            with g3:
                recs = [gr for b in batch for gr in b["gaps"]]
                thrs = [0.40, 0.50, 0.55, 0.65, 0.75]
                cov, acc = [], []
                for t_ in thrs:
                    accpt = [gr for gr in recs if gr["conf"] >= t_]
                    cov.append(len(accpt) / max(len(recs), 1))
                    acc.append(float(np.mean([gr["correct"] for gr in accpt])) if accpt else 0.0)
                f = chart_fig("Coverage vs accuracy (abstain threshold)")
                f.add_trace(go.Scatter(x=thrs, y=cov, name="coverage", mode="lines+markers",
                                       line=dict(color="#38BDF8")))
                f.add_trace(go.Scatter(x=thrs, y=acc, name="accuracy", mode="lines+markers",
                                       line=dict(color="#4ADE80")))
                f.update_layout(xaxis_title="confidence threshold", yaxis_range=[0, 1.05])
                st.plotly_chart(f, use_container_width=True, config=PLOT_CFG)
            with g4:
                f = chart_fig("Area error % per sample (target ≤ 5%)")
                sub = bdf.dropna(subset=["area_err"])
                f.add_trace(go.Bar(x=sub["sample"], y=sub["area_err"], marker_color="#F59E0B",
                                   text=[f"{v:.1f}%" for v in sub["area_err"]], textposition="outside"))
                f.add_hline(y=5.0, line_dash="dash", line_color="#F87171")
                f.update_layout(showlegend=False, xaxis_tickangle=-35)
                st.plotly_chart(f, use_container_width=True, config=PLOT_CFG)
            st.download_button("⬇ Batch metrics CSV", bdf.to_csv(index=False).encode(),
                               "blueprintlens_batch.csv", "text/csv")
            ac1, ac2 = st.columns(2)
            with ac1:
                st.markdown("**Ablation — L1 rules vs L2 learned × lighting normalization**")
                if st.button("🧪 Run ablation (6 samples × 4 combos)"):
                    with st.spinner("Running 24 pipeline evaluations…"):
                        st.session_state["ablation"] = [
                            abl_combo(p, le, li) for le in (False, True) for li in (False, True)]
                if st.session_state.get("ablation"):
                    adf = pd.DataFrame(st.session_state["ablation"])
                    adf["combo"] = adf.apply(lambda r: ("L2 learned" if r["learned"] else "L1 rules")
                                             + ("" if r["light"] else " · no light-norm"), axis=1)
                    adf["lift vs naive"] = (adf["iou"] - naive_iou()).round(3)
                    st.dataframe(adf[["combo", "iou", "label", "area", "lift vs naive"]],
                                 hide_index=True, use_container_width=True)
                    best = adf.loc[adf["iou"].idxmax(), "combo"]
                    st.caption(f"Best combo on this split: **{best}**. Lighting normalization matters most on "
                               "the noisy/faded samples; the learned refiner mainly rescues ambiguous openings.")
            with ac2:
                st.markdown("**Robustness sweep — Gaussian noise σ on a clean plan**")
                if st.button("🌪 Run noise sweep (σ = 0…30)"):
                    with st.spinner("Injecting noise and re-running…"):
                        st.session_state["robust"] = robust_sweep(p)
                if st.session_state.get("robust"):
                    rdf = pd.DataFrame(st.session_state["robust"])
                    f = chart_fig("Degradation curve vs noise", 260)
                    f.add_trace(go.Scatter(x=rdf["sigma"], y=rdf["iou"], name="Room IoU",
                                           mode="lines+markers", line=dict(color="#38BDF8")))
                    f.add_trace(go.Scatter(x=rdf["sigma"], y=rdf["label_acc"], name="Label acc",
                                           mode="lines+markers", line=dict(color="#4ADE80")))
                    f.update_layout(xaxis_title="noise σ", yaxis_range=[0, 1.05])
                    st.plotly_chart(f, use_container_width=True, config=PLOT_CFG)
            with st.expander("🔬 Error analysis — worst samples & causes"):
                worst = bdf.sort_values("iou").head(10)
                causes = {"skew": ("residual deskew (<0.3°)", "energy-refined rotation; acceptable"),
                          "dashed": ("dash bridge parameter", "raise Dash bridge; warning is emitted"),
                          "noisy": ("threshold speckle + JPEG artifacts", "denoise passes=2 + lighting norm"),
                          "faded": ("low ink contrast", "adaptive C lower / lighting norm"),
                          "no_scale": ("calibration absent (expected)", "manual scale or door prior"),
                          "demo": ("missing door symbol (planted defect)", "manual reclassification workflow"),
                          "normal": ("boundary rasterization", "±1 px boundary uncertainty modeled")}
                rows = [{"sample": r_["sample"], "IoU": r_["iou"], "area err %": r_["area_err"],
                         "cause": causes.get(r_["scenario"], ("unknown", "inspect"))[0],
                         "fix / limitation": causes.get(r_["scenario"], ("—", "—"))[1]}
                        for _, r_ in worst.iterrows()]
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    # ================= REPORTS & AUDIT =================
    with tab5:
        rc1, rc2 = st.columns([1.1, 1])
        with rc1:
            st.markdown('<div class="bl-card"><h4>APPROVAL GATE (RULE 3)</h4>'
                        '<div class="bl-ev">Outputs are <b>ESTIMATED</b> until a human attests review and an '
                        'Approver stamps them <b>VERIFIED</b>. The construction disclaimer (Rule 1) stays on '
                        'every export regardless.</div></div>', unsafe_allow_html=True)
            st.checkbox("I have visually reviewed every room, opening and measurement.", key="k_reviewed")
            ap_ok = can(role, "approve")
            if st.button("🖋 Approve & stamp VERIFIED", disabled=not ap_ok,
                         help=None if ap_ok else "Approver or Admin role required."):
                try:
                    guard_approve(role, st.session_state["k_reviewed"])
                    st.session_state["approved"] = True
                    audit_append(st.session_state["audit"], "approval",
                                 f"run={vm['run_id']} reviewed=True corrections={len(st.session_state['corrections'])}",
                                 role)
                    st.toast("Approved — outputs stamped VERIFIED (human-reviewed).", icon="🖋")
                    st.rerun()
                except GuardError as e:
                    st.error(str(e))
            if vm["approved"] and st.button("↩ Revoke approval"):
                st.session_state["approved"] = False
                audit_append(st.session_state["audit"], "revoke_approval", vm["run_id"], role)
                st.rerun()
            st.markdown("**Exports** (every file carries the Rule 1 stamp):")
            e1, e2, e3 = st.columns(3)
            e1.download_button("⬇ CSV", pd.DataFrame(
                [{k: v for k, v in row.items() if not k.startswith("_")} for row in vm["measure_rows"]]
            ).to_csv(index=False).encode(), f"report_{vm['run_id']}.csv", "text/csv")
            e2.download_button("⬇ JSON", json.dumps(build_report(vm), indent=2, default=str).encode(),
                               f"report_{vm['run_id']}.json", "application/json")
            e3.download_button("⬇ Printable HTML", build_html_report(vm).encode(),
                               f"report_{vm['run_id']}.html", "text/html")
            st.caption("HTML report is print-ready: open it and Ctrl+P → Save as PDF (keeps the app dependency-light "
                       "and fully offline). Every plotly chart also exports PNG from its toolbar.")
            with st.expander("📄 Report preview"):
                rep = build_report(vm)
                st.markdown(f"**Verdict:** {rep['verdict']} · **Data:** {rep['data_label']} · "
                            f"**Run:** {rep['run_id']} · **v**{rep['pipeline_version']}")
                st.markdown(f"> {DISCLAIMER}")
                st.json({"totals": rep["totals"], "scale": rep["scale"],
                         "detections": len(rep["detections"]), "limitations": rep["limitations"]})
        with rc2:
            st.markdown('<div class="bl-card"><h4>APPEND-ONLY AUDIT — HASH CHAIN</h4></div>',
                        unsafe_allow_html=True)
            chain = st.session_state["audit"]
            shown = chain
            if st.session_state.get("tampered"):
                shown = copy.deepcopy(chain)
                if shown:
                    shown[len(shown) // 2]["detail"] += " [TAMPERED]"
            adf = pd.DataFrame([{ "seq": e["seq"], "ts": e["ts"], "role": e["role"],
                                  "action": e["action"], "detail": e["detail"][:60],
                                  "hash": e["hash"][:12] + "…"} for e in shown])
            st.dataframe(adf, hide_index=True, use_container_width=True, height=220)
            v1, v2, v3 = st.columns(3)
            if v1.button("🔗 Verify chain"):
                ok, bad = audit_verify(shown)
                if ok:
                    st.toast(f"Chain intact — {len(shown)} entries verified.", icon="🔗")
                    banner("ok", f"Hash chain verified: {len(shown)} entries, no tampering.")
                else:
                    banner("err", f"<b>TAMPER DETECTED</b> at entry #{bad}. The chain refuses verification.")
            if v2.button("🧨 Simulate tamper", disabled=not can(role, "tamper"),
                         help="Admin demo: mutates a copy of one entry so Verify visibly fails."):
                st.session_state["tampered"] = True
                st.toast("One audit entry mutated (demo copy). Now press Verify.", icon="🧨")
                st.rerun()
            if v3.button("🩹 Restore", disabled=not st.session_state.get("tampered", False)):
                st.session_state["tampered"] = False
                st.rerun()
            st.download_button("⬇ Audit chain JSON", json.dumps(chain, indent=2).encode(),
                               "audit_chain.json", "application/json")
        st.divider()
        sc1, sc2 = st.columns([1, 1])
        with sc1:
            st.markdown("**🧪 System self-check** — safety-rule bypass attempts, determinism, idempotence, "
                        "OCR sanity, latency budget. Runs live against this session.")
            if st.button("Run 10 self-checks"):
                with st.spinner("Executing checks (includes two fresh pipeline runs)…"):
                    st.session_state["selfchecks"] = run_selfchecks(vm, img, p)
            if st.session_state.get("selfchecks"):
                scdf = pd.DataFrame(st.session_state["selfchecks"])
                npass = int((scdf["Result"] == "PASS").sum())
                banner("ok" if npass == len(scdf) else "err",
                       f"<b>{npass}/{len(scdf)} checks passed.</b>")
                st.dataframe(scdf, hide_index=True, use_container_width=True)
        with sc2:
            with st.expander("📜 Decisions (safest-simple choices, recorded)"):
                st.markdown(
                    "- **Offline OCR** via drafting-font template matching + lexicon snap — no Tesseract binary "
                    "needed on a fresh Windows box; real scans need a production OCR engine.\n"
                    "- **Printable HTML report** instead of a PDF dependency — Ctrl+P → PDF, zero extra libs.\n"
                    "- **Learned Level 2** is a seeded numpy softmax refiner (real training, <1 s CPU) with "
                    "automatic Level 1 fallback and a visible notice.\n"
                    "- **Grayscale pipeline** — architectural linework is monochrome; halves memory and complexity.\n"
                    "- **Audit lives in-session** with export — single-file prototype, no hidden disk writes.\n"
                    "- **Door-prior scale** is explicitly ESTIMATED ±12%, never silently treated as verified.\n"
                    "- **Plotly 6 compatibility** — scene-axis titles use `title={text, font}` (not the removed "
                    "`titlefont`); all stage arrays size from the actual image, so uploads of any aspect work.")
            with st.expander("⚠️ Limitations & responsible use"):
                st.markdown(
                    "- Validation is **synthetic only**; a domain-gap study (real scans, blur, JPEG, lighting) "
                    "is required before any accuracy claim.\n"
                    "- Axis-aligned plans; curved/oblique walls and multi-floor sheets are out of scope.\n"
                    "- Areas are **estimates with propagated uncertainty** — never construction, permitting, "
                    "costing or life-safety inputs.\n"
                    "- No personal or proprietary data is used or stored; uploads are validated, size-limited, "
                    "sanitized and never executed.\n"
                    "- Human oversight: Analyst corrections → Approver attestation → hash-chained audit.")
            if st.session_state.get("model_fallback"):
                banner("warn", esc(st.session_state["model_fallback"]))
            reg = get_refiner()
            if reg:
                st.caption(f"Model registry · {reg['registry']['name']} v{reg['registry']['version']} · "
                           f"checksum {reg['checksum']} · {reg['registry']['training']}")
            with st.expander("🪵 Run log (JSON lines, redacted)"):
                st.code("\n".join(json.dumps(x, default=str) for x in st.session_state["runlog"][-30:])
                        or "no events yet", language="json")

    st.markdown(
        f'<div class="bl-foot">BLUEPRINTLENS AI v{PIPELINE_VERSION} · run {esc(vm["run_id"])} · '
        f'synthetic data · no network · no keys · CPU only · {esc(DISCLAIMER)}</div>',
        unsafe_allow_html=True)


if __name__ == "__main__":
    main()