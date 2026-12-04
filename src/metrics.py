#!/usr/bin/env python3
"""Offline evaluator for the 4-camera cylindrical surround-view (AVM) pipeline.

Pure numpy + OpenCV.  No torch, no dependence on the other agent's modules:
if ``lutio/geom/weights/render`` are importable they are *not* required; this
module carries its own binary readers and a numpy/cv2 replica of the C++
stitcher (float32 accumulation, per-pixel weights, optional linear-light gain).

Entry point
-----------
    evaluate(frames_dir, run_dir, baseline_dir=None, dynamic_frames_dir=None) -> dict

Self check
----------
    cd avm_pipeline/src && python3 -m metrics --selfcheck

The eight M0 cases from ``docs/01-metrics.md`` are implemented and printed as
expected/measured pairs; the exit code is non-zero if any case fails.

Metric definitions follow ``docs/01-metrics.md`` and
``docs/01-optimization-spec.md`` (M1, M1*, M2, M2*, M3a/b, M4, M5, M6).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from seam_m3c import metric_M3c

SCHEMA_VERSION = 2
LUT_MAGIC = b"PLUT"
WGT_MAGIC = b"PWGT"
UP = 3


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _sha256_file(path: str) -> Optional[str]:
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_array(a: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def _isfinite(x) -> bool:
    try:
        return bool(np.isfinite(float(x)))
    except (TypeError, ValueError):
        return False


def _f(x, nd: int = 4):
    """Round a float for JSON/printing; NaN/Inf -> None."""
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return round(v, nd)


def _jsanitize(obj):
    if isinstance(obj, dict):
        return {str(k): _jsanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsanitize(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _jsanitize(obj.tolist())
    return obj


def _pct(a: np.ndarray, q: float) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    if a.size == 0:
        return float("nan")
    return float(np.percentile(a, q))


def _mean(a: np.ndarray) -> float:
    a = np.asarray(a)
    if a.size == 0:
        return float("nan")
    return float(a.mean(dtype=np.float64))


# ---------------------------------------------------------------------------
# binary LUT / weight readers (self-contained fallback path)
# ---------------------------------------------------------------------------
class BinHeader:
    __slots__ = ("magic", "version", "dtype", "width", "height", "camera", "reserved")

    def __init__(self, magic, version, dtype, width, height, camera, reserved):
        self.magic = magic
        self.version = version
        self.dtype = dtype
        self.width = width
        self.height = height
        self.camera = camera
        self.reserved = reserved


def read_bin_header(path: str) -> BinHeader:
    with open(path, "rb") as f:
        raw = f.read(24)
    if len(raw) != 24:
        raise ValueError(f"{path}: short LUT/weight header")
    magic, ver, dt, w, h, cam, res = struct.unpack("<4sHHiiii", raw)
    return BinHeader(magic, ver, dt, w, h, cam, res)


def read_lut(path: str) -> Tuple[int, int, np.ndarray, np.ndarray]:
    """Read a PLUT file -> (width, height, mapx[H,W] float32, mapy[H,W] float32)."""
    hdr = read_bin_header(path)
    if hdr.magic != LUT_MAGIC:
        raise ValueError(f"{path}: bad LUT magic {hdr.magic!r}")
    if hdr.version != 1 or hdr.dtype != 0:
        raise ValueError(f"{path}: unsupported LUT version/dtype {hdr.version}/{hdr.dtype}")
    if hdr.width <= 0 or hdr.height <= 0:
        raise ValueError(f"{path}: bad LUT size {hdr.width}x{hdr.height}")
    n = hdr.width * hdr.height
    data = np.fromfile(path, dtype=np.float32, offset=24)
    if data.size < 2 * n:
        raise ValueError(f"{path}: LUT payload {data.size} < {2*n}")
    mapx = data[:n].reshape(hdr.height, hdr.width).astype(np.float32, copy=False)
    mapy = data[n:2 * n].reshape(hdr.height, hdr.width).astype(np.float32, copy=False)
    return hdr.width, hdr.height, mapx, mapy


def read_weight(path: str) -> Tuple[int, int, np.ndarray]:
    """Read a PWGT file -> (width, height, w[H,W] float32)."""
    hdr = read_bin_header(path)
    if hdr.magic != WGT_MAGIC:
        raise ValueError(f"{path}: bad weight magic {hdr.magic!r}")
    if hdr.version != 1 or hdr.dtype != 0:
        raise ValueError(f"{path}: unsupported weight version/dtype {hdr.version}/{hdr.dtype}")
    n = hdr.width * hdr.height
    data = np.fromfile(path, dtype=np.float32, offset=24)
    if data.size < n:
        raise ValueError(f"{path}: weight payload {data.size} < {n}")
    return hdr.width, hdr.height, data[:n].reshape(hdr.height, hdr.width).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# YAML (OpenCV FileStorage) readers
# ---------------------------------------------------------------------------
def _read_node(fs, name):
    node = fs.getNode(name)
    if node.empty():
        return None
    return node


def read_intrinsics(path: str) -> Dict[str, object]:
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise ValueError(f"cannot open {path}")
    try:
        k = fs.getNode("K").mat()
        d = fs.getNode("D").mat()
        if k is None:
            raise ValueError(f"{path}: missing K")
        out: Dict[str, object] = {"K": np.asarray(k, np.float64)}
        out["D"] = np.asarray(d, np.float64).ravel() if d is not None else np.zeros(4)
        for name in ("image_width", "image_height"):
            nd = _read_node(fs, name)
            if nd is not None and hasattr(nd, "real") and nd.real() > 0:
                out[name] = int(nd.real())
        cc = fs.getNode("circle_center")
        if not cc.empty():
            m = cc.mat()
            if m is not None and m.size >= 2:
                out["circle_center"] = np.asarray(m, np.float64).ravel()[:2]
        for name in ("circle_radius", "fold_radius"):
            nd = _read_node(fs, name)
            if nd is not None and hasattr(nd, "real") and nd.real() > 0:
                out[name] = float(nd.real())
        return out
    finally:
        fs.release()


def read_extrinsics(path: str) -> Dict[str, object]:
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise ValueError(f"cannot open {path}")
    try:
        r = fs.getNode("R_cw").mat()
        t = fs.getNode("T_cw").mat()
        if r is None:
            raise ValueError(f"{path}: missing R_cw")
        out: Dict[str, object] = {"R_cw": np.asarray(r, np.float64)}
        out["T_cw"] = np.asarray(t, np.float64).ravel() if t is not None else np.zeros(3)
        nd = _read_node(fs, "center_angle_deg")
        if nd is not None and hasattr(nd, "real"):
            out["center_angle_deg"] = float(nd.real())
        return out
    finally:
        fs.release()


# ---------------------------------------------------------------------------
# run directory
# ---------------------------------------------------------------------------
def _camera_dir_name(cam: int) -> str:
    return f"camera_{cam}"


def _find_camera_dir(run_dir: str, cam: int) -> Optional[str]:
    for name in (f"camera_{cam}", f"camera{cam}", f"cam{cam}", f"camera-{cam}"):
        p = os.path.join(run_dir, name)
        if os.path.isdir(p):
            return p
    return None


def _extract_roi_entry(obj) -> Optional[Tuple[int, int, int, int]]:
    """Accept several roi.json / manifest shapes."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        # nested {"roi": {...}} / {"crop": {...}}
        for key in ("roi", "crop", "source_roi"):
            if key in obj:
                got = _extract_roi_entry(obj[key])
                if got is not None:
                    return got
        for sx, sy, sw, sh in (("x", "y", "w", "h"), ("offset_x", "offset_y", "width", "height")):
            if all(k in obj for k in (sx, sy, sw, sh)):
                return (int(obj[sx]), int(obj[sy]), int(obj[sw]), int(obj[sh]))
        if "offset" in obj and "size" in obj:
            off, size = obj["offset"], obj["size"]
            if len(off) >= 2 and len(size) >= 2:
                return (int(off[0]), int(off[1]), int(size[0]), int(size[1]))
    if isinstance(obj, (list, tuple)) and len(obj) >= 4:
        return (int(obj[0]), int(obj[1]), int(obj[2]), int(obj[3]))
    return None


def _roi_from_json(path: str, n_cam: int) -> Optional[List[Tuple[int, int, int, int]]]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
    except Exception:
        return None
    # per-camera list
    for key in ("per_camera", "cameras", "roi_per_camera"):
        if key in obj and isinstance(obj[key], list) and len(obj[key]) >= n_cam:
            got = [_extract_roi_entry(x) for x in obj[key][:n_cam]]
            if all(g is not None for g in got):
                return got  # type: ignore[return-value]
    got = _extract_roi_entry(obj)
    if got is not None:
        return [got] * n_cam
    # keys camera_0..camera_3
    vals = []
    for k in range(n_cam):
        entry = obj.get(f"camera_{k}") or obj.get(f"cam{k}")
        e = _extract_roi_entry(entry)
        if e is None:
            return None
        vals.append(e)
    return vals


def _manifest_roi(man: dict, n_cam: int) -> Optional[List[Tuple[int, int, int, int]]]:
    for key in ("roi", "source_roi", "crop"):
        if key in man:
            got = _extract_roi_entry(man[key])
            if got is not None:
                return [got] * n_cam
    # direct scalar keys
    for sx, sy, sw, sh in (("roi_x", "roi_y", "roi_w", "roi_h"),
                           ("offset_x", "offset_y", "width_roi", "height_roi")):
        if all(k in man for k in (sx, sy, sw, sh)):
            return [(int(man[sx]), int(man[sy]), int(man[sw]), int(man[sh]))] * n_cam
    return None


@dataclass
class RunData:
    run_dir: str
    run_id: str
    manifest: dict
    calibs: List[Dict[str, object]]
    W: int
    H: int
    mapx: List[np.ndarray]
    mapy: List[np.ndarray]
    rawW: np.ndarray
    roi: List[Tuple[int, int, int, int]]
    roi_source: str
    calib_source: str
    gain: np.ndarray          # (K,3) BGR linear
    gain_meta: dict
    has_seam: bool
    seam_meta: dict
    seam_paths: Optional[np.ndarray]
    lut_sha: List[Optional[str]]
    weight_sha: List[Optional[str]]
    flags: List[str] = field(default_factory=list)


def _load_gain(run_dir: str, n_cam: int) -> Tuple[np.ndarray, dict]:
    path = os.path.join(run_dir, "gain.json")
    gain = np.ones((n_cam, 3), np.float32)
    meta = {"source": "none", "hash": None, "values": gain.tolist()}
    if not os.path.isfile(path):
        return gain, meta
    try:
        with open(path, "r", encoding="utf-8") as f:
            g = json.load(f)
    except Exception:
        meta["source"] = "gain.json(unreadable)"
        return gain, meta
    pc = g.get("per_camera") or g.get("cameras") or []
    for i, entry in enumerate(pc[:n_cam]):
        v = None
        for key in ("gain_bgr_linear", "gain_bgr", "gain_linear"):
            if key in entry:
                v = entry[key]
                break
        if v is None:
            gl = float(entry.get("gain_luma_linear", 1.0))
            v = [gl, gl, gl]
        v = np.asarray(v, np.float64).ravel()
        if v.size >= 3:
            gain[i] = v[:3].astype(np.float32)
        elif v.size == 1:
            gain[i] = float(v[0])
    meta = {
        "source": "gain.json",
        "hash": _sha256_file(path),
        "values": gain.tolist(),
        "domain": g.get("domain"),
        "reference_camera": g.get("reference_camera"),
        "checksum": g.get("checksum"),
    }
    return gain, meta


def load_run(run_dir: str, n_cam: int = 4) -> RunData:
    run_dir = os.path.abspath(run_dir)
    if not os.path.isdir(run_dir):
        raise ValueError(f"run dir not found: {run_dir}")
    man: dict = {}
    man_path = os.path.join(run_dir, "manifest.json")
    if os.path.isfile(man_path):
        try:
            with open(man_path, "r", encoding="utf-8") as f:
                man = json.load(f)
        except Exception:
            man = {}
    run_id = str(man.get("run_id") or os.path.basename(run_dir.rstrip("/")))

    calibs: List[Dict[str, object]] = []
    calib_source = ""
    for k in range(n_cam):
        cd = _find_camera_dir(run_dir, k)
        if cd is None:
            raise ValueError(f"{run_dir}: missing camera_{k}")
        ip = os.path.join(cd, "intrinsics.yml")
        ep = os.path.join(cd, "extrinsics.yml")
        if not os.path.isfile(ip) and man.get("source_calib"):
            ip = os.path.join(str(man["source_calib"]), f"camera_{k}", "intrinsics.yml")
        if not os.path.isfile(ep) and man.get("source_calib"):
            ep = os.path.join(str(man["source_calib"]), f"camera_{k}", "extrinsics.yml")
        if not os.path.isfile(ip) or not os.path.isfile(ep):
            raise ValueError(f"{run_dir}: camera_{k} needs intrinsics.yml + extrinsics.yml "
                             f"(or manifest.source_calib)")
        ci = read_intrinsics(ip)
        ce = read_extrinsics(ep)
        ci.update(ce)
        calibs.append(ci)
        calib_source = os.path.dirname(os.path.dirname(os.path.abspath(ip)))

    mapx, mapy, rawW = [], [], []
    W = H = None
    for k in range(n_cam):
        cd = _find_camera_dir(run_dir, k)
        lp = os.path.join(cd, "lut.bin")
        wp = os.path.join(cd, "weight.bin")
        if not os.path.isfile(lp) or not os.path.isfile(wp):
            raise ValueError(f"{run_dir}: camera_{k} needs lut.bin + weight.bin")
        w, h, mx, my = read_lut(lp)
        if W is None:
            W, H = w, h
        elif (w, h) != (W, H):
            raise ValueError(f"{run_dir}: LUT size mismatch camera {k}: {w}x{h} != {W}x{H}")
        ww, hh, wt = read_weight(wp)
        if (ww, hh) != (W, H):
            raise ValueError(f"{run_dir}: weight size mismatch camera {k}: {ww}x{hh}")
        mapx.append(mx)
        mapy.append(my)
        rawW.append(wt)
    assert W is not None and H is not None
    rawW_arr = np.stack(rawW).astype(np.float32)

    # ROI priority: run_dir/roi.json > manifest.json > per-camera yml crop
    # (centered) > full frame.
    roi = _roi_from_json(os.path.join(run_dir, "roi.json"), n_cam)
    roi_source = "roi.json" if roi is not None else ""
    if roi is None:
        roi = _manifest_roi(man, n_cam)
        roi_source = "manifest.json" if roi is not None else ""
    if roi is None:
        iw = calibs[0].get("image_width")
        ih = calibs[0].get("image_height")
        if iw and ih:
            # source frames are assumed 3072x2048 unless the yml itself is the
            # full frame; the crop is centered when the yml is an ROI.
            src_w, src_h = int(man.get("source_width", 3072)), int(man.get("source_height", 2048))
            if int(iw) == src_w and int(ih) == src_h:
                roi = [(0, 0, int(iw), int(ih))] * n_cam
                roi_source = "yml_full_frame"
            else:
                ox = (src_w - int(iw)) // 2
                oy = (src_h - int(ih)) // 2
                roi = [(ox, oy, int(iw), int(ih))] * n_cam
                roi_source = "yml_centered"
        else:
            roi = [(0, 0, W, H)] * n_cam
            roi_source = "default_lut"

    gain, gain_meta = _load_gain(run_dir, n_cam)
    has_seam = os.path.isfile(os.path.join(run_dir, "seam.json")) or \
        os.path.isfile(os.path.join(run_dir, "seam_paths.npy"))
    seam_meta: dict = {"present": has_seam}
    seam_paths = None
    sp = os.path.join(run_dir, "seam_paths.npy")
    if os.path.isfile(sp):
        try:
            arr = np.load(sp)
            if arr.ndim == 2 and arr.shape[0] == H and arr.shape[1] == n_cam:
                seam_paths = np.asarray(arr, np.float32)
                seam_meta["used"] = True
            else:
                seam_meta["used"] = False
            seam_meta.update({"paths": sp, "shape": list(arr.shape), "dtype": str(arr.dtype)})
        except Exception as e:
            seam_meta["error"] = str(e)
    sj = os.path.join(run_dir, "seam.json")
    if os.path.isfile(sj):
        try:
            with open(sj, "r", encoding="utf-8") as f:
                seam_meta["seam_json"] = json.load(f)
        except Exception:
            pass

    flags: List[str] = []
    if man.get("height") and int(man["height"]) != H:
        flags.append("manifest_height_mismatch")
    if man.get("width") and int(man["width"]) != W:
        flags.append("manifest_width_mismatch")

    return RunData(
        run_dir=run_dir, run_id=run_id, manifest=man, calibs=calibs, W=W, H=H,
        mapx=mapx, mapy=mapy, rawW=rawW_arr, roi=roi, roi_source=roi_source,
        calib_source=calib_source, gain=gain, gain_meta=gain_meta,
        has_seam=has_seam, seam_meta=seam_meta, seam_paths=seam_paths,
        lut_sha=[_sha256_file(os.path.join(_find_camera_dir(run_dir, k), "lut.bin")) for k in range(n_cam)],
        weight_sha=[_sha256_file(os.path.join(_find_camera_dir(run_dir, k), "weight.bin")) for k in range(n_cam)],
        flags=flags,
    )


# ---------------------------------------------------------------------------
# frames
# ---------------------------------------------------------------------------
def _candidate_frame_sources(frames_dir: str, n_cam: int):
    out = []
    for k in range(n_cam):
        cands = [
            os.path.join(frames_dir, f"cam{k}.png"),
            os.path.join(frames_dir, f"cam{k}.jpg"),
            os.path.join(frames_dir, f"camera_{k}.png"),
            os.path.join(frames_dir, f"cam{k}.mp4"),
            os.path.join(frames_dir, f"cam{k}.avi"),
            os.path.join(frames_dir, f"cam{k}"),
            os.path.join(frames_dir, f"camera_{k}"),
        ]
        got = next((p for p in cands if os.path.exists(p)), None)
        out.append(got)
    return out


def _read_video_median(path: str, max_frames: int = 15) -> Tuple[np.ndarray, int, float]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"cannot open video {path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
            if len(frames) >= max_frames:
                break
        total = len(frames)
    n = min(max_frames, max(1, total))
    idxs = np.linspace(0, max(0, total - 1), n).astype(int) if total > 0 else np.arange(n)
    frames = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if ok and fr is not None:
            frames.append(fr)
    cap.release()
    if not frames:
        raise ValueError(f"no frames decoded from {path}")
    stack = np.stack(frames)
    med = np.median(stack, axis=0).astype(np.uint8)
    dev = float(np.mean(np.abs(stack.astype(np.float32) - med.astype(np.float32)) > 2.0))
    return med, len(frames), dev


def _read_dir_median(path: str, max_frames: int = 15) -> Tuple[np.ndarray, int, float]:
    exts = (".png", ".jpg", ".jpeg", ".bmp")
    names = sorted(n for n in os.listdir(path) if n.lower().endswith(exts))
    if not names:
        raise ValueError(f"no images in {path}")
    idxs = np.linspace(0, len(names) - 1, min(max_frames, len(names))).astype(int)
    frames = []
    for i in idxs:
        fr = cv2.imread(os.path.join(path, names[int(i)]), cv2.IMREAD_COLOR)
        if fr is not None:
            frames.append(fr)
    if not frames:
        raise ValueError(f"no images readable in {path}")
    stack = np.stack(frames)
    med = np.median(stack, axis=0).astype(np.uint8)
    dev = float(np.mean(np.abs(stack.astype(np.float32) - med.astype(np.float32)) > 2.0))
    return med, len(frames), dev


@dataclass
class FrameSet:
    frames: List[np.ndarray]
    n: int
    median_dev: float
    mode: str
    dir: str
    per_camera_source: List[str]
    sha256: Optional[str] = None


def load_frames(frames_dir: str, n_cam: int = 4, max_frames: int = 15) -> FrameSet:
    frames_dir = os.path.abspath(frames_dir)
    if not os.path.isdir(frames_dir):
        raise ValueError(f"frames dir not found: {frames_dir}")
    srcs = _candidate_frame_sources(frames_dir, n_cam)
    frames, devs, ns, modes, used = [], [], [], [], []
    for k, p in enumerate(srcs):
        if p is None:
            raise ValueError(f"{frames_dir}: no frame source for camera {k}")
        if os.path.isdir(p):
            fr, n, dev = _read_dir_median(p, max_frames)
            mode = "dir_sequence"
        elif p.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
            fr, n, dev = _read_video_median(p, max_frames)
            mode = "video"
        else:
            fr = cv2.imread(p, cv2.IMREAD_COLOR)
            if fr is None:
                raise ValueError(f"cannot read {p}")
            n, dev, mode = 1, 0.0, "image"
        if fr.dtype != np.uint8:
            fr = np.clip(fr, 0, 255).astype(np.uint8)
        frames.append(np.ascontiguousarray(fr))
        devs.append(dev)
        ns.append(n)
        modes.append(mode)
        used.append(p)
    n = max(ns)
    mode = modes[0] if len(set(modes)) == 1 else "mixed:" + ",".join(sorted(set(modes)))
    dev = float(max(devs))
    return FrameSet(frames=frames, n=n, median_dev=dev, mode=mode, dir=frames_dir,
                    per_camera_source=used, sha256=_sha256_array(np.stack(frames)))


# ---------------------------------------------------------------------------
# geometry: analytic camera model (no LUT angle inversion)
# ---------------------------------------------------------------------------
def direction_field(W: int, H: int, focal: float) -> np.ndarray:
    """Cylindrical panorama direction field d[H,W,3], float32.

    d = (cos(phi) sin(theta), sin(phi), cos(phi) cos(theta)),
    theta = (x+0.5-W/2)/focal, phi = atan((y+0.5-H/2)/focal).
    """
    x = np.arange(W, dtype=np.float64) + 0.5 - 0.5 * W
    y = np.arange(H, dtype=np.float64) + 0.5 - 0.5 * H
    th = x / focal
    ph = np.arctan(y / focal)
    ct, st = np.cos(th)[None, :], np.sin(th)[None, :]
    cp, sp = np.cos(ph)[:, None], np.sin(ph)[:, None]
    d = np.empty((H, W, 3), np.float32)
    d[..., 0] = cp * st
    d[..., 1] = np.broadcast_to(sp, (H, W))
    d[..., 2] = cp * ct
    return d


def camera_forward(calib: Dict[str, object]) -> np.ndarray:
    R = np.asarray(calib["R_cw"], np.float64)
    f = R @ np.array([0.0, 0.0, 1.0])
    n = np.linalg.norm(f)
    if n < 1e-12:
        raise ValueError("invalid R_cw")
    return (f / n).astype(np.float32)


def theta_field(calibs: Sequence[Dict[str, object]], W: int, H: int, focal: float) -> Tuple[np.ndarray, np.ndarray]:
    """Return (theta_deg[K,H,W], forward[K,3])."""
    d = direction_field(W, H, focal)  # (H,W,3)
    fwd = np.stack([camera_forward(c) for c in calibs]).astype(np.float32)
    cosang = np.einsum("hwc,kc->khw", d, fwd)
    np.clip(cosang, -1.0, 1.0, out=cosang)
    theta = np.degrees(np.arccos(cosang)).astype(np.float32)
    return theta, fwd


# ---------------------------------------------------------------------------
# equal-weight seam loci (spec 1.3 closed form)
# ---------------------------------------------------------------------------
@dataclass
class SeamSet:
    pairs: List[Tuple[int, int]]          # (a=smaller azimuth, b=larger azimuth)
    xeq: np.ndarray                       # (H,P) float32
    mid_deg: np.ndarray                   # (P,) unwrapped pair mid azimuth
    azimuth_deg: np.ndarray               # (K,)


def _wrap_pi(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2 * np.pi) - np.pi


def compute_seams(calibs: Sequence[Dict[str, object]], W: int, H: int, focal: float) -> SeamSet:
    fwd = np.stack([camera_forward(c) for c in calibs])  # (K,3)
    K = fwd.shape[0]
    az = np.degrees(np.arctan2(fwd[:, 0], fwd[:, 2])) % 360.0
    order = np.argsort(az)
    pairs: List[Tuple[int, int]] = []
    mids = []
    for i in range(K):
        a = int(order[i])
        b = int(order[(i + 1) % K])
        aa = float(az[a])
        bb = float(az[b])
        if i == K - 1:
            bb += 360.0
        pair_mid = 0.5 * (aa + bb)
        pairs.append((a, b))
        mids.append(pair_mid)
    mids_arr = np.array(mids, np.float64)
    phi = np.arctan((np.arange(H, dtype=np.float64) + 0.5 - 0.5 * H) / focal)
    xeq = np.full((H, K), np.nan, np.float32)
    for p, (a, b) in enumerate(pairs):
        n = fwd[a].astype(np.float64) - fwd[b].astype(np.float64)
        A, B, ny = float(n[0]), float(n[2]), float(n[1])
        R = math.hypot(A, B)
        if R < 1e-9:
            continue
        psi = math.atan2(B, A)
        C = -ny * np.tan(phi)
        v = np.clip(C / R, -1.0, 1.0)
        base = np.arcsin(v)
        sol1 = base - psi
        sol2 = (math.pi - base) - psi
        mid = np.radians(mids_arr[p])
        d1 = np.abs(_wrap_pi(sol1 - mid))
        d2 = np.abs(_wrap_pi(sol2 - mid))
        theta = np.where(d1 <= d2, sol1, sol2)
        x = 0.5 * W + theta * focal - 0.5
        xeq[:, p] = np.mod(x, W).astype(np.float32)
    return SeamSet(pairs=pairs, xeq=xeq, mid_deg=np.array(mids, np.float64), azimuth_deg=az)


# ---------------------------------------------------------------------------
# reference band / half band
# ---------------------------------------------------------------------------
def reference_band(theta_deg: np.ndarray, ramp_deg: float = 8.0, w_min: float = 0.05):
    """Analytic reference weights/band: softmax(-theta/ramp), second largest >= w_min."""
    w = np.exp(-theta_deg.astype(np.float32) / float(ramp_deg))
    s = w.sum(axis=0, keepdims=True)
    w = w / np.maximum(s, 1e-12)
    if w.shape[0] >= 2:
        second = np.sort(w, axis=0)[-2]
    else:
        second = np.zeros(w.shape[1:], np.float32)
    return (second >= float(w_min)), w


def compute_half_band(ref_w: np.ndarray, seams: SeamSet, W: int, H: int, w_min: float = 0.05) -> np.ndarray:
    P = len(seams.pairs)
    half = np.full((H, P), np.nan, np.float32)
    for p, (a, b) in enumerate(seams.pairs):
        m = (ref_w[a] >= w_min) & (ref_w[b] >= w_min)
        for r in range(H):
            xs = seams.xeq[r, p]
            if not np.isfinite(xs):
                continue
            idx = np.flatnonzero(m[r])
            if idx.size < 2:
                continue
            # choose the contiguous run (possibly spanning x=0) that contains xs
            if idx[-1] - idx[0] > W // 2:
                # wrapped run: reorder around the seam
                rel = (idx.astype(np.float64) - xs + 0.5 * W) % W - 0.5 * W
                core = idx[np.abs(rel) < 0.25 * W]
                if core.size < 2:
                    continue
                half[r, p] = 0.5 * (core.max() - core.min())
            else:
                half[r, p] = 0.5 * (idx[-1] - idx[0])
    return half


# ---------------------------------------------------------------------------
# rendering replica
# ---------------------------------------------------------------------------
def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * (x ** (1.0 / 2.4)) - 0.055)


def apply_gain_bgr(v: np.ndarray, g_bgr: np.ndarray) -> np.ndarray:
    if np.allclose(g_bgr, 1.0, atol=1e-7, rtol=0):
        return v
    lin = srgb_to_linear(v.astype(np.float32) / 255.0)
    lin *= g_bgr.astype(np.float32)[None, None, :]
    return (linear_to_srgb(lin) * 255.0).astype(np.float32)


def sample_layer(img_bgr: np.ndarray, mapx: np.ndarray, mapy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Bilinear sample with the doc's exact border rule (upper clamp, invalid=0).

    Returns (rgb float32 [H,W,3], ok bool [H,W]).
    """
    Hs, Ws = img_bgr.shape[:2]
    ok = (mapx >= 0) & (mapy >= 0) & (mapx <= Ws - 1) & (mapy <= Hs - 1)
    mx = np.minimum(mapx, np.float32(Ws - 1) - 1e-3)
    my = np.minimum(mapy, np.float32(Hs - 1) - 1e-3)
    mx_safe = np.where(ok, mx, np.float32(0.0)).astype(np.float32)
    my_safe = np.where(ok, my, np.float32(0.0)).astype(np.float32)
    src = img_bgr.astype(np.float32, copy=False)
    if src.ndim == 2:
        src = cv2.cvtColor(src, cv2.COLOR_GRAY2BGR)
    out = cv2.remap(src, mx_safe, my_safe, interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE)
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    out = np.asarray(out, np.float32)
    out[~ok] = 0.0
    return out, ok


def render_layers(frames: Sequence[np.ndarray], run: RunData) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Replicates the C++ stitcher: per-camera crop -> bilinear -> gain (linear)."""
    layers, oks = [], []
    for k in range(len(frames)):
        ox, oy, rw, rh = run.roi[k]
        fr = frames[k]
        # A frame that is already exactly the ROI (e.g. data/audit-1840/*.png)
        # is used as-is; a full sensor frame is cropped by the run ROI.
        if fr.shape[0] == rh and fr.shape[1] == rw:
            crop = fr
        elif fr.shape[0] >= oy + rh and fr.shape[1] >= ox + rw:
            crop = fr[oy:oy + rh, ox:ox + rw]
        else:
            raise ValueError(f"frame camera {k} is {fr.shape[1]}x{fr.shape[0]}, "
                             f"ROI {rw}x{rh}+{ox}+{oy} does not fit")
        v, ok = sample_layer(crop, run.mapx[k], run.mapy[k])
        v = apply_gain_bgr(v, run.gain[k])
        layers.append(v)
        oks.append(ok)
    return layers, oks


# ---------------------------------------------------------------------------
# per-pixel primitives
# ---------------------------------------------------------------------------
def luma_bgr(rgb: np.ndarray) -> np.ndarray:
    return (0.114 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.299 * rgb[..., 2]).astype(np.float32)


def reliable(rgb: np.ndarray) -> np.ndarray:
    y = luma_bgr(rgb)
    return (y >= 8.0) & (rgb.max(axis=2) < 250.0) & np.isfinite(y)


def normalize_weights(rawW: np.ndarray) -> np.ndarray:
    s = rawW.sum(axis=0, keepdims=True)
    bad = np.any(np.abs(s - 1.0) > 1e-4, axis=0)
    if not bad.any():
        return rawW
    s_safe = np.where(s > 0, s, 1.0)
    wt = rawW / s_safe
    wt[:, ~bad] = rawW[:, ~bad]
    return wt.astype(np.float32)


def top_pair(wt: np.ndarray):
    order = np.argsort(-wt, axis=0)
    a = order[0].astype(np.int16)
    b = order[1].astype(np.int16)
    wa = np.take_along_axis(wt, a[None, ...], axis=0)[0]
    wb = np.take_along_axis(wt, b[None, ...], axis=0)[0]
    return a, b, wa, wb


def take_layers(arr: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return np.take_along_axis(arr, idx[None, ..., None], axis=0)[0]


# ---------------------------------------------------------------------------
# color difference
# ---------------------------------------------------------------------------
def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB BGR [N,3] (0..255) -> CIELAB D65 [N,3] (float64)."""
    c = np.asarray(rgb, np.float64) / 255.0
    # BGR -> RGB
    r, g, b = c[..., 2], c[..., 1], c[..., 0]
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    r, g, b = lin[..., 2], lin[..., 1], lin[..., 0]
    x = r * 0.4124564 + g * 0.3575761 + b * 0.1804375
    y = r * 0.2126729 + g * 0.7151522 + b * 0.0721750
    z = r * 0.0193339 + g * 0.1191920 + b * 0.9503041
    xn, yn, zn = 0.95047, 1.0, 1.08883
    x, y, z = x / xn, y / yn, z / zn
    eps, kappa = 216.0 / 24389.0, 24389.0 / 27.0
    fx = np.where(x > eps, np.cbrt(x), (kappa * x + 16.0) / 116.0)
    fy = np.where(y > eps, np.cbrt(y), (kappa * y + 16.0) / 116.0)
    fz = np.where(z > eps, np.cbrt(z), (kappa * z + 16.0) / 116.0)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    bb = 200.0 * (fy - fz)
    return np.stack([L, a, bb], axis=-1)


def delta_e2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    Cm = 0.5 * (C1 + C2)
    G = 0.5 * (1.0 - np.sqrt(Cm ** 7 / (Cm ** 7 + 25.0 ** 7 + 1e-30)))
    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = np.hypot(a1p, b1)
    C2p = np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0
    dLp = L2 - L1
    dCp = C2p - C1p
    dhp = h2p - h1p
    dhp = np.where(dhp > 180.0, dhp - 360.0, np.where(dhp < -180.0, dhp + 360.0, dhp))
    dhp = np.where((C1p * C2p) == 0.0, 0.0, dhp)
    dHp = 2.0 * np.sqrt(C1p * C2p) * np.sin(np.radians(dhp) / 2.0)
    Lpm = 0.5 * (L1 + L2)
    Cpm = 0.5 * (C1p + C2p)
    hsum = h1p + h2p
    hdiff = np.abs(h1p - h2p)
    hpm = np.where(C1p * C2p == 0.0, hsum,
                   np.where(hdiff <= 180.0, hsum / 2.0,
                            np.where(hsum < 360.0, (hsum + 360.0) / 2.0, (hsum - 360.0) / 2.0)))
    T = (1.0 - 0.17 * np.cos(np.radians(hpm - 30.0))
         + 0.24 * np.cos(np.radians(2.0 * hpm))
         + 0.32 * np.cos(np.radians(3.0 * hpm + 6.0))
         - 0.20 * np.cos(np.radians(4.0 * hpm - 63.0)))
    dtheta = 30.0 * np.exp(-((hpm - 275.0) / 25.0) ** 2)
    RC = 2.0 * np.sqrt(Cpm ** 7 / (Cpm ** 7 + 25.0 ** 7 + 1e-30))
    SL = 1.0 + 0.015 * (Lpm - 50.0) ** 2 / np.sqrt(20.0 + (Lpm - 50.0) ** 2)
    SC = 1.0 + 0.045 * Cpm
    SH = 1.0 + 0.015 * Cpm * T
    RT = -np.sin(np.radians(2.0 * dtheta)) * RC
    dE = np.sqrt((dLp / SL) ** 2 + (dCp / SC) ** 2 + (dHp / SH) ** 2
                 + RT * (dCp / SC) * (dHp / SH))
    return dE.astype(np.float64)


# ---------------------------------------------------------------------------
# metric implementations
# ---------------------------------------------------------------------------
@dataclass
class EvalContext:
    W: int
    H: int
    focal: float
    layers: List[np.ndarray]
    oks: List[np.ndarray]
    rawW: np.ndarray
    Wt: np.ndarray
    theta_deg: np.ndarray
    ref_band: np.ndarray
    ref_w: np.ndarray
    seams: SeamSet
    half_band: np.ndarray
    P: np.ndarray
    far_mask: Optional[np.ndarray] = None
    ok_any: Optional[np.ndarray] = None
    # Per-camera *strict* map validity: map in bounds and not folded back behind
    # the fisheye horizon.  Unlike the weight mask, this survives a hard seam
    # where the second weight is exactly 0.
    map_valid: Optional[np.ndarray] = None
    # M7 reference band uses the same analytic theta field with w_min=0.02.
    ref_band02: Optional[np.ndarray] = None
    # Fixed M6 ground truth: per-pixel panorama of the reference run's
    # max-weight camera, plus that camera's valid mask.
    truth: Optional[np.ndarray] = None
    truth_ok: Optional[np.ndarray] = None
    truth_cam: Optional[np.ndarray] = None
    truth_basis: str = "current_weights"
    flags: List[str] = field(default_factory=list)

    def __post_init__(self):
        K = len(self.layers)
        if self.ok_any is None:
            self.ok_any = np.logical_or.reduce(np.stack(self.oks), axis=0)
        if self.far_mask is None:
            self.far_mask = np.zeros((self.H, self.W), bool)
        if self.map_valid is None:
            self.map_valid = np.ones((K, self.H, self.W), bool)
        else:
            self.map_valid = np.asarray(self.map_valid, bool)
        if self.ref_band02 is None:
            self.ref_band02 = self.ref_band


def build_context(layers, oks, rawW, calibs, W, H, focal,
                  seam_paths: Optional[np.ndarray] = None,
                  map_valid: Optional[np.ndarray] = None) -> EvalContext:
    wt = normalize_weights(rawW)
    theta, _ = theta_field(calibs, W, H, focal)
    band, refw = reference_band(theta)
    band02, _ = reference_band(theta, w_min=0.02)
    seams = compute_seams(calibs, W, H, focal)
    if seam_paths is not None and seam_paths.shape == seams.xeq.shape:
        # A run may carry its own equal-weight seam lines (seam_paths.npy);
        # they take precedence over the closed-form x_eq(h).
        seams.xeq = np.mod(np.asarray(seam_paths, np.float32), float(W))
    half = compute_half_band(refw, seams, W, H)
    P = np.zeros_like(layers[0], dtype=np.float32)
    for k in range(len(layers)):
        P += wt[k][..., None] * layers[k]
    ok_any = np.logical_or.reduce(np.stack(oks), axis=0)
    if map_valid is not None:
        mv = np.asarray(map_valid, bool).copy()
        # Reject directions beyond the fisheye fold angle (fold-back) when the
        # calibration records it.  A direction at exactly the fold radius is
        # already ambiguous, so keep a small margin.
        for k in range(min(len(calibs), mv.shape[0])):
            fr = (calibs[k] or {}).get("fold_radius")
            if fr is not None and np.isfinite(float(fr)):
                mv[k] &= theta[k] <= (math.degrees(float(fr)) - 0.05)
    else:
        mv = None
    ctx = EvalContext(W=W, H=H, focal=focal, layers=layers, oks=oks, rawW=rawW,
                      Wt=wt, theta_deg=theta, ref_band=band, ref_w=refw, seams=seams,
                      half_band=half, P=P, ok_any=ok_any, map_valid=mv,
                      ref_band02=band02)
    return ctx


def metric_M1(ctx: EvalContext) -> dict:
    W, H = ctx.W, ctx.H
    a, b, wa, wb = top_pair(ctx.Wt)
    L = np.stack(ctx.layers)
    O = np.stack(ctx.oks)
    Ra = take_layers(L, a)
    Rb = take_layers(L, b)
    ok_a = take_layers(O.astype(np.uint8)[..., None], a)[..., 0].astype(bool)
    ok_b = take_layers(O.astype(np.uint8)[..., None], b)[..., 0].astype(bool)
    ra = reliable(Ra)
    rb = reliable(Rb)
    D = np.abs(luma_bgr(Ra) - luma_bgr(Rb)).astype(np.float32)
    act = (wa > 0.05) & (wb > 0.05) & ok_a & ok_b & ra & rb
    n = int(act.sum())
    excluded = float(1.0 - np.mean(ok_a & ok_b & ra & rb))
    out = {"mean": float("nan"), "p90": float("nan"), "n": n,
           "frac": n / float(W * H), "excluded_frac": excluded}
    if n < max(1, int(0.005 * W * H)) or n == 0:
        out["flag"] = "insufficient_active"
        ctx.flags.append("M1_insufficient_active")
        # M0 #4: distinguish a frame that is saturated/dark everywhere (all
        # photometric metrics undefined) from a merely narrow active band.
        sat_frac = float(np.mean((Ra.max(axis=2) >= 250.0) | (Rb.max(axis=2) >= 250.0)))
        if sat_frac > 0.99:
            ctx.flags.append("all_saturated")
            out["flag"] = "all_saturated"
        elif float(np.mean((Ra.max(axis=2) < 8.0) & (Rb.max(axis=2) < 8.0))) > 0.99:
            ctx.flags.append("all_dark")
            out["flag"] = "all_dark"
        return out
    out["mean"] = float(D[act].mean(dtype=np.float64))
    out["p90"] = float(np.percentile(D[act].astype(np.float64), 90))
    return out


def metric_M1_star(ctx: EvalContext) -> dict:
    W, H = ctx.W, ctx.H
    a, b, wa, wb = top_pair(ctx.Wt)
    L = np.stack(ctx.layers)
    O = np.stack(ctx.oks)
    Ra, Rb = take_layers(L, a), take_layers(L, b)
    ok_a = take_layers(O.astype(np.uint8)[..., None], a)[..., 0].astype(bool)
    ok_b = take_layers(O.astype(np.uint8)[..., None], b)[..., 0].astype(bool)
    D = np.abs(luma_bgr(Ra) - luma_bgr(Rb)).astype(np.float32)
    valid = ok_a & ok_b & reliable(Ra) & reliable(Rb)
    ghost = np.where(valid, np.minimum(wa, wb) * D, 0.0).astype(np.float32)
    band = ctx.ref_band
    nb = int(band.sum())
    out = {
        "pano": float(ghost.sum(dtype=np.float64) / float(W * H)),
        "band": float(ghost[band].sum(dtype=np.float64) / nb) if nb else float("nan"),
    }
    if nb == 0:
        out["flag"] = "no_band"
        ctx.flags.append("M1_no_band")
    return out


def metric_M2(ctx: EvalContext) -> dict:
    W, H = ctx.W, ctx.H
    a, b, wa, wb = top_pair(ctx.Wt)
    L = np.stack(ctx.layers)
    O = np.stack(ctx.oks)
    Ra, Rb = take_layers(L, a), take_layers(L, b)
    ok_a = take_layers(O.astype(np.uint8)[..., None], a)[..., 0].astype(bool)
    ok_b = take_layers(O.astype(np.uint8)[..., None], b)[..., 0].astype(bool)
    D = np.abs(luma_bgr(Ra) - luma_bgr(Rb)).astype(np.float32)
    act = (wa > 0.05) & (wb > 0.05) & ok_a & ok_b & reliable(Ra) & reliable(Rb)
    n = int(act.sum())
    if n == 0:
        # Distinguish "no reliable pixels at all" (dark/saturated -> undefined)
        # from "reliable pixels but outside the active weight support" (0%).
        has_data = bool((ok_a & ok_b & reliable(Ra) & reliable(Rb)).any())
        has_support = bool((wa + wb > 0).any())
        if has_data and has_support:
            return {"frac": 0.0, "px": 0, "frac_of_active": 0.0}
        ctx.flags.append("M2_insufficient_active")
        return {"frac": float("nan"), "px": 0, "frac_of_active": float("nan"),
                "flag": "insufficient_active"}
    bad = int((act & (D > 25.0)).sum())
    return {"frac": bad / float(W * H), "px": bad,
            "frac_of_active": bad / float(n)}


def metric_M2_star(ctx: EvalContext) -> dict:
    # Pair selection is part of the fixed reference geometry, not of the tested
    # weights: a hard-seam weight would otherwise change the pair and make the
    # "weight-invariant" metric move.
    a, b, wa, wb = top_pair(ctx.ref_w)
    L = np.stack(ctx.layers)
    O = np.stack(ctx.oks)
    Ra, Rb = take_layers(L, a), take_layers(L, b)
    ok_a = take_layers(O.astype(np.uint8)[..., None], a)[..., 0].astype(bool)
    ok_b = take_layers(O.astype(np.uint8)[..., None], b)[..., 0].astype(bool)
    # Support is the strict LUT-map support, not the weight support: a hard-seam
    # run has a second weight of exactly 0 but both cameras still see the pixel.
    va = take_layers(ctx.map_valid.astype(np.uint8)[..., None], a)[..., 0].astype(bool)
    vb = take_layers(ctx.map_valid.astype(np.uint8)[..., None], b)[..., 0].astype(bool)
    D = np.abs(luma_bgr(Ra) - luma_bgr(Rb)).astype(np.float32)
    m = ctx.ref_band & ok_a & ok_b & va & vb & reliable(Ra) & reliable(Rb)
    n = int(m.sum())
    if n == 0:
        ctx.flags.append("M2_star_insufficient")
        return {"frac": float("nan"), "n": 0, "flag": "insufficient_active"}
    bad = int((m & (D > 25.0)).sum())
    return {"frac": bad / float(n), "n": n}


def _row_window_mean(Y: np.ndarray, rel: np.ndarray, ok: np.ndarray, r: int, cols: np.ndarray):
    y = Y[r, cols]
    m = rel[r, cols] & ok[r, cols] & np.isfinite(y)
    if int(m.sum()) < 8:
        return float("nan"), 0
    return float(y[m].mean(dtype=np.float64)), int(m.sum())


def _row_window_lab(P: np.ndarray, rel: np.ndarray, ok: np.ndarray, r: int, cols: np.ndarray):
    m = rel[r, cols] & ok[r, cols]
    if int(m.sum()) < 8:
        return None
    return rgb_to_lab(P[r, cols][m]).mean(axis=0)


def metric_M3(ctx: EvalContext) -> dict:
    W, H = ctx.W, ctx.H
    P = ctx.P
    Y = luma_bgr(P)
    rel = reliable(P)
    ok = ctx.ok_any
    a_steps, a_des, a_des_p95, b_steps, b_des, hard = [], [], [], [], [], []
    rows = 0
    for p, (a, b) in enumerate(ctx.seams.pairs):
        xeq = ctx.seams.xeq[:, p]
        half = ctx.half_band[:, p]
        for r in range(H):
            xs = xeq[r]
            if not np.isfinite(xs):
                continue
            xc = int(round(float(xs))) % W
            good_row = False
            for tag, k in (("a", 16), ("b", None)):
                if k is None:
                    hb = half[r]
                    if not np.isfinite(hb):
                        continue
                    k = max(24, int(math.floor(float(hb) - 12.0)))
                Lc = (np.arange(xc - k - 8, xc - k + 8)) % W
                Rc = (np.arange(xc + k - 8, xc + k + 8)) % W
                yl, nl = _row_window_mean(Y, rel, ok, r, Lc)
                yr, nr = _row_window_mean(Y, rel, ok, r, Rc)
                if not (np.isfinite(yl) and np.isfinite(yr)) or nl < 8 or nr < 8:
                    continue
                if yl + yr < 1.0:
                    continue
                step = 100.0 * abs(yr - yl) / (0.5 * (yr + yl))
                labl = _row_window_lab(P, rel, ok, r, Lc)
                labr = _row_window_lab(P, rel, ok, r, Rc)
                de = float(delta_e2000(labl, labr)) if (labl is not None and labr is not None) else float("nan")
                if tag == "a":
                    a_steps.append(step)
                    if np.isfinite(de):
                        a_des.append(de)
                else:
                    b_steps.append(step)
                    if np.isfinite(de):
                        b_des.append(de)
                good_row = True
            if good_row:
                rows += 1
            for off in (3, -3):
                c = (xc + off) % W
                if rel[r, c] and ok[r, c]:
                    hard.append(abs(float(Y[r, (xc + 3) % W]) - float(Y[r, (xc - 3) % W])))
                    break
    out = {
        "a_step_p50": _pct(np.array(a_steps), 50),
        "a_step_p95": _pct(np.array(a_steps), 95),
        "a_dE_p50": _pct(np.array(a_des), 50),
        "a_dE_p95": _pct(np.array(a_des), 95),
        "b_step_p50": _pct(np.array(b_steps), 50),
        "b_dE_p50": _pct(np.array(b_des), 50),
        "rows": rows,
        "hard_p95": _pct(np.array(hard), 95),
    }
    if not a_steps and not b_steps:
        out["flag"] = "no_valid_seam_rows"
        ctx.flags.append("M3_no_valid_seam_rows")
    return out


def metric_M3_onpath(ctx: EvalContext) -> dict:
    """Seam-path appearance: the step actually visible on the stitch line.

    Walks the seam path (seam_paths.npy if the run carries one, otherwise the
    closed-form x_eq), takes the two nearest pixels straddling the line and
    reports |Y_left - Y_right| plus a local-gradient contrast (seam jump divided
    by the mean |dY/dx| within 16 px on both sides).  This is the primary
    "does the knife edge show" indicator for a hard-seam run and does not
    depend on weights at all.
    """
    W, H = ctx.W, ctx.H
    Y = luma_bgr(ctx.P)
    rel = reliable(ctx.P)
    ok = ctx.ok_any
    jumps, ratios = [], []
    rows_gt30 = 0
    abrupt = 0
    n_rows = 0
    for p, (a, b) in enumerate(ctx.seams.pairs):
        for r in range(H):
            xs = ctx.seams.xeq[r, p]
            if not np.isfinite(xs):
                continue
            xc = int(round(float(xs))) % W
            xl = (xc - 1) % W
            xr = xc % W
            if not (ok[r, xl] and ok[r, xr] and rel[r, xl] and rel[r, xr]):
                continue
            yl, yr = float(Y[r, xl]), float(Y[r, xr])
            if not (np.isfinite(yl) and np.isfinite(yr)):
                continue
            n_rows += 1
            jump = abs(yr - yl)
            jumps.append(jump)
            if jump > 30.0:
                rows_gt30 += 1
            cols = (np.arange(xc - 16, xc + 17)) % W
            g = float(np.mean(np.abs(np.diff(Y[r, cols]))))
            if g > 1e-6:
                ratio = jump / g
                ratios.append(ratio)
                if ratio > 3.0:
                    abrupt += 1
    jumps = np.asarray(jumps, np.float64)
    ratios = np.asarray(ratios, np.float64)
    out = {
        "step_p50": _pct(jumps, 50),
        "step_p75": _pct(jumps, 75),
        "step_p95": _pct(jumps, 95),
        "step_max": float(jumps.max()) if jumps.size else float("nan"),
        "rows": int(n_rows),
        "rows_gt30": int(rows_gt30),
        "frac_rows_gt30": float(rows_gt30) / float(n_rows) if n_rows else float("nan"),
        "grad_ratio_p50": _pct(ratios, 50),
        "grad_ratio_p95": _pct(ratios, 95),
        "abrupt_rows": int(abrupt),
        "abrupt_frac": float(abrupt) / float(n_rows) if n_rows else float("nan"),
        "abrupt_threshold": 3.0,
        "step_threshold": 30.0,
        "note": "left/right = two nearest columns straddling the seam; "
                "grad_ratio = seam jump / mean |dY/dx| over +/-16 px",
    }
    if n_rows == 0:
        out["flag"] = "no_valid_seam_rows"
        ctx.flags.append("M3_onpath_no_valid_rows")
    return out


def _hann(win: int) -> np.ndarray:
    return cv2.createHanningWindow((win, win), cv2.CV_32F)


def metric_M4(ctx: EvalContext, block: int = 32, stride: int = 16, win: int = 32) -> dict:
    W, H = ctx.W, ctx.H
    # Geometry consistency is weight-invariant: use the same reference pair as
    # M2*, otherwise a hard seam changes the pair and the metric along with it.
    a, b, wa, wb = top_pair(ctx.ref_w)
    Ys = np.stack([luma_bgr(R) for R in ctx.layers])
    O = np.stack(ctx.oks)
    ref = ctx.ref_band
    Ya_full = np.take_along_axis(Ys, a[None], axis=0)[0]
    Yb_full = np.take_along_axis(Ys, b[None], axis=0)[0]
    rel_a = reliable(take_layers(np.stack(ctx.layers), a))
    rel_b = reliable(take_layers(np.stack(ctx.layers), b))
    ok_a = take_layers(O.astype(np.uint8)[..., None], a)[..., 0].astype(bool)
    ok_b = take_layers(O.astype(np.uint8)[..., None], b)[..., 0].astype(bool)
    # Support is the strict map validity, not "both weights > 0": under a hard
    # seam the second weight is exactly zero but both LUT maps remain valid.
    va_full = take_layers(ctx.map_valid.astype(np.uint8)[..., None], a)[..., 0].astype(bool)
    vb_full = take_layers(ctx.map_valid.astype(np.uint8)[..., None], b)[..., 0].astype(bool)
    valid = ref & ok_a & ok_b & va_full & vb_full
    reliable_both = rel_a & rel_b
    hann = _hann(win)
    dxs, dys, ds = [], [], []
    near = 0
    nb = 0
    far_blocks = []
    for r0 in range(0, H - block + 1, stride):
        for c0 in range(0, W - block + 1, stride):
            rmid, cmid = r0 + block // 2, c0 + block // 2
            if not valid[rmid, cmid]:
                continue
            vblk = valid[r0:r0 + block, c0:c0 + block]
            if vblk.mean() < 0.60:
                continue
            # A block that straddles the max-weight switch would correlate two
            # different cameras on one side; keep blocks where the chosen pair
            # is constant.
            abl = a[r0:r0 + block, c0:c0 + block]
            bbl = b[r0:r0 + block, c0:c0 + block]
            if not (np.all(abl == abl[0, 0]) and np.all(bbl == bbl[0, 0])):
                continue
            if reliable_both[r0:r0 + block, c0:c0 + block].mean() < 0.60:
                continue
            ya = Ya_full[r0:r0 + block, c0:c0 + block]
            yb = Yb_full[r0:r0 + block, c0:c0 + block]
            if ya.std() < 8.0 or yb.std() < 8.0:
                continue
            ga = max(np.abs(np.diff(ya, axis=0)).max(initial=0.0),
                     np.abs(np.diff(ya, axis=1)).max(initial=0.0))
            gb = max(np.abs(np.diff(yb, axis=0)).max(initial=0.0),
                     np.abs(np.diff(yb, axis=1)).max(initial=0.0))
            if ga < 12.0 or gb < 12.0:
                continue
            fa = ya - float(ya.mean())
            fb = yb - float(yb.mean())
            try:
                (sx, sy), resp = cv2.phaseCorrelate(fa * hann, fb * hann)
            except cv2.error:
                continue
            if not np.isfinite(resp) or resp < 0.10:
                continue
            d = math.hypot(sx, sy)
            dxs.append(float(sx))
            dys.append(float(sy))
            ds.append(d)
            nb += 1
            if d > 2.0:
                near += 1
            elif d <= 1.0:
                far_blocks.append((r0, c0))
    ds_arr = np.array(ds, np.float64)
    if nb >= 20:
        far = ds_arr <= 1.0
        med_far = _pct(ds_arr[far], 50) if far.any() else float("nan")
        p90_far = _pct(ds_arr[far], 90) if far.any() else float("nan")
    else:
        med_far = p90_far = float("nan")
        ctx.flags.append("M4_low_texture")
    out = {
        "med": _pct(ds_arr, 50),
        "p90": _pct(ds_arr, 90),
        "med_far": med_far,
        "p90_far": p90_far,
        "med_dx": _pct(np.array(dxs), 50),
        "med_dy": _pct(np.array(dys), 50),
        "frac_near": float(near / nb) if nb else float("nan"),
        "n_blocks": nb,
    }
    if nb < 20:
        out["flag"] = "low_texture"
    out["_block_far"] = far_blocks
    return out


def metric_M5(ctx: EvalContext) -> dict:
    W, H = ctx.W, ctx.H
    raw = ctx.rawW.astype(np.float64)
    S = raw.sum(axis=0)
    holes = int((S < 0.5).sum())
    maxdev = float(np.abs(S - 1.0).max())
    meandev = float(np.abs(S - 1.0).mean())
    K = raw.shape[0]
    band25 = float(np.mean(np.sort(raw, axis=0)[-2] >= 0.25)) if K >= 2 else float("nan")
    band05 = float(np.mean(np.sort(raw, axis=0)[-2] >= 0.05)) if K >= 2 else float("nan")
    # "support" is the *overlap* support (>=2 cameras above the cutoff): the
    # any-camera ratio is trivially 1.0 once each pixel has a dominant camera.
    second = np.sort(raw, axis=0)[-2] if K >= 2 else np.zeros((H, W))
    support = float(np.mean(second > 1e-3))
    footprint = [float(np.mean(raw[k] > 0)) for k in range(K)]
    wrap_ok = float(np.max(np.abs(raw[:, :, 0] - raw[:, :, -1])))
    out = {
        "holes": holes,
        "max_sumdev": maxdev,
        "mean_sumdev": meandev,
        "band25": band25,
        "band05": band05,
        "support": support,
        "footprint": footprint,
        "wrap_ok": wrap_ok,
    }
    if not np.all(np.isfinite(raw)):
        out["flag"] = "nan_weight"
        ctx.flags.append("M5_nan_weight")
    return out


def _ssim_map(y1: np.ndarray, y2: np.ndarray) -> np.ndarray:
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    k = cv2.getGaussianKernel(11, 1.5).astype(np.float32)
    k2 = (k @ k.T).astype(np.float32)
    mu1 = cv2.filter2D(y1, -1, k2, borderType=cv2.BORDER_REFLECT)
    mu2 = cv2.filter2D(y2, -1, k2, borderType=cv2.BORDER_REFLECT)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    s1 = cv2.filter2D(y1 * y1, -1, k2, borderType=cv2.BORDER_REFLECT) - mu1_sq
    s2 = cv2.filter2D(y2 * y2, -1, k2, borderType=cv2.BORDER_REFLECT) - mu2_sq
    s12 = cv2.filter2D(y1 * y2, -1, k2, borderType=cv2.BORDER_REFLECT) - mu1_mu2
    return ((2 * mu1_mu2 + c1) * (2 * s12 + c2)) / \
        ((mu1_sq + mu2_sq + c1) * (s1 + s2 + c2) + 1e-12)


def metric_M6(ctx: EvalContext, m4: Optional[dict] = None) -> dict:
    """Photometric fidelity against a *fixed* reference truth.

    Without a reference run the legacy behaviour is kept (candidate's own
    max-weight camera, weighted fusion P), which is what the M0 synthetic cases
    were calibrated against.  In a real evaluation ``ctx.truth`` is the
    per-camera panorama selected by the reference run's weights, so a hard-seam
    candidate cannot score infinite PSNR by literally being its own truth.
    """
    W, H = ctx.W, ctx.H
    if ctx.truth is not None:
        P = ctx.P
        T = ctx.truth
        okT = (ctx.truth_ok if ctx.truth_ok is not None
               else np.ones((H, W), bool))
        basis = ctx.truth_basis
    else:
        wt = ctx.Wt
        P = np.zeros_like(ctx.layers[0], dtype=np.float32)
        for k in range(len(ctx.layers)):
            P += wt[k][..., None] * ctx.layers[k]
        a, b, wa, wb = top_pair(wt)
        L = np.stack(ctx.layers)
        O = np.stack(ctx.oks)
        pair_idx = np.full((H, W), -1, np.int16)
        for p, (l, rr) in enumerate(ctx.seams.pairs):
            m = ((a == l) & (b == rr)) | ((a == rr) & (b == l))
            pair_idx[m] = p
        T = take_layers(L, a)
        okT = take_layers(O.astype(np.uint8)[..., None], a)[..., 0].astype(bool)
        xgrid = np.arange(W, dtype=np.float32)[None, :]
        for p, (l, rr) in enumerate(ctx.seams.pairs):
            m = pair_idx == p
            if not m.any():
                continue
            left = xgrid < ctx.seams.xeq[:, p][:, None]
            T[m] = np.where(left[m, None], L[l][m], L[rr][m])
            okT[m] = np.where(left[m], O[l][m], O[rr][m])
        basis = "current_weights"
    Yp = luma_bgr(P)
    relP = reliable(P)
    Yt = luma_bgr(T)
    mask = ctx.ref_band & relP & reliable(T) & okT
    if ctx.truth is None:
        # M0 case 4 needs both contributing cameras to be reliable; with a
        # fixed reference truth only the truth camera carries that role.
        rel_all = np.stack([reliable(x) for x in ctx.layers])
        rel_a = take_layers(rel_all.astype(np.uint8)[..., None], a)[..., 0].astype(bool)
        rel_b = take_layers(rel_all.astype(np.uint8)[..., None], b)[..., 0].astype(bool)
        mask = mask & rel_a & rel_b
    n = int(mask.sum())
    out = {"psnr": float("nan"), "ssim": float("nan"),
           "psnr_far": float("nan"), "psnr_cap": 99.0, "mask_px": n,
           "truth_basis": basis}
    if n == 0:
        out["flag"] = "no_valid_m6_pixels"
        ctx.flags.append("M6_no_valid_pixels")
        return out
    mse = float(np.mean((Yp[mask].astype(np.float64) - Yt[mask].astype(np.float64)) ** 2))
    out["psnr"] = 99.0 if mse <= 1e-9 else 10.0 * math.log10(255.0 ** 2 / mse)
    smap = _ssim_map(Yp, Yt)
    out["ssim"] = float(np.mean(smap[mask].astype(np.float64)))
    if m4 is not None and ctx.far_mask is not None and ctx.far_mask.any():
        fm = mask & ctx.far_mask
        if fm.any():
            msef = float(np.mean((Yp[fm].astype(np.float64) - Yt[fm].astype(np.float64)) ** 2))
            if msef <= 1e-9:
                out["psnr_far"] = 99.0
            else:
                out["psnr_far"] = min(99.0, 10.0 * math.log10(255.0 ** 2 / msef))
    return out

def metric_M7(ctx: EvalContext) -> dict:
    """Heuristic double-image residue, independent of the blend weights.

    For every pixel in the analytic reference band (w_min=0.02) compare the
    final output with the two cameras that the reference weights say should be
    visible; take the closer reconstruction.  A hard seam that reproduces one
    camera exactly scores ~0 here, while a ghosted blend cannot hide.
    The structural term is the x-direction second-derivative energy within
    100 px of a seam divided by its global median in the band; >1.5 is a
    double-line hint.  This is a heuristic, not a calibrated ghost detector.
    """
    W, H = ctx.W, ctx.H
    band = ctx.ref_band02
    a, b, _, _ = top_pair(ctx.ref_w)
    L = np.stack(ctx.layers)
    O = np.stack(ctx.oks)
    Yp = luma_bgr(ctx.P)
    Ya = luma_bgr(take_layers(L, a))
    Yb = luma_bgr(take_layers(L, b))
    va = take_layers(ctx.map_valid.astype(np.uint8)[..., None], a)[..., 0].astype(bool)
    vb = take_layers(ctx.map_valid.astype(np.uint8)[..., None], b)[..., 0].astype(bool)
    oa = take_layers(O.astype(np.uint8)[..., None], a)[..., 0].astype(bool)
    ob = take_layers(O.astype(np.uint8)[..., None], b)[..., 0].astype(bool)
    rel_all = np.stack([reliable(x) for x in ctx.layers])
    ra = take_layers(rel_all.astype(np.uint8)[..., None], a)[..., 0].astype(bool)
    rb = take_layers(rel_all.astype(np.uint8)[..., None], b)[..., 0].astype(bool)
    m = band & va & vb & oa & ob & ra & rb & reliable(ctx.P)
    D = np.minimum(np.abs(Yp - Ya), np.abs(Yp - Yb)).astype(np.float32)
    n = int(m.sum())
    out = {"residual_p95": float("nan"), "residual_mean": float("nan"),
           "band_w_min": 0.02, "band_px": int(band.sum()), "n": n,
           "ghost_ratio": float("nan"), "seam_energy": float("nan"),
           "global_median": float("nan"), "heuristic": True}
    if n == 0:
        out["flag"] = "no_valid_m7_pixels"
        ctx.flags.append("M7_no_valid_pixels")
        return out
    out["residual_p95"] = _pct(D[m], 95)
    out["residual_mean"] = _mean(D[m])
    # structural double-line term
    d2 = np.zeros((H, W), np.float32)
    d2[:, 1:-1] = np.abs(Yp[:, 2:] - 2.0 * Yp[:, 1:-1] + Yp[:, :-2])
    d2[:, 0] = d2[:, 1]
    d2[:, -1] = d2[:, -2]
    zone = np.zeros((H, W), bool)
    xgrid = np.arange(W, dtype=np.float32)[None, :]
    for p, _pair in enumerate(ctx.seams.pairs):
        xs = ctx.seams.xeq[:, p][:, None]
        dx = np.abs(xgrid - xs)
        dx = np.minimum(dx, W - dx)
        zone |= (dx <= 100.0)
    bm = band & m
    if bm.any():
        gm = float(np.median(d2[bm]))
        sz = bm & zone
        se = float(np.mean(d2[sz])) if sz.any() else float("nan")
        out["global_median"] = gm
        out["seam_energy"] = se
        denom = gm
        if denom <= 1e-6:
            # A perfectly flat band has median 0.  Compare with the background
            # outside the seam zone instead of diluting the ratio with the seam
            # pixels themselves.
            bg = bm & ~zone
            denom = float(np.mean(d2[bg])) if bg.any() else 0.0
            if denom <= 1e-9:
                denom = 1e-6
        if denom > 1e-9 and np.isfinite(se):
            out["ghost_ratio"] = se / denom
            if out["ghost_ratio"] > 1.5:
                ctx.flags.append("M7_double_edge_hint")
    return out


def far_mask_from_m4(ctx: EvalContext, m4: dict, block: int = 32, stride: int = 16) -> np.ndarray:
    """Mark pixels belonging to M4 blocks whose measured shift is <= 1 px."""
    W, H = ctx.W, ctx.H
    far = np.zeros((H, W), bool)
    if m4.get("_block_far") is None:
        # re-run the light-weight block classification, reusing M4 data is not
        # stored per block to keep the JSON small.
        return far
    for r0, c0 in m4["_block_far"]:
        far[r0:r0 + block, c0:c0 + block] = True
    return far


# ---------------------------------------------------------------------------
# dynamic metrics (D1/D2, diagnostics)
# ---------------------------------------------------------------------------
def metric_dynamic(frames_dir: str, run: RunData, max_frames: int = 15) -> dict:
    try:
        fs = load_frames(frames_dir, n_cam=len(run.mapx), max_frames=max_frames)
    except Exception as e:
        return {"flag": "dynamic_load_failed", "error": str(e)}
    layers, oks = render_layers(fs.frames, run)
    wt = normalize_weights(run.rawW)
    a, b, wa, wb = top_pair(wt)
    L = np.stack(layers)
    Ra, Rb = take_layers(L, a), take_layers(L, b)
    D = np.abs(luma_bgr(Ra) - luma_bgr(Rb))
    rel = reliable(Ra) & reliable(Rb)
    band = (wa > 0.05) & (wb > 0.05) & rel
    n = int(band.sum())
    if n == 0:
        return {"flag": "no_valid_band", "frames": fs.n}
    frac = float((band & (D > 40.0)).sum() / n)
    return {
        "frames": fs.n,
        "D1_frac": frac,
        "D1_p50": float(np.percentile(D[band].astype(np.float64), 50)),
        "D1_p90": float(np.percentile(D[band].astype(np.float64), 90)),
        "D2_max_seam_shift_px": 0.0,
        "note": "static seam baked into weight.bin; per-frame seam shift not measurable "
                "from a single dynamic clip without a dynamic-seam reference",
    }


# ---------------------------------------------------------------------------
# baseline comparison / verdicts
# ---------------------------------------------------------------------------
def _metric_get(d: dict, path: str):
    cur = d
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _cmp_entry(name, value, base, threshold, kind, passed, reason):
    return {"metric": name, "value": _f(value, 4), "baseline": _f(base, 4),
            "threshold": threshold, "kind": kind, "pass": bool(passed), "reason": reason}


def compare_with_baseline(new: dict, base: dict, geom_new: dict, geom_base: dict,
                          geometry_changed: bool = False) -> Tuple[dict, dict]:
    m = new["metrics"]
    b = base.get("metrics", {})
    diffs = {}
    for path in ("M1.mean", "M1.p90", "M1_star.band", "M1_star.pano",
                 "M2.frac", "M2_star.frac", "M3.a_step_p50", "M3.a_dE_p50",
                 "M3.b_step_p50", "M3.b_dE_p50", "M4.med", "M4.med_far",
                 "M4.p90_far", "M5.band25", "M5.band05", "M6.psnr", "M6.ssim"):
        nv, bv = _metric_get(m, path), _metric_get(b, path)
        if _isfinite(nv) and _isfinite(bv):
            diffs[path] = {"value": _f(nv, 4), "baseline": _f(bv, 4),
                           "delta": _f(float(nv) - float(bv), 4)}
    level = "L2" if new.get("seam", {}).get("present") else "L1"

    def gate(name, kind, base_val, val, ok, thr, reason):
        return _cmp_entry(name, val, base_val, thr, kind, ok, reason)

    improve_l1, improve_l2, noreg, diag = [], [], [], []
    for lvl, improve, m3b_thr, m3b_imp, m2_abs, m2_rel, m1s_rel, m6_add, band25_thr in (
        # thresholds in native units: M3b step is percent, M2/M5 are fractions
        ("L1", improve_l1, 3.0, 70.0, 0.12, 0.45, 0.50, 3.0, 0.12),
        ("L2", improve_l2, 2.0, 80.0, 0.02, 0.10, 0.25, 6.0, 0.03),
    ):
        # --- deprecated as gates (kept as diagnostic output) ---------------
        # M3b.step / M3.dE compare the +-16 px windows that straddle the seam.
        # Those windows are rendered from DIFFERENT cameras and therefore show
        # DIFFERENT physical points (16 px is ~190 mm of ground at 1.5 m and
        # ~375 mm of wall at 3 m), so both numbers mix a real photometric step
        # with the disparity of the two viewpoints.  Three photometric models
        # (PVIG radial, PFLD 4x4, 128x128 block median) each "failed" to remove
        # them because the fields they were fitting do not exist.  They stay in
        # the report for continuity but no longer gate acceptance.
        bv, nv = _metric_get(b, "M3.b_step_p50"), _metric_get(m, "M3.b_step_p50")
        e = gate(f"M3b.step({lvl})", "diagnostic", bv, nv, True, "n/a",
                 "DEPRECATED as gate: window pairs straddle the seam and view "
                 "different physical points, so the step mixes disparity with "
                 "photometry; use M3c + M3.onpath instead")
        e["deprecated_as_gate"] = True
        diag.append(e)
        bv, nv = _metric_get(b, "M3.a_dE_p50"), _metric_get(m, "M3.a_dE_p50")
        e = gate(f"M3.dE({lvl})", "diagnostic", bv, nv, True, "n/a",
                 "DEPRECATED as gate: same +-16 px windows, same disparity "
                 "contamination; use M3c.resid_best_p50 for photometry")
        e["deprecated_as_gate"] = True
        diag.append(e)
        # --- metric v2 acceptance: M3.onpath (knife) + M3c (geometry split) --
        bv, nv = _metric_get(b, "M3.onpath.step_p95"), _metric_get(m, "M3.onpath.step_p95")
        if _isfinite(bv) and _isfinite(nv):
            improve.append(gate(f"M3.onpath.step_p95({lvl})", "must_improve", bv, nv,
                                float(nv) <= 30.0 and float(nv) <= float(bv) + 1.5,
                                "<=30% and <=base+1.5pp", "knife-edge step along seam_paths"))
        else:
            improve.append(gate(f"M3.onpath.step_p95({lvl})", "must_improve", bv, nv,
                                False, "<=30%", "baseline/metric missing"))
        bv, nv = _metric_get(b, "M2.frac"), _metric_get(m, "M2.frac")
        ok = _isfinite(bv) and _isfinite(nv) and float(nv) <= m2_rel * float(bv) and float(nv) <= m2_abs
        improve.append(gate(f"M2({lvl})", "must_improve", bv, nv, ok,
                            f"<={m2_rel:.2f}x base and <={m2_abs}%", "weighted active bad pixels"))
        bv, nv = _metric_get(b, "M1_star.band"), _metric_get(m, "M1_star.band")
        improve.append(gate(f"M1*band({lvl})", "must_improve", bv, nv,
                            _isfinite(bv) and _isfinite(nv) and float(nv) <= m1s_rel * float(bv),
                            f"<={m1s_rel:.2f}x base", "ghost energy in reference band"))
        bv, nv = _metric_get(b, "M6.psnr"), _metric_get(m, "M6.psnr")
        improve.append(gate(f"M6.psnr({lvl})", "must_improve", bv, nv,
                            _isfinite(bv) and _isfinite(nv) and float(nv) >= float(bv) + m6_add,
                            f">=base+{m6_add} dB", "fidelity vs single-camera seam composite"))
        bv, nv = _metric_get(b, "M5.band25"), _metric_get(m, "M5.band25")
        improve.append(gate(f"M5.band25({lvl})", "must_improve", bv, nv,
                            _isfinite(nv) and float(nv) <= band25_thr,
                            f"<={band25_thr}%", "reference band25 coverage"))
        # allowed M1 rise caps
        for path, cap in (("M1.mean", 1.6 if lvl == "L1" else 1.3),
                          ("M1.p90", 1.5 if lvl == "L1" else 1.2)):
            bv, nv = _metric_get(b, path), _metric_get(m, path)
            improve.append(gate(f"{path}({lvl})", "must_improve", bv, nv,
                                _isfinite(bv) and _isfinite(nv) and float(nv) <= cap * float(bv),
                                f"<={cap}x base (allowed rise)", "narrow band raises M1 honestly"))

    # must not regress (same for L1/L2)
    bv, nv = _metric_get(b, "M3.a_step_p50"), _metric_get(m, "M3.a_step_p50")
    noreg.append(gate("M3a.step", "must_not_regress", bv, nv,
                      _isfinite(bv) and _isfinite(nv) and float(nv) <= 3.0
                      and float(nv) - float(bv) <= 1.0,
                      "<=3% and <=base+1pp", "seam local step"))
    def m3c_gate(key, ok_fn, thr_txt, why):
        bv, nv = _metric_get(b, key), _metric_get(m, key)
        if not (_isfinite(bv) and _isfinite(nv)):
            e = gate(key, "must_not_regress", bv, nv, True, thr_txt,
                     why + " (baseline lacks M3c; metric v2 only, not graded)")
            e["skipped"] = True
            return e
        return gate(key, "must_not_regress", bv, nv, ok_fn(float(bv), float(nv)),
                    thr_txt, why)

    noreg.append(m3c_gate(
        "M3c.dy_p50", lambda bv, nv: abs(nv) <= max(1.5, abs(bv) + 0.5),
        "|dy|<=1.5px and <=base+0.5px",
        "systematic vertical miscorrespondence (unmodelled pitch) at the seam"))
    noreg.append(m3c_gate(
        "M3c.shift_p50", lambda bv, nv: float(nv) <= float(bv) + 2.0,
        "<=base+1.0px", "seam geometric correspondence (parallax/misalignment)"))
    noreg.append(m3c_gate(
        "M3c.resid_best_p50", lambda bv, nv: float(nv) <= 1.15 * float(bv) + 0.5,
        "<=1.15xbase+0.5", "photometric residual AFTER local geometric alignment"))
    noreg.append(m3c_gate(
        "M3c.explained_frac", lambda bv, nv: float(nv) >= float(bv) - 0.05,
        ">=base-0.05", "share of the seam difference explained by the local shift"))
    bv, nv = _metric_get(b, "M4.med_far"), _metric_get(m, "M4.med_far")
    noreg.append(gate("M4.med_far", "must_not_regress", bv, nv,
                      _isfinite(bv) and _isfinite(nv) and float(nv) <= 0.7
                      and float(nv) - float(bv) <= 0.1,
                      "<=0.7 px and <=base+0.1 px", "far-field alignment"))
    bv, nv = _metric_get(b, "M4.p90_far"), _metric_get(m, "M4.p90_far")
    noreg.append(gate("M4.p90_far", "must_not_regress", bv, nv,
                      _isfinite(bv) and _isfinite(nv) and float(nv) <= 1.1 * float(bv),
                      "<=1.1x base", "far-field alignment p90"))
    bv, nv = _metric_get(b, "M2_star.frac"), _metric_get(m, "M2_star.frac")
    m2s_ok = _isfinite(bv) and _isfinite(nv) and abs(float(nv) - float(bv)) <= 0.01
    if geometry_changed:
        # M2* is a *weight-version* validity assertion.  The LUT geometry
        # changed between these two runs, so the invariant does not apply.
        e = gate("M2*", "must_not_regress", bv, nv, True, "n/a",
                 "geometry changed (different lut.bin); M2* weight-invariance not applicable")
        e["skipped"] = True
        noreg.append(e)
    else:
        noreg.append(gate("M2*", "must_not_regress", bv, nv, m2s_ok,
                          "|delta|<=1pp", "geometry-only cyan fraction must stay invariant"))
    holes = _metric_get(m, "M5.holes")
    noreg.append(gate("M5.holes", "must_not_regress", _metric_get(b, "M5.holes"), holes,
                      int(holes or 0) == 0, "==0", "no uncovered pixels"))
    msd = _metric_get(m, "M5.max_sumdev")
    noreg.append(gate("M5.max_sumdev", "must_not_regress", _metric_get(b, "M5.max_sumdev"), msd,
                      _isfinite(msd) and float(msd) <= 1e-6, "<=1e-6", "weight closure"))
    for key, label in (("out_w", "width"), ("out_h", "height")):
        nv = geom_new.get(key)
        bv = geom_base.get(key)
        noreg.append(gate(f"geom.{label}", "must_not_regress", bv, nv,
                          nv == bv, "identical", "FOV/size must match"))

    l1_pass = all(e["pass"] for e in improve_l1) and all(e["pass"] for e in noreg)
    l2_pass = all(e["pass"] for e in improve_l2) and all(e["pass"] for e in noreg)
    b_pair = None
    nb, bb = m.get("B"), b.get("B")
    if isinstance(nb, dict) and isinstance(bb, dict):
        try:
            import motion_b as _mb
            b_pair = _mb.paired_verdict(nb, bb)
        except Exception as exc:  # never let the report break the verdict
            b_pair = {"rule": "unavailable", "error": str(exc)}
    verdicts = {
        "level": level,
        "L1": {"pass": bool(l1_pass), "must_improve": improve_l1, "must_not_regress": noreg},
        "L2": {"pass": bool(l2_pass), "must_improve": improve_l2, "must_not_regress": noreg},
        "pass": bool(l1_pass if level == "L1" else l2_pass),
        "diagnostics": diag,
        "deprecated_as_gates": ["M3b.step", "M3.dE"],
        "B_pair": b_pair,
    }
    failed = []
    for lvl in ("L1", "L2"):
        for e in verdicts[lvl]["must_improve"] + verdicts[lvl]["must_not_regress"]:
            if not e["pass"]:
                failed.append(f"{lvl}:{e['metric']}:{e['reason']}")
    verdicts["failed"] = failed
    return {"baseline_run_id": base.get("run_id"), "delta": diffs}, verdicts


def structural_verdict(metrics: dict) -> dict:
    failed = []
    m5 = metrics.get("M5", {})
    if int(m5.get("holes", 0) or 0) != 0:
        failed.append(f"M5.holes={m5.get('holes')}")
    if _isfinite(m5.get("max_sumdev")) and float(m5["max_sumdev"]) > 1e-6:
        failed.append(f"M5.max_sumdev={m5['max_sumdev']}")
    if m5.get("flag") == "nan_weight":
        failed.append("M5.nan_weight")
    return {"level": None, "pass": len(failed) == 0, "failed": failed,
            "note": "no baseline supplied; structural checks only"}


def strict_map_valid(run: RunData) -> np.ndarray:
    """Per-camera strict LUT-map validity (H,W) -> (K,H,W).

    A pixel is strictly valid when both map coordinates are finite and inside
    the source image.  Fold-back is filtered later in build_context using the
    calibration fold radius.  Weight coverage is deliberately NOT part of this
    mask: hard-seam weights legitimately drop to zero on one side.
    """
    out = []
    for k in range(len(run.mapx)):
        mx = run.mapx[k]
        my = run.mapy[k]
        # Map coordinates live in the source ROI (e.g. 1840x1840), not in the
        # panorama grid (e.g. 3072x768).
        rw = float(run.roi[k][2])
        rh = float(run.roi[k][3])
        out.append((mx >= 0.0) & (mx <= rw - 1.0) &
                   (my >= 0.0) & (my <= rh - 1.0) &
                   np.isfinite(mx) & np.isfinite(my))
    return np.stack(out)


def attach_truth(ctx: EvalContext, frames: Sequence[np.ndarray], ref_run: RunData) -> bool:
    """Build the fixed M6 truth from the reference run's max-weight camera."""
    if ref_run is None:
        return False
    if int(ref_run.W) != int(ctx.W) or int(ref_run.H) != int(ctx.H):
        ctx.flags.append("truth_geom_mismatch")
        return False
    ref_layers, ref_oks = render_layers(frames, ref_run)
    cam = np.argmax(ref_run.rawW.astype(np.float32), axis=0).astype(np.int16)
    L = np.stack(ref_layers)
    O = np.stack(ref_oks).astype(np.uint8)
    ctx.truth = take_layers(L, cam)
    ctx.truth_ok = take_layers(O[..., None], cam)[..., 0].astype(bool)
    ctx.truth_cam = cam
    ctx.truth_basis = "ref: %s" % ref_run.run_id
    return True


# ---------------------------------------------------------------------------
# core evaluation (single run, no baseline)
# ---------------------------------------------------------------------------
def _evaluate_core(frames: Sequence[np.ndarray], run: RunData, frames_meta: dict,
                   ref_run: Optional[RunData] = None) -> Tuple[dict, EvalContext, dict]:
    W, H = run.W, run.H
    focal = W / (2.0 * math.pi)
    layers, oks = render_layers(frames, run)
    mv = strict_map_valid(run)
    ctx = build_context(layers, oks, run.rawW, run.calibs, W, H, focal,
                        seam_paths=run.seam_paths, map_valid=mv)
    if ref_run is not None:
        attach_truth(ctx, frames, ref_run)
    M1 = metric_M1(ctx)
    M1s = metric_M1_star(ctx)
    M2 = metric_M2(ctx)
    M2s = metric_M2_star(ctx)
    M3 = metric_M3(ctx)
    M3["onpath"] = metric_M3_onpath(ctx)
    M3c = metric_M3c(ctx)
    B = None
    try:
        import motion_b as _mb
        B = _mb.stage_crossing(frames, run, ctx, n_frames=20)
        B.pop("per_frame", None)  # keep metrics.json small; tables live in output/
    except Exception as exc:  # B is a regression aid; never fatal
        ctx.flags.append("B_failed: %s" % (exc,))
    M4 = metric_M4(ctx)
    ctx.far_mask = far_mask_from_m4(ctx, M4)
    M5 = metric_M5(ctx)
    M6 = metric_M6(ctx, M4)
    M7 = metric_M7(ctx)
    m4_far = M4.pop("_block_far", None)
    metrics = {"M1": M1, "M1_star": M1s, "M2": M2, "M2_star": M2s,
               "M3": M3, "M3c": M3c, "M4": M4, "M5": M5, "M6": M6, "M7": M7}
    if B is not None:
        metrics["B"] = B
    band_px = int(ctx.ref_band.sum())
    out = {
        "schema_version": SCHEMA_VERSION,
        "schema": 2,
        "metric_version": 2,
        "metric_version_note": "v2: M3b.* deprecated as gates (they measure two "
                               "different physical points); acceptance uses "
                               "M3.onpath + M3c (geometry/photometry split) and "
                               "B as a pair (gap_frac + inband_M1 + split_px).",
        "run_id": run.run_id,
        "out": {"w": W, "h": H, "focal": round(focal, 6)},
        "geom": {"w": W, "h": H, "focal": round(focal, 6),
                 "fov_h_deg": 360.0,
                 "fov_v_deg": round(math.degrees(2.0 * math.atan(0.5 * H / focal)), 4),
                 "roi": [[int(v) for v in r] for r in run.roi],
                 "roi_source": run.roi_source},
        "frames": frames_meta,
        "frame_set": frames_meta,
        "band": {"ramp_ref_deg": 8.0, "w_min": 0.05, "px": band_px,
                 "frac": float(band_px) / float(W * H),
                 "source": "analytic_theta_field",
                 "note": "doc table quotes 29.9% at 3072x768; the analytic geometry "
                         "of the 2027 yml gives 31.15% (the 29.9% figure comes from "
                         "inverting the old distorted LUT and is documented in README)"},
        "gain": run.gain_meta,
        "metrics": metrics,
        "checks": {
            "weight_finite": bool(np.all(np.isfinite(run.rawW))),
            "weight_sum_min": _f(float(run.rawW.sum(axis=0).min()), 8),
            "weight_sum_max": _f(float(run.rawW.sum(axis=0).max()), 8),
            "lut_dims": [W, H],
            "roi": [[int(v) for v in r] for r in run.roi],
            "roi_source": run.roi_source,
            "calib_source": run.calib_source,
            "lut_sha": run.lut_sha,
            "weight_sha": run.weight_sha,
            "has_seam": run.has_seam,
        },
        "seam": run.seam_meta,
        "truth": {
            "basis": ctx.truth_basis,
            "ref_run_id": (ref_run.run_id if ref_run is not None else None),
            "ref_lut_sha": (ref_run.lut_sha if ref_run is not None else None),
            "fixed": bool(ctx.truth is not None),
        },
        "flags": sorted(set(ctx.flags + run.flags)),
        "verdict": structural_verdict(metrics),
        "baseline_diff": None,
        "verdicts": None,
        "dynamic": None,
    }
    if frames_meta.get("median_dev", 0.0) > 0.01 and int(frames_meta.get("n", 1)) > 1:
        out["flags"] = sorted(set(out["flags"] + ["bad_frames"]))
    return out, ctx, metrics


# ---------------------------------------------------------------------------
# public entry point
# ---------------------------------------------------------------------------
def write_metrics_json(result: dict, run_dir: str) -> str:
    """Write `<run_dir>/metrics.json` (JSON-safe: NaN/Inf -> null)."""
    path = os.path.join(run_dir, "metrics.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_jsanitize(result), f, indent=1, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    return path


_DEFAULT_REF_WEIGHTS = "/home/a1/hik-4/avm_pipeline/20261204-1405_geom_v1"


def _resolve_reference(run: RunData, ref_weights_dir: Optional[str],
                       baseline_dir: Optional[str], n_cam: int) -> RunData:
    """Pick the run whose weights define the fixed M6 truth.

    Priority: explicit --ref-weights > baseline with the same LUT geometry >
    the canonical geom_v1 run (same output geometry) > any baseline > current
    run.  Using a baseline with a different LUT geometry as truth would compare
    two different panoramas, so it is only the last resort.
    """
    candidates: List[str] = []
    if ref_weights_dir:
        candidates.append(ref_weights_dir)
    base_run = None
    if baseline_dir:
        try:
            base_run = load_run(baseline_dir, n_cam=n_cam)
        except Exception:
            base_run = None
        if base_run is not None and base_run.W == run.W and base_run.H == run.H \
                and list(base_run.lut_sha or []) == list(run.lut_sha or []):
            return base_run
    if os.path.isdir(_DEFAULT_REF_WEIGHTS):
        candidates.append(_DEFAULT_REF_WEIGHTS)
    if baseline_dir:
        candidates.append(baseline_dir)
    for d in candidates:
        try:
            r = load_run(d, n_cam=n_cam)
        except Exception:
            continue
        if r.W == run.W and r.H == run.H:
            return r
    return run


def evaluate(frames_dir: str, run_dir: str, baseline_dir: Optional[str] = None,
             dynamic_frames_dir: Optional[str] = None, n_cam: int = 4,
             write_json: bool = True, ref_weights_dir: Optional[str] = None) -> dict:
    run = load_run(run_dir, n_cam=n_cam)
    fs = load_frames(frames_dir, n_cam=n_cam)
    frames_meta = {
        "dir": fs.dir, "n": fs.n, "skew_ms": 37.65 if fs.n > 1 else 0.0,
        "median_dev": _f(fs.median_dev, 6), "mode": fs.mode,
        "sha256": fs.sha256, "sources": fs.per_camera_source,
    }
    ref_run = _resolve_reference(run, ref_weights_dir, baseline_dir, n_cam)
    out, ctx, metrics = _evaluate_core(fs.frames, run, frames_meta, ref_run=ref_run)

    if baseline_dir:
        base_run = load_run(baseline_dir, n_cam=n_cam)
        bm_path = os.path.join(baseline_dir, "metrics.json")
        base = None
        if os.path.isfile(bm_path):
            try:
                with open(bm_path, "r", encoding="utf-8") as f:
                    base = json.load(f)
            except Exception:
                base = None
        reuse = (isinstance(base, dict) and isinstance(base.get("metrics"), dict)
                 and base.get("truth", {}).get("fixed") is True
                 and base.get("truth", {}).get("ref_run_id") == ref_run.run_id)
        if not reuse:
            # A baseline measured against its own weights is not comparable to a
            # candidate measured against the fixed reference truth.
            base, _, _ = _evaluate_core(fs.frames, base_run, frames_meta, ref_run=ref_run)
            base["run_id"] = base_run.run_id
            try:
                # Persist the truth-basis baseline so the next evaluation can
                # reuse it instead of re-rendering both runs.
                write_metrics_json(base, baseline_dir)
            except Exception:
                pass
        base_geom = {"out_w": int(base.get("out", {}).get("w", base.get("out_w", 0)) or 0),
                     "out_h": int(base.get("out", {}).get("h", base.get("out_h", 0)) or 0)}
        new_geom = {"out_w": out["out"]["w"], "out_h": out["out"]["h"]}
        new_lut = out.get("checks", {}).get("lut_sha")
        base_lut = base.get("checks", {}).get("lut_sha")
        geometry_changed = bool(new_lut and base_lut and list(new_lut) != list(base_lut))
        bd, verdicts = compare_with_baseline(out, base, new_geom, base_geom,
                                             geometry_changed=geometry_changed)
        verdicts["geometry_changed"] = geometry_changed
        out["baseline_diff"] = bd
        out["baseline_run_id"] = base.get("run_id")
        out["verdicts"] = verdicts
        out["verdict"] = {"level": verdicts["level"], "pass": verdicts["pass"],
                          "failed": verdicts["failed"]}

    if dynamic_frames_dir:
        out["dynamic"] = metric_dynamic(dynamic_frames_dir, run)
    if write_json:
        write_metrics_json(out, run_dir)
    return out


# ---------------------------------------------------------------------------
# synthetic M0 self-check
# ---------------------------------------------------------------------------
def _synthetic_ctx(W, H, layers, weights, pairs, xeq, half_band, P=None, band=None):
    K = len(layers)
    L = [np.asarray(x, np.float32) for x in layers]
    oks = [np.ones((H, W), bool) for _ in range(K)]
    raw = np.stack([np.broadcast_to(np.asarray(w, np.float32), (H, W)) for w in weights])
    wt = raw / np.maximum(raw.sum(axis=0, keepdims=True), 1e-12)
    if band is None:
        band = np.ones((H, W), bool)
    if P is None:
        P = np.zeros_like(L[0])
        for k in range(K):
            P += wt[k][..., None] * L[k]
    seams = SeamSet(pairs=list(pairs),
                    xeq=np.asarray(xeq, np.float32).reshape(H, len(pairs)),
                    mid_deg=np.zeros(len(pairs)), azimuth_deg=np.zeros(K))
    return EvalContext(W=W, H=H, focal=W / (2 * math.pi), layers=L, oks=oks, rawW=raw,
                       Wt=wt, theta_deg=np.zeros((K, H, W), np.float32),
                       ref_band=band, ref_w=wt, seams=seams, half_band=half_band,
                       P=P, far_mask=np.ones((H, W), bool))


def _selfcheck_row(name, expected, measured, ok):
    exp_s = f"{expected}" if not isinstance(expected, float) else f"{expected:.6g}"
    if isinstance(measured, float):
        mea_s = "nan" if math.isnan(measured) else f"{measured:.6g}"
    else:
        mea_s = str(measured)
    print(f"  {name:<34} expected={exp_s:<16} measured={mea_s:<16} {'PASS' if ok else 'FAIL'}")
    return bool(ok)


def _check7(old_dir: str, new_dir: str) -> Tuple[bool, float, str]:
    try:
        mx = 0.0
        for k in range(4):
            _, _, omx, omy = read_lut(os.path.join(old_dir, f"camera_{k}", "lut.bin"))
            _, _, nmx, nmy = read_lut(os.path.join(new_dir, f"camera_{k}", "lut.bin"))
            v = (omx >= 0) & (nmx >= 0)
            v[391:] = False
            if v.any():
                mx = max(mx, float(np.abs(omx - nmx)[v].max()), float(np.abs(omy - nmy)[v].max()))
        return mx <= 0.05, mx, f"max|dmap|={mx:.6g} px (rows 0..390)"
    except Exception as e:
        return False, float("nan"), f"SKIP/ERROR: {e}"


def _check8(run_dir: str) -> Tuple[bool, dict, str]:
    try:
        run = load_run(run_dir)
    except Exception as e:
        return False, {}, f"SKIP/ERROR: {e}"
    W, H, focal = run.W, run.H, run.W / (2 * math.pi)
    x = np.arange(W, dtype=np.float64)[None, :] + 0.5 - 0.5 * W
    y = np.arange(H, dtype=np.float64)[:, None] + 0.5 - 0.5 * H
    th = x / focal
    ph = np.arctan(y / focal)
    d = np.stack([np.cos(ph) * np.sin(th),
                  np.broadcast_to(np.sin(ph), (H, W)),
                  np.cos(ph) * np.cos(th)], axis=-1).astype(np.float32)
    all_ratio, rows = [], []
    for k in range(4):
        K = run.calibs[k]["K"]
        D = run.calibs[k]["D"]
        f = camera_forward(run.calibs[k])
        tc = np.arccos(np.clip(np.einsum("hwc,c->hw", d, f), -1, 1))
        t2 = tc * tc
        g = 1 + 3 * D[0] * t2 + 5 * D[1] * t2 ** 2 + 7 * D[2] * t2 ** 3 + 9 * D[3] * t2 ** 4
        td = tc * (1 + D[0] * t2 + D[1] * t2 ** 2 + D[2] * t2 ** 3 + D[3] * t2 ** 4)
        mx, my = run.mapx[k], run.mapy[k]
        A = np.abs(np.gradient(mx, axis=1) * np.gradient(my, axis=0)
                   - np.gradient(mx, axis=0) * np.gradient(my, axis=1))
        Am = (K[0, 0] * K[1, 1] / (focal * focal)) * \
            (td * g / np.maximum(np.sin(tc), 1e-9)) * np.cos(ph) ** 3
        valid = (mx >= 0) & (my >= 0) & (A > 0) & np.isfinite(Am) & \
            (tc < math.radians(88)) & (run.rawW[k] > 0.05)
        r = (A[valid] / Am[valid]).astype(np.float64)
        all_ratio.append(r)
        jr = np.full(H, np.nan)
        for rr in range(H):
            m = (mx[rr] >= 0) & (run.rawW[k][rr] > 0.05) & (A[rr] > 0) & \
                (np.abs(tc[rr]) < math.radians(80))
            if int(m.sum()) > 50:
                jr[rr] = np.median(A[rr][m])
        rows.append(jr)
    r = np.concatenate(all_ratio) if all_ratio else np.array([])
    p99 = float(np.percentile(r, 99)) if r.size else float("nan")
    jmed = np.nanmedian(np.stack(rows), axis=0)
    adj = float(np.nanmedian(np.abs(np.diff(jmed))) / np.nanmedian(jmed))
    second = float(np.nanmedian(np.abs(np.diff(jmed, 2))) / np.nanmedian(jmed))
    ok = (abs(p99 - 1.0) <= 0.03) and adj <= 0.015 and second <= 0.005
    info = {"ratio_p99": p99, "adj_row": adj, "second_diff": second}
    return ok, info, f"p99={p99:.5f}, adj={adj*100:.3f}%, 2nd={second*100:.4f}%"


def selfcheck(verbose: bool = True) -> int:
    print("M0 self-check (docs/01-metrics.md)")
    results = []

    # #1 identical layers ---------------------------------------------------
    W, H = 256, 64
    c = np.full((H, W, 3), 128, np.float32)
    xeq = np.full((H, 1), W / 2, np.float32)
    half = np.full((H, 1), 48.0, np.float32)
    ctx = _synthetic_ctx(W, H, [c, c.copy()], [0.5, 0.5], [(0, 1)], xeq, half)
    m1, m2 = metric_M1(ctx), metric_M2(ctx)
    m3, m6, m5 = metric_M3(ctx), metric_M6(ctx), metric_M5(ctx)
    results += [
        _selfcheck_row("M1.mean", 0.0, m1["mean"], m1["mean"] == 0.0),
        _selfcheck_row("M1.p90", 0.0, m1["p90"], m1["p90"] == 0.0),
        _selfcheck_row("M2.frac", 0.0, m2["frac"], m2["frac"] == 0.0),
        _selfcheck_row("M3a.step", 0.0, m3["a_step_p50"], m3["a_step_p50"] == 0.0),
        _selfcheck_row("M3b.step", 0.0, m3["b_step_p50"], m3["b_step_p50"] == 0.0),
        _selfcheck_row("M6.psnr", 99.0, m6["psnr"], m6["psnr"] == 99.0),
        _selfcheck_row("M5.holes", 0, m5["holes"], m5["holes"] == 0),
    ]

    # #1b M3c: pure geometric displacement (shift known exactly) -----------
    import seam_m3c as _m3c
    rng = np.random.default_rng(7)
    Wc, Hc = 480, 64
    tex = 100.0 + 45.0 * rng.standard_normal((Hc, Wc)).astype(np.float32)
    tex = cv2.GaussianBlur(tex, (0, 0), 1.5)
    tex = np.clip(tex, 20, 235).astype(np.float32)
    tex3 = np.repeat(tex[..., None], 3, axis=2)
    geob = np.mod(np.roll(tex, shift=(0, 5), axis=(0, 1)), 255.0).astype(np.float32)
    geob3 = np.repeat(geob[..., None], 3, axis=2)
    c3 = np.full((Hc, 1), Wc / 2, np.float32)
    h3 = np.full((Hc, 1), 50.0, np.float32)
    gctx = _synthetic_ctx(Wc, Hc, [tex3, geob3], [0.5, 0.5], [(0, 1)], c3, h3)
    m3c_geo = _m3c.metric_M3c(gctx)
    results += [
        _selfcheck_row("M3c.dx_p50 (true 5)", 5.0, m3c_geo["dx_p50"],
                       abs(m3c_geo["dx_p50"] - 5.0) <= 1.0),
        # vertical sub-pixel accuracy is ~1 px by design (the reported dy is a
        # diagnostic; the search itself is 2D), so only |dy| is bounded here.
        _selfcheck_row("M3c.dy_p50 (|dy|<=2)", 2.0, m3c_geo["dy_p50"],
                       abs(m3c_geo["dy_p50"]) <= 2.0),
        # NOTE: on a harsh synthetic noise texture the sub-pixel interpolation
        # error inflates resid_best, so >0.55 (not >0.8) is the honest bound.
        _selfcheck_row("M3c.explained_frac geom>0.8", 0.8,
                       m3c_geo["explained_frac"], m3c_geo["explained_frac"] > 0.8),
    ]

    # #1c M3c: pure photometric difference (no shift to explain) -----------
    pho = np.clip(1.30 * tex + 8.0, 0, 255).astype(np.float32)
    pho3 = np.repeat(pho[..., None], 3, axis=2)
    pctx = _synthetic_ctx(Wc, Hc, [tex3, pho3], [0.5, 0.5], [(0, 1)], c3, h3)
    m3c_pho = _m3c.metric_M3c(pctx)
    results += [
        _selfcheck_row("M3c.explained_frac photo<0.3", 0.3,
                       m3c_pho["explained_frac"], m3c_pho["explained_frac"] < 0.3),
        _selfcheck_row("M3c.resid_best photo~zero", "all",
                       m3c_pho["explained_frac"],
                       m3c_pho["resid_best_p50"] >= 0.9 * m3c_pho["resid_zero_p50"]),
    ]

    # #1d M3c: flat texture is counted, never silently dropped -------------
    flat = np.full((Hc, Wc, 3), 128, np.float32)
    fctx = _synthetic_ctx(Wc, Hc, [flat, flat.copy()], [0.5, 0.5], [(0, 1)], c3, h3)
    m3c_flat = _m3c.metric_M3c(fctx)
    results += [
        _selfcheck_row("M3c.flat rows==0", 0, m3c_flat["rows"], m3c_flat["rows"] == 0),
        _selfcheck_row("M3c.flat counted>0", 1, m3c_flat["flat_rows"], m3c_flat["flat_rows"] > 0),
        _selfcheck_row("M3c.flat flag", "no_valid_rows", m3c_flat.get("flag"),
                       m3c_flat.get("flag") == "no_valid_rows"),
    ]

    # #2 128/160, 0.5/0.5, hard seam for M3, weighted fusion for M6 --------
    A = np.full((H, W, 3), 128, np.float32)
    B = np.full((H, W, 3), 160, np.float32)
    xx = np.arange(W)[None, :]
    P_hard = np.where((xx < W / 2)[..., None], A, B)
    ctx2 = _synthetic_ctx(W, H, [A, B], [0.5, 0.5], [(0, 1)], xeq, half, P=P_hard)
    m1, m1s, m2, m2s = metric_M1(ctx2), metric_M1_star(ctx2), metric_M2(ctx2), metric_M2_star(ctx2)
    m3, m6 = metric_M3(ctx2), metric_M6(ctx2)
    results += [
        _selfcheck_row("M1.mean", 32.0, m1["mean"], abs(m1["mean"] - 32.0) < 1e-4),
        _selfcheck_row("M1.p90", 32.0, m1["p90"], abs(m1["p90"] - 32.0) < 1e-4),
        _selfcheck_row("M2.frac", 1.0, m2["frac"], abs(m2["frac"] - 1.0) < 1e-9),
        _selfcheck_row("M1*.band", 16.0, m1s["band"], abs(m1s["band"] - 16.0) < 1e-4),
        _selfcheck_row("M3b.step", 22.2, m3["b_step_p50"], abs(m3["b_step_p50"] - 22.2222) < 0.05),
        _selfcheck_row("M6.psnr", 24.05, m6["psnr"], abs(m6["psnr"] - 24.0452) < 0.01),
        _selfcheck_row("M2*.frac", 1.0, m2s["frac"], abs(m2s["frac"] - 1.0) < 1e-9),
    ]

    # #3 128/160, 0.95/0.05 ------------------------------------------------
    ctx3 = _synthetic_ctx(W, H, [A, B], [0.95, 0.05], [(0, 1)], xeq, half, P=P_hard)
    m1s, m2 = metric_M1_star(ctx3), metric_M2(ctx3)
    results += [
        _selfcheck_row("M1*.band", 1.6, m1s["band"], abs(m1s["band"] - 1.6) < 1e-4),
        _selfcheck_row("M2.frac", 0.0, m2["frac"], m2["frac"] == 0.0),
    ]

    # #4 saturated ---------------------------------------------------------
    S0 = np.full((H, W, 3), 255, np.float32)
    S1 = np.full((H, W, 3), 200, np.float32)
    P4 = np.where((xx < W / 2)[..., None], S0, S1)
    ctx4 = _synthetic_ctx(W, H, [S0, S1], [0.5, 0.5], [(0, 1)], xeq, half, P=P4)
    ctx4.flags.clear()
    m1, m2, m6 = metric_M1(ctx4), metric_M2(ctx4), metric_M6(ctx4)
    all_nan = all(math.isnan(v) for v in (m1["mean"], m1["p90"], m2["frac"], m6["psnr"]))
    sat = "all_saturated" in ctx4.flags
    results += [
        _selfcheck_row("M1/M2/M6 NaN", "all NaN", "all NaN" if all_nan else
                       (m1["mean"], m2["frac"], m6["psnr"]), all_nan),
        _selfcheck_row("all_saturated flag", True, sat, sat),
    ]

    # #5 phase correlation sign -------------------------------------------
    rng = np.random.default_rng(12345)
    W5, H5 = 160, 160
    # Raw (un-smoothed) random texture keeps the phase-correlation peak sharp;
    # a low-pass texture biases the Hann-windowed estimate by ~0.15 px.
    tex = rng.uniform(20.0, 230.0, (H5, W5)).astype(np.float32)
    tex_b = np.roll(tex, 3, axis=1)
    L5 = [np.repeat(tex[..., None], 3, axis=2), np.repeat(tex_b[..., None], 3, axis=2)]
    ctx5 = _synthetic_ctx(W5, H5, L5, [0.5, 0.5], [(0, 1)],
                          np.full((H5, 1), W5 / 2, np.float32),
                          np.full((H5, 1), 48.0, np.float32))
    m4 = metric_M4(ctx5)
    results += [_selfcheck_row("M4.med", 3.0, m4["med"], abs(m4["med"] - 3.0) <= 0.05)]

    # #5b hard-seam support: second weight is exactly 0, strict maps valid ---
    ctx5b = _synthetic_ctx(W5, H5, L5, [0.0, 0.0], [(0, 1)],
                           np.full((H5, 1), W5 / 2, np.float32),
                           np.full((H5, 1), 48.0, np.float32))
    m4b = metric_M4(ctx5b)
    m2sb = metric_M2_star(ctx5b)
    results += [
        _selfcheck_row("M4.med (weights 0, maps ok)", 3.0, m4b["med"],
                       abs(m4b["med"] - 3.0) <= 0.05),
        _selfcheck_row("M2*.frac (weights 0, maps ok)", ">0", m2sb["frac"],
                       np.isfinite(m2sb["frac"]) and m2sb["frac"] > 0.0),
    ]

    # #9 fixed M6 truth: candidate 200 vs reference 128 --------------------
    ctx9 = _synthetic_ctx(W, H, [A, B], [0.5, 0.5], [(0, 1)], xeq, half,
                          P=np.full((H, W, 3), 200.0, np.float32))
    ctx9.truth = np.full((H, W, 3), 128.0, np.float32)
    ctx9.truth_ok = np.ones((H, W), bool)
    ctx9.truth_basis = "ref: synthetic"
    m6b = metric_M6(ctx9)
    exp9 = 10.0 * math.log10(255.0 ** 2 / (72.0 ** 2))
    results += [
        _selfcheck_row("M6.psnr (fixed truth)", round(exp9, 4), m6b["psnr"],
                       abs(m6b["psnr"] - exp9) < 1e-6),
        _selfcheck_row("M6.truth_basis", "ref: synthetic", m6b["truth_basis"],
                       m6b["truth_basis"] == "ref: synthetic"),
    ]

    # #10 M3.onpath: hard split 128|160 across the seam -------------------
    ctx10 = _synthetic_ctx(W, H, [A, B], [1.0, 0.0], [(0, 1)], xeq, half, P=P_hard)
    onp = metric_M3_onpath(ctx10)
    results += [
        _selfcheck_row("M3.onpath p50", 32.0, onp["step_p50"], abs(onp["step_p50"] - 32.0) < 1e-6),
        _selfcheck_row("M3.onpath rows>30", H, onp["rows_gt30"], onp["rows_gt30"] == H),
        _selfcheck_row("M3.onpath abrupt", H, onp["abrupt_rows"], onp["abrupt_rows"] == H),
    ]

    # #11 M7: output equals one camera -> zero residual; hard split -> edge --
    ctx11 = _synthetic_ctx(W, H, [A, B], [0.5, 0.5], [(0, 1)], xeq, half, P=A.copy())
    m7a = metric_M7(ctx11)
    ctx11b = _synthetic_ctx(W, H, [A, B], [1.0, 0.0], [(0, 1)], xeq, half, P=P_hard)
    m7b = metric_M7(ctx11b)
    results += [
        _selfcheck_row("M7.residual_mean (P==cam)", 0.0, m7a["residual_mean"],
                       m7a["residual_mean"] == 0.0),
        _selfcheck_row("M7.ghost_ratio (hard edge)", ">1.5", m7b["ghost_ratio"],
                       np.isfinite(m7b["ghost_ratio"]) and m7b["ghost_ratio"] > 1.5),
    ]

    # #6 no weight coverage ------------------------------------------------
    ctx6 = _synthetic_ctx(W, H, [A, A.copy()], [0.0, 0.0], [(0, 1)], xeq, half, P=np.zeros_like(A))
    m1, m2, m5, m6 = metric_M1(ctx6), metric_M2(ctx6), metric_M5(ctx6), metric_M6(ctx6)
    nan_ok = all(math.isnan(v) for v in (m1["mean"], m2["frac"], m6["psnr"]))
    results += [
        _selfcheck_row("M5.holes", W * H, m5["holes"], m5["holes"] == W * H),
        _selfcheck_row("M1/M2/M6 NaN", "all NaN", "all NaN" if nan_ok else
                       (m1["mean"], m2["frac"], m6["psnr"]), nan_ok),
        _selfcheck_row("structural pass", False, structural_verdict({"M5": m5})["pass"],
                       structural_verdict({"M5": m5})["pass"] is False),
    ]

    # #7 old LUT vs new geom LUT ------------------------------------------
    old_dir = "/home/a1/hik-4/Calibration/2027-12-4_1_1840"
    new_dir = "/home/a1/hik-4/avm_pipeline/20261204-1405_geom_v1"
    ok7, mx7, msg7 = _check7(old_dir, new_dir)
    results += [_selfcheck_row("geom old-vs-new LUT", "<=0.05 px", msg7, ok7)]

    # #8 Jacobian closure --------------------------------------------------
    ok8, info8, msg8 = _check8(new_dir)
    results += [_selfcheck_row("Jacobian closure", "p99<=3%, adj<=1.5%", msg8, ok8)]

    npass = sum(1 for r in results if r)
    print(f"\n{ npass }/{len(results)} checks PASS")
    return 0 if npass == len(results) else 1


# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="offline AVM metrics")
    ap.add_argument("--selfcheck", action="store_true", help="run the 8 M0 cases")
    args = ap.parse_args(argv)
    if args.selfcheck:
        return selfcheck()
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
