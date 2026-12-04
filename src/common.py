"""Shared constants and small filesystem helpers for the AVM pipeline.

All values that a caller might want to tune live here or in the module that
owns the algorithm.  Nothing in this module reads global mutable state.

The constants below are frozen by ``docs/01-optimization-spec.md`` §0.3.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Final

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SRC_DIR: Final[Path] = Path(__file__).resolve().parent
PIPELINE_DIR: Final[Path] = SRC_DIR.parent
PROJECT_ROOT: Final[Path] = PIPELINE_DIR.parent
CALIBRATION_ROOT: Final[Path] = PROJECT_ROOT / "Calibration"
DEFAULT_CALIBRATION: Final[Path] = CALIBRATION_ROOT / "2027-12-4_1_1840"
HIK_QUAD_GPU_DIR: Final[Path] = PROJECT_ROOT / "hik-quad_gpu"
GPU_STITCH_BIN: Final[Path] = HIK_QUAD_GPU_DIR / "build-09-a" / "hik_quad_stitch"

# ---------------------------------------------------------------------------
# Panorama geometry / blending constants (spec §0.3)
# ---------------------------------------------------------------------------
CAMERA_COUNT: Final[int] = 4
PANORAMA_WIDTH: Final[int] = 3072
PANORAMA_HEIGHT: Final[int] = 768
PANORAMA_FOV_H_DEG: Final[float] = 360.0
PANORAMA_FOCAL: Final[float] = PANORAMA_WIDTH / (2.0 * 3.141592653589793)
PX_PER_DEG: Final[float] = PANORAMA_WIDTH / 360.0  # 8.533333 px/°
DEG_PER_PX: Final[float] = 360.0 / PANORAMA_WIDTH

DEFAULT_RAMP_DEG: Final[float] = 8.0
DEFAULT_SIGMA_DEG: Final[float] = 35.0
DEFAULT_FEATHER_N: Final[int] = 16
DEFAULT_TRUNC: Final[float] = 1e-3
DEFAULT_BAND_W_MIN: Final[float] = 0.02
DEFAULT_CORRIDOR_PX: Final[int] = 96
DEFAULT_LAMBDA: Final[float] = 0.05
DEFAULT_KAPPA: Final[float] = 0.05

#: Source-space ROI of the 1840x1840 sensor window inside the 3072x2048 frame.
#: The window is centred, hence (3072-1840)//2 = 616 and (2048-1840)//2 = 104.
SOURCE_ROI: Final[tuple[int, int, int, int]] = (616, 104, 1840, 1840)

#: Camera order around the vehicle (smaller azimuth first) and the four seams.
CAMERA_ORDER: Final[tuple[int, ...]] = (0, 3, 2, 1)
SEAM_PAIRS: Final[tuple[tuple[int, int], ...]] = ((1, 0), (0, 3), (3, 2), (2, 1))
PAIR_TO_SEAM: Final[dict[tuple[int, int], int]] = {
    pair: index for index, pair in enumerate(SEAM_PAIRS)
}

# ---------------------------------------------------------------------------
# Binary format constants (spec §1.5, src/lut.cpp)
# ---------------------------------------------------------------------------
HEADER_STRUCT: Final[str] = "<4sHHiiii"
HEADER_SIZE: Final[int] = 24
LUT_MAGIC: Final[bytes] = b"PLUT"
WEIGHT_MAGIC: Final[bytes] = b"PWGT"
FORMAT_VERSION: Final[int] = 1
FORMAT_DTYPE: Final[int] = 0

RUN_ID_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?P<date>\d{8})-(?P<time>\d{4})_(?P<tech>[a-z0-9][a-z0-9-]{0,23})_v(?P<version>\d+)$"
)

_LOG_FORMAT: Final[str] = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def get_logger(name: str = "avm_pipeline") -> logging.Logger:
    """Return a configured module logger without adding duplicate handlers."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt="%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def ensure_dir(path: str | os.PathLike[str]) -> Path:
    """Create *path* (and parents) and return it as a :class:`Path`."""
    result = Path(path)
    result.mkdir(parents=True, exist_ok=True)
    return result


def json_safe(value: Any) -> Any:
    """Recursively convert numpy scalars/arrays and non-finite floats to JSON.

    Non-finite floats become ``None`` so that a rejected gain diagnostic with
    an infinite closure residual still produces strictly valid JSON.
    """
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    try:
        import numpy as np

        if isinstance(value, np.ndarray):
            return json_safe(value.tolist())
        if isinstance(value, np.generic):
            return json_safe(value.item())
    except ImportError:  # pragma: no cover - numpy is a hard dependency
        pass
    return value


def atomic_write_bytes(path: str | os.PathLike[str], data: bytes) -> None:
    """Write *data* to *path* atomically (same directory, fsync then rename)."""
    target = Path(path)
    ensure_dir(target.parent)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
        os.chmod(target, 0o644)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise


def atomic_write_text(path: str | os.PathLike[str], text: str) -> None:
    """UTF-8 (no BOM) atomic text write."""
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: str | os.PathLike[str], payload: Any) -> None:
    """Write canonical, human-readable JSON atomically."""
    text = json.dumps(json_safe(payload), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    atomic_write_text(path, text)


def atomic_write_npy(path: str | os.PathLike[str], array: Any) -> None:
    """Write a ``.npy`` payload atomically without a second in-memory copy."""
    import io

    import numpy as np

    buffer = io.BytesIO()
    np.save(buffer, np.asarray(array), allow_pickle=False)
    atomic_write_bytes(path, buffer.getvalue())


def md5_file(path: str | os.PathLike[str], chunk: int = 1 << 20) -> str:
    """Return the hexadecimal MD5 digest of a file."""
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_file(path: str | os.PathLike[str], chunk: int = 1 << 20) -> str:
    """Return the hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    """Return the hexadecimal SHA-256 digest of an in-memory payload."""
    return hashlib.sha256(data).hexdigest()


def canonical_json_bytes(payload: Any) -> bytes:
    """Canonical JSON used for embedded checksums."""
    return json.dumps(
        json_safe(payload), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def now_local() -> datetime:
    """Current timezone-aware local time (Asia/Shanghai on this host)."""
    return datetime.now().astimezone()


def timestamp_compact(moment: datetime | None = None) -> str:
    """``YYYYMMDD-HHMM`` in local time, the run_id timestamp format."""
    moment = moment or now_local()
    return moment.strftime("%Y%m%d-%H%M")


def timestamp_iso(moment: datetime | None = None) -> str:
    """ISO-8601 local timestamp with seconds precision."""
    moment = moment or now_local()
    return moment.isoformat(timespec="seconds")


def make_run_id(
    tech: str = "base",
    version: int = 1,
    moment: datetime | None = None,
) -> str:
    """Build and validate a run id following ``README.md``.

    ``tech`` must be lowercase ASCII letters/digits/hyphens, at most 24 chars.
    """
    normalized = tech.strip().lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,23}", normalized):
        raise ValueError(
            f"tech must match [a-z0-9][a-z0-9-]{{0,23}}, got {tech!r}"
        )
    if version < 1:
        raise ValueError("version starts at 1")
    run_id = f"{timestamp_compact(moment)}_{normalized}_v{version}"
    validate_run_id(run_id)
    return run_id


def parse_run_id(run_id: str) -> dict[str, str | int]:
    """Parse a run id into its date, time, tech and version components."""
    match = RUN_ID_RE.fullmatch(run_id)
    if not match:
        raise ValueError(f"invalid run_id {run_id!r}")
    return {
        "date": match.group("date"),
        "time": match.group("time"),
        "tech": match.group("tech"),
        "version": int(match.group("version")),
    }


def validate_run_id(run_id: str) -> None:
    """Raise :class:`ValueError` when *run_id* does not follow the README rule."""
    parse_run_id(run_id)


def repo_git_sha() -> str:
    """Best-effort short git SHA of the project checkout."""
    try:
        output = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), "rev-parse", "--short", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return output.stdout.strip() or "unknown"
