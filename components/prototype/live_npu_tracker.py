#!/usr/bin/env python3
"""Live OpenTrack NeuralNet head-tracker prototype (CPU Localizer + NPU PoseEstimator).

Implements strict algorithmic parity with upstream OpenTrack `tracker-neuralnet`:
- Frame 4:3 aspect-ratio & pyramid-multiple center crop (`NeuralNetTracker::copy_frame`)
- 4-level image pyramid with `MIN_WIDTH = 320` and `get_matching_level`
- Intermittent CPU `Localizer` (`288x224`, `INTER_AREA`, `x / 255.0 - 0.5`, IoU < 0.25 gate)
- NPU/ORT `PoseEstimator` (`getRectSubPix`, `INTER_AREA`, 90th-percentile brightness normalization)
- Uncompiled source ONNX `model_version` inspection for rotation coordinate convention
- Pinhole camera intrinsics, perspective off-center rotation correction, neck offset, and
  OpenTrack `Axis` (`TX, TY, TZ` in cm; `Yaw, Pitch, Roll` in deg) output conversion
- Optional 48-byte little-endian `double[6]` OpenTrack UDP output (`--udp 127.0.0.1:4242`)
- No invented pose smoothing/filtering so NPU vs CPU parity remains unobscured.
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import math
import socket
import struct
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

try:
    import cv2
except ImportError as exc:  # pragma: no cover - reported clearly at runtime
    cv2 = None  # type: ignore[assignment]
    _CV2_IMPORT_ERROR = exc
else:
    _CV2_IMPORT_ERROR = None


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / ".npu_cache"

# OpenTrack Axis enum indices (api/plugin-api.hpp)
AXIS_TX = 0
AXIS_TY = 1
AXIS_TZ = 2
AXIS_YAW = 3
AXIS_PITCH = 4
AXIS_ROLL = 5
AXIS_COUNT = 6

HEAD_SIZE_MM = 200.0
FPS_RC = 0.25


def _require_cv2() -> Any:
    if cv2 is None:
        raise RuntimeError(f"OpenCV (cv2) is required: {_CV2_IMPORT_ERROR}")
    return cv2


def default_model_path(filename: str) -> Path:
    """Resolve stock model from workspace `models/` or upstream `external/opentrack/`."""
    candidates = [
        REPO_ROOT / "models" / filename,
        REPO_ROOT / "external" / "opentrack" / "tracker-neuralnet" / "models" / filename,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


# ---------------------------------------------------------------------------
# Uncompiled ONNX ModelProto metadata parser (zero external `onnx` dependency)
# ---------------------------------------------------------------------------


def _read_varint(buf: bytes | memoryview, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    n = len(buf)
    while pos < n:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
        if shift > 70:
            raise ValueError("Invalid protobuf varint in ONNX header")
    raise ValueError("Truncated protobuf varint in ONNX header")


def resolve_uncompiled_source_model(model_path: Path) -> Path:
    """Ensure metadata comes from the uncompiled stock ONNX file even if a `.compiled.onnx` path is given."""
    p = Path(model_path)
    name_lower = p.name.lower()
    if name_lower.endswith(".compiled.onnx"):
        stem_base = p.name[: -len(".compiled.onnx")] + ".onnx"
        candidates = [
            p.with_name(stem_base),
            REPO_ROOT / "models" / stem_base,
            REPO_ROOT / "external" / "opentrack" / "tracker-neuralnet" / "models" / stem_base,
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
    return p


def read_onnx_model_metadata(model_path: Path) -> dict[str, Any]:
    """Read top-level ONNX ModelProto fields (`model_version`, `ir_version`, `metadata_props`) from file."""
    src_path = resolve_uncompiled_source_model(model_path)
    raw = src_path.read_bytes()
    view = memoryview(raw)
    pos = 0
    n = len(view)
    meta: dict[str, Any] = {
        "source_path": str(src_path),
        "ir_version": 0,
        "model_version": 0,
        "producer_name": "",
        "doc_string": "",
        "metadata_props": {},
    }
    while pos < n:
        tag, pos = _read_varint(view, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 0:  # varint
            val, pos = _read_varint(view, pos)
            if val >= (1 << 63):
                val -= 1 << 64
            if field_num == 1:
                meta["ir_version"] = int(val)
            elif field_num == 5:
                meta["model_version"] = int(val)
        elif wire_type == 1:  # 64-bit
            pos += 8
        elif wire_type == 2:  # length-delimited
            length, pos = _read_varint(view, pos)
            end = pos + length
            if end > n:
                raise ValueError("Truncated length-delimited field in ONNX header")
            if field_num == 2:
                meta["producer_name"] = bytes(view[pos:end]).decode("utf-8", errors="replace")
            elif field_num == 6:
                meta["doc_string"] = bytes(view[pos:end]).decode("utf-8", errors="replace")
            elif field_num == 14:  # StringStringEntryProto
                sub = view[pos:end]
                spos = 0
                key = ""
                val_str = ""
                while spos < len(sub):
                    stag, spos = _read_varint(sub, spos)
                    sfield = stag >> 3
                    swire = stag & 0x07
                    if swire == 2:
                        slen, spos = _read_varint(sub, spos)
                        sval = bytes(sub[spos : spos + slen]).decode("utf-8", errors="replace")
                        spos += slen
                        if sfield == 1:
                            key = sval
                        elif sfield == 2:
                            val_str = sval
                    elif swire == 0:
                        _, spos = _read_varint(sub, spos)
                    elif swire == 1:
                        spos += 8
                    elif swire == 5:
                        spos += 4
                    else:
                        break
                if key:
                    meta["metadata_props"][key] = val_str
            pos = end
        elif wire_type == 5:  # 32-bit
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire_type} in ONNX header")
    return meta


def normalize_opentrack_model_version(raw_version: int) -> int:
    """Match OpenTrack `PoseEstimator` version clamping (`model_adapters.cpp`)."""
    if raw_version <= 0 or raw_version > 4:
        return 1
    return int(raw_version)


def resolve_pose_model_version(source_model_path: Path | None, session: Any | None = None) -> int:
    """Resolve OpenTrack `model_version_` from the uncompiled source ONNX model first."""
    if source_model_path is not None:
        meta = read_onnx_model_metadata(Path(source_model_path))
        return normalize_opentrack_model_version(int(meta["model_version"]))
    if session is not None and hasattr(session, "get_modelmeta"):
        raw = int(getattr(session.get_modelmeta(), "version", 0))
        return normalize_opentrack_model_version(raw)
    return 1


# ---------------------------------------------------------------------------
# Geometry, Quaternion, Pyramid, Normalization & Coordinate Transforms
# ---------------------------------------------------------------------------


def sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-float(x))
        return 1.0 / (1.0 + z)
    z = math.exp(float(x))
    return z / (1.0 + z)


def saturate_cast_int(val: float) -> int:
    """Match OpenCV `cv::saturate_cast<int>(float)` (`cvRound` round-half-to-even)."""
    if not math.isfinite(val):
        return 0
    rounded = int(round(float(val)))
    return max(-2147483648, min(2147483647, rounded))


@dataclasses.dataclass(frozen=True)
class Rect2f:
    x: float
    y: float
    width: float
    height: float

    @property
    def tl(self) -> tuple[float, float]:
        return (self.x, self.y)

    @property
    def br(self) -> tuple[float, float]:
        return (self.x + self.width, self.y + self.height)

    @property
    def area(self) -> float:
        return self.width * self.height

    def to_cv_rect(self) -> tuple[int, int, int, int]:
        """Match C++ implicit `cv::Rect2f` -> `cv::Rect` conversion in `PoseEstimator::run`."""
        return (
            saturate_cast_int(self.x),
            saturate_cast_int(self.y),
            saturate_cast_int(self.width),
            saturate_cast_int(self.height),
        )


@dataclasses.dataclass(frozen=True)
class Quatf:
    """Quaternion `(w, x, y, z)` matching `cv::Quatf` in OpenCV."""

    w: float
    x: float
    y: float
    z: float

    def conjugate(self) -> "Quatf":
        return Quatf(self.w, -self.x, -self.y, -self.z)

    def norm(self) -> float:
        return math.sqrt(self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z)

    def normalize(self) -> "Quatf":
        n = self.norm()
        if n < 1.0e-12:
            return Quatf(1.0, 0.0, 0.0, 0.0)
        inv_n = 1.0 / n
        return Quatf(self.w * inv_n, self.x * inv_n, self.y * inv_n, self.z * inv_n)

    def __mul__(self, other: "Quatf") -> "Quatf":
        return Quatf(
            self.w * other.w - self.x * other.x - self.y * other.y - self.z * other.z,
            self.x * other.w + self.w * other.x + self.y * other.z - self.z * other.y,
            self.y * other.w + self.w * other.y + self.z * other.x - self.x * other.z,
            self.z * other.w + self.w * other.z + self.x * other.y - self.y * other.x,
        )

    @staticmethod
    def create_from_angle_axis(angle: float, axis: Sequence[float]) -> "Quatf":
        ax, ay, az = float(axis[0]), float(axis[1]), float(axis[2])
        v_norm = math.sqrt(ax * ax + ay * ay + az * az)
        if v_norm < 1.0e-12:
            return Quatf(1.0, 0.0, 0.0, 0.0)
        half = 0.5 * float(angle)
        sin_norm = math.sin(half) / v_norm
        return Quatf(math.cos(half), sin_norm * ax, sin_norm * ay, sin_norm * az)

    def to_rot_mat_3x3(self, assume_unit: bool = True) -> np.ndarray:
        """Match `cv::Quatf::toRotMat3x3`."""
        q = self if assume_unit else self.normalize()
        a, b, c, d = q.w, q.x, q.y, q.z
        return np.array(
            [
                [1.0 - 2.0 * (c * c + d * d), 2.0 * (b * c - a * d), 2.0 * (b * d + a * c)],
                [2.0 * (b * c + a * d), 1.0 - 2.0 * (b * b + d * d), 2.0 * (c * d - a * b)],
                [2.0 * (b * d - a * c), 2.0 * (c * d + a * b), 1.0 - 2.0 * (b * b + c * c)],
            ],
            dtype=np.float32,
        )


def rotate_vec(q: Quatf, v: Sequence[float]) -> np.ndarray:
    """Match `cvcontrib::rotate(const cv::Quatf& q, const cv::Vec3f& v)`."""
    r = q * Quatf(0.0, float(v[0]), float(v[1]), float(v[2])) * q.conjugate()
    return np.array([r.x, r.y, r.z], dtype=np.float32)


def image_to_world_quat(q: Quatf) -> Quatf:
    """Match `image_to_world(cv::Quatf)` in `ftnoir_tracker_neuralnet.cpp`."""
    # std::swap(q[1], q[3]); q[1] = -q[1]; q[2] = -q[2]; q[3] = -q[3];
    return Quatf(q.w, -q.z, -q.y, -q.x)


def world_to_image_quat(q: Quatf) -> Quatf:
    """Match `world_to_image(cv::Quatf)` (involutory)."""
    return image_to_world_quat(q)


@dataclasses.dataclass(frozen=True)
class CamIntrinsics:
    focal_length_w: float
    focal_length_h: float
    fov_w: float
    fov_h: float


@dataclasses.dataclass
class TrackerSettings:
    """Settings matching `neuralnet_tracker_ns::Settings` defaults in `ftnoir_tracker_neuralnet.h`."""

    offset_fwd: float = -100.0  # mm
    offset_up: float = 0.0  # mm
    offset_right: float = 0.0  # mm
    fov: float = 56.0  # diagonal FOV in degrees
    roi_filter_alpha: float = 1.0
    roi_zoom: float = 1.0
    num_threads: int = 2
    show_network_input: bool = False


@dataclasses.dataclass(frozen=True)
class FaceDetection:
    rotation: Quatf
    rotaxis_cov_tril: np.ndarray
    box: Rect2f
    center: tuple[float, float]
    size: float
    center_size_cov_tril: np.ndarray


@dataclasses.dataclass(frozen=True)
class QuatPose:
    rot: Quatf
    pos: np.ndarray  # float32 shape (3,), world mm


@dataclasses.dataclass(frozen=True)
class AffinePose:
    R: np.ndarray  # float32 shape (3, 3)
    t: np.ndarray  # float32 shape (3,)


def make_intrinsics(aspect_ratio: float, fov_deg: float = 56.0) -> CamIntrinsics:
    """Match `make_intrinsics` in `ftnoir_tracker_neuralnet.cpp`."""
    diag_fov = float(fov_deg) * math.pi / 180.0
    aspect_2 = float(aspect_ratio) * float(aspect_ratio)
    fov_w = 2.0 * math.atan(math.tan(diag_fov / 2.0) / math.sqrt(1.0 + 1.0 / aspect_2))
    fov_h = 2.0 * math.atan(math.tan(diag_fov / 2.0) / math.sqrt(1.0 + aspect_2))
    focal_length_w = 1.0 / math.tan(0.5 * fov_w)
    focal_length_h = 1.0 / math.tan(0.5 * fov_h)
    return CamIntrinsics(
        focal_length_w=float(np.float32(focal_length_w)),
        focal_length_h=float(np.float32(focal_length_h)),
        fov_w=float(np.float32(fov_w)),
        fov_h=float(np.float32(fov_h)),
    )


def make_crop_rect_for_aspect(
    width: int, height: int, aspect_w: int = 4, aspect_h: int = 3
) -> tuple[int, int, int, int]:
    """Match `make_crop_rect_for_aspect` in `preview.cpp`."""
    if width * aspect_h > aspect_w * height:
        new_w = (aspect_w * height) // aspect_h
        return ((width - new_w) // 2, 0, new_w, height)
    new_h = (aspect_h * width) // aspect_w
    return (0, (height - new_h) // 2, width, new_h)


def make_crop_rect_multiple_of(width: int, height: int, multiple: int) -> tuple[int, int, int, int]:
    """Match `make_crop_rect_multiple_of` in `ftnoir_tracker_neuralnet.cpp`."""
    new_w = (width // multiple) * multiple
    new_h = (height // multiple) * multiple
    return ((width - new_w) // 2, (height - new_h) // 2, new_w, new_h)


def tracking_crop(width: int, height: int) -> tuple[int, int, int, int]:
    x, y, w, h = make_crop_rect_for_aspect(width, height)
    dx, dy, w, h = make_crop_rect_multiple_of(w, h, 1 << (ImagePyramid.MAX_LEVELS - 1))
    return x + dx, y + dy, w, h


def prepare_camera_frame(frame: np.ndarray) -> np.ndarray:
    """Match `NeuralNetTracker::copy_frame`: 4:3 center-crop + multiple-of-8 center-crop."""
    if frame.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image array, got shape {frame.shape}")
    if frame.ndim == 3 and frame.shape[2] == 4:
        _cv2 = _require_cv2()
        frame = _cv2.cvtColor(frame, _cv2.COLOR_BGRA2BGR)
    if frame.ndim == 3 and frame.shape[2] not in (1, 3):
        raise ValueError(f"Unsupported channel count: {frame.shape[2]}")
    if frame.ndim == 3 and frame.shape[2] == 1:
        frame = frame[:, :, 0]

    rx, ry, rw, rh = tracking_crop(frame.shape[1], frame.shape[0])
    img = frame[ry : ry + rh, rx : rx + rw]
    return np.ascontiguousarray(img)


def squarize_rect(r: Rect2f) -> Rect2f:
    cx = r.x + 0.5 * r.width
    cy = r.y + 0.5 * r.height
    sz = max(r.height, r.width)
    return Rect2f(cx - 0.5 * sz, cy - 0.5 * sz, sz, sz)


def expand_rect(r: Rect2f, factor: float) -> Rect2f:
    new_w = r.width * factor
    new_h = r.height * factor
    new_x = r.x + 0.5 * (r.width - new_w)
    new_y = r.y + 0.5 * (r.height - new_h)
    return Rect2f(new_x, new_y, new_w, new_h)


def ewa_filter_rect(last: Rect2f, current: Rect2f, alpha: float) -> Rect2f:
    last_cx = last.x + 0.5 * last.width
    last_cy = last.y + 0.5 * last.height
    cur_cx = current.x + 0.5 * current.width
    cur_cy = current.y + 0.5 * current.height
    new_w = last.width + alpha * (current.width - last.width)
    new_h = last.height + alpha * (current.height - last.height)
    new_cx = last_cx + alpha * (cur_cx - last_cx)
    new_cy = last_cy + alpha * (cur_cy - last_cy)
    return Rect2f(new_cx - 0.5 * new_w, new_cy - 0.5 * new_h, new_w, new_h)


def scaled_rect(r: Rect2f, factor: float) -> Rect2f:
    return Rect2f(r.x * factor, r.y * factor, r.width * factor, r.height * factor)


def scaled_face(face: FaceDetection, factor: float) -> FaceDetection:
    return FaceDetection(
        rotation=face.rotation,
        rotaxis_cov_tril=face.rotaxis_cov_tril,
        box=scaled_rect(face.box, factor),
        center=(face.center[0] * factor, face.center[1] * factor),
        size=face.size * factor,
        center_size_cov_tril=face.center_size_cov_tril * np.float32(factor),
    )


def iou_rect(a: Rect2f, b: Rect2f) -> float:
    """Match `iou(const cv::Rect_<T>& a, const cv::Rect_<T>& b)`."""
    if a.width <= 0.0 or a.height <= 0.0 or b.width <= 0.0 or b.height <= 0.0:
        inter_area = 0.0
    else:
        x1 = max(a.x, b.x)
        y1 = max(a.y, b.y)
        x2 = min(a.x + a.width, b.x + b.width)
        y2 = min(a.y + a.height, b.y + b.height)
        iw = x2 - x1
        ih = y2 - y1
        inter_area = (iw * ih) if (iw > 0.0 and ih > 0.0) else 0.0
    denom = a.area + b.area - inter_area
    if denom == 0.0:
        return 0.0
    return float(inter_area / denom)


def unnormalize_rect(x0_n: float, y0_n: float, x1_n: float, y1_n: float, h: int, w: int) -> Rect2f:
    """Match `unnormalize` in `model_adapters.cpp`."""
    x0 = 0.5 * (x0_n + 1.0) * w
    y0 = 0.5 * (y0_n + 1.0) * h
    x1 = 0.5 * (x1_n + 1.0) * w
    y1 = 0.5 * (y1_n + 1.0) * h
    return Rect2f(float(x0), float(y0), float(x1 - x0), float(y1 - y0))


class ImagePyramid:
    """Match `neuralnet_tracker_ns::ImagePyramid` (`ftnoir_tracker_neuralnet.h`/`.cpp`)."""

    MAX_LEVELS = 4
    MIN_WIDTH = 320
    max_levels = MAX_LEVELS

    def __init__(self) -> None:
        self._images: list[np.ndarray] = []
        self._greyscale: list[np.ndarray] = []
        self._depth: int = 0

    def init(self, image: np.ndarray) -> None:
        _cv2 = _require_cv2()
        is_color = image.ndim == 3 and image.shape[2] == 3
        images: list[np.ndarray] = [image]
        while len(images) < self.MAX_LEVELS and images[-1].shape[1] >= (self.MIN_WIDTH * 2):
            images.append(_cv2.pyrDown(images[-1]))
        greyscale: list[np.ndarray] = []
        for lvl_img in images:
            if is_color:
                greyscale.append(_cv2.cvtColor(lvl_img, _cv2.COLOR_BGR2GRAY))
            else:
                greyscale.append(lvl_img if lvl_img.ndim == 2 else lvl_img[:, :, 0])
        self._images = images
        self._greyscale = greyscale
        self._depth = len(images)

    def image(self, level: int = 0) -> np.ndarray:
        return self._images[level]

    def greyscale(self, level: int = 0) -> np.ndarray:
        return self._greyscale[level]

    def coarsest_greyscale(self) -> np.ndarray:
        return self._greyscale[self._depth - 1]

    def coarsest_image(self) -> np.ndarray:
        return self._images[self._depth - 1]

    def depth(self) -> int:
        return self._depth


def get_matching_level(
    pyramid: ImagePyramid,
    current_level: int,
    current_roi_width: float,
    desired_roi_width: float,
) -> tuple[float, int]:
    """Match `get_matching_level` in `ftnoir_tracker_neuralnet.cpp`."""
    if not (0 <= current_level < pyramid.depth()):
        raise ValueError(f"current_level {current_level} out of range [0, {pyramid.depth()})")
    full_image = pyramid.image(0)
    current_image = pyramid.image(current_level)
    full_size_width = (float(full_image.shape[0]) / float(current_image.shape[0])) * float(
        current_roi_width
    )
    if full_size_width <= 0.0 or desired_roi_width <= 0.0:
        depth = 0
    else:
        fdepth = math.log2(full_size_width / float(desired_roi_width))
        depth = max(0, min(pyramid.depth() - 1, int(math.floor(fdepth))))
    factor = float(pyramid.image(depth).shape[0]) / float(current_image.shape[0])
    return (float(np.float32(factor)), depth)


def find_input_intensity_quantile(frame: np.ndarray, percentage: float) -> int:
    """Match `find_input_intensity_quantile` in `model_adapters.cpp`."""
    if frame.dtype != np.uint8:
        raise ValueError(f"Expected uint8 frame, got {frame.dtype}")
    counts = np.bincount(frame.ravel(), minlength=256)
    num_pixels_quantile = int(
        np.float32(frame.size) * np.float32(percentage) * np.float32(0.01)
    )
    accum = 0
    for i in range(256):
        accum += int(counts[i])
        if accum > num_pixels_quantile:
            return i
    return 0


def normalize_brightness(frame: np.ndarray) -> np.ndarray:
    """Match `normalize_brightness` in `model_adapters.cpp`."""
    pct = 90.0
    brightness = find_input_intensity_quantile(frame, pct)
    if brightness < 127:
        alpha = float(np.float32(pct) / np.float32(100.0) * np.float32(0.5)) / float(
            max(5, brightness)
        )
    else:
        alpha = 1.0 / 255.0
    beta = -0.5
    return np.ascontiguousarray((frame.astype(np.float64) * alpha + beta).astype(np.float32))


def image_to_world_pos(
    x: float,
    y: float,
    size: float,
    reference_size_in_mm: float,
    image_size_wh: tuple[int, int],
    intrinsics: CamIntrinsics,
) -> np.ndarray:
    """Match `image_to_world` (position) in `ftnoir_tracker_neuralnet.cpp`."""
    w, h = float(image_size_wh[0]), float(image_size_wh[1])
    head_size_vertical = 2.0 * float(size)
    xpos = -(intrinsics.focal_length_w * w * 0.5) / head_size_vertical * float(reference_size_in_mm)
    zpos = (float(x) / w * 2.0 - 1.0) * xpos / intrinsics.focal_length_w
    ypos = (float(y) / h * 2.0 - 1.0) * xpos / intrinsics.focal_length_h
    return np.array([xpos, ypos, zpos], dtype=np.float32)


def world_to_image_pos(
    pos: Sequence[float],
    image_size_wh: tuple[int, int],
    intrinsics: CamIntrinsics,
) -> tuple[float, float]:
    """Match `world_to_image` (position) in `ftnoir_tracker_neuralnet.cpp`."""
    w, h = float(image_size_wh[0]), float(image_size_wh[1])
    px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
    if abs(px) < 1.0e-9:
        return (0.5 * w, 0.5 * h)
    xscr = (pz / px) * intrinsics.focal_length_w
    yscr = (py / px) * intrinsics.focal_length_h
    x = (xscr + 1.0) * 0.5 * w
    y = (yscr + 1.0) * 0.5 * h
    return (float(x), float(y))


def rotation_from_two_vectors(a: Sequence[float], b: Sequence[float]) -> Quatf:
    """Match `rotation_from_two_vectors` in `ftnoir_tracker_neuralnet.cpp`."""
    av = np.array([a[0], a[1], a[2]], dtype=np.float32)
    bv = np.array([b[0], b[1], b[2]], dtype=np.float32)
    axis = np.cross(av, bv)
    dot = float(np.dot(av, bv))
    length = float(np.linalg.norm(axis))
    with np.errstate(divide="ignore", invalid="ignore"):
        normed_axis = axis / np.float32(length)
    angle = float(math.atan2(length, dot))
    if not (
        length > 0.0
        and math.isfinite(float(normed_axis[0]))
        and math.isfinite(float(normed_axis[1]))
        and math.isfinite(float(normed_axis[2]))
    ):
        angle = 0.0
        normed_axis = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    return Quatf.create_from_angle_axis(angle, normed_axis)


def compute_rotation_correction(p: Sequence[float]) -> Quatf:
    """Match `compute_rotation_correction` in `ftnoir_tracker_neuralnet.cpp`."""
    return rotation_from_two_vectors((-1.0, 0.0, 0.0), p)


def transform_to_world_pose(
    face_rotation: Quatf,
    face_xy: tuple[float, float],
    face_size: float,
    reference_size_wh: tuple[int, int],
    intrinsics: CamIntrinsics,
    settings: TrackerSettings,
) -> QuatPose:
    """Match `NeuralNetTracker::transform_to_world_pose` in `ftnoir_tracker_neuralnet.cpp`."""
    face_world_pos = image_to_world_pos(
        face_xy[0],
        face_xy[1],
        face_size,
        HEAD_SIZE_MM,
        reference_size_wh,
        intrinsics,
    )
    rot_correction = compute_rotation_correction(face_world_pos)
    rot = rot_correction * image_to_world_quat(face_rotation)
    local_offset = np.array(
        [settings.offset_fwd, settings.offset_up, settings.offset_right],
        dtype=np.float32,
    )
    offset = rotate_vec(rot, local_offset)
    pos = face_world_pos + offset
    return QuatPose(rot=rot, pos=pos.astype(np.float32))


def affine_to_opentrack_data(pose: AffinePose | None, tracked: bool = True) -> np.ndarray:
    """Match `NeuralNetTracker::data(double* data)` (`[TX, TY, TZ, Yaw, Pitch, Roll]`)."""
    out = np.full((AXIS_COUNT,), np.nan, dtype=np.float64)
    if not tracked or pose is None:
        return out

    R = pose.R
    t = pose.t
    # Columns mx = R[:, 0], my = R[:, 1], mz = R[:, 2]
    mx0, mx1, mx2 = float(R[0, 0]), float(R[1, 0]), float(R[2, 0])
    my1 = float(R[1, 1])
    mz1 = float(R[1, 2])

    yaw = math.atan2(mx2, mx0)
    pitch = -math.atan2(-mx1, math.sqrt(mx2 * mx2 + mx0 * mx0))
    roll = math.atan2(-mz1, my1)

    rad2deg = 180.0 / math.pi
    out[AXIS_YAW] = rad2deg * yaw
    out[AXIS_PITCH] = rad2deg * pitch
    out[AXIS_ROLL] = -rad2deg * roll

    # Convert mm -> cm with OpenTrack axis mapping
    out[AXIS_TX] = -float(t[2]) * 0.1
    out[AXIS_TY] = float(t[1]) * 0.1
    out[AXIS_TZ] = -float(t[0]) * 0.1
    return out


# ---------------------------------------------------------------------------
# Model Adapters (`Localizer` and `PoseEstimator` matching `model_adapters.cpp`)
# ---------------------------------------------------------------------------


class LocalizerAdapter:
    """Stock OpenTrack `Localizer` adapter (`288x224`, CPU ORT session)."""

    INPUT_IMG_WIDTH = 288
    INPUT_IMG_HEIGHT = 224

    def __init__(self, session: Any) -> None:
        self._session = session
        inputs = session.get_inputs()
        outputs = session.get_outputs()
        self._input_name = inputs[0].name if inputs else "x"
        self._output_name = outputs[0].name if outputs else "logit_box"
        self._last_inference_ms: float = 0.0

    def run(self, frame: np.ndarray) -> tuple[float, Rect2f]:
        _cv2 = _require_cv2()
        if frame.ndim != 2:
            raise ValueError(f"Localizer expects 2D greyscale frame, got shape {frame.shape}")
        scaled = _cv2.resize(
            frame,
            (self.INPUT_IMG_WIDTH, self.INPUT_IMG_HEIGHT),
            interpolation=_cv2.INTER_AREA,
        )
        input_mat = np.ascontiguousarray(
            (scaled.astype(np.float64) * (1.0 / 255.0) - 0.5).astype(np.float32)
        )
        tensor = input_mat.reshape(1, 1, self.INPUT_IMG_HEIGHT, self.INPUT_IMG_WIDTH)

        t0 = time.perf_counter()
        raw_out = self._session.run([self._output_name], {self._input_name: tensor})[0]
        self._last_inference_ms = (time.perf_counter() - t0) * 1000.0

        results = np.asarray(raw_out, dtype=np.float32).reshape(-1)
        if results.size < 5:
            raise RuntimeError(f"Unexpected localizer output shape {np.shape(raw_out)}")
        roi = unnormalize_rect(
            float(results[1]),
            float(results[2]),
            float(results[3]),
            float(results[4]),
            frame.shape[0],
            frame.shape[1],
        )
        score = sigmoid(float(results[0]))
        return (score, roi)

    def last_inference_time_millis(self) -> float:
        return self._last_inference_ms


class PoseEstimatorAdapter:
    """Stock OpenTrack `PoseEstimator` adapter (NPU or CPU ORT session)."""

    def __init__(self, session: Any, source_model_path: Path | None = None) -> None:
        self._session = session
        self._source_model_path = Path(source_model_path) if source_model_path is not None else None
        self.model_version: int = resolve_pose_model_version(self._source_model_path, session)

        inputs = session.get_inputs()
        if not inputs:
            raise ValueError("Pose model must take at least one input tensor")
        in_shape = inputs[0].shape
        if len(in_shape) != 4:
            raise ValueError(f"Pose model input tensor must be 4D (NCHW), got {in_shape}")
        self._input_h = int(in_shape[2])
        self._input_w = int(in_shape[3])
        self._input_name = inputs[0].name

        outputs = session.get_outputs()
        if len(outputs) < 2:
            raise RuntimeError("Invalid Pose Model: must have at least two outputs")
        self._output_names = [o.name for o in outputs]
        output_set = set(self._output_names)

        self._has_uncertainty = (
            ("rotaxis_scales_tril" in output_set or "rotaxis_std" in output_set)
            and (
                "pos_size_std" in output_set
                or "pos_size_scales" in output_set
                or "pos_size_scales_tril" in output_set
            )
        )
        self._pos_scale_uncertainty_is_matrix = "pos_size_scales_tril" in output_set
        self._last_inference_ms: float = 0.0
        self._last_input_mat: np.ndarray | None = None

    def input_image_size(self) -> tuple[int, int]:
        """Return `(width, height)` matching `cv::Size`."""
        return (self._input_w, self._input_h)

    def has_uncertainty(self) -> bool:
        return self._has_uncertainty

    def last_inference_time_millis(self) -> float:
        return self._last_inference_ms

    def last_network_input(self) -> np.ndarray | None:
        if self._last_input_mat is None:
            return None
        _cv2 = _require_cv2()
        u8 = np.clip(
            np.rint(self._last_input_mat.astype(np.float64) * 255.0 + 127.0), 0, 255
        ).astype(np.uint8)
        return _cv2.cvtColor(u8, _cv2.COLOR_GRAY2BGR)

    def run(self, frame: np.ndarray, box: Rect2f | tuple[int, int, int, int]) -> FaceDetection | None:
        _cv2 = _require_cv2()
        if frame.ndim != 2:
            raise ValueError(f"PoseEstimator expects 2D greyscale frame, got shape {frame.shape}")

        if isinstance(box, Rect2f):
            bx, by, bw, bh = box.to_cv_rect()
        else:
            bx, by, bw, bh = int(box[0]), int(box[1]), int(box[2]), int(box[3])

        patch_size = max(bw, bh)
        if patch_size <= 0:
            return None

        rows, cols = frame.shape[:2]
        cx = max(0.0, min(float(cols), float(bx) + 0.5 * float(bw)))
        cy = max(0.0, min(float(rows), float(by) + 0.5 * float(bh)))

        try:
            cropped = _cv2.getRectSubPix(frame, (patch_size, patch_size), (cx, cy))
        except Exception:
            return None

        if cropped is None or cropped.shape[0] != patch_size or cropped.shape[1] != patch_size:
            return None

        scaled = _cv2.resize(
            cropped,
            (self._input_w, self._input_h),
            interpolation=_cv2.INTER_AREA,
        )
        input_mat = normalize_brightness(scaled)
        self._last_input_mat = input_mat
        tensor = input_mat.reshape(1, 1, self._input_h, self._input_w)

        t0 = time.perf_counter()
        try:
            raw_outputs = self._session.run(self._output_names, {self._input_name: tensor})
        except Exception:
            return None
        self._last_inference_ms = (time.perf_counter() - t0) * 1000.0

        out_map = dict(zip(self._output_names, raw_outputs))
        output_coord = np.asarray(out_map["pos_size"], dtype=np.float32).reshape(3)
        output_quat = np.asarray(out_map["quat"], dtype=np.float32).reshape(4)
        output_box = np.asarray(out_map["box"], dtype=np.float32).reshape(4)

        center_size_cov_tril = np.zeros((3, 3), dtype=np.float32)
        rotaxis_scales_tril = np.zeros((3, 3), dtype=np.float32)
        if self._has_uncertainty:
            if self._pos_scale_uncertainty_is_matrix:
                center_size_cov_tril = (
                    np.asarray(out_map["pos_size_scales_tril"], dtype=np.float32)
                    .reshape(3, 3)
                    .copy()
                )
            else:
                std_key = "pos_size_scales" if "pos_size_scales" in out_map else "pos_size_std"
                std_vec = np.asarray(out_map[std_key], dtype=np.float32).reshape(3)
                center_size_cov_tril[0, 0] = std_vec[0]
                center_size_cov_tril[1, 1] = std_vec[1]
                center_size_cov_tril[2, 2] = std_vec[2]
            center_size_cov_tril *= np.float32(0.5 * patch_size)

            rot_key = (
                "rotaxis_scales_tril" if "rotaxis_scales_tril" in out_map else "rotaxis_std"
            )
            rotaxis_scales_tril = np.asarray(out_map[rot_key], dtype=np.float32).reshape(3, 3).copy()

        half_patch = 0.5 * float(patch_size)
        center = (
            cx + half_patch * float(output_coord[0]),
            cy + half_patch * float(output_coord[1]),
        )
        size = half_patch * float(output_coord[2])

        rotation = Quatf(
            float(output_quat[3]),
            float(output_quat[0]),
            float(output_quat[1]),
            float(output_quat[2]),
        )
        if self.model_version < 2:
            rotation = world_to_image_quat(rotation)

        outbox = Rect2f(
            cx + half_patch * float(output_box[0]),
            cy + half_patch * float(output_box[1]),
            half_patch * float(output_box[2] - output_box[0]),
            half_patch * float(output_box[3] - output_box[1]),
        )
        return FaceDetection(
            rotation=rotation,
            rotaxis_cov_tril=rotaxis_scales_tril,
            box=outbox,
            center=center,
            size=float(size),
            center_size_cov_tril=center_size_cov_tril,
        )


# ---------------------------------------------------------------------------
# Stateful NeuralNetTracker Pipeline (`NeuralNetTracker::detect` parity)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class FrameTrackResult:
    tracked: bool
    pose_data: np.ndarray  # float64[6]: [TX, TY, TZ, Yaw, Pitch, Roll] (cm, deg)
    pose_affine: AffinePose | None
    face: FaceDetection | None
    last_roi: Rect2f | None
    last_localizer_roi: Rect2f | None
    ran_localizer: bool
    localizer_score: float | None
    localizer_ms: float
    last_localizer_ms: float
    pose_ms: float
    last_pose_ms: float
    fps: float
    pyramid_depth: int
    pose_input_level: int | None


class LiveNeuralNetPipeline:
    """Exact OpenTrack `NeuralNetTracker` frame pipeline without invented smoothing."""

    def __init__(
        self,
        localizer: LocalizerAdapter,
        pose_estimator: PoseEstimatorAdapter,
        settings: TrackerSettings | None = None,
        pose_provider_label: str = "unknown",
    ) -> None:
        self.localizer = localizer
        self.pose_estimator = pose_estimator
        self.settings = settings or TrackerSettings()
        self.pose_provider_label = pose_provider_label

        self.pyramid = ImagePyramid()
        self.intrinsics: CamIntrinsics | None = None
        self.last_localizer_roi: Rect2f | None = None
        self.last_roi: Rect2f | None = None
        self.last_pose: QuatPose | None = None
        self.last_pose_affine: AffinePose | None = None
        self.tracking_valid: bool = False

        self.fps: float = 0.0
        self.last_localizer_ms: float = 0.0
        self.last_pose_ms: float = 0.0
        self.localizer_runs: int = 0
        self.pose_runs: int = 0
        self.frame_count: int = 0
        self._last_frame_ts: float | None = None

    def update_fps(self, dt: float) -> float:
        if dt > 1.0e-6:
            alpha = dt / (dt + FPS_RC)
            self.fps = (1.0 - alpha) * self.fps + alpha * (1.0 / dt)
        return self.fps

    def process_frame(self, raw_frame: np.ndarray, now: float | None = None) -> FrameTrackResult:
        t_now = time.perf_counter() if now is None else float(now)
        if self._last_frame_ts is not None:
            self.update_fps(t_now - self._last_frame_ts)
        self._last_frame_ts = t_now
        self.frame_count += 1

        cropped_frame = prepare_camera_frame(raw_frame)
        self.pyramid.init(cropped_frame)
        finest = self.pyramid.image(0)
        aspect_ratio = float(finest.shape[1]) / float(finest.shape[0])
        self.intrinsics = make_intrinsics(aspect_ratio, self.settings.fov)

        ran_localizer = False
        localizer_score: float | None = None
        frame_loc_ms = 0.0
        frame_pose_ms = 0.0
        pose_input_level: int | None = None

        # Intermittent localizer check (`NeuralNetTracker::detect`)
        if (
            self.last_localizer_roi is None
            or self.last_roi is None
            or iou_rect(self.last_localizer_roi, self.last_roi) < 0.25
        ):
            p, rect = self.localizer.run(self.pyramid.coarsest_greyscale())
            frame_loc_ms = self.localizer.last_inference_time_millis()
            self.last_localizer_ms = frame_loc_ms
            self.localizer_runs += 1
            ran_localizer = True

            if rect.height < 16.0 and rect.width < 16.0:
                p = 0.0
            localizer_score = p

            if self.last_roi is not None and iou_rect(rect, self.last_roi) >= 0.25 and p > 0.5:
                self.last_localizer_roi = rect
            elif p > 0.5:
                self.last_localizer_roi = rect
                self.last_roi = rect
            elif self.last_roi is not None and p <= 0.5:
                self.last_localizer_roi = None
            else:
                self.last_roi = None
                self.last_localizer_roi = None

        if self.last_roi is None:
            self.tracking_valid = False
            return FrameTrackResult(
                tracked=False,
                pose_data=affine_to_opentrack_data(None, tracked=False),
                pose_affine=None,
                face=None,
                last_roi=self.last_roi,
                last_localizer_roi=self.last_localizer_roi,
                ran_localizer=ran_localizer,
                localizer_score=localizer_score,
                localizer_ms=frame_loc_ms,
                last_localizer_ms=self.last_localizer_ms,
                pose_ms=0.0,
                last_pose_ms=self.last_pose_ms,
                fps=self.fps,
                pyramid_depth=self.pyramid.depth(),
                pose_input_level=None,
            )

        scale_factor, input_depth = get_matching_level(
            self.pyramid,
            self.pyramid.depth() - 1,
            self.last_roi.width,
            float(self.pose_estimator.input_image_size()[0]),
        )
        pose_input_level = input_depth
        input_roi = scaled_rect(self.last_roi, scale_factor)

        face = self.pose_estimator.run(self.pyramid.greyscale(input_depth), input_roi)
        frame_pose_ms = self.pose_estimator.last_inference_time_millis()
        self.last_pose_ms = frame_pose_ms
        self.pose_runs += 1

        if face is None:
            self.last_roi = None
            self.tracking_valid = False
            return FrameTrackResult(
                tracked=False,
                pose_data=affine_to_opentrack_data(None, tracked=False),
                pose_affine=None,
                face=None,
                last_roi=self.last_roi,
                last_localizer_roi=self.last_localizer_roi,
                ran_localizer=ran_localizer,
                localizer_score=localizer_score,
                localizer_ms=frame_loc_ms,
                last_localizer_ms=self.last_localizer_ms,
                pose_ms=frame_pose_ms,
                last_pose_ms=self.last_pose_ms,
                fps=self.fps,
                pyramid_depth=self.pyramid.depth(),
                pose_input_level=pose_input_level,
            )

        face = scaled_face(face, 1.0 / scale_factor)
        roi = expand_rect(face.box, self.settings.roi_zoom)
        self.last_roi = ewa_filter_rect(self.last_roi, roi, self.settings.roi_filter_alpha)

        ref_gray = self.pyramid.coarsest_greyscale()
        ref_size_wh = (ref_gray.shape[1], ref_gray.shape[0])
        quat_pose = transform_to_world_pose(
            face.rotation,
            face.center,
            face.size,
            ref_size_wh,
            self.intrinsics,
            self.settings,
        )
        self.last_pose = quat_pose
        pose_affine = AffinePose(
            R=quat_pose.rot.to_rot_mat_3x3(assume_unit=True),
            t=quat_pose.pos,
        )
        self.last_pose_affine = pose_affine
        self.tracking_valid = True
        pose_data = affine_to_opentrack_data(pose_affine, tracked=True)

        return FrameTrackResult(
            tracked=True,
            pose_data=pose_data,
            pose_affine=pose_affine,
            face=face,
            last_roi=self.last_roi,
            last_localizer_roi=self.last_localizer_roi,
            ran_localizer=ran_localizer,
            localizer_score=localizer_score,
            localizer_ms=frame_loc_ms,
            last_localizer_ms=self.last_localizer_ms,
            pose_ms=frame_pose_ms,
            last_pose_ms=self.last_pose_ms,
            fps=self.fps,
            pyramid_depth=self.pyramid.depth(),
            pose_input_level=pose_input_level,
        )


# ---------------------------------------------------------------------------
# OpenTrack UDP Protocol Sender (`proto-udp` / `tracker-udp`: 6x float64 LE)
# ---------------------------------------------------------------------------


def parse_udp_endpoint(spec: str) -> tuple[str, int]:
    text = spec.strip()
    if ":" not in text:
        return ("127.0.0.1", int(text))
    host, port_str = text.rsplit(":", 1)
    host = host.strip() or "127.0.0.1"
    port = int(port_str.strip())
    if not (1 <= port <= 65535):
        raise ValueError(f"UDP port out of range: {port}")
    return (host, port)


def pack_opentrack_udp_packet(pose_data: Sequence[float]) -> bytes:
    """Pack `[TX, TY, TZ, Yaw, Pitch, Roll]` as 48-byte little-endian `double[6]`."""
    if len(pose_data) != AXIS_COUNT:
        raise ValueError(f"Expected 6 pose values, got {len(pose_data)}")
    vals = [float(v) for v in pose_data]
    if not all(math.isfinite(v) for v in vals):
        raise ValueError("Cannot pack non-finite pose values into OpenTrack UDP packet")
    return struct.pack("<6d", *vals)


class OpenTrackUdpSender:
    def __init__(self, endpoint: str) -> None:
        self.host, self.port = parse_udp_endpoint(endpoint)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.packets_sent: int = 0

    def send_pose(self, pose_data: Sequence[float]) -> bool:
        if len(pose_data) != AXIS_COUNT or not all(math.isfinite(float(v)) for v in pose_data):
            return False
        payload = pack_opentrack_udp_packet(pose_data)
        self._sock.sendto(payload, (self.host, self.port))
        self.packets_sent += 1
        return True

    def close(self) -> None:
        self._sock.close()


# ---------------------------------------------------------------------------
# Preview & On-Screen HUD Rendering (`preview.cpp` + latency/FPS metrics)
# ---------------------------------------------------------------------------


def _draw_hud_panel(
    image: np.ndarray,
    lines: Sequence[tuple[str, tuple[int, int, int]]],
    *,
    bottom: bool = False,
) -> None:
    _cv2 = _require_cv2()
    h, w = image.shape[:2]
    font = _cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.56 * min(w / 640, h / 480)
    weight = max(1, round(scale))
    pad = max(2, round(12 * scale))
    sizes = [_cv2.getTextSize(text, font, scale, weight) for text, _ in lines]
    longest = max(size[0] for size, _ in sizes)
    if longest > w - 4 * pad:
        scale *= max(1, w - 4 * pad) / longest
        sizes = [_cv2.getTextSize(text, font, scale, weight) for text, _ in lines]
    panel_w = max(size[0] for size, _ in sizes) + 2 * pad
    row_h = max(size[1] + base for size, base in sizes) + pad
    panel_h = len(lines) * row_h + pad
    y = max(0, h - panel_h - pad) if bottom else pad
    image[y:y + panel_h, pad:pad + panel_w] = (24, 24, 24)
    for i, ((text, color), ((_, text_h), _)) in enumerate(zip(lines, sizes, strict=True)):
        origin = (2 * pad, y + pad + i * row_h + text_h)
        _cv2.putText(image, text, origin, font, scale, color, weight, _cv2.LINE_AA)


def render_preview_frame(
    pipeline: LiveNeuralNetPipeline,
    result: FrameTrackResult,
    frame: np.ndarray,
    udp_sender: OpenTrackUdpSender | None = None,
) -> np.ndarray:
    """Draw diagnostics over the full camera frame, not the inference pyramid."""
    _cv2 = _require_cv2()
    ph, pw = frame.shape[:2]
    if frame.ndim == 2 or frame.shape[2] == 1:
        preview = _cv2.cvtColor(frame, _cv2.COLOR_GRAY2BGR)
    elif frame.shape[2] == 4:
        preview = _cv2.cvtColor(frame, _cv2.COLOR_BGRA2BGR)
    else:
        preview = frame.copy()

    ch, cw = pipeline.pyramid.coarsest_greyscale().shape[:2]
    rx, ry, rw, rh = tracking_crop(pw, ph)
    sx, sy = rw / cw, rh / ch

    def tx_pt(pt: tuple[float, float]) -> tuple[int, int]:
        return (round(rx + pt[0] * sx), round(ry + pt[1] * sy))

    def tx_rect(r: Rect2f) -> tuple[int, int, int, int]:
        x0, y0 = tx_pt((r.x, r.y))
        return (x0, y0, round(r.width * sx), round(r.height * sy))

    if result.last_roi is not None:
        x0, y0, w0, h0 = tx_rect(result.last_roi)
        _cv2.rectangle(preview, (x0, y0), (x0 + w0, y0 + h0), (0, 255, 0), 1)
    if result.last_localizer_roi is not None:
        x0, y0, w0, h0 = tx_rect(result.last_localizer_roi)
        _cv2.rectangle(preview, (x0, y0), (x0 + w0, y0 + h0), (255, 0, 0), 1)

    if result.face is not None and result.pose_affine is not None and pipeline.intrinsics is not None:
        face = result.face
        c_px = tx_pt(face.center)
        if face.size >= 1.0:
            _cv2.circle(preview, c_px, max(1, int(face.size * sx)), (255, 255, 255), 2)
        _cv2.circle(preview, c_px, 3, (255, 255, 255), -1)

        R_face = face.rotation.to_rot_mat_3x3(assume_unit=True)
        axis_colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]
        for idx, col in enumerate(axis_colors):
            vx, vy = float(R_face[0, idx]), float(R_face[1, idx])
            q_pt = (face.center[0] + 100.0 * vx, face.center[1] + 100.0 * vy)
            _cv2.line(preview, c_px, tx_pt(q_pt), col, 2)

        ref_gray = pipeline.pyramid.coarsest_greyscale()
        neck_xy = world_to_image_pos(
            result.pose_affine.t, (ref_gray.shape[1], ref_gray.shape[0]), pipeline.intrinsics
        )
        _cv2.circle(preview, tx_pt(neck_xy), 5, (0, 0, 255), -1)

    inset_width = 0
    if pipeline.settings.show_network_input:
        net_in = pipeline.pose_estimator.last_network_input()
        if net_in is not None:
            nh, nw = min(net_in.shape[0], ph), min(net_in.shape[1], pw)
            preview[:nh, :nw] = net_in[:nh, :nw]
            inset_width = nw

    # HUD text lines: FPS, Pose latency, Localizer latency, 6DoF Pose, UDP
    loc_tag = "RUN" if result.ran_localizer else "IDLE"
    line1 = (
        f"FPS: {result.fps:5.1f} Hz | Pose [{pipeline.pose_provider_label}]: "
        f"{result.pose_ms:5.2f} ms (last {result.last_pose_ms:5.2f} ms)"
    )
    line2 = (
        f"Localizer [CPU/{loc_tag}]: {result.localizer_ms:5.2f} ms "
        f"(last {result.last_localizer_ms:5.2f} ms, runs {pipeline.localizer_runs}/{pipeline.frame_count})"
    )
    if result.tracked:
        d = result.pose_data
        line3 = (
            f"Yaw:{d[AXIS_YAW]:+6.1f} Pitch:{d[AXIS_PITCH]:+6.1f} Roll:{d[AXIS_ROLL]:+6.1f} deg | "
            f"TX:{d[AXIS_TX]:+5.1f} TY:{d[AXIS_TY]:+5.1f} TZ:{d[AXIS_TZ]:+5.1f} cm"
        )
        pose_color = (0, 255, 0)
    else:
        line3 = "Pose: TRACKING LOST"
        pose_color = (0, 165, 255)

    _draw_hud_panel(preview, ((line1, (240, 240, 240)), (line2, (240, 240, 240)), (line3, pose_color)),
                    bottom=True)

    if udp_sender is not None:
        udp_line = f"UDP -> {udp_sender.host}:{udp_sender.port} ({udp_sender.packets_sent} pkts)"
        if inset_width < pw:
            _draw_hud_panel(preview[:, inset_width:], ((udp_line, (240, 240, 240)),))

    return preview


# ---------------------------------------------------------------------------
# Lazy ORT / `npu_validate.create_pose_session` Session Builders
# ---------------------------------------------------------------------------


def _import_npu_validate() -> Any:
    proto_dir = str(Path(__file__).resolve().parent)
    if proto_dir not in sys.path:
        sys.path.insert(0, proto_dir)
    import npu_validate  # type: ignore[import-not-found]

    return npu_validate


def create_pose_ort_session(
    pose_model: Path,
    cache_dir: Path,
    provider: str | None = None,
) -> tuple[Any, str]:
    """Create the PoseEstimator ORT session via `components/prototype/npu_validate.py`."""
    pose_model = Path(pose_model).resolve()
    cache_dir = Path(cache_dir).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)

    try:
        npu_validate = _import_npu_validate()
    except ImportError as exc:
        if provider is not None and provider.strip().lower() in ("cpu", "cpuexecutionprovider"):
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
            sess = ort.InferenceSession(
                str(pose_model), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            return (sess, "CPUExecutionProvider")
        raise RuntimeError(
            f"Could not import components/prototype/npu_validate.py required for NPU session creation: {exc}"
        ) from exc

    fn = getattr(npu_validate, "create_pose_session", None)
    if fn is None:
        raise RuntimeError("components/prototype/npu_validate.py does not export `create_pose_session`")

    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    pos_params = [
        p
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    kwargs: dict[str, Any] = {}
    if "provider" in sig.parameters or has_var_kw:
        kwargs["provider"] = provider

    if len(pos_params) >= 2:
        result = fn(pose_model, cache_dir, **kwargs)
    else:
        if "model" in sig.parameters:
            kwargs["model"] = pose_model
        elif "model_path" in sig.parameters:
            kwargs["model_path"] = pose_model
        if "cache_dir" in sig.parameters:
            kwargs["cache_dir"] = cache_dir
        result = fn(**kwargs)
    if isinstance(result, tuple) and len(result) >= 2:
        return (result[0], str(result[1]))
    if hasattr(result, "session") and hasattr(result, "provider"):
        return (result.session, str(result.provider))
    raise RuntimeError(
        f"Unexpected return value from npu_validate.create_pose_session: {type(result)!r}"
    )


def create_localizer_cpu_session(localizer_model: Path, num_threads: int = 2) -> Any:
    """Create the stock CPU `Localizer` ORT session matching `load_and_initialize_model`."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, int(num_threads))
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return ort.InferenceSession(
        str(Path(localizer_model).resolve()),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


# ---------------------------------------------------------------------------
# Synthetic / Camera Frame Sources & Main CLI Loop
# ---------------------------------------------------------------------------


def make_synthetic_frame(frame_idx: int, width: int = 640, height: int = 480) -> np.ndarray:
    """Generate a deterministic synthetic portrait-like frame for headless smoke checks."""
    _cv2 = _require_cv2()
    img = np.full((height, width, 3), 185, dtype=np.uint8)
    cx = int(width * 0.5 + 18.0 * math.sin(frame_idx * 0.08))
    cy = int(height * 0.48 + 10.0 * math.cos(frame_idx * 0.06))

    # Shoulders + head silhouette + facial contrast cues
    _cv2.ellipse(img, (cx, cy + 145), (125, 75), 0, 0, 360, (70, 75, 85), -1)
    _cv2.ellipse(img, (cx, cy), (68, 88), 0, 0, 360, (145, 160, 185), -1)
    _cv2.ellipse(img, (cx, cy - 52), (70, 42), 0, 180, 360, (45, 40, 38), -1)
    _cv2.circle(img, (cx - 24, cy - 12), 8, (35, 35, 35), -1)
    _cv2.circle(img, (cx + 24, cy - 12), 8, (35, 35, 35), -1)
    _cv2.ellipse(img, (cx, cy + 8), (8, 18), 0, 0, 360, (120, 130, 150), -1)
    _cv2.ellipse(img, (cx, cy + 38), (22, 7), 0, 0, 180, (70, 70, 110), 2)
    return img


def open_webcam(camera_index: int, backend: str, width: int, height: int, fps: int) -> Any:
    _cv2 = _require_cv2()
    backend_norm = backend.strip().lower()
    api_candidates: list[int] = []
    if backend_norm == "dshow" and hasattr(_cv2, "CAP_DSHOW"):
        api_candidates = [_cv2.CAP_DSHOW]
    elif backend_norm == "msmf" and hasattr(_cv2, "CAP_MSMF"):
        api_candidates = [_cv2.CAP_MSMF]
    elif backend_norm == "any":
        api_candidates = [_cv2.CAP_ANY]
    else:
        if sys.platform == "win32" and hasattr(_cv2, "CAP_DSHOW"):
            api_candidates.append(_cv2.CAP_DSHOW)
        if hasattr(_cv2, "CAP_MSMF"):
            api_candidates.append(_cv2.CAP_MSMF)
        api_candidates.append(_cv2.CAP_ANY)

    for api in api_candidates:
        cap = _cv2.VideoCapture(camera_index, api)
        if cap is not None and cap.isOpened():
            if width > 0 and height > 0:
                cap.set(_cv2.CAP_PROP_FRAME_WIDTH, float(width))
                cap.set(_cv2.CAP_PROP_FRAME_HEIGHT, float(height))
            if fps > 0:
                cap.set(_cv2.CAP_PROP_FPS, float(fps))
            ok, test_frame = cap.read()
            if ok and test_frame is not None and test_frame.size > 0:
                return (cap, test_frame)
            cap.release()
    raise RuntimeError(f"Could not open or read from webcam index {camera_index} (backend={backend})")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Live OpenTrack NeuralNet tracker prototype (CPU Localizer + NPU PoseEstimator)."
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0)")
    parser.add_argument(
        "--camera-backend",
        type=str,
        default="auto",
        choices=("auto", "dshow", "msmf", "any"),
        help="OpenCV VideoCapture backend preference",
    )
    parser.add_argument("--width", type=int, default=640, help="Requested camera width (0 = default)")
    parser.add_argument("--height", type=int, default=480, help="Requested camera height (0 = default)")
    parser.add_argument("--fps", type=int, default=0, help="Requested camera FPS (0 = default)")
    parser.add_argument(
        "--pose-model",
        type=Path,
        default=default_model_path("head-pose-0.5-small.onnx"),
        help="Uncompiled stock PoseEstimator ONNX model path",
    )
    parser.add_argument(
        "--localizer-model",
        type=Path,
        default=default_model_path("head-localizer.onnx"),
        help="Stock Localizer ONNX model path (runs on CPU)",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="NPU compiled model / context cache directory",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default=None,
        help="Pose execution provider override passed to npu_validate.create_pose_session",
    )
    parser.add_argument("--threads", type=int, default=2, help="CPU intra-op threads for Localizer")
    parser.add_argument("--fov", type=float, default=56.0, help="Camera diagonal FOV in degrees")
    parser.add_argument("--offset-fwd", type=float, default=-100.0, help="Neck forward offset (mm)")
    parser.add_argument("--offset-up", type=float, default=0.0, help="Neck upward offset (mm)")
    parser.add_argument("--offset-right", type=float, default=0.0, help="Neck right offset (mm)")
    parser.add_argument("--roi-zoom", type=float, default=1.0, help="ROI expansion factor")
    parser.add_argument("--roi-filter-alpha", type=float, default=1.0, help="ROI EWA alpha (1.0 = raw)")
    parser.add_argument(
        "--show-network-input",
        action="store_true",
        help="Overlay normalized 129x129 PoseEstimator network patch in top-left corner",
    )
    parser.add_argument(
        "--udp",
        type=str,
        default=None,
        metavar="HOST:PORT",
        help="Send OpenTrack 48-byte UDP pose packets (e.g. 127.0.0.1:4242)",
    )
    parser.add_argument("--headless", action="store_true", help="Run without opening a GUI window")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use deterministic synthetic frames instead of opening a webcam",
    )
    parser.add_argument("--image", type=Path, default=None, help="Run repeatedly on a static image file")
    parser.add_argument("--video", type=Path, default=None, help="Run on a video file instead of webcam")
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Stop automatically after N frames (0 = run until interrupted / 'q')",
    )
    parser.add_argument(
        "--save-preview",
        type=Path,
        default=None,
        help="Optional path to save the last rendered HUD preview image",
    )
    parser.add_argument(
        "--force-seed-roi",
        action="store_true",
        help="In synthetic mode only, seed initial ROI if synthetic drawing does not trigger face localizer",
    )
    return parser


def run_tracker(args: argparse.Namespace) -> dict[str, Any]:
    _cv2 = _require_cv2()
    pose_model = Path(args.pose_model).resolve()
    localizer_model = Path(args.localizer_model).resolve()
    if not pose_model.is_file():
        raise FileNotFoundError(f"Pose model not found: {pose_model}")
    if not localizer_model.is_file():
        raise FileNotFoundError(f"Localizer model not found: {localizer_model}")

    # Create PoseEstimator session FIRST so `npu_validate` can initialize WinML/ORT DLLs cleanly.
    pose_session, pose_provider = create_pose_ort_session(
        pose_model, Path(args.cache_dir), provider=args.provider
    )
    localizer_session = create_localizer_cpu_session(localizer_model, num_threads=args.threads)

    localizer = LocalizerAdapter(localizer_session)
    pose_estimator = PoseEstimatorAdapter(pose_session, source_model_path=pose_model)

    settings = TrackerSettings(
        offset_fwd=args.offset_fwd,
        offset_up=args.offset_up,
        offset_right=args.offset_right,
        fov=args.fov,
        roi_filter_alpha=args.roi_filter_alpha,
        roi_zoom=args.roi_zoom,
        num_threads=args.threads,
        show_network_input=args.show_network_input,
    )
    pipeline = LiveNeuralNetPipeline(
        localizer=localizer,
        pose_estimator=pose_estimator,
        settings=settings,
        pose_provider_label=pose_provider,
    )

    udp_sender = OpenTrackUdpSender(args.udp) if args.udp else None
    cap = None
    first_webcam_frame: np.ndarray | None = None
    static_image: np.ndarray | None = None

    if args.image is not None:
        static_image = _cv2.imread(str(args.image), _cv2.IMREAD_COLOR)
        if static_image is None:
            raise RuntimeError(f"Failed to read image: {args.image}")
    elif args.video is not None:
        cap = _cv2.VideoCapture(str(args.video))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {args.video}")
    elif not args.synthetic:
        cap, first_webcam_frame = open_webcam(
            args.camera, args.camera_backend, args.width, args.height, args.fps
        )

    loc_latencies: list[float] = []
    pose_latencies: list[float] = []
    tracked_frames = 0
    last_preview: np.ndarray | None = None
    last_preview_input: tuple[FrameTrackResult, np.ndarray] | None = None
    window_name = "OpenTrack NeuralNet Live Prototype (q / ESC to quit)"
    t_loop_start = time.perf_counter()

    try:
        frame_idx = 0
        while True:
            if args.max_frames > 0 and frame_idx >= args.max_frames:
                break

            if static_image is not None:
                frame = static_image
            elif args.synthetic:
                frame = make_synthetic_frame(
                    frame_idx,
                    width=args.width if args.width > 0 else 640,
                    height=args.height if args.height > 0 else 480,
                )
                if args.force_seed_roi and pipeline.last_roi is None and frame_idx > 0:
                    # Exercise PoseEstimator path on synthetic non-photorealistic frames after localizer check
                    ch, cw = pipeline.pyramid.coarsest_greyscale().shape[:2]
                    seeded = Rect2f(cw * 0.25, ch * 0.2, cw * 0.5, ch * 0.6)
                    pipeline.last_localizer_roi = seeded
                    pipeline.last_roi = seeded
            else:
                if first_webcam_frame is not None:
                    frame = first_webcam_frame
                    first_webcam_frame = None
                else:
                    assert cap is not None
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        if args.video is not None:
                            break
                        time.sleep(0.02)
                        continue

            frame_idx += 1
            res = pipeline.process_frame(frame)
            if res.ran_localizer:
                loc_latencies.append(res.localizer_ms)
            if res.pose_ms > 0.0:
                pose_latencies.append(res.pose_ms)
            if res.tracked:
                tracked_frames += 1
                if udp_sender is not None:
                    udp_sender.send_pose(res.pose_data)

            if args.headless:
                if args.save_preview is not None:
                    last_preview_input = (res, frame)
                continue
            if last_preview is None:
                _cv2.namedWindow(window_name, _cv2.WINDOW_NORMAL | _cv2.WINDOW_KEEPRATIO)
                _cv2.resizeWindow(window_name, frame.shape[1], frame.shape[0])
            last_preview = render_preview_frame(pipeline, res, frame, udp_sender=udp_sender)
            _cv2.imshow(window_name, last_preview)
            key = _cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")) or _cv2.getWindowProperty(window_name, _cv2.WND_PROP_VISIBLE) < 1:
                break

        elapsed_s = max(1.0e-6, time.perf_counter() - t_loop_start)
        if last_preview_input is not None:
            result, frame = last_preview_input
            last_preview = render_preview_frame(pipeline, result, frame, udp_sender=udp_sender)
        if args.save_preview is not None and last_preview is not None:
            args.save_preview.parent.mkdir(parents=True, exist_ok=True)
            _cv2.imwrite(str(args.save_preview), last_preview)

        summary = {
            "frames": pipeline.frame_count,
            "tracked_frames": tracked_frames,
            "pose_provider": pose_provider,
            "pose_model": str(pose_model),
            "pose_source_model_version": pose_estimator.model_version,
            "localizer_model": str(localizer_model),
            "localizer_runs": pipeline.localizer_runs,
            "pose_runs": pipeline.pose_runs,
            "avg_fps": float(pipeline.frame_count / elapsed_s) if pipeline.frame_count else 0.0,
            "ema_fps": float(pipeline.fps),
            "localizer_mean_ms": float(np.mean(loc_latencies)) if loc_latencies else 0.0,
            "pose_mean_ms": float(np.mean(pose_latencies)) if pose_latencies else 0.0,
            "pose_median_ms": float(np.median(pose_latencies)) if pose_latencies else 0.0,
            "udp_packets_sent": udp_sender.packets_sent if udp_sender is not None else 0,
        }
        return summary
    finally:
        if cap is not None:
            cap.release()
        if udp_sender is not None:
            udp_sender.close()
        if not args.headless and cv2 is not None:
            _cv2.destroyAllWindows()


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    summary = run_tracker(args)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
