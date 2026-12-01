#!/usr/bin/env python3
"""Focused OpenTrack source-parity & synthetic/CPU pipeline tests for `live_npu_tracker.py`."""

from __future__ import annotations

from dataclasses import replace
import math
import socket
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PROTO_DIR = Path(__file__).resolve().parent
if str(PROTO_DIR) not in sys.path:
    sys.path.insert(0, str(PROTO_DIR))

import live_npu_tracker as lnt


class _FakeNode:
    def __init__(self, name: str, shape: list[int]) -> None:
        self.name = name
        self.shape = shape


class _FakeMeta:
    def __init__(self, version: int) -> None:
        self.version = version


class _FakeLocalizerSession:
    def __init__(self, outputs_seq: list[list[float]]) -> None:
        self._seq = list(outputs_seq)
        self.calls = 0

    def get_inputs(self) -> list[_FakeNode]:
        return [_FakeNode("x", [1, 1, 224, 288])]

    def get_outputs(self) -> list[_FakeNode]:
        return [_FakeNode("logit_box", [1, 5])]

    def run(self, output_names: list[str], feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        x = feeds["x"]
        assert x.shape == (1, 1, 224, 288)
        assert x.dtype == np.float32
        idx = min(self.calls, len(self._seq) - 1)
        self.calls += 1
        return [np.array([self._seq[idx]], dtype=np.float32)]


class _FakePoseSession:
    def __init__(
        self,
        meta_version: int = 0,
        quat_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
        coord_xys: tuple[float, float, float] = (0.0, 0.0, 0.5),
        box_xyxy: tuple[float, float, float, float] = (-0.8, -0.8, 0.8, 0.8),
    ) -> None:
        self._meta = _FakeMeta(meta_version)
        self.quat_xyzw = quat_xyzw
        self.coord_xys = coord_xys
        self.box_xyxy = box_xyxy
        self.calls = 0

    def get_modelmeta(self) -> _FakeMeta:
        return self._meta

    def get_inputs(self) -> list[_FakeNode]:
        return [_FakeNode("x", [1, 1, 129, 129])]

    def get_outputs(self) -> list[_FakeNode]:
        return [
            _FakeNode("pos_size", [1, 3]),
            _FakeNode("quat", [1, 4]),
            _FakeNode("box", [1, 4]),
        ]

    def run(self, output_names: list[str], feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        x = feeds["x"]
        assert x.shape == (1, 1, 129, 129)
        assert x.dtype == np.float32
        self.calls += 1
        out = {
            "pos_size": np.array([self.coord_xys], dtype=np.float32),
            "quat": np.array([self.quat_xyzw], dtype=np.float32),
            "box": np.array([self.box_xyxy], dtype=np.float32),
        }
        return [out[k] for k in output_names]


class OpenTrackUpstreamCppTestsParity(unittest.TestCase):
    """Port of every assertion in `opentrack/tracker-neuralnet/tests.cpp` plus math/protocol checks."""

    def test_find_input_intensity_quantile_matches_cpp_test(self) -> None:
        data = np.arange(100, dtype=np.uint8).reshape(10, 10)
        val = lnt.find_input_intensity_quantile(data, 90.0)
        self.assertEqual(val, 90)

    def test_normalize_brightness_matches_cpp_test(self) -> None:
        data = np.arange(100, dtype=np.uint8).reshape(10, 10)
        out = lnt.normalize_brightness(data)
        self.assertEqual(out.dtype, np.float32)
        self.assertLess(abs(float(out.min()) + 0.5), 0.02)
        self.assertLess(abs(float(out.max()) - 0.0), 0.02)

        bright = np.full((10, 10), 200, dtype=np.uint8)
        out_bright = lnt.normalize_brightness(bright)
        expected = float(np.float32(200.0 / 255.0 - 0.5))
        self.assertAlmostEqual(float(out_bright[0, 0]), expected, places=6)

    def test_image_pyramid_and_get_matching_level_match_cpp_tests(self) -> None:
        if lnt.cv2 is None:
            self.skipTest("cv2 not installed in this interpreter")

        big_w = 7680
        big_img = np.full(((big_w * 10) // 16, big_w, 3), 42, dtype=np.uint8)
        pyramid = lnt.ImagePyramid()
        pyramid.init(big_img)
        self.assertEqual(pyramid.max_levels, 4)
        self.assertEqual(pyramid.depth(), 4)
        self.assertEqual(pyramid.image(0).shape[1], big_w)
        self.assertEqual(pyramid.image(1).shape[1], big_w // 2)
        self.assertEqual(pyramid.image(2).shape[1], big_w // 4)
        self.assertEqual(pyramid.image(3).shape[1], big_w // 8)
        self.assertEqual(pyramid.coarsest_image().shape[1], big_w // 8)
        self.assertEqual(pyramid.coarsest_image().ndim, 3)
        self.assertEqual(int(pyramid.coarsest_image()[0, 0, 0]), 42)
        self.assertEqual(pyramid.coarsest_greyscale().ndim, 2)

        test_roi_widths = [
            10000.0, 800.0, 410.0, 380.0, 310.0, 290.0, 210.0, 190.0,
            110.0, 90.0, 55.0, 45.0, 10.0, 1.0, 0.0,
        ]
        desired_roi_width = 100.0
        for tw in test_roi_widths:
            factor, depth = lnt.get_matching_level(pyramid, 1, tw, desired_roi_width)
            self.assertGreaterEqual(depth, 0)
            self.assertLess(depth, pyramid.depth())
            if tw >= desired_roi_width / 2.0:
                self.assertGreaterEqual(factor * tw, desired_roi_width)
                self.assertIn(factor, (0.25, 0.5, 1.0, 2.0))
            else:
                self.assertEqual(depth, 0)
                self.assertEqual(factor, 2.0)

        small_w = 320
        small_img = np.full(((small_w * 10) // 16, small_w, 3), 42, dtype=np.uint8)
        pyramid.init(small_img)
        self.assertEqual(pyramid.depth(), 1)
        self.assertEqual(pyramid.coarsest_image().shape[1], small_w)
        for tw in test_roi_widths:
            factor, depth = lnt.get_matching_level(pyramid, 0, tw, desired_roi_width)
            self.assertEqual(depth, 0)
            self.assertEqual(factor, 1.0)

    def test_source_onnx_metadata_overrides_compiled_session_version(self) -> None:
        pose_05 = lnt.default_model_path("head-pose-0.5-small.onnx")
        pose_02 = lnt.default_model_path("head-pose-0.2-small.onnx")
        self.assertTrue(pose_05.is_file(), f"Missing {pose_05}")
        self.assertTrue(pose_02.is_file(), f"Missing {pose_02}")

        self.assertEqual(lnt.read_onnx_model_metadata(pose_05)["model_version"], 4)
        self.assertEqual(lnt.read_onnx_model_metadata(pose_02)["model_version"], 3)

        # Simulate a compiled NPU session whose metadata version was stripped to 0:
        compiled_session = _FakePoseSession(meta_version=0, quat_xyzw=(0.1, 0.2, 0.3, 0.92736185))
        adapter = lnt.PoseEstimatorAdapter(compiled_session, source_model_path=pose_05)
        self.assertEqual(adapter.model_version, 4)

        if lnt.cv2 is not None:
            gray = np.full((240, 320), 120, dtype=np.uint8)
            face_v4 = adapter.run(gray, lnt.Rect2f(80.0, 40.0, 120.0, 120.0))
            self.assertIsNotNone(face_v4)
            assert face_v4 is not None
            self.assertAlmostEqual(face_v4.rotation.x, 0.1, places=6)
            self.assertAlmostEqual(face_v4.rotation.y, 0.2, places=6)
            self.assertAlmostEqual(face_v4.rotation.z, 0.3, places=6)

            # Now test an uncompiled v0/v1 ONNX header (unset model_version -> clamped to 1 -> world_to_image_quat)
            loc_v0 = lnt.default_model_path("head-localizer.onnx")
            adapter_v1 = lnt.PoseEstimatorAdapter(compiled_session, source_model_path=loc_v0)
            self.assertEqual(adapter_v1.model_version, 1)
            face_v1 = adapter_v1.run(gray, lnt.Rect2f(80.0, 40.0, 120.0, 120.0))
            assert face_v1 is not None
            self.assertAlmostEqual(face_v1.rotation.x, -0.3, places=6)
            self.assertAlmostEqual(face_v1.rotation.y, -0.2, places=6)
            self.assertAlmostEqual(face_v1.rotation.z, -0.1, places=6)

    def test_pinhole_projection_and_opentrack_axes_conventions(self) -> None:
        intr = lnt.make_intrinsics(4.0 / 3.0, fov_deg=56.0)
        settings = lnt.TrackerSettings(offset_fwd=-100.0, offset_up=0.0, offset_right=0.0, fov=56.0)

        # Centered neutral head: identity rotation in image space -> identity in world space
        q_ident = lnt.Quatf(1.0, 0.0, 0.0, 0.0)
        pose_center = lnt.transform_to_world_pose(
            q_ident, (160.0, 120.0), 40.0, (320, 240), intr, settings
        )
        affine_center = lnt.AffinePose(R=pose_center.rot.to_rot_mat_3x3(), t=pose_center.pos)
        data_center = lnt.affine_to_opentrack_data(affine_center, tracked=True)

        self.assertAlmostEqual(data_center[lnt.AXIS_TX], 0.0, places=5)
        self.assertAlmostEqual(data_center[lnt.AXIS_TY], 0.0, places=5)
        self.assertGreater(data_center[lnt.AXIS_TZ], 20.0)
        self.assertAlmostEqual(data_center[lnt.AXIS_YAW], 0.0, places=5)
        self.assertAlmostEqual(data_center[lnt.AXIS_PITCH], 0.0, places=5)
        self.assertAlmostEqual(data_center[lnt.AXIS_ROLL], 0.0, places=5)

        # Move right & up in image -> +TX, +TY in OpenTrack cm
        pose_ru = lnt.transform_to_world_pose(
            q_ident, (220.0, 70.0), 40.0, (320, 240), intr, settings
        )
        data_ru = lnt.affine_to_opentrack_data(
            lnt.AffinePose(R=pose_ru.rot.to_rot_mat_3x3(), t=pose_ru.pos), tracked=True
        )
        self.assertGreater(data_ru[lnt.AXIS_TX], 0.0)
        self.assertGreater(data_ru[lnt.AXIS_TY], 0.0)

        # world_to_image round-trip
        xy_rt = lnt.world_to_image_pos(
            lnt.image_to_world_pos(210.0, 85.0, 42.0, 200.0, (320, 240), intr),
            (320, 240),
            intr,
        )
        self.assertAlmostEqual(xy_rt[0], 210.0, places=4)
        self.assertAlmostEqual(xy_rt[1], 85.0, places=4)

    def test_intermittent_localizer_state_machine_and_udp_wire_format(self) -> None:
        if lnt.cv2 is None:
            self.skipTest("cv2 not installed in this interpreter")

        # Frame 1: confident face box [-0.4, -0.4, 0.4, 0.4] -> runs localizer once.
        # Frames 2 & 3: pose keeps overlapping ROI (IoU >= 0.25) -> localizer NOT called!
        # Frame 4: pose box drifts far away so IoU < 0.25 -> localizer called again on Frame 5!
        loc_sess = _FakeLocalizerSession(
            [
                [4.0, -0.4, -0.4, 0.4, 0.4],
                [4.0, 0.1, 0.1, 0.8, 0.8],
            ]
        )
        pose_sess = _FakePoseSession(
            meta_version=4,
            quat_xyzw=(0.0, 0.0, 0.0, 1.0),
            coord_xys=(0.0, 0.0, 0.5),
            box_xyxy=(-0.9, -0.9, 0.9, 0.9),
        )
        pipeline = lnt.LiveNeuralNetPipeline(
            lnt.LocalizerAdapter(loc_sess),
            lnt.PoseEstimatorAdapter(pose_sess, source_model_path=lnt.default_model_path("head-pose-0.5-small.onnx")),
            pose_provider_label="FakeNPU",
        )

        frame = np.full((720, 1280, 3), 128, dtype=np.uint8)  # 16:9 -> cropped to 960x720 (4:3)
        r1 = pipeline.process_frame(frame, now=1.00)
        self.assertTrue(r1.tracked)
        self.assertTrue(r1.ran_localizer)
        self.assertEqual(loc_sess.calls, 1)
        self.assertEqual(pose_sess.calls, 1)

        r2 = pipeline.process_frame(frame, now=1.02)
        self.assertTrue(r2.tracked)
        self.assertFalse(r2.ran_localizer)
        self.assertEqual(loc_sess.calls, 1)
        self.assertEqual(pose_sess.calls, 2)
        self.assertGreater(r2.fps, 0.0)

        # Force pose output box far from localizer ROI so next frame triggers intermittent re-localization
        pose_sess.box_xyxy = (0.7, 0.7, 1.3, 1.3)
        r3 = pipeline.process_frame(frame, now=1.04)
        self.assertTrue(r3.tracked)
        self.assertFalse(r3.ran_localizer)

        r4 = pipeline.process_frame(frame, now=1.06)
        self.assertTrue(r4.ran_localizer)
        self.assertEqual(loc_sess.calls, 2)

        # Verify UDP 48-byte little-endian double[6] wire format over real loopback socket
        recv_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        recv_sock.bind(("127.0.0.1", 0))
        recv_sock.settimeout(1.0)
        port = recv_sock.getsockname()[1]
        sender = lnt.OpenTrackUdpSender(f"127.0.0.1:{port}")
        try:
            self.assertTrue(sender.send_pose(r2.pose_data))
            raw, _ = recv_sock.recvfrom(128)
            self.assertEqual(len(raw), 48)
            unpacked = struct.unpack("<6d", raw)
            for got, expected in zip(unpacked, r2.pose_data):
                self.assertAlmostEqual(got, float(expected), places=9)

            # Untracked NaN pose must NOT emit a datagram
            nan_pose = lnt.affine_to_opentrack_data(None, tracked=False)
            self.assertFalse(sender.send_pose(nan_pose))
        finally:
            sender.close()
            recv_sock.close()

    def test_npu_validate_create_pose_session_contract(self) -> None:
        captured: dict[str, object] = {}
        fake_sess = _FakePoseSession(meta_version=0)

        def fake_create_pose_session(
            model: Path,
            cache_dir: Path,
            extra_flag: bool = True,
            *,
            provider: str | None = None,
        ) -> tuple[object, str]:
            captured["model"] = model
            captured["cache_dir"] = cache_dir
            captured["extra_flag"] = extra_flag
            captured["provider"] = provider
            return (fake_sess, "VitisAIExecutionProvider")

        fake_mod = SimpleNamespace(create_pose_session=fake_create_pose_session)
        prev_mod = sys.modules.get("npu_validate")
        sys.modules["npu_validate"] = fake_mod  # type: ignore[assignment]
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                pose_path = lnt.default_model_path("head-pose-0.5-small.onnx")
                cache_path = Path(tmpdir) / "npu_cache"
                sess, label = lnt.create_pose_ort_session(pose_path, cache_path, provider="npu")
                self.assertIs(sess, fake_sess)
                self.assertEqual(label, "VitisAIExecutionProvider")
                self.assertIsInstance(captured["model"], Path)
                self.assertIsInstance(captured["cache_dir"], Path)
                self.assertEqual(captured["model"], pose_path.resolve())
                self.assertEqual(captured["cache_dir"], cache_path.resolve())
                self.assertEqual(captured["provider"], "npu")
        finally:
            if prev_mod is None:
                sys.modules.pop("npu_validate", None)
            else:
                sys.modules["npu_validate"] = prev_mod

    def test_real_stock_models_on_aflw2kmini_faces_cpu(self) -> None:
        if lnt.cv2 is None:
            self.skipTest("cv2 not installed")
        try:
            import h5py
            import onnxruntime  # noqa: F401
        except ImportError:
            self.skipTest("h5py or onnxruntime not installed")

        h5_path = lnt.REPO_ROOT / "external" / "neuralnet-tracker-traincode" / "aflw2kmini.h5"
        if not h5_path.is_file():
            self.skipTest(f"Missing {h5_path}")

        loc_model = lnt.default_model_path("head-localizer.onnx")
        pose_model = lnt.default_model_path("head-pose-0.5-small.onnx")
        pose_sess, pose_label = lnt.create_pose_ort_session(
            pose_model, Path(tempfile.gettempdir()) / "ot_test_cache", provider="cpu"
        )
        loc_sess = lnt.create_localizer_cpu_session(loc_model, num_threads=2)

        pipeline = lnt.LiveNeuralNetPipeline(
            lnt.LocalizerAdapter(loc_sess),
            lnt.PoseEstimatorAdapter(pose_sess, source_model_path=pose_model),
            pose_provider_label=pose_label,
        )

        with h5py.File(h5_path, "r") as f:
            raw_jpg = np.asarray(f["images"][0], dtype=np.uint8)
            gt_quat_xyzw = np.asarray(f["quats"][0], dtype=np.float32)

        bgr = lnt.cv2.imdecode(raw_jpg, lnt.cv2.IMREAD_COLOR)
        self.assertIsNotNone(bgr)
        # Pad into a 640x480 webcam-like frame so full pyramid + localizer + pose run end-to-end
        canvas = np.full((480, 640, 3), 128, dtype=np.uint8)
        resized = lnt.cv2.resize(bgr, (360, 360), interpolation=lnt.cv2.INTER_AREA)
        canvas[60:420, 140:500] = resized

        r1 = pipeline.process_frame(canvas, now=10.0)
        self.assertTrue(r1.tracked, f"Expected real face to be tracked, score={r1.localizer_score}")
        self.assertTrue(r1.ran_localizer)
        self.assertGreater(r1.localizer_score or 0.0, 0.5)
        self.assertTrue(np.all(np.isfinite(r1.pose_data)))

        # Second identical frame must skip intermittent CPU localizer and still track!
        r2 = pipeline.process_frame(canvas, now=10.016)
        self.assertTrue(r2.tracked)
        self.assertFalse(r2.ran_localizer)
        self.assertEqual(pipeline.localizer_runs, 1)
        self.assertEqual(pipeline.pose_runs, 2)

        # Geodesic rotation error against AFLW2000-3D ground truth quaternion (< 15 deg)
        assert r2.face is not None
        pred_xyzw = np.array(
            [r2.face.rotation.x, r2.face.rotation.y, r2.face.rotation.z, r2.face.rotation.w],
            dtype=np.float64,
        )
        pred_xyzw /= np.linalg.norm(pred_xyzw)
        gt_norm = gt_quat_xyzw.astype(np.float64) / np.linalg.norm(gt_quat_xyzw)
        dot = min(1.0, abs(float(np.dot(pred_xyzw, gt_norm))))
        geodesic_deg = math.degrees(2.0 * math.acos(dot))
        self.assertLess(geodesic_deg, 15.0, f"Unexpectedly high geodesic error: {geodesic_deg:.2f} deg")

        # Verify HUD preview rendering succeeds and has expected 640x480x3 shape
        hud = lnt.render_preview_frame(pipeline, r2, canvas)
        self.assertEqual(hud.shape, (480, 640, 3))
        self.assertEqual(hud.dtype, np.uint8)

        # Verify original edge detail outside the 4:3 tracking crop and the ROI transform.
        full = lnt.cv2.resize(canvas, (1440, 1080))
        wide = np.full((1080, 1920, 3), 96, dtype=np.uint8)
        wide[:, 240:1680] = full
        wide[:, :200:2] = 123
        result = replace(pipeline.process_frame(wide, now=10.032),
                         last_roi=lnt.Rect2f(20, 90, 10, 10), last_localizer_roi=None)
        old = wide.copy()
        hud = lnt.render_preview_frame(pipeline, result, wide)
        self.assertEqual(hud.shape, (1080, 1920, 3))
        np.testing.assert_array_equal(hud[200:800, :200], old[200:800, :200])
        np.testing.assert_array_equal(wide, old)
        np.testing.assert_array_equal(hud[360, 320], (0, 255, 0))

    def test_hud_only_draws_text_once_per_line(self):
        image = np.full((480, 640, 3), 200, dtype=np.uint8)
        with patch.object(lnt.cv2, "putText", wraps=lnt.cv2.putText) as put_text:
            lnt._draw_hud_panel(image, (("First", (240, 240, 240)), ("Second", (0, 255, 0))))
        self.assertEqual([call.args[1] for call in put_text.call_args_list], ["First", "Second"])
        self.assertTrue(np.any(np.all(image == (24, 24, 24), axis=2)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
