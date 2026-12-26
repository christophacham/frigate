"""Tests for bit-identical CUDA PTX detector preprocessing and CPU fallback paths."""

from __future__ import annotations

import os
import tempfile
import unittest
import uuid
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import zmq
from pydantic import TypeAdapter

import frigate.detectors.detection_runners as detection_runners
import frigate.object_detection.base as od_base
from frigate.config import DetectConfig, DetectorConfig, ModelConfig
from frigate.detectors.detector_config import (
    InputDTypeEnum,
    InputTensorEnum,
    ModelTypeEnum,
    PixelFormatEnum,
)
from frigate.detectors.plugins.onnx import ONNXDetector, ONNXDetectorConfig
from frigate.object_detection.cuda_preprocess import (
    YuvCapabilityReader,
    create_cuda_preprocessor,
    is_cuda_preprocess_enabled,
    model_output_spec,
    set_yuv_preprocess_capability,
)
from frigate.object_detection.util import tensor_transform
from frigate.util.image import (
    SharedMemoryFrameManager,
    UntrackedSharedMemory,
    yuv_crop_and_resize,
    yuv_to_3_channel_yuv,
)
from frigate.util.object import create_tensor_input
from frigate.video.detect import detect as video_detect


def _reference_preprocess(
    frame: np.ndarray,
    region: tuple[int, int, int, int],
    model_config: ModelConfig,
) -> np.ndarray:
    """Reference CPU preprocessing matching pre-optimization Frigate behavior."""
    height = frame.shape[0] // 3 * 2
    width = frame.shape[1]
    crop_x1 = max(0, region[0])
    crop_y1 = max(0, region[1])
    crop_x2 = min(width, region[2])
    crop_y2 = min(height, region[3])

    uv_width = width // 2
    uv_height = height // 4
    uv_x_offset = crop_x1 // 2
    uv_y_offset = crop_y1 // 4
    uv_crop_width = (crop_x2 - crop_x1) // 2
    uv_crop_height = (crop_y2 - crop_y1) // 4

    y_box = (
        crop_x1,
        crop_y1,
        crop_x1 + uv_crop_width * 2,
        crop_y1 + uv_crop_height * 4,
    )
    u1 = (
        uv_x_offset,
        height + uv_y_offset,
        uv_x_offset + uv_crop_width,
        height + uv_y_offset + uv_crop_height,
    )
    u2 = (
        uv_width + uv_x_offset,
        height + uv_y_offset,
        uv_width + uv_x_offset + uv_crop_width,
        height + uv_y_offset + uv_crop_height,
    )
    v1 = (
        uv_x_offset,
        height + uv_height + uv_y_offset,
        uv_x_offset + uv_crop_width,
        height + uv_height + uv_y_offset + uv_crop_height,
    )
    v2 = (
        uv_width + uv_x_offset,
        height + uv_height + uv_y_offset,
        uv_width + uv_x_offset + uv_crop_width,
        height + uv_height + uv_y_offset + uv_crop_height,
    )

    y_dx = abs(min(0, region[0]))
    y_dy = abs(min(0, region[1]))
    uv_dx = y_dx // 2
    uv_dy = y_dy // 4

    size = (region[3] - region[1]) // 4 * 4
    yuv_crop = np.zeros((size + size // 2, size), np.uint8)
    yuv_crop[:] = 128
    yuv_crop[0:size, 0:size] = 16
    yuv_crop[y_dy : y_dy + y_box[3] - y_box[1], y_dx : y_dx + y_box[2] - y_box[0]] = (
        frame[y_box[1] : y_box[3], y_box[0] : y_box[2]]
    )
    yuv_crop[
        size + uv_dy : size + uv_dy + uv_crop_height, uv_dx : uv_dx + uv_crop_width
    ] = frame[u1[1] : u1[3], u1[0] : u1[2]]
    yuv_crop[
        size + uv_dy : size + uv_dy + uv_crop_height,
        size // 2 + uv_dx : size // 2 + uv_dx + uv_crop_width,
    ] = frame[u2[1] : u2[3], u2[0] : u2[2]]
    yuv_crop[
        size + size // 4 + uv_dy : size + size // 4 + uv_dy + uv_crop_height,
        uv_dx : uv_dx + uv_crop_width,
    ] = frame[v1[1] : v1[3], v1[0] : v1[2]]
    yuv_crop[
        size + size // 4 + uv_dy : size + size // 4 + uv_dy + uv_crop_height,
        size // 2 + uv_dx : size // 2 + uv_dx + uv_crop_width,
    ] = frame[v2[1] : v2[3], v2[0] : v2[2]]

    if model_config.input_pixel_format == PixelFormatEnum.rgb:
        cropped = cv2.cvtColor(yuv_crop, cv2.COLOR_YUV2RGB_I420)
    elif model_config.input_pixel_format == PixelFormatEnum.bgr:
        cropped = cv2.cvtColor(yuv_crop, cv2.COLOR_YUV2BGR_I420)
    else:
        flat = yuv_crop.ravel()
        y_count = size * size
        uv_count = y_count // 4
        cropped = np.empty((size, size, 3), dtype=np.uint8)
        cropped[:, :, 0] = flat[:y_count].reshape((size, size))
        cropped[:, :, 1] = np.repeat(
            np.reshape(
                np.repeat(flat[y_count : y_count + uv_count], repeats=2, axis=0),
                (size // 2, size),
            ),
            repeats=2,
            axis=0,
        )
        cropped[:, :, 2] = np.repeat(
            np.reshape(
                np.repeat(
                    flat[y_count + uv_count : y_count + 2 * uv_count], repeats=2, axis=0
                ),
                (size // 2, size),
            ),
            repeats=2,
            axis=0,
        )

    if cropped.shape != (model_config.height, model_config.width, 3):
        cropped = cv2.resize(
            cropped,
            dsize=(model_config.width, model_config.height),
            interpolation=cv2.INTER_LINEAR,
        )

    tensor = np.expand_dims(cropped, axis=0)
    xform = tensor_transform(model_config.input_tensor)
    if xform:
        tensor = np.transpose(tensor, xform)
    if model_config.input_dtype == InputDTypeEnum.float:
        tensor = tensor.astype(np.float32)
        tensor /= 255
    elif model_config.input_dtype == InputDTypeEnum.float_denorm:
        tensor = tensor.astype(np.float32)

    return np.ascontiguousarray(tensor)


def _assert_bit_identical(expected: np.ndarray, actual: np.ndarray) -> None:
    assert expected.shape == actual.shape, f"shape {expected.shape} != {actual.shape}"
    assert expected.dtype == actual.dtype, f"dtype {expected.dtype} != {actual.dtype}"
    if expected.dtype == np.float32:
        assert np.array_equal(expected.view(np.uint32), actual.view(np.uint32)), (
            "float32 bits differ"
        )
    else:
        assert np.array_equal(expected, actual), "integer bytes differ"


def _make_minimal_onnx_identity(shape: list[int], elem_type: int) -> bytes:
    """Build a minimal valid ONNX model (Identity: images -> output) without onnx pkg."""

    def varint(n: int) -> bytes:
        out = bytearray()
        while True:
            b = n & 0x7F
            n >>= 7
            if n:
                out.append(b | 0x80)
            else:
                out.append(b)
                break
        return bytes(out)

    def f_varint(fn: int, val: int) -> bytes:
        return varint((fn << 3) | 0) + varint(val)

    def f_bytes(fn: int, data: bytes) -> bytes:
        return varint((fn << 3) | 2) + varint(len(data)) + data

    def tensor_type(et: int, dims: list[int]) -> bytes:
        s = b"".join(f_bytes(1, f_varint(1, d)) for d in dims)
        return f_bytes(1, f_varint(1, et) + f_bytes(2, s))

    def value_info(name: str, et: int, dims: list[int]) -> bytes:
        return f_bytes(1, name.encode()) + f_bytes(2, tensor_type(et, dims))

    node = f_bytes(1, b"images") + f_bytes(2, b"output") + f_bytes(4, b"Identity")
    graph = (
        f_bytes(1, node)
        + f_bytes(2, b"identity_graph")
        + f_bytes(11, value_info("images", elem_type, shape))
        + f_bytes(12, value_info("output", elem_type, shape))
    )
    return f_varint(1, 7) + f_bytes(7, graph) + f_bytes(8, f_varint(2, 11))


class TestCudaPreprocessUnit(unittest.TestCase):
    """CPU-only unit tests for configuration, SHM lifecycle, and CPU fast paths."""

    def test_env_var_toggle(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CUDA_PREPROCESS", None)
            self.assertTrue(is_cuda_preprocess_enabled())

        for val in ("false", "False", "0", "no", "off"):
            with (
                self.subTest(val=val),
                patch.dict(os.environ, {"CUDA_PREPROCESS": val}),
            ):
                self.assertFalse(is_cuda_preprocess_enabled())

        for val in ("true", "True", "1", "yes", "on"):
            with (
                self.subTest(val=val),
                patch.dict(os.environ, {"CUDA_PREPROCESS": val}),
            ):
                self.assertTrue(is_cuda_preprocess_enabled())

    def test_model_output_spec_all_combinations(self) -> None:
        for tensor_fmt, expected_shape in (
            (InputTensorEnum.nchw, (1, 3, 320, 416)),
            (InputTensorEnum.nhwc, (1, 320, 416, 3)),
            (InputTensorEnum.hwnc, (320, 416, 1, 3)),
            (InputTensorEnum.hwcn, (320, 416, 3, 1)),
        ):
            for dtype_enum, expected_dtype in (
                (InputDTypeEnum.int, np.uint8),
                (InputDTypeEnum.float, np.float32),
                (InputDTypeEnum.float_denorm, np.float32),
            ):
                cfg = ModelConfig(
                    width=416,
                    height=320,
                    input_tensor=tensor_fmt,
                    input_dtype=dtype_enum,
                )
                shape, dtype = model_output_spec(cfg)
                self.assertEqual(shape, expected_shape)
                self.assertEqual(dtype, np.dtype(expected_dtype))

    def test_yuv_capability_shm_roundtrip(self) -> None:
        scene = f"test_{uuid.uuid4().hex[:8]}"
        reader = YuvCapabilityReader(scene)
        self.assertFalse(reader.is_enabled())

        cap_shm = set_yuv_preprocess_capability(scene, True)
        self.assertIsNotNone(cap_shm)
        assert cap_shm is not None
        try:
            self.assertTrue(reader.is_enabled())
            cap_shm.buf[0] = 0
            self.assertFalse(reader.is_enabled())
            cap_shm.buf[0] = 1
            self.assertTrue(reader.is_enabled())
        finally:
            reader.close()
            cap_shm.close()
            cap_shm.unlink()

    def test_shared_memory_frame_manager_on_close_callback(self) -> None:
        closed_events: list[str] = []
        prefix = f"test_cb_{uuid.uuid4().hex[:8]}"
        name = f"{prefix}_frame0"
        created = UntrackedSharedMemory(name=name, create=True, size=64)
        fm = SharedMemoryFrameManager(on_close=closed_events.append)
        try:
            arr = fm.get(name, (8, 8))
            self.assertIsNotNone(arr)
            fm.close_camera(prefix)
            self.assertEqual(closed_events, [name])
        finally:
            created.close()
            created.unlink()

    def test_cpu_fallback_paths_bit_identical(self) -> None:
        rng = np.random.default_rng(1234)
        frame = rng.integers(0, 256, size=(720 * 3 // 2, 1280), dtype=np.uint8)

        for region in ((100, 40, 740, 680), (0, 0, 320, 320), (-16, -12, 304, 308)):
            for pix in (
                PixelFormatEnum.rgb,
                PixelFormatEnum.bgr,
                PixelFormatEnum.yuv,
            ):
                for tens in (
                    InputTensorEnum.nhwc,
                    InputTensorEnum.nchw,
                    InputTensorEnum.hwnc,
                    InputTensorEnum.hwcn,
                ):
                    for dtype in (
                        InputDTypeEnum.int,
                        InputDTypeEnum.float,
                        InputDTypeEnum.float_denorm,
                    ):
                        cfg = ModelConfig(
                            width=320,
                            height=320,
                            input_pixel_format=pix,
                            input_tensor=tens,
                            input_dtype=dtype,
                        )
                        ref = _reference_preprocess(frame, region, cfg)
                        with patch.dict(
                            "frigate.detectors.api_types",
                            {
                                k: MagicMock()
                                for k in od_base.create_detector.__globals__[
                                    "api_types"
                                ]
                            },
                        ):
                            det_cfg = TypeAdapter(DetectorConfig).validate_python(
                                {"type": "cpu", "model": cfg.model_dump()}
                            )
                            det = od_base.LocalObjectDetector(detector_config=det_cfg)
                            actual = det._transform_input(
                                create_tensor_input(frame, cfg, region)
                            )
                        _assert_bit_identical(ref, np.ascontiguousarray(actual))

    def test_video_detect_uses_yuv_offload_when_enabled(self) -> None:
        detect_cfg = DetectConfig(width=1280, height=720)
        model_cfg = ModelConfig(width=320, height=320)
        frame = np.zeros((720 * 3 // 2, 1280), dtype=np.uint8)
        region = (100, 100, 420, 420)

        mock_det = MagicMock()
        mock_det.yuv_offload_enabled.return_value = True
        mock_det.detect_yuv.return_value = [("person", 0.9, (0.1, 0.2, 0.5, 0.6))]

        with patch("frigate.video.detect.create_tensor_input") as mock_create:
            dets = video_detect(
                detect_cfg,
                mock_det,
                frame,
                model_cfg,
                region,
                ["person"],
                {},
                frame_name="front_frame0",
                frame_shape=(720, 1280),
                frame_time=1234.5,
            )

        mock_create.assert_not_called()
        mock_det.detect_yuv.assert_called_once_with(
            "front_frame0", (720, 1280), region, frame_time=1234.5
        )
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0][0], "person")

    def test_remote_object_detector_detect_yuv_sends_tuple(self) -> None:
        detector = od_base.RemoteObjectDetector.__new__(od_base.RemoteObjectDetector)
        detector.labels = {0: "person"}
        detector.name = "front_door"
        detector.fps = MagicMock()
        detector.stop_event = MagicMock()
        detector.stop_event.is_set.return_value = False
        detector.unnamed_class_ids = set()
        detector.out_np_shm = np.array(
            [[0, 0.9, 0.1, 0.2, 0.3, 0.4]] + [[0, 0, 0, 0, 0, 0]] * 19, np.float32
        )
        detector.detection_queue = MagicMock()
        detector.detector_subscriber = MagicMock()
        detector.detector_subscriber.socket.recv_string.side_effect = zmq.Again()
        detector.detector_subscriber.check_for_update.return_value = "front_door"

        results = detector.detect_yuv(
            "front_door_frame2", (720, 1280), (100, 40, 740, 680), frame_time=42.5
        )
        detector.detection_queue.put.assert_called_once_with(
            (
                "yuv",
                "front_door",
                "front_door_frame2",
                720,
                1280,
                42.5,
                100,
                40,
                740,
                680,
            )
        )
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0][0], "person")

    def test_get_optimized_runner_wires_user_compute_stream_for_detectors_only(
        self,
    ) -> None:
        fake_pre = MagicMock()
        fake_pre.stream_handle = 0x12345678
        session = MagicMock()
        session.get_providers.return_value = ["CUDAExecutionProvider"]

        with (
            patch.object(detection_runners, "is_rknn_compatible", return_value=False),
            patch.object(detection_runners, "get_lighter_ane_devices", return_value=[]),
            patch.object(detection_runners, "get_migraphx_devices", return_value=[]),
            patch.object(
                detection_runners,
                "get_ort_providers",
                return_value=(["CUDAExecutionProvider"], [{"device_id": 0}]),
            ),
            patch.object(detection_runners, "enable_cuda_blocking_sync"),
            patch.object(
                detection_runners.ort, "InferenceSession", return_value=session
            ) as mock_sess,
            patch(
                "frigate.object_detection.cuda_preprocess.create_cuda_preprocessor",
                return_value=fake_pre,
            ) as mock_create,
        ):
            runner = detection_runners.get_optimized_runner(
                "/models/yolo.onnx", "AUTO", ModelTypeEnum.yologeneric.value
            )
            self.assertIs(runner.cuda_preprocessor, fake_pre)
            opts = mock_sess.call_args.kwargs["provider_options"][0]
            self.assertEqual(opts["user_compute_stream"], str(0x12345678))
            mock_create.assert_called_once_with(0)

        # Enrichment models must not create a detector CUDA preprocessor
        with (
            patch.object(detection_runners, "is_rknn_compatible", return_value=False),
            patch.object(detection_runners, "get_lighter_ane_devices", return_value=[]),
            patch.object(detection_runners, "get_migraphx_devices", return_value=[]),
            patch.object(
                detection_runners,
                "get_ort_providers",
                return_value=(["CUDAExecutionProvider"], [{"device_id": 0}]),
            ),
            patch.object(detection_runners, "enable_cuda_blocking_sync"),
            patch.object(
                detection_runners.ort, "InferenceSession", return_value=session
            ),
            patch(
                "frigate.object_detection.cuda_preprocess.create_cuda_preprocessor",
                return_value=fake_pre,
            ) as mock_create,
        ):
            runner = detection_runners.get_optimized_runner(
                "/models/paddleocr.onnx", "AUTO", "paddleocr"
            )
            self.assertIsNone(runner.cuda_preprocessor)
            mock_create.assert_not_called()

    def test_yuv_crop_and_yuv3_match_reference(self) -> None:
        rng = np.random.default_rng(99)
        frame = rng.integers(0, 256, size=(720 * 3 // 2, 1280), dtype=np.uint8)
        for region in ((100, 100, 420, 420), (0, 0, 720, 720), (1200, 660, 1520, 980)):
            cfg = ModelConfig(
                width=320,
                height=320,
                input_pixel_format=PixelFormatEnum.yuv,
                input_tensor=InputTensorEnum.nhwc,
                input_dtype=InputDTypeEnum.int,
            )
            ref = _reference_preprocess(frame, region, cfg)
            actual = create_tensor_input(frame, cfg, region)
            _assert_bit_identical(ref, actual)

            cropped_yuv = yuv_crop_and_resize(frame, region)
            self.assertEqual(yuv_to_3_channel_yuv(cropped_yuv).shape[2], 3)

    def test_detector_runner_handles_yuv_request_and_lapped_slot(self) -> None:
        """DetectorRunner routes YUV tuples to detect_yuv and handles lapped slots."""
        import queue as py_queue
        from multiprocessing import Event, Value

        cam = f"cam_{uuid.uuid4().hex[:6]}"
        frame_name = f"{cam}_frame0"
        ledger_name = f"{cam}_frame_times"
        out_name = f"out-{cam}"
        frame_h, frame_w = 100, 200
        frame_shm = UntrackedSharedMemory(
            name=frame_name, create=True, size=(frame_h * 3 // 2) * frame_w
        )
        ledger_shm = UntrackedSharedMemory(name=ledger_name, create=True, size=16)
        out_shm = UntrackedSharedMemory(name=out_name, create=True, size=20 * 6 * 4)

        try:
            np.ndarray((2,), dtype=np.float64, buffer=ledger_shm.buf)[0] = 100.5
            det_q: py_queue.Queue = py_queue.Queue()
            # 1. Valid YUV request matching frame_time=100.5
            det_q.put(("yuv", cam, frame_name, frame_h, frame_w, 100.5, 0, 0, 100, 100))
            # 2. Lapped YUV request with mismatched frame_time=99.0
            det_q.put(("yuv", cam, frame_name, frame_h, frame_w, 99.0, 0, 0, 100, 100))

            stop_event = Event()
            published: list[tuple[str, np.ndarray]] = []
            out_view = np.ndarray((20, 6), dtype=np.float32, buffer=out_shm.buf)

            class FakePublisher:
                def publish(self, cid: str) -> None:
                    published.append((cid, out_view.copy()))
                    if len(published) >= 2:
                        stop_event.set()

                def stop(self) -> None:
                    pass

            fake_det = MagicMock()
            fake_det.supports_yuv_preprocess = True
            expected_row = np.zeros((20, 6), dtype=np.float32)
            expected_row[0] = [2.0, 0.95, 0.1, 0.2, 0.3, 0.4]
            fake_det.detect_yuv.return_value = expected_row

            model_cfg = ModelConfig(scene=f"s_{uuid.uuid4().hex[:6]}")
            det_cfg = TypeAdapter(DetectorConfig).validate_python(
                {"type": "onnx", "model": model_cfg.model_dump()}
            )
            fake_app_cfg = MagicMock()
            fake_app_cfg.devices_for_model.return_value = [MagicMock(detector="onnx")]

            runner = od_base.DetectorRunner(
                "test-det",
                det_q,  # type: ignore[arg-type]
                [cam],
                Value("d", 0.0),
                Value("d", 0.0),
                fake_app_cfg,
                det_cfg,
                stop_event,
            )

            with (
                patch.object(runner, "pre_run_setup"),
                patch.object(od_base, "LocalObjectDetector", return_value=fake_det),
                patch.object(
                    od_base, "ObjectDetectorPublisher", return_value=FakePublisher()
                ),
            ):
                runner.run()

            self.assertEqual(len(published), 2)
            self.assertEqual(published[0][0], cam)
            self.assertTrue(np.array_equal(published[0][1], expected_row))
            # Second (lapped) request must still publish zeros instead of stalling
            self.assertEqual(published[1][0], cam)
            self.assertTrue(np.all(published[1][1] == 0.0))
            fake_det.detect_yuv.assert_called_once()
            # Unregister must have been triggered on shutdown via on_close
            unreg_keys = [c.args[0] for c in fake_det.unregister_shm.call_args_list]
            self.assertIn(frame_name, unreg_keys)
            fake_det.close.assert_called_once()
        finally:
            cap_name = f"det-yuv-cap-{model_cfg.scene}"
            try:
                s = UntrackedSharedMemory(name=cap_name, create=False)
                s.close()
                s.unlink()
            except FileNotFoundError:
                pass
            for shm in (frame_shm, ledger_shm, out_shm):
                shm.close()
                shm.unlink()

    def test_local_detector_detect_yuv_falls_back_to_cpu(self) -> None:
        """When the detector API lacks YUV offload, detect_yuv uses CPU fallback."""
        rng = np.random.default_rng(5)
        frame = rng.integers(0, 256, size=(360 * 3 // 2, 640), dtype=np.uint8)
        region = (10, 10, 330, 330)
        cfg = ModelConfig(
            width=320,
            height=320,
            input_pixel_format=PixelFormatEnum.rgb,
            input_tensor=InputTensorEnum.nchw,
            input_dtype=InputDTypeEnum.float,
        )
        ref = _reference_preprocess(frame, region, cfg)
        mock_api = MagicMock()
        mock_api.yuv_preprocess_offload = False
        mock_api.input_transform_offload = False
        mock_api.detect_raw.return_value = np.zeros((20, 6), np.float32)

        with patch.object(od_base, "create_detector", return_value=mock_api):
            det_cfg = TypeAdapter(DetectorConfig).validate_python(
                {"type": "cpu", "model": cfg.model_dump()}
            )
            det = od_base.LocalObjectDetector(detector_config=det_cfg)
            det.detect_yuv(frame, region)

        mock_api.detect_raw.assert_called_once()
        passed = mock_api.detect_raw.call_args.kwargs["tensor_input"]
        _assert_bit_identical(ref, np.ascontiguousarray(passed))


class TestCudaPreprocessGpu(unittest.TestCase):
    """GPU bit-exactness and end-to-end ORT CUDA tests (skipped without GPU)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.pre = create_cuda_preprocessor(0)
        if cls.pre is None:
            raise unittest.SkipTest("CUDA driver/GPU not available")

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.pre is not None:
            cls.pre.close()

    def test_bit_identical_all_formats_layouts_dtypes_and_edges(self) -> None:
        assert self.pre is not None
        rng = np.random.default_rng(2026)

        cases = [
            (
                720,
                1280,
                (100, 100, 420, 420),
                320,
                320,
                PixelFormatEnum.rgb,
                InputTensorEnum.nchw,
                InputDTypeEnum.float,
            ),
            (
                720,
                1280,
                (100, 40, 740, 680),
                320,
                320,
                PixelFormatEnum.rgb,
                InputTensorEnum.nchw,
                InputDTypeEnum.float,
            ),
            (
                1080,
                1920,
                (200, 100, 840, 740),
                640,
                640,
                PixelFormatEnum.rgb,
                InputTensorEnum.nchw,
                InputDTypeEnum.float,
            ),
            (
                1080,
                1920,
                (200, 0, 1280, 1080),
                640,
                640,
                PixelFormatEnum.rgb,
                InputTensorEnum.nchw,
                InputDTypeEnum.float,
            ),
            (
                1080,
                1920,
                (200, 0, 1280, 1080),
                320,
                320,
                PixelFormatEnum.rgb,
                InputTensorEnum.nhwc,
                InputDTypeEnum.int,
            ),
            (
                1080,
                1920,
                (200, 100, 840, 740),
                640,
                640,
                PixelFormatEnum.bgr,
                InputTensorEnum.nchw,
                InputDTypeEnum.float_denorm,
            ),
            (
                720,
                1280,
                (100, 40, 740, 680),
                320,
                320,
                PixelFormatEnum.yuv,
                InputTensorEnum.nhwc,
                InputDTypeEnum.int,
            ),
            (
                720,
                1280,
                (100, 40, 740, 680),
                320,
                320,
                PixelFormatEnum.yuv,
                InputTensorEnum.nchw,
                InputDTypeEnum.float,
            ),
            (
                720,
                1280,
                (100, 40, 740, 680),
                560,
                560,
                PixelFormatEnum.bgr,
                InputTensorEnum.hwnc,
                InputDTypeEnum.float,
            ),
            (
                720,
                1280,
                (100, 40, 740, 680),
                416,
                416,
                PixelFormatEnum.rgb,
                InputTensorEnum.hwcn,
                InputDTypeEnum.int,
            ),
            (
                720,
                1280,
                (100, 100, 420, 420),
                640,
                640,
                PixelFormatEnum.rgb,
                InputTensorEnum.nchw,
                InputDTypeEnum.float,
            ),
            (
                100,
                200,
                (0, 0, 200, 200),
                320,
                320,
                PixelFormatEnum.rgb,
                InputTensorEnum.nchw,
                InputDTypeEnum.float,
            ),
            (
                100,
                200,
                (0, 0, 200, 200),
                200,
                200,
                PixelFormatEnum.rgb,
                InputTensorEnum.nhwc,
                InputDTypeEnum.int,
            ),
            (
                720,
                1280,
                (-20, -16, 300, 304),
                320,
                320,
                PixelFormatEnum.rgb,
                InputTensorEnum.nchw,
                InputDTypeEnum.float,
            ),
            (
                1920,
                1080,
                (0, 852, 648, 1500),
                320,
                320,
                PixelFormatEnum.rgb,
                InputTensorEnum.nchw,
                InputDTypeEnum.float,
            ),
            (
                720,
                1280,
                (13, 17, 337, 341),
                320,
                320,
                PixelFormatEnum.rgb,
                InputTensorEnum.nchw,
                InputDTypeEnum.float,
            ),
            (
                720,
                1280,
                (11, 22, 651, 662),
                512,
                320,
                PixelFormatEnum.bgr,
                InputTensorEnum.nchw,
                InputDTypeEnum.float,
            ),
            (
                720,
                1280,
                (1200, 660, 1520, 980),
                320,
                320,
                PixelFormatEnum.rgb,
                InputTensorEnum.nchw,
                InputDTypeEnum.float,
            ),
        ]

        for idx, (fh, fw, region, mw, mh, pix, tens, dtype) in enumerate(cases):
            with self.subTest(case=idx):
                shm_name = f"test_gpu_{uuid.uuid4().hex[:8]}"
                nbytes = (fh * 3 // 2) * fw
                shm = UntrackedSharedMemory(name=shm_name, create=True, size=nbytes)
                try:
                    frame = np.ndarray(
                        (fh * 3 // 2, fw), dtype=np.uint8, buffer=shm.buf
                    )
                    frame[:] = rng.integers(0, 256, size=frame.shape, dtype=np.uint8)
                    cfg = ModelConfig(
                        width=mw,
                        height=mh,
                        input_pixel_format=pix,
                        input_tensor=tens,
                        input_dtype=dtype,
                    )
                    ref = _reference_preprocess(frame, region, cfg)
                    out_zc = self.pre.preprocess_yuv_to_host(
                        frame, region, cfg, shm_key=shm_name
                    )
                    out_stg = self.pre.preprocess_yuv_to_host(
                        frame, region, cfg, shm_key=None
                    )
                    _assert_bit_identical(ref, out_zc)
                    _assert_bit_identical(ref, out_stg)

                    # Also verify HWC uint8 direct kernel
                    hwc = create_tensor_input(frame, cfg, region)
                    shape, dt = model_output_spec(cfg)
                    out_hwc = np.empty(shape, dtype=dt)
                    dptr = self.pre._ensure_host_out(out_hwc.nbytes)
                    self.pre.preprocess_hwc_u8_to_device(hwc, dptr, cfg)
                    self.pre._cuMemcpyDtoHAsync(
                        out_hwc.ctypes.data, dptr, out_hwc.nbytes, self.pre._stream
                    )
                    self.pre.synchronize()
                    _assert_bit_identical(ref, out_hwc)
                finally:
                    self.pre.unregister_shm(shm_name)
                    shm.close()
                    shm.unlink()

    def test_end_to_end_onnx_cuda_graph_and_non_graph_bit_identical(self) -> None:
        """Verify Identity ONNX models receive bit-identical tensors on GPU vs CPU."""
        rng = np.random.default_rng(7)
        frame_h, frame_w = 720, 1280
        shm_name = f"test_e2e_{uuid.uuid4().hex[:8]}"
        nbytes = (frame_h * 3 // 2) * frame_w
        shm = UntrackedSharedMemory(name=shm_name, create=True, size=nbytes)

        try:
            frame = np.ndarray(
                (frame_h * 3 // 2, frame_w), dtype=np.uint8, buffer=shm.buf
            )
            frame[:] = rng.integers(0, 256, size=frame.shape, dtype=np.uint8)
            region = (100, 40, 740, 680)

            model_bytes = _make_minimal_onnx_identity([1, 3, 320, 320], elem_type=1)
            with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as tf:
                tf.write(model_bytes)
                model_path = tf.name

            try:
                # Test both CudaGraphRunner (yologeneric) and ONNXModelRunner (yolonas)
                for model_type in (ModelTypeEnum.yologeneric, ModelTypeEnum.yolonas):
                    with self.subTest(model_type=model_type):
                        cfg = ModelConfig(
                            path=model_path,
                            width=320,
                            height=320,
                            input_pixel_format=PixelFormatEnum.rgb,
                            input_tensor=InputTensorEnum.nchw,
                            input_dtype=InputDTypeEnum.float,
                            model_type=model_type,
                        )
                        det_cfg = ONNXDetectorConfig(type="onnx", device="0", model=cfg)
                        # Intercept postprocess to inspect exact tensor received by ORT
                        captured_gpu: list[np.ndarray] = []
                        with patch.object(
                            ONNXDetector,
                            "_postprocess",
                            side_effect=lambda out: (
                                captured_gpu.append(out[0].copy()),
                                np.zeros((20, 6), np.float32),
                            )[1],
                        ):
                            det = ONNXDetector(det_cfg)
                            try:
                                self.assertTrue(det.yuv_preprocess_offload)
                                self.assertTrue(det.input_transform_offload)
                                # Run 3 frames with changing pixels to verify graph replay
                                for step in range(3):
                                    frame[50 + step, 150 + step] = (
                                        step * 77 + 13
                                    ) % 256
                                    ref = _reference_preprocess(frame, region, cfg)
                                    captured_gpu.clear()
                                    det.detect_yuv(frame, region, frame_name=shm_name)
                                    self.assertEqual(len(captured_gpu), 1)
                                    _assert_bit_identical(ref, captured_gpu[0])
                            finally:
                                det.unregister_shm(shm_name)
                                det.close()
            finally:
                os.unlink(model_path)
        finally:
            shm.close()
            shm.unlink()


if __name__ == "__main__":
    unittest.main()
