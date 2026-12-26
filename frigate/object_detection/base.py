import logging
import queue
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from multiprocessing import Queue, Value
from multiprocessing.synchronize import Event as MpEvent
from typing import Any

import cv2
import numpy as np
import zmq

from frigate.comms.object_detector_signaler import (
    ObjectDetectorPublisher,
    ObjectDetectorSubscriber,
)
from frigate.config import FrigateConfig
from frigate.const import PROCESS_PRIORITY_HIGH
from frigate.detectors import create_detector
from frigate.detectors.detector_config import (
    BaseDetectorConfig,
    InputDTypeEnum,
    ModelConfig,
)
from frigate.object_detection.cuda_preprocess import (
    YuvCapabilityReader,
    set_yuv_preprocess_capability,
)
from frigate.util.builtin import EventsPerSecond, InferenceSpeed, load_labels
from frigate.util.image import SharedMemoryFrameManager, UntrackedSharedMemory
from frigate.util.object import create_tensor_input
from frigate.util.process import FrigateProcess

from .util import tensor_transform

logger = logging.getLogger(__name__)

# Bit-exact float32 lookup tables matching astype(np.float32) and /= 255
_U8_TO_F32 = np.arange(256, dtype=np.float32)
_U8_TO_F32_NORM = _U8_TO_F32 / np.float32(255.0)


class ObjectDetector(ABC):
    @abstractmethod
    def detect(self, tensor_input: np.ndarray, threshold: float = 0.4) -> list:
        pass


class BaseLocalDetector(ObjectDetector):
    def __init__(
        self,
        detector_config: BaseDetectorConfig | None = None,
        labels: str | None = None,
        stop_event: MpEvent | None = None,
    ) -> None:
        self.fps = EventsPerSecond()
        if labels is None:
            self.labels: dict[int, str] = {}
        else:
            self.labels = load_labels(labels)

        if detector_config and detector_config.model:
            self.input_transform = tensor_transform(detector_config.model.input_tensor)
            self.dtype = detector_config.model.input_dtype
            self._model_config: ModelConfig | None = detector_config.model
        else:
            self.input_transform = None
            self.dtype = InputDTypeEnum.int
            self._model_config = None

        self._nchw_scratch: np.ndarray | None = None
        self.detect_api = create_detector(detector_config)

        # If the detector supports stop_event, pass it
        if hasattr(self.detect_api, "set_stop_event") and stop_event:
            self.detect_api.set_stop_event(stop_event)

    @property
    def supports_yuv_preprocess(self) -> bool:
        """Return True if the detector API preprocesses raw I420 YUV frames directly."""
        return getattr(self.detect_api, "yuv_preprocess_offload", False) is True

    def unregister_shm(self, shm_key: str) -> None:
        """Release any pinned GPU registration before a SHM slot is closed."""
        unregister = getattr(self.detect_api, "unregister_shm", None)
        if unregister is not None:
            unregister(shm_key)

    def close(self) -> None:
        """Release any GPU preprocessing resources owned by the detector API."""
        close_fn = getattr(self.detect_api, "close", None)
        if close_fn is not None:
            close_fn()

    def _transform_input(self, tensor_input: np.ndarray) -> np.ndarray:
        # If the detector supports input transform offloading, return the frame unmodified
        if getattr(self.detect_api, "input_transform_offload", False) is True:
            return tensor_input

        # Fast contiguous NCHW conversion for uint8 (1, H, W, 3) tensors: avoids
        # NumPy's strided transpose + astype + divide two-pass scalar loop while
        # producing bit-identical float32/uint8 output.
        if (
            self.input_transform == (0, 3, 1, 2)
            and isinstance(tensor_input, np.ndarray)
            and tensor_input.dtype == np.uint8
            and tensor_input.ndim == 4
            and tensor_input.shape[0] == 1
            and tensor_input.shape[3] == 3
        ):
            h, w = tensor_input.shape[1], tensor_input.shape[2]
            out_shape = (1, 3, h, w)
            out_dtype = (
                np.float32
                if self.dtype in (InputDTypeEnum.float, InputDTypeEnum.float_denorm)
                else np.uint8
            )
            if (
                self._nchw_scratch is None
                or self._nchw_scratch.shape != out_shape
                or self._nchw_scratch.dtype != out_dtype
            ):
                self._nchw_scratch = np.empty(out_shape, dtype=out_dtype)

            planes = cv2.split(tensor_input[0])
            if self.dtype == InputDTypeEnum.float:
                for c, plane in enumerate(planes):
                    np.take(_U8_TO_F32_NORM, plane, out=self._nchw_scratch[0, c])
            elif self.dtype == InputDTypeEnum.float_denorm:
                for c, plane in enumerate(planes):
                    np.take(_U8_TO_F32, plane, out=self._nchw_scratch[0, c])
            else:
                for c, plane in enumerate(planes):
                    self._nchw_scratch[0, c] = plane
            return self._nchw_scratch

        if self.input_transform:
            tensor_input = np.transpose(tensor_input, self.input_transform)

        if self.dtype == InputDTypeEnum.float:
            tensor_input = tensor_input.astype(np.float32)
            tensor_input /= 255
        elif self.dtype == InputDTypeEnum.float_denorm:
            tensor_input = tensor_input.astype(np.float32)

        return tensor_input

    def detect(self, tensor_input: np.ndarray, threshold: float = 0.4) -> list:
        detections = []

        raw_detections = self.detect_raw(tensor_input)  # type: ignore[attr-defined]

        for d in raw_detections:
            if int(d[0]) not in self.labels:
                logger.warning(f"Raw Detect returned invalid label: {d}")
                continue
            if d[1] < threshold:
                break
            detections.append(
                (self.labels[int(d[0])], float(d[1]), (d[2], d[3], d[4], d[5]))
            )
        self.fps.update()
        return detections


class LocalObjectDetector(BaseLocalDetector):
    def detect_raw(self, tensor_input: np.ndarray) -> np.ndarray:
        tensor_input = self._transform_input(tensor_input)
        return self.detect_api.detect_raw(tensor_input=tensor_input)  # type: ignore[no-any-return]

    def detect_yuv(
        self,
        frame: np.ndarray,
        region: tuple[int, int, int, int] | list[int],
        frame_name: str | None = None,
    ) -> np.ndarray:
        """Run detection directly from a raw I420 YUV frame and region."""
        if self.supports_yuv_preprocess:
            return self.detect_api.detect_yuv(  # type: ignore[no-any-return]
                frame, region, frame_name=frame_name
            )
        assert self._model_config is not None
        tensor_input = create_tensor_input(frame, self._model_config, region)
        return self.detect_raw(tensor_input)


class AsyncLocalObjectDetector(BaseLocalDetector):
    def async_send_input(self, tensor_input: np.ndarray, connection_id: str) -> None:
        tensor_input = self._transform_input(tensor_input)
        self.detect_api.send_input(connection_id, tensor_input)

    def async_receive_output(self) -> Any:
        return self.detect_api.receive_output()


def map_input_frame(
    frame_manager: SharedMemoryFrameManager, camera: str, model: ModelConfig
) -> np.ndarray | None:
    """Map a camera's detection input segment as this model's input tensor.

    The segment is sized for the largest configured model, so it can be larger
    than this model's input.
    """
    buf = frame_manager.write(camera)
    shape = (1, model.height, model.width, 3)

    if buf is None or len(buf) < model.height * model.width * 3:
        return None

    return np.ndarray(shape, dtype=np.uint8, buffer=buf)


class DetectorRunner(FrigateProcess):
    def __init__(
        self,
        name: str,
        detection_queue: Queue,
        cameras: list[str],
        avg_speed: Any,
        start_time: Any,
        config: FrigateConfig,
        detector_config: BaseDetectorConfig,
        stop_event: MpEvent,
    ) -> None:
        super().__init__(stop_event, PROCESS_PRIORITY_HIGH, name=name, daemon=True)
        self.detection_queue = detection_queue
        self.cameras = cameras
        self.avg_speed = InferenceSpeed(avg_speed)
        self.start_time = start_time
        self.config = config
        self.detector_config = detector_config
        self.outputs: dict[str, Any] = {}

    def create_output_shm(self, name: str) -> None:
        out_shm = UntrackedSharedMemory(name=f"out-{name}", create=False)
        out_np: np.ndarray = np.ndarray((20, 6), dtype=np.float32, buffer=out_shm.buf)
        self.outputs[name] = {"shm": out_shm, "np": out_np}

    def _should_advertise_yuv_offload(
        self, object_detector: LocalObjectDetector
    ) -> bool:
        """Return True when all detectors on this scene can run GPU YUV offload."""
        if not object_detector.supports_yuv_preprocess:
            return False
        model = self.detector_config.model
        if model is None:
            return False
        try:
            devices = self.config.devices_for_model(model)
        except Exception:
            return True
        return all(device.detector == "onnx" for device in devices)

    def run(self) -> None:
        self.pre_run_setup(self.config.logger)

        object_detector = LocalObjectDetector(detector_config=self.detector_config)
        frame_manager = SharedMemoryFrameManager(
            on_close=object_detector.unregister_shm
        )
        detector_publisher = ObjectDetectorPublisher()

        model = self.detector_config.model
        cap_shm: UntrackedSharedMemory | None = None
        if model is not None:
            cap_shm = set_yuv_preprocess_capability(
                model.scene,
                self._should_advertise_yuv_offload(object_detector),
            )

        for name in self.cameras:
            self.create_output_shm(name)

        try:
            while not self.stop_event.is_set():
                try:
                    request = self.detection_queue.get(timeout=1)
                except queue.Empty:
                    continue

                if (
                    isinstance(request, tuple)
                    and len(request) == 10
                    and request[0] == "yuv"
                ):
                    (
                        _,
                        connection_id,
                        frame_name,
                        frame_h,
                        frame_w,
                        frame_time,
                        r0,
                        r1,
                        r2,
                        r3,
                    ) = request
                    yuv_frame = frame_manager.get(
                        frame_name,
                        (frame_h * 3 // 2, frame_w),
                        frame_time=frame_time,
                    )
                    if yuv_frame is None:
                        logger.debug(
                            "YUV frame %s unavailable for %s, returning empty detections",
                            frame_name,
                            connection_id,
                        )
                        if connection_id not in self.outputs:
                            self.create_output_shm(connection_id)
                        self.outputs[connection_id]["np"][:] = 0.0
                        detector_publisher.publish(connection_id)
                        continue

                    mono_start = time.monotonic()
                    self.start_time.value = mono_start
                    detections = object_detector.detect_yuv(
                        yuv_frame, (r0, r1, r2, r3), frame_name=frame_name
                    )
                    duration = time.monotonic() - mono_start
                else:
                    connection_id = request
                    input_frame = map_input_frame(
                        frame_manager,
                        connection_id,
                        self.detector_config.model,  # type: ignore[arg-type]
                    )

                    if input_frame is None:
                        logger.warning(f"Failed to get frame {connection_id} from SHM")
                        continue

                    # detect and send the output. start_time is monotonic so the watchdog
                    # doesn't mistake a wall clock step for a stuck detector
                    mono_start = time.monotonic()
                    self.start_time.value = mono_start
                    detections = object_detector.detect_raw(input_frame)
                    duration = time.monotonic() - mono_start

                if connection_id not in self.outputs:
                    self.create_output_shm(connection_id)

                self.outputs[connection_id]["np"][:] = detections[:]
                detector_publisher.publish(connection_id)
                self.start_time.value = 0.0

                self.avg_speed.update(duration)
        finally:
            if cap_shm is not None:
                try:
                    if cap_shm.buf is not None:
                        cap_shm.buf[0] = 0
                    cap_shm.close()
                except Exception:
                    pass
            # Close cached SHM views without unlinking segments owned by cameras
            for name in list(frame_manager.shm_store):
                frame_manager.close(name)
            object_detector.close()
            detector_publisher.stop()
            logger.info("Exited detection process...")


class AsyncDetectorRunner(FrigateProcess):
    def __init__(
        self,
        name: str,
        detection_queue: Queue,
        cameras: list[str],
        avg_speed: Any,
        start_time: Any,
        config: FrigateConfig,
        detector_config: BaseDetectorConfig,
        stop_event: MpEvent,
    ) -> None:
        super().__init__(stop_event, PROCESS_PRIORITY_HIGH, name=name, daemon=True)
        self.detection_queue = detection_queue
        self.cameras = cameras
        self.avg_speed = InferenceSpeed(avg_speed)
        self.start_time = start_time
        self.config = config
        self.detector_config = detector_config
        self.outputs: dict[str, Any] = {}
        self._frame_manager: SharedMemoryFrameManager | None = None
        self._publisher: ObjectDetectorPublisher | None = None
        self._detector: AsyncLocalObjectDetector | None = None
        self.send_times: deque[float] = deque()

    def create_output_shm(self, name: str) -> None:
        out_shm = UntrackedSharedMemory(name=f"out-{name}", create=False)
        out_np: np.ndarray = np.ndarray((20, 6), dtype=np.float32, buffer=out_shm.buf)
        self.outputs[name] = {"shm": out_shm, "np": out_np}

    def _detect_worker(self) -> None:
        logger.info("Starting Detect Worker Thread")
        while not self.stop_event.is_set():
            try:
                connection_id = self.detection_queue.get(timeout=1)
            except queue.Empty:
                continue

            assert self._frame_manager is not None
            input_frame = map_input_frame(
                self._frame_manager,
                connection_id,
                self.detector_config.model,  # type: ignore[arg-type]
            )

            if input_frame is None:
                logger.warning(f"Failed to get frame {connection_id} from SHM")
                continue

            # mark start time and send to accelerator
            self.send_times.append(time.perf_counter())
            assert self._detector is not None
            self._detector.async_send_input(input_frame, connection_id)

    def _result_worker(self) -> None:
        logger.info("Starting Result Worker Thread")
        while not self.stop_event.is_set():
            assert self._detector is not None
            connection_id, detections = self._detector.async_receive_output()

            # Handle timeout case (queue.Empty) - just continue
            if connection_id is None:
                continue

            if not self.send_times:
                # guard; shouldn't happen if send/recv are balanced
                continue
            ts = self.send_times.popleft()
            duration = time.perf_counter() - ts

            if connection_id not in self.outputs:
                self.create_output_shm(connection_id)

            # write results and publish
            if detections is not None:
                self.outputs[connection_id]["np"][:] = detections[:]
            assert self._publisher is not None
            self._publisher.publish(connection_id)

            # update timers
            self.avg_speed.update(duration)
            self.start_time.value = 0.0

    def run(self) -> None:
        self.pre_run_setup(self.config.logger)

        self._frame_manager = SharedMemoryFrameManager()
        self._publisher = ObjectDetectorPublisher()
        self._detector = AsyncLocalObjectDetector(
            detector_config=self.detector_config,
            stop_event=self.stop_event,
        )

        if self.detector_config.model is not None:
            cap_shm = set_yuv_preprocess_capability(
                self.detector_config.model.scene, False
            )
            if cap_shm is not None:
                cap_shm.close()

        for name in self.cameras:
            self.create_output_shm(name)

        t_detect = threading.Thread(target=self._detect_worker, daemon=False)
        t_result = threading.Thread(target=self._result_worker, daemon=False)
        t_detect.start()
        t_result.start()

        try:
            while not self.stop_event.is_set():
                time.sleep(0.5)

            logger.info(
                "Stop event detected, waiting for detector threads to finish..."
            )

            # Wait for threads to finish processing
            t_detect.join(timeout=5)
            t_result.join(timeout=5)

            # Shutdown the AsyncDetector
            self._detector.detect_api.shutdown()

            self._publisher.stop()
        except Exception as e:
            logger.error(f"Error during async detector shutdown: {e}")
        finally:
            logger.info("Exited Async detection process...")


class ObjectDetectProcess:
    def __init__(
        self,
        name: str,
        detection_queue: Queue,
        cameras: list[str],
        config: FrigateConfig,
        detector_config: BaseDetectorConfig,
        stop_event: MpEvent,
    ):
        self.name = name
        self.cameras = cameras
        self.detection_queue = detection_queue
        # stays 0 until the first inference, so stats can tell an idle detector
        self.avg_inference_speed = Value("d", 0.0)
        self.detection_start = Value("d", 0.0)
        self.detect_process: FrigateProcess | None = None
        self.config = config
        self.detector_config = detector_config
        self.stop_event = stop_event
        self.start_or_restart()

    def stop(self) -> None:
        # if the process has already exited on its own, just return
        if self.detect_process and self.detect_process.exitcode:
            return

        if self.detect_process is None:
            return

        logging.info("Waiting for detection process to exit gracefully...")
        self.detect_process.join(timeout=30)
        if self.detect_process.exitcode is None:
            logging.info("Detection process didn't exit. Force killing...")
            self.detect_process.kill()
            self.detect_process.join()
        logging.info("Detection process has exited...")

    def start_or_restart(self) -> None:
        if (self.detect_process is not None) and self.detect_process.is_alive():
            logging.info("Waiting for detection process to exit gracefully...")
            self.detect_process.join(timeout=30)
            if self.detect_process.exitcode is None:
                # detection_start is set only after detection_queue.get()
                # returns. If it was reset during the grace period, the process
                # recovered and may be waiting on the shared queue again.
                if self.detection_start.value == 0.0:
                    logging.info("Detection process recovered before restart")
                    return

                logging.info("Detection process didn't exit. Force killing...")
                self.detect_process.kill()
                self.detect_process.join()
            logging.info("Detection process has exited...")

        self.detection_start.value = 0.0

        # Async path for MemryX and Axelera (send/receive contract)
        if self.detector_config.type in ("memryx", "axelera"):
            self.detect_process = AsyncDetectorRunner(
                f"frigate.detector:{self.name}",
                self.detection_queue,
                self.cameras,
                self.avg_inference_speed,
                self.detection_start,
                self.config,
                self.detector_config,
                self.stop_event,
            )
        else:
            self.detect_process = DetectorRunner(
                f"frigate.detector:{self.name}",
                self.detection_queue,
                self.cameras,
                self.avg_inference_speed,
                self.detection_start,
                self.config,
                self.detector_config,
                self.stop_event,
            )
        self.detect_process.start()


class RemoteObjectDetector:
    def __init__(
        self,
        name: str,
        labels: dict[int, str],
        detection_queue: Queue,
        model_config: ModelConfig,
        stop_event: MpEvent,
    ):
        self.labels = labels
        self.name = name
        self.fps = EventsPerSecond()
        # class ids already warned about, so an incomplete labelmap logs once
        # per id instead of once per frame
        self.unnamed_class_ids: set[int] = set()
        self.detection_queue = detection_queue
        self.stop_event = stop_event
        self.shm = UntrackedSharedMemory(name=self.name, create=False)
        self.np_shm: np.ndarray = np.ndarray(
            (1, model_config.height, model_config.width, 3),
            dtype=np.uint8,
            buffer=self.shm.buf,
        )
        self.out_shm = UntrackedSharedMemory(name=f"out-{self.name}", create=False)
        self.out_np_shm: np.ndarray = np.ndarray(
            (20, 6), dtype=np.float32, buffer=self.out_shm.buf
        )
        self.detector_subscriber = ObjectDetectorSubscriber(name)
        self._yuv_cap: YuvCapabilityReader | None = YuvCapabilityReader(
            model_config.scene
        )

    def yuv_offload_enabled(self) -> bool:
        """Return True if the scene's detector accepts raw YUV region requests."""
        cap = getattr(self, "_yuv_cap", None)
        return cap.is_enabled() if cap is not None else False

    def _drain_stale_results(self) -> None:
        # Drain any stale detection results from the ZMQ buffer before making a new request
        # This prevents reading detection results from a previous request
        # NOTE: This should never happen, but can in some rare cases
        while True:
            try:
                self.detector_subscriber.socket.recv_string(flags=zmq.NOBLOCK)
            except zmq.Again:
                break

    def _receive_detections(self, threshold: float) -> list:
        detections: list = []
        result = self.detector_subscriber.check_for_update()

        # if it timed out
        if result is None:
            return detections

        for d in self.out_np_shm:
            if d[1] < threshold:
                break

            class_id = int(d[0])
            label = self.labels.get(class_id)

            if label is None:
                if class_id not in self.unnamed_class_ids:
                    self.unnamed_class_ids.add(class_id)
                    logger.warning(
                        "Detector returned class id %d for %s, which the labelmap does not name. Check that labelmap_path matches the model",
                        class_id,
                        self.name,
                    )
                continue

            detections.append((label, float(d[1]), (d[2], d[3], d[4], d[5])))
        self.fps.update()
        return detections

    def detect_yuv(
        self,
        frame_name: str,
        frame_shape: tuple[int, int],
        region: tuple[int, int, int, int] | list[int],
        frame_time: float | None = None,
        threshold: float = 0.4,
    ) -> list:
        """Request detection directly from a camera's I420 YUV SHM frame."""
        if self.stop_event.is_set():
            return []

        self._drain_stale_results()
        self.detection_queue.put(
            (
                "yuv",
                self.name,
                frame_name,
                int(frame_shape[0]),
                int(frame_shape[1]),
                frame_time,
                int(region[0]),
                int(region[1]),
                int(region[2]),
                int(region[3]),
            )
        )
        return self._receive_detections(threshold)

    def detect(self, tensor_input: np.ndarray, threshold: float = 0.4) -> list:
        if self.stop_event.is_set():
            return []

        self._drain_stale_results()

        # copy input to shared memory
        self.np_shm[:] = tensor_input[:]
        self.detection_queue.put(self.name)
        return self._receive_detections(threshold)

    def cleanup(self) -> None:
        cap = getattr(self, "_yuv_cap", None)
        if cap is not None:
            cap.close()
        self.detector_subscriber.stop()
        self.shm.unlink()
        self.out_shm.unlink()
