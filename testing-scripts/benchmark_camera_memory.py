"""Measure two real camera pipelines in an isolated Linux container.

Run with PYTHONPATH=. and at least 512 MiB of /dev/shm. Uses the normal camera
supervisor with lavfi inputs, an empty region history and synthetic inference.
Never run alongside Frigate in the same IPC or filesystem namespace.
"""

import importlib.util
import multiprocessing as mp
import queue
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np

from frigate.camera import CameraMetrics, PTZMetrics
from frigate.camera.maintainer import CameraMaintainer
from frigate.comms.inter_process import InterProcessCommunicator
from frigate.comms.object_detector_signaler import (
    DetectorProxy,
    ObjectDetectorPublisher,
)
from frigate.config import FrigateConfig
from frigate.log import setup_logging
from frigate.object_detection.util import create_detection_input_shm
from frigate.util import image
from frigate.util.image import UntrackedSharedMemory
from frigate.util.object import create_empty_regions_grid


def memory(pid: int) -> dict[str, int]:
    """Return Linux memory charges in KiB, separating shared frames."""
    fields = {}
    for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
        if ":" in line and line.endswith(" kB"):
            key, value, _ = line.split()
            fields[key[:-1]] = int(value)
    # Count private anonymous pages only. A frame mapped by just capture
    # can otherwise be counted both as private memory and as SHM.
    private = 0
    for line in Path(f"/proc/{pid}/smaps").read_text().splitlines():
        if line.startswith("Private_Dirty:"):
            dirty = int(line.split()[1])
        elif line.startswith("Anonymous:"):
            private += min(dirty, int(line.split()[1]))
    return {
        "private_anon": private,
        **{key: fields[key] for key in ("Pss_Anon", "Pss_File", "Pss_Shmem", "Pss")},
    }


def ring_kib(name: str) -> int:
    """Count allocated tmpfs blocks, including slots with no current mapping."""
    return sum(p.stat().st_blocks for p in Path("/dev/shm").glob(f"{name}_frame*")) // 2


def serve_detector(requests, stop) -> None:
    """Answer detector requests through the real SHM and ZMQ interfaces."""
    publisher = ObjectDetectorPublisher()
    try:
        while not stop.is_set():
            try:
                name = requests.get(timeout=0.2)
            except queue.Empty:
                continue
            publisher.publish(name)
    finally:
        publisher.stop()


def main() -> None:
    """Fill both rings, sample memory, then kill and recover each role."""
    mp.set_start_method("forkserver", force=True)
    if importlib.util.find_spec("frigate.forkserver"):
        mp.set_forkserver_preload(["frigate.forkserver"])
    else:
        mp.set_forkserver_preload(
            [
                "sqlite3",
                "numpy",
                "cv2",
                "peewee",
                "zmq",
                "ruamel.yaml",
                "frigate.camera.maintainer",
            ]
        )
    manager = mp.get_context("fork").Manager()
    setup_logging(manager)
    names = ("bench_a", "bench_b")
    config = FrigateConfig(
        mqtt={"enabled": False},
        cameras={
            name: {
                "detect": {"enabled": True, "width": 1280, "height": 720, "fps": 5},
                "ffmpeg": {
                    "retry_interval": 1,
                    "inputs": [
                        {
                            "path": "testsrc2=size=1280x720:rate=5",
                            "input_args": "-re -f lavfi",
                            "roles": ["detect"],
                        }
                    ],
                },
            }
            for name in names
        },
    )
    stop = mp.Event()
    requests = mp.Queue()
    frames = mp.Queue(maxsize=8)
    metrics = {name: CameraMetrics(manager) for name in names}
    supervisor = CameraMaintainer(
        config,
        {config.models[0].scene: requests},
        frames,
        metrics,
        {name: PTZMetrics() for name in names},
        stop,
        manager,
    )
    ipc = InterProcessCommunicator()
    ipc.subscribe(lambda *_: None)
    ipc.start()
    proxy = DetectorProxy()
    detector = threading.Thread(target=serve_detector, args=(requests, stop))
    detector.start()
    buffers = []
    roles = (supervisor.capture_processes, supervisor.camera_processes)

    def wait_for_frames(count, after, hold_review=False):
        counts = Counter()
        objects = Counter()
        deadline = time.monotonic() + 30
        while any(counts[name] < count or not objects[name] for name in names):
            if time.monotonic() > deadline:
                raise TimeoutError(counts)
            name, slot, timestamp, detections, *_ = frames.get(timeout=10)
            if hasattr(image, "FrameReader"):
                for reader in image.FrameReader:
                    if (
                        hold_review
                        and reader == image.FrameReader.review
                        and name == "bench_a"
                    ):
                        continue
                    supervisor.frame_manager.reading(name, reader, timestamp)
            if (
                supervisor.frame_manager.get(
                    slot, config.cameras[name].frame_shape_yuv, timestamp
                )
                is None
            ):
                raise RuntimeError(f"Lost frame {slot}")
            if timestamp > after:
                counts[name] += 1
                objects[name] += bool(detections)
        print("frames", dict(counts), "with tracks", dict(objects))

    try:
        for name, camera in config.cameras.items():
            buffers.append(create_detection_input_shm(name, config.models))
            output = UntrackedSharedMemory(name=f"out-{name}", create=True, size=480)
            buffers.append(output)
            np.ndarray((20, 6), dtype=np.float32, buffer=output.buf)[0] = [
                0,
                0.99,
                0.2,
                0.2,
                0.7,
                0.7,
            ]
            supervisor.region_grids[name] = create_empty_regions_grid()
            supervisor._CameraMaintainer__start_camera_processor(name, camera)
            supervisor._CameraMaintainer__start_camera_capture(name, camera)
        wait_for_frames(65, 0)
        for name in names:
            total = Counter()
            for role in roles:
                process = role[name]
                sample = memory(process.pid)
                total.update(sample)
                print(process.name, sample)
            print(
                "rates", metrics[name].camera_fps.value, metrics[name].process_fps.value
            )
            print(
                "ring KiB",
                ring_kib(name),
                "combined PSS KiB",
                total["Pss"],
                "private anon + ring KiB",
                total["private_anon"] + ring_kib(name),
            )
        if hasattr(image, "FrameReader"):
            initial = ring_kib("bench_a")
            wait_for_frames(12, time.time(), hold_review=True)
            peak = ring_kib("bench_a")
            wait_for_frames(25, time.time())
            recovered = ring_kib("bench_a")
            print("review stall KiB", initial, peak, recovered)
            if not initial < peak or recovered > initial:
                raise RuntimeError("Ring did not grow and shrink")
        for role in roles:
            victim = role["bench_a"]
            survivors = [
                group[n] for group in roles for n in names if group[n] != victim
            ]
            victim.kill()
            victim.join(timeout=5)
            supervisor.check_camera_health()
            if role["bench_a"] is victim or not role["bench_a"].is_alive():
                raise RuntimeError("Failed to replace worker")
            wait_for_frames(12, time.time())
            if not all(p.is_alive() for p in survivors):
                raise RuntimeError("Interrupted another worker")
    finally:
        for name in names:
            supervisor._CameraMaintainer__stop_camera_capture_process(name)
            supervisor._CameraMaintainer__stop_camera_process(
                name, close_frame_queue=False
            )
            supervisor._CameraMaintainer__unlink_camera_frame_slots(name)
        for buf in buffers:
            buf.close()
            buf.unlink()
        stop.set()
        detector.join()
        proxy.stop()
        ipc.stop()
        supervisor.update_subscriber.stop()


if __name__ == "__main__":
    main()
