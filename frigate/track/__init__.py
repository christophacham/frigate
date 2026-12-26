from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from frigate.config import DetectConfig


class ObjectTracker(ABC):
    @abstractmethod
    def __init__(self, config: DetectConfig) -> None:
        pass

    @abstractmethod
    def match_and_update(
        self,
        frame_name: str,
        frame_time: float,
        detections: list[tuple[Any, Any, Any, Any, Any, Any]],
        *,
        yuv_frame: np.ndarray | None = None,
    ) -> None:
        pass
