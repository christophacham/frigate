"""Pure, stateless helpers used by the chat tool dispatchers."""

import logging
import math
import time
from collections.abc import Generator
from datetime import datetime
from typing import Any

from frigate.embeddings.util import ZScoreNormalization
from frigate.models import Event

logger = logging.getLogger(__name__)

# Similarity fusion weights for find_similar_objects.
# If these change, update the test in test_chat_find_similar_objects.py.
VISUAL_WEIGHT = 0.65
DESCRIPTION_WEIGHT = 0.35


def chunk_content(content: str, chunk_size: int = 80) -> Generator[str, None, None]:
    """Yield content in word-aware chunks for streaming."""
    if not content:
        return
    current: list[str] = []
    current_len = 0
    for word in content.split(" "):
        current.append(word)
        current_len += len(word) + 1
        if current_len >= chunk_size:
            yield " ".join(current) + " "
            current = []
            current_len = 0
    if current:
        yield " ".join(current)


def format_local_time(timestamp: float) -> str:
    """Format a unix timestamp as the server-local string quoted to users."""
    return datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d %I:%M:%S %p")


def format_events_with_local_time(
    events_list: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Add human-readable local start/end times to each event for the LLM."""
    result = []
    for evt in events_list:
        if not isinstance(evt, dict):
            result.append(evt)
            continue
        copy_evt = dict(evt)
        try:
            if (start_ts := evt.get("start_time")) is not None:
                copy_evt["start_time_local"] = format_local_time(start_ts)
            if (end_ts := evt.get("end_time")) is not None:
                copy_evt["end_time_local"] = format_local_time(end_ts)
        except (TypeError, ValueError, OSError):
            pass
        result.append(copy_evt)
    return result


def distance_to_score(distance: float, stats: ZScoreNormalization) -> float:
    """Convert a cosine distance to a [0, 1] similarity score."""
    if stats.stddev == 0:
        return 0.5
    z = (distance - stats.mean) / stats.stddev
    return 1.0 / (1.0 + math.exp(z))


def fuse_scores(
    visual_score: float | None,
    description_score: float | None,
) -> float | None:
    """Weighted fusion of visual and description similarity scores."""
    if visual_score is None:
        return description_score
    if description_score is None:
        return visual_score
    return VISUAL_WEIGHT * visual_score + DESCRIPTION_WEIGHT * description_score


def parse_iso_to_timestamp(value: str | None) -> float | None:
    """Parse an ISO-8601 string as server-local time into a unix timestamp."""
    if not value:
        return None
    try:
        s = value.replace("Z", "").strip()[:19]
        return time.mktime(datetime.strptime(s, "%Y-%m-%dT%H:%M:%S").timetuple())
    except (ValueError, AttributeError, TypeError):
        logger.warning("Invalid timestamp format: %s", value)
        return None


def hydrate_event(event: Event, score: float | None = None) -> dict[str, Any]:
    """Convert an Event row into the dict shape returned by similarity search."""
    data: dict[str, Any] = {
        "id": event.id,
        "camera": event.camera,
        "label": event.label,
        "sub_label": event.sub_label,
        "start_time": event.start_time,
        "end_time": event.end_time,
        "zones": event.zones,
    }
    if score is not None:
        data["score"] = score
    return data
