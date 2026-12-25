"""Cross-platform ZMQ IPC endpoint resolution."""

import os

from frigate.const import CACHE_DIR

_ZMQ_PORT_BASE = int(os.environ.get("FRIGATE_ZMQ_PORT_BASE", "55500"))

_WINDOWS_PORT_OFFSETS = {
    "config": 0,
    "embeddings": 1,
    "comms": 2,
    "detector_pub": 3,
    "detector_sub": 4,
    "proxy_pub": 5,
    "proxy_sub": 6,
}


def zmq_endpoint(name: str) -> str:
    """Return a ZMQ endpoint URI for internal IPC.

    Uses POSIX ipc:// sockets on Unix and loopback tcp:// sockets on Windows,
    where libzmq IPC sockets are unsupported.
    """
    if os.name == "nt":
        offset = _WINDOWS_PORT_OFFSETS[name]
        return f"tcp://127.0.0.1:{_ZMQ_PORT_BASE + offset}"

    return f"ipc://{os.path.join(CACHE_DIR, name)}"
