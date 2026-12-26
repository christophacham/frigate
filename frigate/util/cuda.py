"""CUDA runtime discovery and DLL preloading helpers for native Windows."""

import logging
import os
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

_cuda_dlls_initialized = False
_dll_dir_handles: list[object] = []


def ensure_cuda_dlls() -> None:
    """Make pip-installed NVIDIA CUDA and cuDNN DLLs discoverable on Windows.

    On Linux, Docker installs ld.so.conf entries and runs ldconfig. On native
    Windows, pip wheels place DLLs inside site-packages/nvidia/<pkg>/bin,
    which must be registered via os.add_dll_directory() and PATH before
    creating ONNX Runtime or CTranslate2 CUDA sessions.
    """
    global _cuda_dlls_initialized
    if sys.platform != "win32" or _cuda_dlls_initialized:
        return
    _cuda_dlls_initialized = True

    added_dirs: list[str] = []
    seen: set[str] = set()

    candidate_roots: list[Path] = []
    for entry in sys.path:
        if not entry:
            continue
        nvidia_dir = Path(entry) / "nvidia"
        if nvidia_dir.is_dir():
            candidate_roots.append(nvidia_dir)

    for nvidia_dir in candidate_roots:
        for bin_dir in sorted(nvidia_dir.glob("*/bin")):
            if bin_dir.is_dir():
                resolved = str(bin_dir.resolve())
                key = os.path.normcase(resolved)
                if key not in seen:
                    seen.add(key)
                    added_dirs.append(resolved)

    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        cuda_bin = Path(cuda_path) / "bin"
        if cuda_bin.is_dir():
            resolved = str(cuda_bin.resolve())
            key = os.path.normcase(resolved)
            if key not in seen:
                seen.add(key)
                added_dirs.append(resolved)

    if added_dirs:
        current_path = os.environ.get("PATH", "")
        path_entries = {
            os.path.normcase(p) for p in current_path.split(os.pathsep) if p
        }
        to_prepend = [d for d in added_dirs if os.path.normcase(d) not in path_entries]
        if to_prepend:
            os.environ["PATH"] = os.pathsep.join(to_prepend) + os.pathsep + current_path
        for d in added_dirs:
            try:
                _dll_dir_handles.append(os.add_dll_directory(d))
            except OSError as err:
                logger.debug("Unable to add CUDA DLL directory %s: %s", d, err)

    try:
        import onnxruntime as ort

        preload = getattr(ort, "preload_dlls", None)
        if callable(preload):
            preload(cuda=True, cudnn=True)
    except Exception as err:
        logger.debug("onnxruntime.preload_dlls skipped: %s", err)
