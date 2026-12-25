"""Unit tests for the CUDA ELF .nv_fatbin pruner."""

import importlib.util
import sys
import unittest
from pathlib import Path

_SCRIPT_PATH = (
    Path(__file__).resolve().parents[2] / "docker" / "fork" / "prune_cuda_fatbins.py"
)


def _load_pruner():
    spec = importlib.util.spec_from_file_location("prune_cuda_fatbins", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["prune_cuda_fatbins"] = mod
    spec.loader.exec_module(mod)
    return mod


@unittest.skipUnless(
    _SCRIPT_PATH.exists(),
    "docker/fork/prune_cuda_fatbins.py not present in runtime image",
)
class TestPruneCudaFatbins(unittest.TestCase):
    def test_selects_exact_or_lower_same_major_sass(self):
        pruner = _load_pruner()
        entries = [
            (2, 50, b"sm50"),
            (2, 70, b"sm70"),
            (2, 75, b"sm75"),
            (2, 80, b"sm80"),
            (2, 86, b"sm86"),
            (2, 90, b"sm90"),
            (1, 120, b"ptx120"),
        ]
        # Exact match for Turing (75)
        self.assertEqual(pruner.select_fatbin_entries(entries, [75]), [b"sm75"])
        # Ada (89) falls back to highest same-major SASS (86)
        self.assertEqual(pruner.select_fatbin_entries(entries, [89]), [b"sm86"])
        # Multi-arch consumer target keeps 75 + 86 without datacenter 70/80/90
        self.assertEqual(
            pruner.select_fatbin_entries(entries, [75, 86, 89]),
            [b"sm75", b"sm86"],
        )

    def test_turing_falls_back_to_sm70_when_sm75_absent(self):
        """Matches libcudnn_ops.so.9 which ships sm_70 SASS but not sm_75."""
        pruner = _load_pruner()
        entries = [
            (2, 60, b"sm60"),
            (2, 70, b"sm70"),
            (2, 80, b"sm80"),
            (1, 120, b"ptx120"),
        ]
        self.assertEqual(pruner.select_fatbin_entries(entries, [75]), [b"sm70"])

    def test_falls_back_to_ptx_when_no_compatible_sass_exists(self):
        pruner = _load_pruner()
        entries = [
            (1, 70, b"ptx70"),
            (2, 80, b"sm80"),
            (2, 90, b"sm90"),
        ]
        self.assertEqual(pruner.select_fatbin_entries(entries, [75]), [b"ptx70"])

    def test_drops_datacenter_only_containers(self):
        pruner = _load_pruner()
        entries = [
            (2, 90, b"sm90"),
            (2, 100, b"sm100"),
            (1, 120, b"ptx120"),
        ]
        self.assertEqual(pruner.select_fatbin_entries(entries, [75]), [])


if __name__ == "__main__":
    unittest.main()
