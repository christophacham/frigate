"""Keep preloaded dependencies shared across forkserver workers."""

import gc

# Preload the camera pipeline before freezing. Otherwise cyclic GC in each
# worker writes to the headers of inherited objects and copies those pages.
import frigate.camera.maintainer  # noqa: F401

gc.collect()
gc.freeze()
