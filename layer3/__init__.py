"""Layer 3: bisection of batches rejected by Layer 2.

`SpecBisector` / `screen_batch` follow the implementation spec (§7.3) and are
the default. `Bisector` is the earlier sequential variant (right half tested on
top of the admitted left half), kept for comparison.
"""
from .bisection import Bisector
from .screen import ScreenResult, SpecBisector, screen_batch

__all__ = ["Bisector", "ScreenResult", "SpecBisector", "screen_batch"]
