"""sctaudit: Standardised evaluation of CBCT-to-CT synthetic CT with a dose-relevant proxy.

Research and education use only. Not a medical device.
"""
from .dose import HUtoRED, rpl_errors
from .metrics import CONVENTIONS, Convention, convention_grid, evaluate
from .phantom import head_phantom

__all__ = [
           "CONVENTIONS",
           "Convention",
           "HUtoRED",
           "convention_grid",
           "evaluate",
           "head_phantom",
           "rpl_errors",
]
__version__ = "1.0.0"
