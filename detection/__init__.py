"""Transparent, provisional two-minute spectral candidate detection."""
from .core import DetectionConfig

__all__=['DetectionConfig','DetectionResult','identify_two_minute_intervals','finalize_saved']

def __getattr__(name):
    if name=='finalize_saved':
        from .final_selection import finalize_saved
        return finalize_saved
    if name in ('DetectionResult','identify_two_minute_intervals'):
        from .api import DetectionResult,identify_two_minute_intervals
        return {'DetectionResult':DetectionResult,'identify_two_minute_intervals':identify_two_minute_intervals}[name]
    raise AttributeError(name)
