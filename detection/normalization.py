"""Fixed UTC ownership for overlapping eight-hour brightness contexts."""
import numpy as np
from ..colors import spectrogram_colors

ANCHOR = np.datetime64('1970-01-01T01:30:00', 'ns')
STEP = np.timedelta64(2, 'h')


def ownership_windows(start, end):
    """Two-hour ownership slots do not depend on search or processing boundaries."""
    slot = ANCHOR + ((start-ANCHOR)//STEP)*STEP
    while slot < end:
        yield max(start, slot), min(end, slot+STEP), slot, slot+STEP
        slot += STEP


def context_colors(segments, percentile, period_range):
    """Pool physical power before CoI masks, never normalize individual columns.

    With magnetic gaps, use existing independent valid-segment transforms. This
    preserves gap/CoI rules; the animation itself has no scale in that case.
    """
    values = []
    for _, _, wave in segments:
        use = (wave['period'] >= period_range[0]) & (wave['period'] <= period_range[1])
        values.append(wave['power_nT2'][use].ravel())
    if not values:
        return spectrogram_colors(None, (0, 1), period_range, 1)
    power = np.concatenate(values)
    return spectrogram_colors(dict(hours=np.arange(len(power)), period=np.array([1.]),
        power_nT2=power[None, :]), (0, len(power)), (1, 1), 1,
        spectrogram_percentile=percentile)
