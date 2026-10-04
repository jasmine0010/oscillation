"""Display-only spectrogram normalization; physical arrays are never modified."""
from copy import deepcopy
import numpy as np
from matplotlib.ticker import MaxNLocator, ScalarFormatter


def color_settings(mode='dynamic', percentile=99.5):
    if mode not in ('dynamic', 'fixed'):
        raise ValueError("spectrogram_color_scale must be 'dynamic' or 'fixed'.")
    percentile = float(percentile)
    if not np.isfinite(percentile) or not 0 < percentile <= 100:
        raise ValueError('spectrogram_percentile must be finite and in (0, 100].')
    return dict(spectrogram_color_scale=mode, spectrogram_percentile=percentile)


def spectrogram_colors(wavelet, time_range, period_range, fixed_max, *,
                       spectrogram_color_scale='dynamic', spectrogram_percentile=99.5):
    settings = color_settings(spectrogram_color_scale, spectrogram_percentile)
    result = dict(**settings, vmin=None, vmax=None, saturated_fraction=None, ticks=[],
                  valid_power_count=0, fallback=None, units='nT^2')
    if wavelet is None:
        return result
    times, periods = wavelet['hours'], wavelet['period']
    t = (times >= time_range[0]) & (times <= time_range[1])
    p = (periods >= period_range[0]) & (periods <= period_range[1])
    values = wavelet['power_nT2'][np.ix_(p, t)]
    values = values[np.isfinite(values) & (values >= 0)]
    if not values.size:
        result['fallback'] = 'no_finite_nonnegative_displayed_power'
        return result
    maximum = float(fixed_max) if spectrogram_color_scale == 'fixed' else float(np.percentile(values, spectrogram_percentile))
    if maximum <= 0:
        maximum = float(values.max())
        result['fallback'] = 'positive_maximum' if maximum > 0 else 'all_zero_0_to_1'
        if maximum <= 0:
            maximum = 1.
    result.update(vmin=0., vmax=maximum, saturated_fraction=float(np.mean(values > maximum)),
                  valid_power_count=int(values.size),
                  ticks=[float(v) for v in MaxNLocator(4).tick_values(0, maximum) if 0 <= v <= maximum])
    return result


def apply_colors(mappable, colorbar, record):
    # A missing topology has its own dummy mappable and no numerical scale.
    if record['vmax'] is None:
        mappable.set_clim(0, 1)
        colorbar.set_ticks([])
        colorbar.ax.yaxis.get_offset_text().set_visible(False)
        colorbar.ax.set_visible(False)
        return
    colorbar.ax.set_visible(True)
    mappable.set_clim(record['vmin'], record['vmax'])
    colorbar.update_normal(mappable)
    formatter = ScalarFormatter(useMathText=True)
    if record['spectrogram_color_scale'] == 'dynamic':
        formatter.set_powerlimits((-2, 4))
    colorbar.formatter = formatter
    colorbar.set_ticks(record['ticks'])
    colorbar.update_ticks()
    colorbar.ax.yaxis.get_offset_text().set_visible(True)
    from .style import format_colorbar
    format_colorbar(colorbar)


def invariant_axes(axes):
    """Only the spectrogram color scale may vary; retain every other assertion."""
    result = deepcopy(axes)
    result['scalogram'].pop('clim', None)
    return result
