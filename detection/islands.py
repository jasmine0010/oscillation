"""Connected bright islands on one assembled Q=fP spectrogram.

No fitted background, time-column normalization, smoothing, or significance test.
"""
import numpy as np
from scipy.ndimage import label, find_objects
from scipy.signal import find_peaks
from ..colors import spectrogram_colors
from .core import runs


def detect_islands(times,period,power,assessed,coi_period,config, *, local_maxima=None, local_contexts=None):
    """Normalize once over the entire search, before CoI masking; label once.

    Eight-connected scale/time pixels define patches. All morphology uses the
    native logarithmic scale grid and two-second display-power cadence. Missing
    or unassessed columns are hard barriers, even for diagonal connectivity.
    """
    times = np.asarray(times)
    period = np.asarray(period)
    power = np.asarray(power)
    if power.shape!=(len(period),len(times)) or np.any(np.diff(period)<=0):
        raise ValueError('Malformed island spectrogram grid.')
    if len(times)<2 or np.any(np.diff(times)!=np.timedelta64(2,'s')):
        raise ValueError('Islands require the uniform two-second UTC grid.')
    if np.shape(assessed)!=(len(times),) or np.shape(coi_period)!=(len(times),):
        raise ValueError('Island coverage arrays must match the time grid.')
    colors=spectrogram_colors(dict(hours=np.arange(len(times)),period=period,power_nT2=power),
        (0,len(times)-1),config.island_period_range_s,1,
        spectrogram_percentile=config.island_percentile)
    normalization=dict(**colors,context='entire_requested_search_before_COI',
        start_utc=str(times[0]-np.timedelta64(1,'s')),
        end_utc_exclusive=str(times[-1]+np.timedelta64(1,'s')),
        period_range_s=list(config.island_period_range_s),threshold=config.island_power_threshold,
        connectivity=8)
    valid=(np.isfinite(power)&(power>=0)&np.asarray(assessed)[None,:]
        &(period[:,None]<coi_period[None,:])
        &(period[:,None]>=config.island_period_range_s[0])
        &(period[:,None]<=config.island_period_range_s[1]))
    maximum = colors['vmax']
    scale = np.full(len(times), maximum or 1.0)
    if local_maxima is not None:
        scale = np.asarray(local_maxima, dtype=float)
        if scale.shape != (len(times),) or np.any(np.isfinite(scale) & (scale <= 0)):
            raise ValueError('Invalid local normalization scales.')
        normalization.update(context='local_eight_hour_fixed_UTC_ownership',
            search_wide_diagnostic=dict(colors), local_contexts=local_contexts,
            ownership_anchor_utc='1970-01-01T01:30:00', ownership_hours=2,
            note='vmax is search-wide diagnostic only; detection uses the recorded local context scales.')
    bright = valid & (power > 0) & (power >= config.island_power_threshold * scale[None, :])
    labels, count = label(bright, structure=np.ones((3, 3), int))
    # Only local maxima inside a bright component contribute peak evidence.
    peak_mask = np.zeros(power.shape, bool)
    for t in np.flatnonzero(bright.any(axis=0)):
        peaks = find_peaks(np.where(np.isfinite(power[:, t]), power[:, t], -np.inf))[0]
        peaks = peaks[(period[peaks] >= config.period_band_s[0]) & (period[peaks] <= config.period_band_s[1])]
        peak_mask[peaks, t] = bright[peaks, t]
    target = (period >= config.period_band_s[0]) & (period <= config.period_band_s[1])
    touches = set((int(v) for v in np.unique(labels[target]) if v))
    packets = []
    audit = []
    accepted_ids = []
    active = np.zeros(len(times), bool)
    chosen = np.full(len(times), np.nan)
    chosen_q = np.zeros(len(times))
    for component,box in enumerate(find_objects(labels),1):
        if component not in touches:
            continue
        ps, ts = box
        patch = labels[box] == component
        peaks = peak_mask[box] & patch
        has_peak = peaks.any(axis=0)
        q = np.where(peaks, power[box], -np.inf)
        indices = np.argmax(q, axis=0)
        ridge = period[ps][indices]
        # Width spans the actual connected island at each time, not the target
        # band and not the full spectrum. Overhanging 200–300 s power is allowed.
        low = np.argmax(patch, axis=0)
        high = len(patch) - 1 - np.argmax(patch[::-1], axis=0)
        widths = np.log2(period[ps][high] / period[ps][low])
        localized = has_peak & (widths <= config.island_max_width_octaves)
        peak_fraction = float(has_peak.mean())
        localized_fraction = float(localized.sum() / max(1, has_peak.sum()))
        # Width is diagnostic only: every qualifying target peak counts.
        joined = has_peak.copy()
        for a,b in runs(~has_peak):
            if a>0 and b<len(joined) and (b-a)*2<=config.max_packet_gap_s:
                joined[a:b] = True
        island_persistence_cycles=max((float(np.sum(2/ridge[a:b][has_peak[a:b]]))
            for a,b in runs(joined)),default=0.)
        reasons = []
        if island_persistence_cycles<config.island_min_cycles:
            reasons.append('insufficient_persistent_target_peak_cycles')
        if peak_fraction<config.island_min_peak_fraction:
            reasons.append('insufficient_target_peak_occupancy')
        # This reports evidence newly admitted below the former three-cycle
        # threshold; it does not relax any other packet or interval condition.
        short_flag = 'short_duration_evidence' if not reasons and 2 <= island_persistence_cycles < 3 else ''
        row=dict(patch_id=component,start_utc=str(times[ts.start]-np.timedelta64(1,'s')),
            end_utc_exclusive=str(times[ts.stop-1]+np.timedelta64(1,'s')),
            duration_seconds=(ts.stop-ts.start)*2,period_min_s=float(period[ps.start]),
            period_max_s=float(period[ps.stop-1]),target_peak_fraction=peak_fraction,
            localized_peak_fraction=localized_fraction,
            median_patch_width_octaves=float(np.median(widths[has_peak])) if has_peak.any() else None,
            max_patch_width_octaves=float(widths.max()),persistent_cycles=island_persistence_cycles,
            decision='rejected' if reasons else 'packet',reason=';'.join(reasons) or 'passed_island_rules',
            maximum_normalized_power=float((power[box]/scale[ts][None, :])[patch].max()),
            quality_flags=short_flag)
        audit.append(row)
        if reasons:
            continue
        accepted_ids.append(component)
        peak_values = q[indices, np.arange(len(indices))]
        improve = has_peak & (peak_values > chosen_q[ts])
        chosen[ts][improve] = ridge[improve]
        chosen_q[ts][improve] = peak_values[improve]
        active[ts] |= has_peak
        packet_active_seconds = int(has_peak.sum()) * 2
        packets.append(dict(first=ts.start,stop=ts.stop,patch_id=component,
            active_seconds=packet_active_seconds,cycles=float(np.sum(2/ridge[has_peak])),
            median_period_s=float(np.median(ridge[has_peak])),occupancy=peak_fraction,
            persistent_cycles=island_persistence_cycles,quality_flags=short_flag,
            median_patch_width_octaves=row['median_patch_width_octaves'],
            max_patch_width_octaves=row['max_patch_width_octaves']))
    packets.sort(key=lambda p:(p['first'],p['stop'],p['patch_id']))
    accepted_labels = np.where(np.isin(labels, accepted_ids), labels, 0).astype(np.int32)
    return dict(packets=packets,audit=audit,labels=accepted_labels,active=active,
        peak_period_s=chosen,normalization=normalization,component_count=int(count))


def draw_outlines(axis,x,period,labels,band,*,show_outlines=False):
    """Review overlay only; independent of the synopsis's own color normalization."""
    for bound in band:
        axis.axhline(bound,color='#00a087',ls=':',zorder=7)
    if show_outlines and len(x)>1 and np.any(labels):
        # Padding closes outlines on the outermost row/column, too.
        xx = np.r_[x[0] - (x[1] - x[0]), x, x[-1] + (x[-1] - x[-2])]
        pp = np.r_[period[0] ** 2 / period[1], period, period[-1] ** 2 / period[-2]]
        axis.contour(xx,pp,np.pad((labels>0).astype(float),1),levels=[.5],
                     colors=['#00ffbf'],zorder=7)
