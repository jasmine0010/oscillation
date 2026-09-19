"""Small, explicit rules for proposing two-minute spectral candidates.

No classifier, fitted detection weights, or statistical significance claims.
Power inputs are physical f*PSD; island mode uses an explicit display percentile.
"""
from dataclasses import dataclass, asdict
import numpy as np
import pycwt
from scipy.signal import find_peaks

# These are detector diagnostics, not new wavelet calculations. Keeping one
# list makes the CSV, numerical timeline, and gap placeholders agree.
DIAGNOSTIC_FIELDS = (
    'target_mean_q', 'shorter_mean_q', 'longer_mean_q',
    'shorter_contrast', 'longer_contrast',
    'local_band_fraction', 'ridge_period_s', 'target_peak_period_s',
    'persistent_peak_period_s', 'target_peak_prominence', 'target_peak_width_octaves',
    'island_peak_period_s',
)
DETECTION_METHOD = 'connected_bright_islands_v12_recursive_spectral_groups'


@dataclass(frozen=True)
class DetectionConfig:
    period_band_s: tuple[float, float] = (90.0, 150.0)
    # Guard bands separate the comparisons from the target.
    shorter_period_band_s: tuple[float, float] = (5.0, 10.0)
    longer_period_band_s: tuple[float, float] = (600.0, 900.0)
    # Bright connected islands are the only supported packet detector.
    island_power_threshold: float = 0.35
    island_percentile: float = 99.5
    island_period_range_s: tuple[float, float] = (1.0, 5500.0)
    # Minimum qualifying target-peak cycles in one island persistence run.
    island_min_cycles: float = 2.0
    island_min_peak_fraction: float = 0.3
    # Reporting-only reference for the fraction of narrow peak-active columns.
    island_max_width_octaves: float = 2.0
    # Reporting-only peak diagnostics; neither setting gates island acceptance.
    min_peak_prominence: float = 0.2
    peak_neighborhood_octaves: float = 1.0
    # Maximum quiet interruption inside an island persistence run.
    max_packet_gap_s: float = 120.0
    max_interval_gap_s: float = 5400.0
    # Historical API compatibility only; recursive groups use max_interval_gap_s.
    max_episode_gap_s: float = 600.0
    # Separate interval requirements: packet count and combined active cycles.
    min_interval_packets: int = 1
    min_interval_cycles: float = 10.0
    # Interval acceptance requires 30 minutes by default; the API floor is five.
    min_interval_seconds: float = 1800.0
    core_hours: float = 2.0
    context_hours: float = 8.0

    def __post_init__(self):
        if not 0<self.island_power_threshold<=1 or not 0<self.island_percentile<=100:
            raise ValueError('Island brightness must be in (0,1] and percentile in (0,100].')
        if not np.isfinite([self.island_min_cycles,self.island_max_width_octaves]).all() or min(self.island_min_cycles,self.island_max_width_octaves)<=0:
            raise ValueError('Island cycles and width must be positive and finite.')
        if not 0<self.island_min_peak_fraction<=1:
            raise ValueError('Target-local-peak occupancy must be in (0,1].')
        bounds = self.island_period_range_s
        if len(bounds)!=2 or not np.isfinite(bounds).all() or not 0<bounds[0]<bounds[1]:
            raise ValueError('Island period range must be a positive increasing pair.')
        if not bounds[0]<=self.shorter_period_band_s[0] or not bounds[1]>=self.longer_period_band_s[1]:
            raise ValueError('Island range must contain the comparison bands.')
        if not np.isfinite(self.min_peak_prominence) or not 0<self.min_peak_prominence<1:
            raise ValueError('min_peak_prominence must be strictly between zero and one.')
        if not np.isfinite(self.peak_neighborhood_octaves) or self.peak_neighborhood_octaves<=0:
            raise ValueError('Peak diagnostic neighborhood must be positive and finite.')
        bands = [self.shorter_period_band_s, self.period_band_s, self.longer_period_band_s]
        if any(len(b)!=2 or not np.isfinite(b).all() or not 0<b[0]<b[1] for b in bands):
            raise ValueError('Period bands must be finite positive increasing pairs.')
        if not bands[0][1]<bands[1][0]<bands[1][1]<bands[2][0]:
            raise ValueError('Comparison bands must lie strictly outside the target band.')
        values=[self.min_interval_cycles,
                self.min_interval_seconds,self.core_hours,self.context_hours]
        if not np.isfinite(values).all() or min(values)<=0:
            raise ValueError('Thresholds, durations, and window lengths must be positive and finite.')
        if not isinstance(self.min_interval_packets,int) or isinstance(self.min_interval_packets,bool) or self.min_interval_packets<1:
            raise ValueError('min_interval_packets must be a positive integer.')
        gaps = [self.max_packet_gap_s, self.max_interval_gap_s, self.max_episode_gap_s]
        if not np.isfinite(gaps).all() or min(gaps)<0:
            raise ValueError('Quiet-gap limits must be finite and nonnegative; zero disables joining.')
        if self.min_interval_seconds<300:
            raise ValueError('Minimum interval must be >=300 s.')
        if self.context_hours<=self.core_hours or (self.core_hours*3600)%10 or (self.context_hours*3600)%10:
            raise ValueError('Context must exceed core length; lengths must align to 10 seconds.')

    @classmethod
    def from_dict(cls, record):
        """Read current or compatible historical island settings."""
        from .compatibility import island_settings
        return cls(**island_settings(record))

    def to_dict(self):
        return asdict(self)


def runs(mask):
    """Start-inclusive/end-exclusive index pairs for consecutive True values."""
    edges = np.diff(np.r_[False, np.asarray(mask, dtype=bool), False].astype(int))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def band_integral(period, values, bounds):
    """Integrate Q=f*P over log(period), interpolating exact band edges.

    Since |d ln(period)|=|d ln(f)|, this measures band energy, not a sum
    biased by the number of logarithmic wavelet bins.
    """
    period = np.asarray(period)
    values = np.asarray(values)
    lo, hi = bounds
    if not period[0]<=lo<hi<=period[-1]:
        raise ValueError('Requested band is outside the available period grid.')
    logp = np.log(period)
    def edge(p):
        j = np.searchsorted(period, p, side='right')
        j = min(max(j, 1), len(period) - 1)
        a = (np.log(p) - logp[j - 1]) / (logp[j] - logp[j - 1])
        return values[j - 1] * (1 - a) + values[j] * a
    inside = (period > lo) & (period < hi)
    grid = np.r_[np.log(lo), logp[inside], np.log(hi)]
    y = np.concatenate([edge(lo)[None, ...], values[inside], edge(hi)[None, ...]], axis=0)
    return np.trapezoid(y, x=grid, axis=0)


def band_mean(period, power, bounds):
    """Arithmetic mean Q over log period, divided by the band's log width.

    The division prevents a wider band from winning just because it has more
    scales. No background slope or power-law shape is fitted.
    """
    return band_integral(period, power, bounds) / np.log(bounds[1] / bounds[0])


def direct_contrast(target, neighbor):
    """Target/neighbor; positive/zero is infinite and zero/zero is zero."""
    ratio = np.zeros_like(target)
    np.divide(target,neighbor,out=ratio,where=neighbor>0)
    ratio[(neighbor == 0) & (target > 0)] = np.inf
    return ratio




def packet_periods(evidence, config):
    """Periods of peaks belonging to accepted connected islands."""
    return evidence['island_peak_period_s']

def peak_properties(period,power,config):
    """Qualifying local bumps on original scales; no smoothing or fitted background.

    Prominence / peak power is the fractional drop to the higher surrounding
    valley, bounded to +/- the configured log-period neighborhood. A stronger
    peak elsewhere is allowed. Width is diagnostic half-prominence width.
    """
    result = [np.full(power.shape[1], np.nan) for _ in range(3)]
    logp = np.log2(period)
    radius = max(1, int(np.ceil(config.peak_neighborhood_octaves / np.median(np.diff(logp)))))
    for i in range(power.shape[1]):
        q = power[:, i]
        if not np.isfinite(q).all():
            continue
        peaks, props = find_peaks(q, prominence=(None, None), width=(None, None), wlen=2 * radius + 1)
        fraction = np.divide(props['prominences'], q[peaks], out=np.zeros(len(peaks)), where=q[peaks] > 0)
        use = (period[peaks] >= config.period_band_s[0]) & (period[peaks] <= config.period_band_s[1])
        use &= fraction >= config.min_peak_prominence
        indices = np.flatnonzero(use)
        if not len(indices):
            continue
        j = indices[np.argmax(q[peaks[indices]])]
        result[0][i] = period[peaks[j]]
        result[1][i] = fraction[j]
        result[2][i] = np.interp(props['right_ips'][j], np.arange(len(period)), logp) - np.interp(props['left_ips'][j], np.arange(len(period)), logp)
    return result




def active_fraction_definition(config):
    return 'Seconds with a bright target-local peak in a persistence- and localization-qualified connected island / full interval duration. Overlapping packets count each second once; quiet time stays in the denominator. Not an energy fraction.'

def target_local_peaks(period,power,bounds):
    """Strongest target-local maximum on existing scales, without smoothing.

    scipy's default peak definition handles flat tops at their middle sample.
    Peaks at target-band edges must still have neighbors outside that band;
    the complete comparison range is searched before restricting the peaks.
    """
    result = np.full(power.shape[1], np.nan)
    for i in range(power.shape[1]):
        if not np.isfinite(power[:,i]).all():
            continue
        peaks = find_peaks(power[:, i])[0]
        peaks = peaks[(period[peaks] >= bounds[0]) & (period[peaks] <= bounds[1])]
        if len(peaks):
            result[i] = period[peaks[np.argmax(power[peaks, i])]]
    return result


def diagnose(wavelet, times, context_start, context_end, config):
    """Return per-time evidence, using the actual transform's edge distance.

    Require the entire comparison range inside the author-convention CoI.
    The selected-window outline painted in a video is not the transform's
    actual boundary. Final candidate spectra receive their own window/CoI.
    """
    period = np.asarray(wavelet['period'], dtype=float)
    order = np.argsort(period)
    period = period[order]
    power = np.asarray(wavelet['power_nT2'], dtype=float)[order]
    if power.shape!=(len(period),len(times)) or np.any(np.diff(period)<=0):
        raise ValueError('Malformed spectrogram arrays.')
    if len(times)>1 and np.any(np.diff(times)!=np.timedelta64(2,'s')):
        raise ValueError('Detector expects the existing two-second display-power cadence.')
    bands = [config.shorter_period_band_s, config.period_band_s, config.longer_period_band_s]
    if period[0]>bands[0][0] or period[-1]<bands[-1][1]:
        # A short valid segment may support a CWT but not our comparison bands.
        return dict(assessed=np.zeros(len(times),bool),active=np.zeros(len(times),bool),
                    **{k:np.full(len(times),np.nan) for k in DIAGNOSTIC_FIELDS})
    masks = [(period >= a) & (period <= b) for a, b in bands]
    if any(m.sum()<2 for m in masks):
        raise ValueError('Too few wavelet scales in a target/comparison band.')
    comparison = (bands[0][0], bands[-1][1])
    # Include interpolation-neighbor bins in finite-input validation.
    lo = max(0, np.searchsorted(period, comparison[0]) - 1)
    hi = min(len(period), np.searchsorted(period, comparison[1], side='right') + 1)
    valid = np.isfinite(power[lo:hi]).all(axis=0) & (power[lo:hi] >= 0).all(axis=0)
    mother = pycwt.Morlet(6)
    distance=np.minimum((times-context_start)/np.timedelta64(1,'s'),
                        (context_end-times)/np.timedelta64(1,'s'))-1.
    valid &= mother.flambda() ** 2 * mother.coi() * distance > period[hi - 1]
    shorter, target_mean, longer = [band_mean(period, power, band) for band in bands]
    shorter_contrast = direct_contrast(target_mean, shorter)
    longer_contrast = direct_contrast(target_mean, longer)
    target = band_integral(period, power, config.period_band_s)
    total = band_integral(period, power, comparison)
    fraction = np.divide(target, total, out=np.zeros_like(target), where=total > 0)
    broader = (period >= comparison[0]) & (period <= comparison[1])
    ridge = period[broader][np.argmax(np.where(np.isfinite(power[broader]), power[broader], -np.inf), axis=0)]
    target_peak = target_local_peaks(period[broader], power[broader], config.period_band_s)
    persistent_peak, prominence, width = peak_properties(period[broader], power[broader], config)
    values=dict(target_mean_q=target_mean,shorter_mean_q=shorter,longer_mean_q=longer,
                shorter_contrast=shorter_contrast,longer_contrast=longer_contrast,
                local_band_fraction=fraction,ridge_period_s=ridge,target_peak_period_s=target_peak,
                persistent_peak_period_s=persistent_peak,target_peak_prominence=prominence,target_peak_width_octaves=width,
                island_peak_period_s=np.full(len(times),np.nan))
    evidence = {key: np.where(valid, value, np.nan) for key, value in values.items()}
    evidence['assessed'] = valid
    # Activity is assigned only after islands are detected on the full timeline.
    evidence['active'] = np.zeros(len(times), bool)
    return evidence




def group_packets(packets, assessed, config, *, gap_limit=None):
    """Link neighboring seeds across allowed quiet data, never unassessed data.

    Operates on the full UTC timeline. Processing-window boundaries carry no
    scientific meaning and do not split a supported group. Joining is transitive:
    each consecutive packet gap must pass, rather than imposing a total length.
    """
    limit = config.max_interval_gap_s if gap_limit is None else gap_limit
    groups = []
    for p in packets:
        if not groups:
            groups.append([p])
            continue
        previous_end = max((p['stop'] for p in groups[-1]))
        gap_seconds = 2 * (p['first'] - previous_end)
        can_join=(gap_seconds<=limit
                  and assessed[previous_end:p['first']].all())
        if can_join:
            groups[-1].append(p)
        else:
            groups.append([p])
    return groups


def interval_summary(times, evidence, group, config):
    """Describe one contiguous seed group, snapping boundaries inward only."""
    active = evidence['active'] & evidence['assessed']
    periods = packet_periods(evidence, config)
    a, b = (min((p['first'] for p in group)), max((p['stop'] for p in group)))
    start = times[a] - np.timedelta64(1, 's')
    end = times[b - 1] + np.timedelta64(1, 's')
    quantum = 10000000000
    start = np.datetime64(int((int(start.astype('int64')) + quantum - 1) // quantum * quantum), 'ns')
    end = np.datetime64(int(int(end.astype('int64')) // quantum * quantum), 'ns')
    length = max(0.0, float((end - start) / np.timedelta64(1, 's')))
    use = (times >= start) & (times < end)
    on = active[use]
    if not evidence['assessed'][use].all():
        raise ValueError('Internal error: interval crosses unassessed data.')
    packet_active_seconds = 0
    combined_interval_cycles = 0.0
    packet_count = 0
    counted = np.zeros(len(times), bool)
    for packet in group:
        a, b = (packet['first'], packet['stop'])
        packet_on = active[a:b] & use[a:b] & ~counted[a:b]
        packet_count += int(bool((active[a:b] & use[a:b]).any()))
        duration = 2 * int(packet_on.sum())
        if duration:
            packet_active_seconds += duration
            combined_interval_cycles += duration / float(np.median(periods[a:b][packet_on]))
            counted[a:b] |= packet_on
    active_seconds = 2 * int(on.sum())
    fraction = active_seconds / length if length else 0.0
    def median(values):
        values = np.asarray(values)
        values = values[~np.isnan(values)]
        if not len(values):
            return None
        value = float(np.median(values))
        return 'inf' if np.isposinf(value) else value
    gaps = [2 * (right['first'] - left['stop']) for left, right in zip(group, group[1:])]
    return dict(start_utc=str(start),end_utc_exclusive=str(end),duration_seconds=length,
        packet_count=packet_count,active_power_seconds=active_seconds,quiet_seconds=length-active_seconds,
        active_power_fraction=fraction,active_fraction=fraction,
        retained_packet_active_seconds=packet_active_seconds,retained_packet_cycles=combined_interval_cycles,
        longest_interpacket_gap_seconds=int(max(gaps,default=0)),
        median_shorter_contrast=median(evidence['shorter_contrast'][use][on]),
        median_longer_contrast=median(evidence['longer_contrast'][use][on]),
        median_target_mean_q=median(evidence['target_mean_q'][use][on]),
        median_local_band_fraction=median(evidence['local_band_fraction'][use]),
        median_packet_period_s=median(periods[use][on]),
        median_peak_prominence=median(evidence.get('target_peak_prominence',np.full(len(times),np.nan))[use][on]),
        median_peak_width_octaves=median(evidence.get('target_peak_width_octaves',np.full(len(times),np.nan))[use][on]),
        selection_reason='sustained or grouped target-band packets; sufficient combined active cycles',
        status='candidate_needs_review')


def interval_failures(row,config):
    reasons = []
    if row['duration_seconds']<config.min_interval_seconds:
        reasons.append('below_minimum_duration')
    if row['packet_count']<config.min_interval_packets:
        reasons.append('insufficient_packets')
    if row['retained_packet_cycles']<config.min_interval_cycles:
        reasons.append('insufficient_active_cycles')
    return reasons


def spectral_failures(row,config):
    """Use the actual full-interval spectrum, never median packet periods."""
    reasons = []
    for name in ('midpoint','peak'):
        value = row.get(name + '_period_s')
        if value is None or not np.isfinite(value):
            reasons.append(name+'_unavailable')
        elif not config.period_band_s[0]<=value<=config.period_band_s[1]:
            reasons.append(name+'_outside_target')
    if not row.get('target_band_reliable',False):
        reasons.append('target_band_not_reliable')
    return reasons






def largest_quiet_gap(group):
    """Split only at a true gap in the packet union; earliest wins equal gaps."""
    furthest_stop = group[0]['stop']
    choices = []
    for index, packet in enumerate(group[1:], 1):
        gap = packet['first'] - furthest_stop
        if gap > 0:
            choices.append((gap, index, furthest_stop, packet['first']))
        furthest_stop = max(furthest_stop, packet['stop'])
    return max(choices, key=lambda value: value[0]) if choices else None


def select_intervals(times, evidence, config, spectrum, *, island_packets=None):
    """Accept passing 90-minute groups, splitting only spectral failures.

    Depth-first evaluation is implemented with a stack to avoid recursion limits.
    Packet detection and exact-boundary scientific spectra are unchanged. Missing
    or CoI-excluded samples remain grouping barriers. Cache/input errors propagate.
    """
    if island_packets is None:
        raise ValueError('Island mode requires assembled connected-patch evidence.')
    groups = group_packets(island_packets, evidence['assessed'], config)
    accepted = []
    audit = []
    computed = {}
    for group_id, original_group in enumerate(groups, 1):
        pending = [(original_group, None)]
        while pending:
            group, parent_id = pending.pop()
            row = interval_summary(times, evidence, group, config)
            row.update(trial_id=len(audit)+1, parent_trial_id=parent_id,
                       kind='merged' if parent_id is None else 'subgroup',
                       related_group_id=group_id, comparison_only=False,
                       patch_ids=[p['patch_id'] for p in group if 'patch_id' in p])
            audit.append(row)
            reasons = interval_failures(row, config)
            if reasons:
                row.update(decision='rejected', reason=';'.join(reasons),
                           spectral_note='Not calculated: minimum interval requirements failed.')
                continue
            key = (row['start_utc'], row['end_utc_exclusive'])
            if key not in computed:
                computed[key] = spectrum(*(np.datetime64(t) for t in key))
            row.update(computed[key])
            for name in ('midpoint', 'peak'):
                value = row.get(name + '_period_s')
                row[('mid' if name == 'midpoint' else name)+'_in_target_band'] = bool(
                    value is not None and np.isfinite(value)
                    and config.period_band_s[0] <= value <= config.period_band_s[1])
            row['quality_flags'] = ';'.join(filter(None, [row.get('quality_flags', ''),
                'short_interval_30_to_60_min_review' if 1800 <= row['duration_seconds'] < 3600 else '']))
            reasons = spectral_failures(row, config)
            if not reasons:
                row.update(decision='accepted', reason='passed')
                accepted.append(row)
                continue
            split = largest_quiet_gap(group) if len(group) > 1 else None
            if split is None:
                stop_reason = 'single_packet' if len(group) == 1 else 'no_interpacket_quiet_gap'
                row.update(decision='rejected', reason=';'.join(reasons), stop_reason=stop_reason)
                continue
            gap, index, left_stop, right_first = split
            row.update(decision='split', reason=';'.join(reasons), split_gap_seconds=2*gap,
                split_left_end_utc=str(times[left_stop-1]+np.timedelta64(1, 's')),
                split_right_start_utc=str(times[right_first]-np.timedelta64(1, 's')))
            # Push right first so the left subtree is evaluated first.
            pending.append((group[index:], row['trial_id']))
            pending.append((group[:index], row['trial_id']))
    return accepted, island_packets, audit
