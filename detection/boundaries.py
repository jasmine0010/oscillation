"""Padded boundary trials and audit formatting; no independent audit-writing command."""
from pathlib import Path
import csv, json, html
import numpy as np
from ..config import utc
from ..cache_identity import sha
from .core import DetectionConfig, packet_periods, spectral_failures, DETECTION_METHOD
from .inputs import json_write

SHIFTS = (-15, -10, -5, 0, 5, 10, 15)


def assess_boundaries(candidates,times,evidence,packets,config,spectrum,shifts=SHIFTS):
    """Independently move each endpoint; reuse existing packet evidence unchanged."""
    shifts = tuple(shifts)
    if not shifts or len(set(shifts))!=len(shifts) or 0 not in shifts or any(not isinstance(v,int) for v in shifts):
        raise ValueError('Shifts must be distinct integer minutes including zero.')
    times = np.asarray(times)
    if len(times)<2 or np.any(np.diff(times)!=np.timedelta64(2,'s')):
        raise ValueError('Sensitivity requires the original two-second evidence grid.')
    assessed = evidence['assessed']
    active = evidence['active'] & assessed
    periods = packet_periods(evidence, config)
    domain_start = times[0] - np.timedelta64(1, 's')
    domain_end = times[-1] + np.timedelta64(1, 's')
    trials = []
    summaries = []
    computed = {}
    for original in candidates:
        records = []
        for left in shifts:
            for right in shifts:
                start = utc(original['start_utc']) + np.timedelta64(left, 'm')
                end = utc(original['end_utc_exclusive']) + np.timedelta64(right, 'm')
                row=dict(interval_id=original['id'],start_shift_minutes=left,end_shift_minutes=right,
                    start_utc=str(start),end_utc_exclusive=str(end),duration_seconds=float((end-start)/np.timedelta64(1,'s')))
                reasons = []
                if start<domain_start or end>domain_end:
                    reasons.append('outside_saved_search_coverage')
                if row['duration_seconds']<config.min_interval_seconds:
                    reasons.append('below_minimum_duration')
                use = (times >= start) & (times < end)
                if not reasons and not assessed[use].all():
                    reasons.append('missing_or_CoI_excluded_data')
                if not reasons:
                    counted = np.zeros(len(times), bool)
                    cycles = 0.0
                    count = 0
                    for p in packets:
                        a, b = (p['first'], p['stop'])
                        on = active[a:b] & use[a:b]
                        count += int(on.any())
                        on &= ~counted[a:b]
                        if on.any():
                            cycles += 2 * int(on.sum()) / float(np.median(periods[a:b][on]))
                            counted[a:b] |= on
                    row.update(packet_count=count,retained_packet_cycles=cycles,
                        active_power_fraction=float(2*active[use].sum()/row['duration_seconds']))
                    if count<config.min_interval_packets:
                        reasons.append('insufficient_packets')
                    if cycles<config.min_interval_cycles:
                        reasons.append('insufficient_active_cycles')
                if reasons:
                    row.update(status='excluded',reason=';'.join(reasons),spectral_pass=None)
                else:
                    key = (str(start), str(end))
                    from ..padded_wavelet import InsufficientWaveletCoverage
                    try:
                        if key not in computed:
                            computed[key] = spectrum(start, end)
                    except InsufficientWaveletCoverage as error:
                        row.update(status='excluded',reason='insufficient_padded_magnetic_coverage: '+str(error),spectral_pass=None)
                        records.append(row)
                        continue
                    row.update(computed[key])
                    failures = spectral_failures(row, config)
                    row.update(status='evaluated',reason=';'.join(failures) or 'passed',spectral_pass=not failures)
                records.append(row)
        evaluated = [r for r in records if r['status'] == 'evaluated']
        passed = sum((r['spectral_pass'] for r in evaluated))
        summary=dict(interval_id=original['id'],original_start_utc=original['start_utc'],original_end_utc_exclusive=original['end_utc_exclusive'],
            original_midpoint_period_s=original['midpoint_period_s'],original_peak_period_s=original['peak_period_s'],
            total_variants=len(records),evaluated_variants=len(evaluated),excluded_variants=len(records)-len(evaluated),
            passing_variants=passed,passing_fraction=passed/len(evaluated) if evaluated else None)
        for field in ('midpoint_period_s','peak_period_s'):
            values = [r[field] for r in evaluated if r.get(field) is not None and np.isfinite(r[field])]
            summary[field + '_range'] = [min(values), max(values)] if values else None
        summaries.append(summary)
        trials.extend(records)
    return dict(schema=1,shifts_minutes=list(shifts),target_band_s=list(config.period_band_s),
        range_definition='Ranges across all evaluated variants, including spectral failures; not confidence intervals.',
        fraction_definition='Passing both characteristic-period and target-coverage checks / evaluated variants. Excluded variants are not in the denominator. Includes zero/zero original.',
        boundaries_changed=False,summaries=summaries,trials=trials)


def save_results(output,result,manual=()):
    output = Path(output)
    result['manual_references'] = list(manual)
    json_write(output/'boundary_sensitivity.json',result)
    fields=['interval_id','start_shift_minutes','end_shift_minutes','start_utc','end_utc_exclusive',
        'status','reason','duration_seconds','packet_count','retained_packet_cycles','active_power_fraction',
        'midpoint_period_s','peak_period_s','target_band_reliable','spectral_pass','spectral_cache','spectral_cache_sha256',
        'wavelet_method','wavelet_support_period_s','padding_seconds','spectral_cache_key']
    temp = output / 'boundary_sensitivity.csv.partial'
    with temp.open('w',newline='',encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(result['trials'])
    temp.replace(output/'boundary_sensitivity.csv')


def add_to_review(path,result,*,selection=()):
    """Add one compact section; retain every existing figure and review section."""
    escape = lambda value: html.escape(str(value))
    def number(value):
        return 'unavailable' if value is None else f'{value:.1f}'
    def span(values):
        return 'unavailable' if values is None else '–'.join((number(v) for v in values)) + ' s'
    explanation=(' Original detector intervals remain in the audit; the accepted plots above use the passing variation closest to 120 s in both characteristic periods.' if selection else
                 ' Original selections and figures are unchanged. No preferred variation is selected.')
    if 'selection_rejections' in result and not selection:
        explanation = ' No original candidate has a valid passing padded variation. No final intervals are accepted; originals and all trials remain in this audit.'
    blocks=['<h2>Boundary sensitivity</h2><p>Independent endpoint shifts: '+escape(result['shifts_minutes'])+
        ' minutes (49 combinations at the default settings, including the original).'+explanation+'</p>']
    if result.get('wavelet_support_period_s'):
        blocks.append('<p>All evaluated variations use measured-time-padded wavelet spectra with '+
            escape(result['padding_seconds'])+' seconds per side and full CoI support through '+
            escape(result['wavelet_support_period_s'][1])+' s. FFTs use only the selected interval. '
            'Original values below are the saved legacy spectra; the zero-shift padded result is retained in the variation audit. '
            '<strong>Selected boundaries favor two-minute dominance, not independent evidence of a 120 s preference.</strong></p>')
    for row in result['summaries']:
        fraction = 'unavailable' if row['passing_fraction'] is None else f"{row['passing_fraction']:.1%}"
        blocks.append(f'<section><h3>{escape(row["interval_id"])}</h3><p>Original: {escape(row["original_start_utc"])} to {escape(row["original_end_utc_exclusive"])} UTC. '
            f'1/f_mid = {number(row["original_midpoint_period_s"])} s; 1/f_peak = {number(row["original_peak_period_s"])} s.<br>'
            f'Across evaluated variations: 1/f_mid {span(row["midpoint_period_s_range"])}; 1/f_peak {span(row["peak_period_s_range"])}.<br>'
            f'Spectral checks passed: {row["passing_variants"]}/{row["evaluated_variants"]} ({fraction}); '
            f'{row["excluded_variants"]}/{row["total_variants"]} excluded by coverage or minimum requirements.</p>')
        if any(r['interval_id'] == row['interval_id'] for r in result.get('selection_rejections', [])):
            blocks.append('<p><strong>Final selection: rejected — no valid passing padded variant.</strong> Original interval retained for audit only.</p>')
        for ref in result.get('manual_references',[]):
            if utc(ref['start_utc'])<utc(row['original_end_utc_exclusive']) and utc(ref['end_utc_exclusive'])>utc(row['original_start_utc']):
                blocks.append(f'<p>Overlapping manual reference: {escape(ref["start_utc"])} to {escape(ref["end_utc_exclusive"])} UTC; '
                    f'1/f_mid {number(ref.get("midpoint_period_s"))} s; 1/f_peak {number(ref.get("peak_period_s"))} s.</p>')
        blocks.append('</section>')
    blocks.append('<p>Ranges include spectral failures and are not confidence intervals. The passing fraction excludes variants without sufficient assessed data or packet support. Variants overlap and are not independent observations.</p><p><a href="boundary_sensitivity.csv">All variations CSV</a> · <a href="boundary_sensitivity.json">Settings and results JSON</a></p>')
    from .report import review_table
    blocks.append(review_table(result['trials'], ['interval_id','start_utc','end_utc_exclusive',
        'start_shift_minutes','end_shift_minutes','status','reason','midpoint_period_s','peak_period_s',
        'packet_count','active_power_fraction','spectral_pass']))
    begin = '<!-- boundary-sensitivity:start -->'
    end = '<!-- boundary-sensitivity:end -->'
    text = Path(path).read_text(encoding='utf8')
    if begin in text:
        a = text.index(begin)
        b = text.index(end, a) + len(end)
        text = text[:a] + text[b:]
    anchor = text.find('<!-- boundary-audit -->')
    if anchor<0:
        anchor = len(text)
    text = text[:anchor] + begin + '<details><summary>Boundary-variation audit</summary>' + ''.join(blocks) + '</details>' + end + text[anchor:]
    temporary = Path(str(path) + '.partial')
    temporary.write_text(text,encoding='utf8')
    temporary.replace(path)


def evaluate_saved(output,*,data_dir=None,work_dir=None,offline=True):
    """Assess a completed detector run without redetection or figure regeneration."""
    from .api import spectral_summary, padded_spectral_summary, validate_current_config
    from ..padded_wavelet import DEFAULT_SUPPORT_PERIOD_S, required_padding_seconds
    from .inputs import VerifiedVideoSource
    from ..config import PROJECT
    output = Path(output).resolve()
    manifest_path = output / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest['settings']['detection_method']!=DETECTION_METHOD:
        raise ValueError('Saved detector method differs; rerun detection before boundary selection.')
    for name in ('core.py','islands.py','inputs.py'):
        if sha(Path(__file__).with_name(name))!=manifest['detector_source_sha256'][name]:
            raise ValueError('Saved evidence code mismatch: ' + name)
    for name in ('timeline.npz','packets.csv','candidates.csv','review.html'):
        if sha(output/name)!=manifest['output_sha256'][name]:
            raise ValueError('Saved output checksum mismatch: ' + name)
    config = DetectionConfig.from_dict(manifest['settings']['detector'])
    validate_current_config(config)
    data = Path(data_dir) if data_dir else PROJECT / 'data'
    work_root = Path(work_dir) if work_dir else PROJECT / 'work/two_minute_detection'
    provenance = manifest['source']
    if 'manifest' in provenance:
        source = VerifiedVideoSource(provenance['manifest'], data)
        if source.provenance['science_identity']!=provenance['science_identity']:
            raise ValueError('Saved source science identity changed.')
    else:
        # Official-input runs use the same method/dependency/source checks;
        # never substitute a different archived source version silently.
        import importlib.metadata
        from ..cache_identity import calculation_methods
        from .inputs import OfficialMagneticSource
        if provenance.get('kind')!='official_full_cadence_MAG':
            raise ValueError('Unsupported source provenance.')
        if set(provenance.get('versions',{}))!={'numpy','scipy','pycwt','cdflib'} or not provenance.get('sources'):
            raise ValueError('Incomplete official source provenance.')
        if provenance['methods']!=calculation_methods():
            raise ValueError('Saved scientific methods changed.')
        for name,version in provenance['versions'].items():
            if importlib.metadata.version(name)!=version:
                raise ValueError('Saved dependency changed: ' + name)
        expected = {r['file']: r['sha256'] for r in provenance['sources']}
        for name,checksum in expected.items():
            if Path(name).name!=name or sha(data/name)!=checksum:
                raise ValueError('Official source checksum mismatch: ' + name)
        source = OfficialMagneticSource(utc(manifest['settings']['start_utc']), utc(manifest['settings']['end_utc_exclusive']), data, offline, config, work_root)
        if {r['file']:r['sha256'] for r in source.provenance['sources']}!=expected:
            raise ValueError('Reloaded official source versions differ from saved inputs.')
    with np.load(output/'timeline.npz',allow_pickle=False) as arrays:
        times = arrays['times']
        evidence = {k: arrays[k] for k in ('assessed', 'active', 'island_peak_period_s', 'target_peak_period_s', 'ridge_period_s', 'persistent_peak_period_s')}
    with (output/'packets.csv').open(newline='',encoding='utf8') as f:
        packets = [dict(first=int(np.searchsorted(times, utc(r['start_utc']))), stop=int(np.searchsorted(times, utc(r['end_utc_exclusive'])))) for r in csv.DictReader(f)]
    search_start = times[0] - np.timedelta64(1, 's')
    padding = required_padding_seconds(DEFAULT_SUPPORT_PERIOD_S)
    data_start = search_start - np.timedelta64(padding, 's')
    search_end = times[-1] + np.timedelta64(1, 's')
    samples = np.full((len(times) * 16 + 2 * padding * 8, 3), np.nan)
    tiles = list(manifest['tiles'])
    tiles.extend([dict(start=str(data_start),end=str(search_start)),
                  dict(start=str(search_end),end=str(search_end+np.timedelta64(padding,'s')))])
    for tile in tiles:
        start, end = (utc(tile['start']), utc(tile['end']))
        cs, ce, half, _ = source.context(start, end, config)
        a = int((start - data_start) / np.timedelta64(125, 'ms'))
        b = int((end - data_start) / np.timedelta64(125, 'ms'))
        donor = int((start - cs) / np.timedelta64(125, 'ms'))
        samples[a:b] = half[donor:donor + b - a]
    work = work_root / 'spectra'
    work.mkdir(parents=True,exist_ok=True)
    # Verify saved original values with their original method first. A padded
    # zero-shift result is legitimately different, not a cache mismatch.
    for original in manifest['candidates']:
        s, e = (utc(original['start_utc']), utc(original['end_utc_exclusive']))
        a = int((s - data_start) / np.timedelta64(125, 'ms'))
        b = int((e - data_start) / np.timedelta64(125, 'ms'))
        old = spectral_summary(samples[a:b], s, e, config, work)
        for field in ('midpoint_period_s','peak_period_s'):
            if not np.isclose(old[field],original[field],rtol=1e-12,atol=1e-12):
                raise ValueError('Original legacy spectrum does not reproduce saved ' + field)
    def spectrum(start,end):
        print('Spectrum',start,end,flush=True)
        cs = start - np.timedelta64(padding, 's')
        ce = end + np.timedelta64(padding, 's')
        a = int((cs - data_start) / np.timedelta64(125, 'ms'))
        b = int((ce - data_start) / np.timedelta64(125, 'ms'))
        x = samples[a:b]
        return padded_spectral_summary(x, cs, start, end, config, work.parent / 'padded_wavelets', DEFAULT_SUPPORT_PERIOD_S)
    result = assess_boundaries(manifest['candidates'], times, evidence, packets, config, spectrum)
    result.update(wavelet_support_period_s=list(DEFAULT_SUPPORT_PERIOD_S),padding_seconds=padding,
        original_intervals=manifest['candidates'],original_values_method='verified legacy interval-only spectra')
    result['verified_input_outputs'] = {k: manifest['output_sha256'][k] for k in ('timeline.npz', 'packets.csv', 'candidates.csv')}
    result['used_scientific_caches'] = source.used
    result['implementation_sha256'] = sha(Path(__file__))
    return result
