"""Reusable interval-to-candidate workflow; source and plotting code stay separate."""
from dataclasses import dataclass
from pathlib import Path
import csv, json, hashlib, time
import numpy as np
import pycwt
from ..config import PROJECT, utc, make_config
from ..cache_identity import sha, digest, calculation_methods
from ..spectra import compute_spectrum, energy_stats
from .core import DetectionConfig, diagnose, select_intervals, runs, DIAGNOSTIC_FIELDS, DETECTION_METHOD, active_fraction_definition
from .inputs import VerifiedVideoSource, OfficialMagneticSource, valid_wavelets, wavelet_times, json_write
from .report import review_plot, write_index
from .islands import detect_islands


@dataclass(frozen=True)
class DetectionResult:
    output_dir: Path
    candidates_csv: Path
    review_html: Path
    manifest: Path
    candidates: list[dict]


def write_csv(path,rows,fields):
    with Path(path).open('w',newline='',encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def candidate_figure(start,end,**kwargs):
    """Keep a valid candidate reviewable when only its extra MAG context fails."""
    from ..api import generate_figure
    try:
        return (generate_figure(start, end, **kwargs), '')
    except ValueError as error:
        if kwargs.get('wavelet_support_period_s') is not None:
            raise  # Required measured CoI support must never fall back to zero padding.
        # Do not treat input/checksum errors or gaps inside the selection as
        # recoverable. This specific error is raised by padded context loading;
        # the API has already checked every selected magnetic sample above.
        if not str(error).startswith('Context interval has invalid or empty 0.125 s filtered magnetic samples'):
            raise
        note = 'Extra magnetic context contains unavailable samples; synopsis uses the exact selected interval with zero context padding. Detection evidence and selected PSD are unchanged.'
        print(note,flush=True)
        return (generate_figure(start, end, context_padding_hours=0, **kwargs), note)


def spectral_summary(x,start,end,config,work):
    """Recompute the final interval itself; never slice a longer CWT spectrum."""
    cfg = make_config(start, end, output_dir=work, offline=True)
    # This numerical cache is independent of detector thresholds/plot styling.
    import importlib.metadata
    identity=dict(start=str(start),end=str(end),samples=hashlib.sha256(x.tobytes()).hexdigest(),
                  methods=calculation_methods(),versions={n:importlib.metadata.version(n) for n in ('numpy','scipy','pycwt')})
    key = digest(identity)
    path = Path(work) / (key + '.json')
    arrays = path.with_suffix('.npz')
    if path.exists() and arrays.exists() and (old:=json.loads(path.read_text())).get('key')==key and old.get('identity')==identity and sha(arrays)==old.get('sha256'):
        with np.load(arrays,allow_pickle=False) as z:
            f, p, coverage = (z['f'], z['p'], z['coverage'])
        stats = energy_stats(f, p, coverage)
        if stats!=old['stats']:
            raise ValueError('Cached spectral statistics do not match their numerical arrays.')
    else:
        spec = compute_spectrum(None, cfg, export=False, samples=x)
        f, p, coverage = (spec['f'], spec['p'], spec['coverage'])
        stats = spec['stats']
        temporary = arrays.with_suffix('.partial.npz')
        np.savez_compressed(temporary,f=f,p=p,coverage=coverage)
        temporary.replace(arrays)
        json_write(path,dict(key=key,sha256=sha(arrays),identity=identity,stats=stats))
    return spectrum_statistics(f, p, coverage, stats, config, arrays)


def padded_spectral_summary(x,context_start,start,end,config,work,period_range):
    from ..padded_wavelet import compute_padded_spectrum
    result = compute_padded_spectrum(x, context_start, start, end, period_range, cache_dir=work)
    summary = spectrum_statistics(result['f'], result['p'], result['coverage'], result['stats'], config, result['meta']['cache'])
    summary.update(wavelet_method=result['meta']['method'],wavelet_support_period_s=list(period_range),
                   padding_seconds=result['meta']['required_padding_seconds'],spectral_cache_key=result['meta']['cache_key'])
    return summary


def spectrum_statistics(f,p,coverage,stats,config,arrays):
    """Same characteristic periods and target-reliability rules for either CWT context."""
    lo, hi = (1 / config.period_band_s[1], 1 / config.period_band_s[0])
    valid = np.isfinite(p) & (coverage >= 0.5)
    ascending = f[::-1]
    left = max(0, int(np.searchsorted(ascending, lo)) - 1)
    right = min(len(f) - 1, int(np.searchsorted(ascending, hi, side='right')))
    reliable = bool(ascending[0] <= lo < hi <= ascending[-1] and valid[::-1][left:right + 1].all())
    f, p = (f[valid][::-1], p[valid][::-1])
    fraction = None
    if reliable:
        inside = (f > lo) & (f < hi)
        grid = np.r_[lo, f[inside], hi]
        fraction = float(np.trapezoid(np.r_[np.interp(lo, f, p), p[inside], np.interp(hi, f, p)], x=grid) / np.trapezoid(p, x=f))
    return dict(midpoint_period_s=stats['midpoint_period_s'],peak_period_s=stats['peak_period_s'],
                target_energy_fraction=fraction,target_band_reliable=reliable,
                middle50_width_octaves=float(np.log2(stats['q75_hz']/stats['q25_hz'])),
                quality_flags='' if fraction is not None else 'target_band_not_fully_reliable_in_interval_spectrum',
                spectral_cache=str(arrays),spectral_cache_sha256=sha(arrays))


@dataclass
class EvidenceTimeline:
    """One assembled search, with unchanged physical arrays and coverage masks."""
    times: np.ndarray
    evidence: dict
    # RTN magnetic measurements at 8 Hz; genuine gaps remain NaN.
    samples: np.ndarray
    # Existing Fourier-period grid [s] and rectified display power Q=fP [nT²].
    period: np.ndarray
    power: np.ndarray
    coi_period: np.ndarray
    magnetic_valid: np.ndarray
    tiles: list
    islands: dict



def _assemble_evidence(source, start, end, config, work, label):
    """Assemble all cores before detecting islands; gaps remain hard barriers."""
    times = np.arange(start, end, np.timedelta64(2, 's')) + np.timedelta64(1, 's')
    evidence = {k: np.full(len(times), np.nan) for k in DIAGNOSTIC_FIELDS}
    evidence.update(assessed=np.zeros(len(times),bool),active=np.zeros(len(times),bool))
    samples = np.full((len(times) * 16, 3), np.nan)
    # Use the existing Morlet scale grid, including all comparison bands.
    first = int(np.floor(12 * np.log2(config.island_period_range_s[0] / 0.25)))
    last = int(np.ceil(12 * np.log2(config.island_period_range_s[1] / 0.25)))
    display_period = 0.25 * 2 ** (np.arange(first, last + 1) / 12)
    display_power = np.full((len(display_period), len(times)), np.nan, dtype=np.float32)
    coi_period = np.zeros(len(times))
    from .normalization import ownership_windows, context_colors
    local_maxima = np.full(len(times), np.nan)
    local_contexts = []
    tiles = []
    for begin, finish, slot_start, slot_end in ownership_windows(start, end):
        cs, ce, half, wave = source.context(slot_start, slot_end, config)
        if ce-cs != np.timedelta64(8, 'h'):
            raise ValueError('Local brightness requires an eight-hour measured context.')
        print(f'{label}: assess {begin} to {finish}',flush=True)
        a = int((begin - start) / np.timedelta64(125, 'ms'))
        b = int((finish - start) / np.timedelta64(125, 'ms'))
        donor = int((begin - cs) / np.timedelta64(125, 'ms'))
        samples[a:b] = half[donor:donor + b - a]
        tiles.append(dict(start=str(begin),end=str(finish),context_start=str(cs),context_end=str(ce)))
        segments = list(valid_wavelets(cs,half,wave,work/'wavelets'))
        period_range = getattr(source, 'manifest', {}).get('fixed_limits', {}).get('period', (1., 5500.))
        colors = context_colors(segments, config.island_percentile, period_range)
        owned = (times >= begin) & (times < finish)
        if colors['vmax'] is not None:
            local_maxima[owned] = colors['vmax']
        local_contexts.append(dict(start_utc=str(begin), end_utc_exclusive=str(finish),
            ownership_start_utc=str(slot_start), ownership_end_utc=str(slot_end),
            context_start_utc=str(cs), context_end_utc=str(ce), period_range_s=list(period_range),
            colors=colors, segmented_for_gaps=not np.isfinite(half).all()))
        for ws,we,wl in segments:
            wt = wavelet_times(wl, ws)
            use = (wt >= begin) & (wt < finish)
            if not use.any():
                continue
            result = diagnose(wl, wt, ws, we, config)
            dest = np.searchsorted(times, wt[use])
            if np.any(dest>=len(times)) or not np.array_equal(times[dest],wt[use]):
                raise ValueError('Cached power timestamps do not align with the search UTC grid.')
            for key in evidence:
                evidence[key][dest] = result[key][use]
            mother = pycwt.Morlet(6)
            distance = np.minimum((wt[use] - ws) / np.timedelta64(1, 's'), (we - wt[use]) / np.timedelta64(1, 's')) - 1.0
            coi_period[dest] = mother.flambda() ** 2 * mother.coi() * distance
            # Plot only exact existing scale values; no scientific interpolation.
            for j,period in enumerate(display_period):
                matches = np.flatnonzero(np.isclose(wl['period'], period, rtol=1e-10, atol=1e-10))
                if len(matches)==1:
                    display_power[j, dest] = wl['power_nT2'][matches[0], use]
    magnetic_valid = np.isfinite(samples).all(axis=1).reshape(-1, 16).all(axis=1)
    evidence['assessed'] &= magnetic_valid
    evidence['active'] &= evidence['assessed']
    islands = detect_islands(times, display_period, display_power, evidence['assessed'], coi_period, config,
                             local_maxima=local_maxima, local_contexts=local_contexts)
    evidence['active'] = islands['active']
    evidence['island_peak_period_s'] = islands['peak_period_s']
    return EvidenceTimeline(times, evidence, samples, display_period, display_power, coi_period, magnetic_valid, tiles, islands)


def _select_candidates(timeline, start, config, work):
    """Evaluate original intervals through the verified numerical spectrum cache."""
    times = timeline.times
    evidence = timeline.evidence
    samples = timeline.samples
    islands = timeline.islands
    # Group after assembling all cores, so processing seams cannot split
    # packet evidence supported on both sides.
    spectral_work = work / 'spectra'
    spectral_work.mkdir(exist_ok=True)
    def spectrum(s,e):
        if not evidence['assessed'][(times>=s)&(times<e)].all():
            raise ValueError('Internal error: proposed interval crosses unassessed coverage.')
        a = int((s - start) / np.timedelta64(125, 'ms'))
        b = int((e - start) / np.timedelta64(125, 'ms'))
        x = samples[a:b]
        if not np.isfinite(x).all():
            raise ValueError('Internal error: proposed interval crosses a magnetic gap.')
        return spectral_summary(x, s, e, config, spectral_work)
    extra = {} if islands is None else dict(island_packets=islands['packets'])
    candidates, packets, audit = select_intervals(times, evidence, config, spectrum, **extra)
    return (candidates, packets, audit, spectrum)


def _compare_manual_intervals(
    manual_reference_path, timeline, label, packets, candidates, spectrum, config, output
):
    """Compare fixed manual references without fitting detector thresholds."""
    times = timeline.times
    evidence = timeline.evidence
    manual = []
    if manual_reference_path is not None:
        from .comparison import compare_manual
        reference_path = Path(manual_reference_path)
        manual=compare_manual(json.loads(reference_path.read_text(encoding='utf-8-sig')),
            label,times,evidence['assessed'],packets,candidates,spectrum)
        for row in manual:
            row['manual_spectrum_passes']=bool(row.get('target_band_reliable') and all(
                config.period_band_s[0]<=row.get(k,-1)<=config.period_band_s[1]
                for k in ('midpoint_period_s','peak_period_s'))) if 'midpoint_period_s' in row else None
        json_write(output/'manual_comparison.json',dict(reference=str(reference_path),
            reference_sha256=sha(reference_path),rows=manual,thresholds_tuned=False))
    return manual


def _render_synopses(
    timeline, candidates, audit, config, label, output, data, offline,
    full_figures, max_full_figures, export_figure_data
):
    """Render all requested audit intervals; identical boundaries share an image."""
    times = timeline.times
    display_period = timeline.period
    tiles = timeline.tiles
    islands = timeline.islands
    # All evaluated episodes and merged comparisons remain reviewable,
    # including rejections. Legacy mode also retains its split trials.
    results = audit if audit else candidates
    rendered = {}
    for i,r in enumerate(results,1):
        r.update(id=f'{label}_{r.get("kind","trial")}_{i:03d}',encounter=label)
        s, e = (utc(r['start_utc']), utc(r['end_utc_exclusive']))
        r['processing_boundaries_crossed'] = int(sum((s < utc(tile['start']) < e for tile in tiles[1:])))
        r['full_figure'] = ''
        r['full_figure_error'] = ''
        r['full_figure_note'] = ''
        key = (str(s), str(e))
        if r['duration_seconds']<300:
            r['full_figure_note'] = 'Below five-minute figure API floor.'
        elif key in rendered:
            r.update(rendered[key])
        elif full_figures and (max_full_figures is None or len(rendered)<max_full_figures):
            try:
                print(f'{label}: full synopsis for {r.get("kind","trial")} {i}/{len(results)} ({r.get("decision","candidate")})',flush=True)
                overlay={} if islands is None else dict(review_overlay=dict(times=times,period=display_period,
                    labels=islands['labels'],target_band=config.period_band_s))
                fig, r['full_figure_note'] = candidate_figure(s, e, output_dir=output / 'full_figures' / r['id'], data_dir=data, offline=offline, formats=('png',), label=label, export_data=export_figure_data, **overlay)
                r['full_figure'] = str(fig.files['png'])
            except (FileNotFoundError,ValueError) as error:
                # Plasma/ephemeris or broader-context failures do not erase a
                # valid magnetic-only detection; expose the exact limitation.
                r['full_figure_error'] = str(error)
            rendered[key] = {k: r[k] for k in ('full_figure', 'full_figure_error', 'full_figure_note')}
    # Legacy accepted rows may be separate dictionaries from the audit.
    for candidate in candidates:
        match=next((r for r in results if candidate.get('trial_id') is not None
                    and r.get('trial_id')==candidate['trial_id']),None)
        if match is not None and candidate is not match:
            candidate.update(match)
    return results


def _export_detection(
    timeline, candidates, packets, audit, results, manual, config, label,
    output, previous, settings, source, full_figures, max_full_figures,
    manual_reference_path, began, export_timeline_csv, export_figure_data
):
    """Publish tables, diagnostics and a manifest with checksums for owned outputs."""
    times = timeline.times
    evidence = timeline.evidence
    display_period = timeline.period
    display_power = timeline.power
    coi_period = timeline.coi_period
    magnetic_valid = timeline.magnetic_valid
    tiles = timeline.tiles
    islands = timeline.islands
    fields=['id','encounter','kind','related_group_id','comparison_only','patch_ids','decision','reason','trial_id','start_utc','end_utc_exclusive','duration_seconds','packet_count',
            'active_power_fraction','active_power_seconds','quiet_seconds','active_fraction',
            'retained_packet_active_seconds','retained_packet_cycles',
            'longest_interpacket_gap_seconds','processing_boundaries_crossed',
            'median_shorter_contrast','median_longer_contrast','median_target_mean_q',
            'median_local_band_fraction','median_packet_period_s','target_energy_fraction','target_band_reliable',
            'middle50_width_octaves','midpoint_period_s','peak_period_s','mid_in_target_band','peak_in_target_band',
            'quality_flags','status','selection_reason','full_figure','full_figure_error','full_figure_note','spectral_cache','spectral_cache_sha256']
    write_csv(output/'candidates.csv',candidates,fields)
    write_csv(output/'all_results.csv',results,fields)
    audit_fields=['id','kind','related_group_id','comparison_only','same_as_single_fragment','trial_id','parent_trial_id','decision','reason','start_utc','end_utc_exclusive',
                  'duration_seconds','packet_count','retained_packet_cycles','active_power_fraction',
                  'midpoint_period_s','peak_period_s','target_band_reliable','split_gap_seconds',
                  'split_left_end_utc','split_right_start_utc','stop_reason','spectral_note','spectral_cache','spectral_cache_sha256']
    json_write(output/'merge_audit.json',audit)
    write_csv(output/'merge_audit.csv',audit,audit_fields)
    write_csv(output/'rejected_intervals.csv',[r for r in audit if r['decision']=='rejected'],audit_fields)
    packet_rows=[dict(start_utc=str(times[p['first']]-np.timedelta64(1,'s')),
                      end_utc_exclusive=str(times[p['stop']-1]+np.timedelta64(1,'s')),**p) for p in packets]
    for row in packet_rows:
        row['interval_id']=next((r['id'] for r in candidates
            if utc(row['start_utc'])<utc(r['end_utc_exclusive'])
            and utc(row['end_utc_exclusive'])>utc(r['start_utc'])), '')
    write_csv(output/'packets.csv',packet_rows,['patch_id','interval_id','start_utc','end_utc_exclusive','active_seconds','cycles','persistent_cycles','median_period_s','occupancy','quality_flags','median_patch_width_octaves','max_patch_width_octaves'])
    if islands is not None:
        json_write(output/'islands.json',dict(normalization=islands['normalization'],
            component_count=islands['component_count'],patches=islands['audit']))
    statuses = np.where(~magnetic_valid, 'magnetic_gap', np.where(evidence['assessed'], 'assessed', 'coi_or_short_valid_segment'))
    coverage_rows = []
    for name in np.unique(statuses):
        for a,b in runs(statuses==name):
            coverage_rows.append(dict(start_utc=str(times[a]-np.timedelta64(1,'s')),end_utc_exclusive=str(times[b-1]+np.timedelta64(1,'s')),
                                      seconds=(b-a)*2,status=name))
    coverage_rows.sort(key=lambda r:r['start_utc'])
    write_csv(output/'coverage.csv',coverage_rows,['start_utc','end_utc_exclusive','seconds','status'])
    coverage=dict(search_seconds=len(times)*2,assessed_seconds=int(evidence['assessed'].sum())*2,
                  assessed_fraction=float(evidence['assessed'].mean()),magnetic_gap_seconds=int((~magnetic_valid).sum())*2)
    if export_timeline_csv:
        write_csv(output/'timeline.csv',(dict(utc=str(t),coverage=statuses[i],**{k:v[i] for k,v in evidence.items()}) for i,t in enumerate(times)),
                  ['utc','coverage',*evidence])
    patch_arrays = {} if islands is None else dict(island_labels=islands['labels'], coi_period=coi_period)
    np.savez_compressed(output/'timeline.npz',times=times,period=display_period,power_nT2=display_power,**evidence,**patch_arrays)
    plots = []
    for i,tile in enumerate(tiles):
        use = (times >= utc(tile['start'])) & (times < utc(tile['end']))
        filename = f'diagnostic_{i + 1:03d}.png'
        review_plot(output/filename,times[use],display_period,display_power[:,use],{k:v[use] for k,v in evidence.items()},candidates,config,label,
            islands=None if islands is None else dict(labels=islands['labels'][:,use],normalization=islands['normalization']))
        plots.append(filename)
    manifest=dict(schema=4,settings=settings,source=source.provenance,used_caches=source.used,
                  detector_source_sha256={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},
                  coverage=coverage,tiles=tiles,candidate_count=len(candidates),packet_count=len(packets),
                  thresholds_status='provisional, fixed before this run; no statistical significance claim',
                  active_power_fraction_definition=active_fraction_definition(config),
                  full_figures_requested=full_figures,full_figure_limit=max_full_figures,
                  full_figures_created=len({r['full_figure'] for r in results if r['full_figure']}),
                  full_figure_errors=sum(bool(r['full_figure_error']) for r in results),
                  candidates=candidates,results=results,merge_audit=audit,
                  island_normalization=None if islands is None else islands['normalization'],
                  manual_comparison=manual,
                  exports=dict(timeline_csv=export_timeline_csv,figure_data=export_figure_data),
                  elapsed_seconds=time.perf_counter()-began)
    write_index(output,candidates,plots,coverage,config,label,audit,packets=packet_rows,
                islands=None if islands is None else dict(normalization=islands['normalization'],patches=islands['audit']),manual=manual,
                export_timeline_csv=export_timeline_csv)
    # Remove only obsolete, explicitly owned diagnostic images from the last
    # completed run, never arbitrary user files or scientific caches.
    for name in previous.get('output_sha256',{}):
        if name.startswith('diagnostic_') and name.endswith('.png') and Path(name).name==name and name not in plots:
            (output/name).unlink(missing_ok=True)
    owned=['candidates.csv','all_results.csv','packets.csv','timeline.npz','coverage.csv','review.html',
           'merge_audit.json','merge_audit.csv','rejected_intervals.csv',*plots]
    if export_timeline_csv:
        owned.append('timeline.csv')
    if islands is not None:
        owned.append('islands.json')
    if manual_reference_path is not None:
        owned.append('manual_comparison.json')
    for r in results:
        if r['full_figure']:
            figure = Path(r['full_figure'])
            owned.append(figure.relative_to(output).as_posix())
            provenance = figure.parent / 'figure1_provenance.json'
            if provenance.exists():
                owned.append(provenance.relative_to(output).as_posix())
    manifest['output_sha256'] = {name: sha(output / name) for name in owned}
    json_write(output/'manifest.json',manifest)
    json_write(output/'run_status.json',dict(status='complete',candidate_count=len(candidates)))
    return DetectionResult(output, output / 'candidates.csv', output / 'review.html', output / 'manifest.json', candidates)


def _detect_original_intervals(start,end,*,label='PSP',config=None,output_dir=None,
                                 data_dir=None,work_dir=None,manifest_path=None,offline=True,
                                 full_figures=False,max_full_figures=None,manual_reference_path=None,
                                 export_timeline_csv=False,export_figure_data=False,
                                 ):
    """Propose variable-length intervals within [start,end), without tuning rules.

    Times are UTC (naive values mean UTC), on ten-second boundaries. Supply an
    existing evolution_manifest.json to reuse verified processed inputs. Without
    a manifest, official full-cadence MAG is loaded and anti-alias filtered once.
    Existing numerical/scientific code and all video outputs remain untouched.

    Original, intermediate and rejected trials are numerical records by default.
    full_figures=True opts into audit synopses; max_full_figures can limit them.
    export_timeline_csv and export_figure_data opt into redundant data exports.
    The required compressed timeline, audits, provenance and caches are retained.
    Run one encounter at a time to keep memory use bounded.
    """
    began = time.perf_counter()
    start, end = (utc(start), utc(end))
    config = DetectionConfig() if config is None else config
    if end-start<np.timedelta64(300,'s') or any(int(t.astype('int64'))%10_000_000_000 for t in (start,end)):
        raise ValueError('Search endpoints must be ten-second UTC boundaries, at least five minutes apart.')
    if max_full_figures is not None and (not isinstance(max_full_figures,int) or max_full_figures<0):
        raise ValueError('max_full_figures must be None or a nonnegative integer.')
    output = Path(output_dir) if output_dir else PROJECT / 'output/two_minute_detection' / f"{label.lower()}_{str(start.astype('datetime64[m]')).replace(':', '')}"
    work = Path(work_dir) if work_dir else PROJECT / 'work/two_minute_detection'
    data = Path(data_dir) if data_dir else PROJECT / 'data'
    output = output.resolve()
    work = work.resolve()
    output.mkdir(parents=True,exist_ok=True)
    work.mkdir(parents=True,exist_ok=True)
    previous = json.loads((output / 'manifest.json').read_text()) if (output / 'manifest.json').exists() else {}
    settings=dict(start_utc=str(start),end_utc_exclusive=str(end),label=label,
                  detection_method=DETECTION_METHOD,detector=config.to_dict())
    json_write(output/'run_status.json',dict(status='running',settings=settings))
    try:
        source = VerifiedVideoSource(manifest_path, data) if manifest_path else OfficialMagneticSource(start, end, data, offline, config, work)
        timeline = _assemble_evidence(source, start, end, config, work, label)
        candidates, packets, audit, spectrum = _select_candidates(timeline, start, config, work)
        manual = _compare_manual_intervals(
            manual_reference_path, timeline, label, packets, candidates, spectrum, config, output)
        results = _render_synopses(
            timeline, candidates, audit, config, label, output, data, offline,
            full_figures, max_full_figures, export_figure_data)
        return _export_detection(
            timeline, candidates, packets, audit, results, manual, config, label,
            output, previous, settings, source, full_figures, max_full_figures,
            manual_reference_path, began, export_timeline_csv, export_figure_data)
    except Exception as error:
        json_write(output/'run_status.json',dict(status='failed',error_type=type(error).__name__,error=str(error)))
        raise


def identify_two_minute_intervals(start,end,*,label='PSP',config=None,output_dir=None,
                                 data_dir=None,work_dir=None,manifest_path=None,offline=True,
                                 full_figures=False,max_full_figures=None,manual_reference_path=None,
                                 export_timeline_csv=False,export_figure_data=False):
    """Supported workflow: original island detection, then padded boundary selection.

    Original candidate records stay in the audit; their figures are opt-in. Returned candidates and
    candidates_csv describe the selected padded intervals. full_figures and its
    limit control original audit figures only; selected synopses are always made.
    Saved compatible runs can resume with finalize_saved(output_dir).
    """
    config = DetectionConfig() if config is None else config
    validate_current_config(config)
    result=_detect_original_intervals(start,end,label=label,config=config,output_dir=output_dir,
        data_dir=data_dir,work_dir=work_dir,manifest_path=manifest_path,offline=offline,
        full_figures=full_figures,max_full_figures=max_full_figures,manual_reference_path=manual_reference_path,
        export_timeline_csv=export_timeline_csv,export_figure_data=export_figure_data)
    from .final_selection import finalize_saved
    try:
        selected = finalize_saved(result.output_dir, offline=offline, data_dir=data_dir, work_dir=work_dir,
                                  export_figure_data=export_figure_data)
    except Exception as error:
        json_write(result.output_dir/'run_status.json',dict(status='selection_failed',error=str(error),resume='python -m oscillation.detection finalize '+str(result.output_dir)))
        raise
    json_write(result.output_dir/'run_status.json',dict(status='complete',selected_count=len(selected)))
    return DetectionResult(result.output_dir, result.output_dir / 'final_intervals.csv', result.review_html, result.manifest, selected)


def validate_current_config(config):
    """Only the current island configuration is supported by the public API."""
    if not isinstance(config, DetectionConfig):
        raise ValueError('The supported workflow requires DetectionConfig for connected islands.')
    if tuple(config.period_band_s)!=(90.,150.):
        raise ValueError('The current padded workflow targets 90–150 s with full CoI support through 180 s.')
