"""Explicit post-selection for two-minute dominance, not a detection test."""
import csv
import json
import math
import shutil
import tempfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np

SELECTION_METHOD = 'padded_closest_to_120s_log_distance_v2'
SELECTION_NOTE = ('Selected among valid, passing padded-wavelet endpoint variations (250 s measured padding per side; CoI support through 180 s) to minimize '
                  '|ln(T_mid/120)| + |ln(T_peak/120)|. This is selection for '
                  'two-minute dominance, not independent evidence of a 120 s preference.')


def remove_obsolete_selected_exports(output,manifest,selected):
    """Remove verified legacy-only exports from replaced final figures, not audits/caches."""
    from ..cache_identity import sha
    root = Path(output).resolve()
    for row in selected:
        folder = Path(row['full_figure']).resolve().parent
        if not folder.is_relative_to(root/'full_figures') or folder.name!=row['id']+'_final':
            raise ValueError('Unexpected selected-figure destination.')
        for filename in ('magnetic_field_125ms.csv','wavelet_scalogram_2s.npz'):
            path = folder / filename
            name = path.relative_to(root).as_posix()
            expected = manifest['output_sha256'].get(name)
            if path.exists() and expected is not None:
                if sha(path)!=expected:
                    raise ValueError('Modified obsolete export is preserved: ' + name)
                path.unlink()
                del manifest['output_sha256'][name]


def choose_variants(result):
    """Minimize log-distance; ties use total endpoint movement, then UTC order."""
    selected = []
    low, high = result['target_band_s']
    for summary in result['summaries']:
        eligible = []
        for trial in result['trials']:
            if trial['interval_id']!=summary['interval_id']:
                continue
            if trial['status']!='evaluated' or trial.get('spectral_pass') is not True:
                continue
            values = [trial.get('midpoint_period_s'), trial.get('peak_period_s')]
            if not trial.get('target_band_reliable') or any(
                v is None or not math.isfinite(v) or not low<=v<=high for v in values
            ):
                continue
            row = dict(trial)
            row['selection_score'] = sum((abs(math.log(v / 120.0)) for v in values))
            row['total_boundary_shift_minutes'] = abs(row['start_shift_minutes']) + abs(row['end_shift_minutes'])
            eligible.append(row)
        if not eligible:
            # A scientific rejection is a valid outcome, not an encounter failure.
            # The caller retains the original and every variation in the audit.
            continue
        best_score = min((r['selection_score'] for r in eligible))
        tied = [r for r in eligible if math.isclose(r['selection_score'], best_score, rel_tol=0, abs_tol=1e-12)]
        best = min(tied, key=lambda r: (r['total_boundary_shift_minutes'], r['start_utc'], r['end_utc_exclusive']))
        best.update(id=summary['interval_id'],decision='accepted',selection_method=SELECTION_METHOD,
                    original_start_utc=summary['original_start_utc'],
                    original_end_utc_exclusive=summary['original_end_utc_exclusive'],
                    original_midpoint_period_s=summary['original_midpoint_period_s'],
                    original_peak_period_s=summary['original_peak_period_s'])
        selected.append(best)
    return selected


def finalize_saved(output, *, offline=True, data_dir=None, work_dir=None, export_figure_data=False, update_batch=True):
    """Verify/reassess saved candidates, render selected boundaries, then publish."""
    from .boundaries import evaluate_saved, add_to_review, save_results
    from .api import candidate_figure
    from .core import DetectionConfig
    from .report import write_index, figure_error
    from ..config import PROJECT, utc
    from ..cache_identity import sha
    from ..video import atomic_replace, write_json
    from .report import save_review
    from ..padded_wavelet import DEFAULT_SUPPORT_PERIOD_S, required_padding_seconds

    output = Path(output).resolve()
    # This rechecks evidence hashes, scientific methods, dependencies, source
    # checksums and each numerical cache; no trust based on an old score alone.
    result = evaluate_saved(output, data_dir=data_dir, work_dir=work_dir, offline=offline)
    selected = choose_variants(result)
    selected_ids = {row['id'] for row in selected}
    rejected = [dict(summary, decision='rejected', reason='no_valid_passing_padded_variant')
                for summary in result['summaries'] if summary['interval_id'] not in selected_ids]
    result['selection_rejections'] = rejected
    manifest_path = output / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    # Legacy records keep their omission reason, but omissions are not errors.
    manifest['full_figure_errors'] = sum(bool(figure_error(row)) for row in manifest.get('results', manifest['candidates']))
    config = DetectionConfig.from_dict(manifest['settings']['detector'])
    originals = {r['id']: r for r in manifest['candidates']}
    with np.load(output/'timeline.npz',allow_pickle=False) as z:
        overlay = dict(times=z['times'], period=z['period'], labels=z['island_labels'], target_band=config.period_band_s) if 'island_labels' in z else None
    work = (Path(work_dir) if work_dir else PROJECT / 'work/two_minute_detection') / 'final_selection'
    work.mkdir(parents=True,exist_ok=True)
    rendered_hashes = {}
    padding = required_padding_seconds(DEFAULT_SUPPORT_PERIOD_S)
    # Validate every replacement before publishing any selected figure.
    with ExitStack() as stages:
        staged = []
        for row in selected:
            print('Final synopsis',row['id'],row['start_utc'],row['end_utc_exclusive'],flush=True)
            stage = stages.enter_context(tempfile.TemporaryDirectory(dir=work))
            figure,note=candidate_figure(utc(row['start_utc']),utc(row['end_utc_exclusive']),
                output_dir=stage,data_dir=Path(data_dir) if data_dir else PROJECT/'data',offline=offline,formats=('png',),
                label=manifest['settings']['label'],review_overlay=overlay,
                wavelet_support_period_s=DEFAULT_SUPPORT_PERIOD_S,export_data=export_figure_data)
            for field in ('midpoint_period_s','peak_period_s'):
                if not np.isclose(figure.spectrum[field],row[field],rtol=1e-10,atol=1e-10):
                    raise ValueError('Rendered spectrum differs from verified selected variant: ' + field)
            provenance = json.loads((Path(stage) / 'figure1_provenance.json').read_text())
            method = provenance['padded_wavelet']
            if (utc(provenance['start_utc']),utc(provenance['end_utc_exclusive']))!=(utc(row['start_utc']),utc(row['end_utc_exclusive'])):
                raise ValueError('Rendered boundaries differ from selected result.')
            if method['cache_key']!=row['spectral_cache_key']:
                raise ValueError('Rendered padded calculation identity differs from selection.')
            padding = required_padding_seconds(DEFAULT_SUPPORT_PERIOD_S)
            if (utc(row['start_utc'])-utc(method['transform_start_utc']))/np.timedelta64(1,'s')!=padding or (
                    utc(method['transform_end_utc_exclusive'])-utc(row['end_utc_exclusive']))/np.timedelta64(1,'s')!=padding:
                raise ValueError('Rendered context is not the required minimum padding.')
            from PIL import Image
            with Image.open(figure.files['png']) as image:
                image.verify()
            row['render_validation']=dict(boundaries_match=True,characteristic_periods_match=True,
                padded_cache_identity_matches=True,padding_seconds=padding)
            staged.append((row,Path(stage),figure.files['png'].name,note))
        for row,stage,image_name,note in staged:
            destination = output / 'full_figures' / (row['id'] + '_final')
            destination.mkdir(parents=True,exist_ok=True)
            for source in Path(stage).iterdir():
                if source.is_file():
                    target = destination / source.name
                    temporary = target.with_name(target.name + '.partial')
                    shutil.copyfile(source,temporary)
                    atomic_replace(temporary,target)
                    rendered_hashes[target.relative_to(output).as_posix()] = sha(target)
            row.update(full_figure=str(destination/image_name),full_figure_note=note,
                       original_full_figure=originals[row['id']]['full_figure'])

    save_results(output,result,manifest.get('manual_comparison',[]))
    selection=dict(method=SELECTION_METHOD,note=SELECTION_NOTE,tie_break='Smallest summed absolute endpoint shift; then earliest start, then earliest end. Scores within 1e-12 are tied.',
                   wavelet_support_period_s=list(DEFAULT_SUPPORT_PERIOD_S),padding_seconds=padding,
                   sensitivity_sha256=sha(output/'boundary_sensitivity.json'),
                   verified_input_outputs=result['verified_input_outputs'],selected=selected,rejected=rejected)
    write_json(output/'final_selection.json',selection)
    fields=['id','start_utc','end_utc_exclusive','midpoint_period_s','peak_period_s','active_power_fraction',
            'duration_seconds','packet_count','retained_packet_cycles','start_shift_minutes','end_shift_minutes',
            'selection_score','original_start_utc','original_end_utc_exclusive','original_midpoint_period_s',
            'original_peak_period_s','full_figure','original_full_figure','selection_method',
            'wavelet_method','padding_seconds','spectral_cache_key']
    temporary = output / 'final_intervals.csv.partial'
    with temporary.open('w',encoding='utf8',newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(selected)
    atomic_replace(temporary,output/'final_intervals.csv')
    with (output/'packets.csv').open(encoding='utf8',newline='') as stream:
        packets = list(csv.DictReader(stream))
    islands_path = output / 'islands.json'
    islands = json.loads(islands_path.read_text(encoding='utf8')) if islands_path.exists() else None
    plots = sorted((n for n in manifest['output_sha256'] if n.startswith('diagnostic_') and n.endswith('.png')))
    write_index(output,manifest['candidates'],plots,manifest['coverage'],config,manifest['settings']['label'],
                manifest['merge_audit'],packets=packets,islands=islands,manual=manifest.get('manual_comparison',[]),
                final_candidates=selected,selection_complete=True,
                export_timeline_csv=manifest.get('exports',{}).get('timeline_csv',False))
    add_to_review(output/'review.html',result,selection=selected)
    manifest.setdefault('exports',{})['figure_data'] = export_figure_data
    manifest['final_candidates'] = selected
    manifest['final_selection_rejections'] = rejected
    manifest['boundary_selection']=dict(method=SELECTION_METHOD,note=SELECTION_NOTE,
        implementation_sha256=sha(Path(__file__)),detector_boundaries_unchanged=True)
    manifest['boundary_sensitivity']=dict(shifts_minutes=result['shifts_minutes'],summaries=result['summaries'],
        wavelet_support_period_s=list(DEFAULT_SUPPORT_PERIOD_S),padding_seconds=required_padding_seconds(DEFAULT_SUPPORT_PERIOD_S))
    manifest['output_sha256'].update(rendered_hashes)
    remove_obsolete_selected_exports(output,manifest,selected)
    for name in ('final_selection.json','final_intervals.csv','review.html','boundary_sensitivity.json','boundary_sensitivity.csv'):
        manifest['output_sha256'][name] = sha(output / name)
    manifest['review_render_source_sha256'] = sha(Path(__file__).with_name('report.py'))
    write_json(manifest_path,manifest)
    batch = output.parent / 'batch_report.json'
    if update_batch and batch.exists():
        report = json.loads(batch.read_text(encoding='utf8'))
        for row in report:
            if row['encounter']==manifest['settings']['label']:
                row.pop('reason', None)
                row.pop('error_type', None)
                row.update(status='complete',workflow_stage='padded_final_selection',candidates=len(selected),
                           figure_errors=manifest['full_figure_errors'])
        save_review(output.parent,report)
    print(json.dumps(selected,indent=2),flush=True)
    return selected

