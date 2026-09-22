"""Render the current Figure 5 reproduction from a verified survey table.

The processor table is an independent reconstruction, not unpublished author
code.  This module verifies the table and its method manifest before use.
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, csv, json, math, os, shutil, tempfile

from PIL import Image

from .cache_identity import sha
from .config import PROJECT
from .figure5_survey import Figure5Config, export_csv, plot, write_json


METHOD = 'huang_figure5_direct_window_period_coi_discrete_energy_v2'
RENDER_METHOD = 'huang_figure5_published_style_discrete_v4'
FIGURE_NAME = 'figure5.png'
EXPECTED_PROCESSOR_SCHEMA = 'figure4-process-prototype-v2'
EXPECTED_METHOD_IDENTITY = 'a6939d7dd0fff48ef23ae73bdea9d71b5f7cec8bc2ad6e7643dc38ce6bef2571'
EXPECTED_E17_MID_SECONDS = 115.36005921418631
EXPECTED_E17_PEAK_SECONDS = 137.18700320464558
PAPER_COUNTS = dict(initial=26625,cleaned=25643,alfvenic=7237)
TRACK_INTERVALS = {
    'E10': dict(start='2021-11-17T00:00:00',end='2021-11-21T00:00:00',
        color='#1f77b4',certainty='inferred broad inbound stream'),
    'E12': dict(start='2022-05-26T02:15:00',end='2022-06-01T21:45:00',
        color='#ff7f0e',certainty='published broad inbound stream'),
}


def _exact_bool(value, label):
    if value == 'True':return True
    if value == 'False':return False
    raise ValueError(f'{label} is not an exact Boolean.')


def _number(value):
    if value in ('',None):return None
    result=float(value)
    return result if math.isfinite(result) else None


def _normalized(row,index):
    primary=_exact_bool(row['passes_t_adv_primary'],f'row {index} primary decision')
    selected=_exact_bool(row['passes_abs_sigma_c_primary_qtn'],f'row {index} selected decision')
    if selected and not primary:raise ValueError(f'row {index} selected population is not nested.')
    result=dict(
        encounter=row['encounter'],
        start_utc=row['window_start_utc'].replace('Z',''),
        end_utc_exclusive=row['window_end_utc'].replace('Z',''),
        heliocentric_distance_Rsun=_number(row['r_mean_rsun']),
        advection_hours=None if _number(row['t_adv_mean_seconds']) is None else _number(row['t_adv_mean_seconds'])/3600,
        advection_relative_variability=_number(row['t_adv_relative_std']),
        midpoint_period_s=_number(row['period_mid_seconds']),
        peak_period_s=_number(row['period_peak_seconds']),
        sigma_c=_number(row['sigma_c']),
        passes_t_adv_primary=primary,
        passes_abs_sigma_c_primary_qtn=selected,
        spectrum_status=row['spectrum_status'],
        coi_mode=row['coi_mode'],
        b_coverage_fraction=_number(row['b_coverage_fraction']),
        source_window_index=int(row['window_index']),
    )
    return result


def load_verified_table(table_path,manifest_path):
    table_path=Path(table_path).resolve();manifest_path=Path(manifest_path).resolve()
    manifest=json.loads(manifest_path.read_text(encoding='utf8'))
    if manifest.get('status')!='complete':raise ValueError('Processor manifest is not complete.')
    if manifest.get('processor_schema_version')!=EXPECTED_PROCESSOR_SCHEMA:
        raise ValueError('Unexpected processor schema.')
    if manifest.get('survey_method_identity_sha256')!=EXPECTED_METHOD_IDENTITY:
        raise ValueError('Unexpected processor scientific-method identity.')
    expected=manifest['output']
    if table_path.stat().st_size!=expected['bytes'] or sha(table_path)!=expected['sha256']:
        raise ValueError('Processor table checksum or size mismatch.')
    rows=[]
    with table_path.open(newline='',encoding='utf8') as stream:
        reader=csv.DictReader(stream)
        if reader.fieldnames!=manifest['csv_fields']:raise ValueError('Processor table schema mismatch.')
        for index,row in enumerate(reader):rows.append(_normalized(row,index))
    if len(rows)!=manifest['rows']:raise ValueError('Processor table row count mismatch.')
    counts={label:sum(r['encounter']==label for r in rows) for label in manifest['encounters']}
    if any(value!=manifest['rows_per_encounter'] for value in counts.values()):
        raise ValueError('Processor encounter grid is incomplete.')
    primary=[row for row in rows if row['passes_t_adv_primary']]
    selected=[row for row in rows if row['passes_abs_sigma_c_primary_qtn']]
    anchor=[row for row in rows if row['encounter']=='E17'
            and row['start_utc'].startswith('2023-09-27T14:45:00')]
    if len(anchor)!=1:raise ValueError('Published E17 validation window is missing or duplicated.')
    if not math.isclose(anchor[0]['midpoint_period_s'],EXPECTED_E17_MID_SECONDS,rel_tol=1e-12):
        raise ValueError('E17 midpoint-period anchor mismatch.')
    if not math.isclose(anchor[0]['peak_period_s'],EXPECTED_E17_PEAK_SECONDS,rel_tol=1e-12):
        raise ValueError('E17 peak-period anchor mismatch.')
    return rows,primary,selected,manifest


def _methods_text(counts,table,manifest):
    return '\n'.join([
        '# Figure 5 reproduction (processor-v2 discrete-period method)','',
        'This is an independent, assumption-based reconstruction of Huang et al. (2024), not the authors’ unreleased processing code.','',
        '## Calculation','',
        '- Official PSP measurements were reduced to 0.5 s magnetic bins.',
        '- Each four-hour window uses a direct Morlet-6 transform with dj=0.1.',
        '- The primary CoI test uses Fourier period and requires at least 50% supported coefficients.',
        '- Characteristic frequencies use discrete cumulative fP(f) weights, without interpolation between wavelet-grid frequencies.',
        '- Magnetic gaps are accepted only with at least 95% coverage, complete edges, and no internal gap over 60 s.',
        '- Cross helicity uses centered 10-minute backgrounds and a ratio of summed Elsässer energies.', '',
        '## Counts','',
        f"- Nominal processor windows: {counts['initial']} (paper: {PAPER_COUNTS['initial']})",
        f"- Primary cleaned windows: {counts['cleaned']} (paper: {PAPER_COUNTS['cleaned']})",
        f"- Alfvénic/QTN windows: {counts['alfvenic']} (paper: {PAPER_COUNTS['alfvenic']})",'',
        'The exact paper counts cannot be forced because source versions, quality handling, gap rules, and unpublished implementation details differ.','',
        '## Rendering','',
        '- Open circles retain low individual opacity; repeated discrete periods naturally form dark overlapping bands.',
        '- Fixed radial and advection-time bin centers were inferred from the published raster.',
        '- Binned means require at least 10 contributing windows. This inferred display safeguard suppresses isolated terminal bins and is not a published Huang threshold.',
        '- E10 and E12 tracks use the broad inbound stream intervals and the primary cleaned population, matching their visible radial extent in the paper.','',
        f'- Verified processor table: `{table}`',
        f"- Processor method identity: `{manifest['survey_method_identity_sha256']}`",'',
    ])


def generate_processor_v2(table_path,manifest_path,output_dir=None):
    table_path=Path(table_path).resolve();manifest_path=Path(manifest_path).resolve()
    rows,primary,selected,source_manifest=load_verified_table(table_path,manifest_path)
    output=Path(output_dir or PROJECT/'output/figure5_e1_e19').resolve();output.mkdir(parents=True,exist_ok=True)
    work=PROJECT/'work/figure5_e1_e19';work.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='render_',dir=work))
    config=Figure5Config()
    try:
        export_csv(stage/'all_windows.csv',rows)
        export_csv(stage/'cleaned_windows.csv',primary)
        export_csv(stage/'alfvenic_windows.csv',selected)
        plot(primary,selected,config,stage/FIGURE_NAME,track_rows=primary,
             track_intervals=TRACK_INTERVALS,minimum_bin_count=10)
        counts=dict(initial=len(rows),cleaned=len(primary),alfvenic=len(selected))
        (stage/'README.md').write_text(_methods_text(counts,table_path,source_manifest),encoding='utf8')
        with Image.open(stage/FIGURE_NAME) as image:
            image.verify()
        deliverables=('all_windows.csv','cleaned_windows.csv','alfvenic_windows.csv',
                      FIGURE_NAME,'README.md')
        manifest=dict(status='complete',method=METHOD,render_method=RENDER_METHOD,
            generated_utc=datetime.now(timezone.utc).isoformat(),counts=counts,
            paper_counts=PAPER_COUNTS,minimum_display_bin_count=10,
            track_intervals=TRACK_INTERVALS,
            source_processor=dict(table=str(table_path),table_sha256=sha(table_path),
                manifest=str(manifest_path),manifest_sha256=sha(manifest_path),
                schema=source_manifest['processor_schema_version'],
                method_identity=source_manifest['survey_method_identity_sha256']),
            validation=dict(e17_midpoint_period_s=EXPECTED_E17_MID_SECONDS,
                e17_peak_period_s=EXPECTED_E17_PEAK_SECONDS,
                table_schema=True,table_checksum=True,encounter_grids=True),
            outputs={name:sha(stage/name) for name in deliverables})
        write_json(stage/'manifest.json',manifest)
        for name in (*deliverables,'manifest.json'):
            os.replace(stage/name,output/name)
        obsolete=output/'figure5_reproduction.png'
        if obsolete.exists():obsolete.unlink()
        write_json(output/'run_status.json',dict(status='complete',manifest='manifest.json'))
        for name,expected in manifest['outputs'].items():
            if sha(output/name)!=expected:
                raise ValueError(f'Published output checksum mismatch: {name}')
        with Image.open(output/FIGURE_NAME) as image:
            image.verify()
        with Image.open(output/FIGURE_NAME) as image:
            size=list(image.size)
        write_json(output/'final_validation_report.json',dict(
            status='complete',generated_utc=datetime.now(timezone.utc).isoformat(),
            counts=counts,paper_counts=PAPER_COUNTS,image_size_pixels=size,
            source_table_checksum_passed=True,e17_anchor_passed=True,
            output_checksums_passed=True,manifest_sha256=sha(output/'manifest.json')))
        return output
    finally:
        shutil.rmtree(stage,ignore_errors=True)


def main(argv=None):
    parser=argparse.ArgumentParser()
    source=PROJECT/'data/derived/figure5_processor_v2'
    parser.add_argument('--table',default=source/'window_table.csv')
    parser.add_argument('--manifest',default=source/'window_table_manifest.json')
    parser.add_argument('--output-dir')
    args=parser.parse_args(argv)
    print(generate_processor_v2(args.table,args.manifest,args.output_dir),flush=True)


if __name__=='__main__':main()
