"""Sequential detection with a combined review of all completed encounters."""
import argparse, json
from oscillation import identify_two_minute_intervals, DetectionConfig

from ..config import PROJECT as ROOT
from .report import save_review


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--first',type=int,default=10)
    parser.add_argument('--last',type=int,default=27)
    parser.add_argument('--encounters',type=int,nargs='+',help='Explicit list, e.g. 10 17 23')
    parser.add_argument('--download',action='store_true',help='Allow official inputs for synopsis figures')
    parser.add_argument('--island-power-threshold',type=float,default=DetectionConfig().island_power_threshold)
    for flag in ('full-figures','export-timeline-csv','export-figure-data'):
        parser.add_argument('--'+flag,action='store_true')
    args = parser.parse_args(argv)
    config = DetectionConfig(island_power_threshold=args.island_power_threshold)
    if not 10<=args.first<=args.last<=27:
        parser.error('Use encounters E10 through E27.')
    numbers = args.encounters or list(range(args.first, args.last + 1))
    if any(not 10<=n<=27 for n in numbers) or len(set(numbers))!=len(numbers):
        parser.error('Choose distinct encounters E10 through E27.')
    output = ROOT / 'work/results/oscillation'
    output.mkdir(parents=True,exist_ok=True)
    saved = output / 'batch_report.json'
    report = json.loads(saved.read_text(encoding='utf8')) if saved.exists() else []
    targets = {f'E{n}' for n in numbers}
    report = [r for r in report if r['encounter'] not in targets]
    report.extend(dict(encounter=f'E{n}',status='pending') for n in numbers)
    report.sort(key=lambda r:int(r['encounter'][1:]))
    save_review(output,report)
    for number in numbers:
        index = next((i for i, r in enumerate(report) if r['encounter'] == f'E{number}'))
        label = f'E{number}'
        path = ROOT / f'work/results/encounter_videos/e{number}/evolution_manifest.json'
        if not path.exists():
            path = ROOT / f'output/encounter_videos/e{number}/evolution_manifest.json'
        report[index]['status'] = 'running'
        save_review(output,report)
        print(f'{label}: starting encounter detection',flush=True)
        if not path.exists():
            report[index] = dict(encounter=label, status='unavailable', reason='No completed source video manifest; no data absence inferred beyond this.')
        else:
            try:
                settings = json.loads(path.read_text())['settings']
                result=identify_two_minute_intervals(settings['trajectory_start_utc'],settings['trajectory_end_utc'],label=label,
                    manifest_path=path,output_dir=output/label.lower(),offline=not args.download,config=config,
                    manual_reference_path=ROOT/'examples/manual_intervals.json',full_figures=args.full_figures,
                    export_timeline_csv=args.export_timeline_csv,export_figure_data=args.export_figure_data)
                completed = json.loads(result.manifest.read_text())
                report[index]=dict(encounter=label,status='complete',workflow_stage='padded_final_selection',candidates=len(result.candidates),
                    packets=completed['packet_count'],manual_comparisons=len(completed.get('manual_comparison',[])),
                    figure_errors=completed['full_figure_errors'],review=str(result.review_html))
            except Exception as error:
                report[index] = dict(encounter=label, status='error', error_type=type(error).__name__, reason=str(error))
        print(json.dumps(report[index]),flush=True)
        save_review(output,report)
    print(output/'batch_report.json',flush=True)

