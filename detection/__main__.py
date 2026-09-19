"""One detection workflow, with a resumable final-selection stage."""
import argparse
import sys
from . import DetectionConfig, identify_two_minute_intervals, finalize_saved


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0]=='batch':
        from .batch import main as batch_main
        return batch_main(argv[1:])
    parser = argparse.ArgumentParser(description='Connected islands followed by padded-wavelet boundary selection.')
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('detect', help='Detect original intervals and select padded final boundaries')
    p.add_argument('start',help='First search time, UTC')
    p.add_argument('end',help='Exclusive last search time, UTC')
    p.add_argument('--label',default='PSP')
    p.add_argument('--manifest',dest='manifest_path',help='Verified source video manifest')
    p.add_argument('--manual-reference-path')
    for name in ('output-dir','data-dir','work-dir'):
        p.add_argument('--'+name)
    p.add_argument('--download',action='store_true')
    p.add_argument('--full-figures',action=argparse.BooleanOptionalAction,default=False,
                   help='Original audit synopses; selected final synopses are always generated')
    p.add_argument('--max-full-figures',type=int,help='Optional limit on original audit synopses')
    p.add_argument('--export-timeline-csv',action='store_true',help='Also write large per-time CSV; compressed evidence is always saved')
    p.add_argument('--export-figure-data',action='store_true',help='Also write duplicate synopsis data CSVs')
    defaults = DetectionConfig()
    for name in ('island_power_threshold','island_percentile','island_min_cycles','island_min_peak_fraction',
                 'max_packet_gap_s',
                 'max_interval_gap_s','max_episode_gap_s','min_interval_cycles','min_interval_seconds'):
        p.add_argument('--'+name.replace('_','-'),type=float,default=getattr(defaults,name))
    p.add_argument('--island-max-width-octaves',type=float,default=defaults.island_max_width_octaves,
                   help='Reporting-only width reference; never gates acceptance or cycle counting')
    for name in ('island_period_range_s','shorter_period_band_s','longer_period_band_s'):
        p.add_argument('--'+name.replace('_','-'),type=float,nargs=2,default=getattr(defaults,name))
    p.add_argument('--min-interval-packets',type=int,default=defaults.min_interval_packets)
    p = commands.add_parser('finalize', help='Verify and finalize saved original detections without redetecting')
    p.add_argument('output_dir')
    p.add_argument('--data-dir')
    p.add_argument('--work-dir')
    p.add_argument('--download',action='store_true')
    p.add_argument('--export-figure-data',action='store_true')
    commands.add_parser('batch',help='Run the full workflow for saved encounter intervals (batch --help)')
    args = vars(parser.parse_args(argv))
    command = args.pop('command')
    offline = not args.pop('download')
    if command=='finalize':
        output = args.pop('output_dir')
        result = finalize_saved(output, **args, offline=offline)
        print(f'{len(result)} selected intervals; review: '+str(output)+'/review.html')
        return result
    settings = {k: args.pop(k) for k in list(args) if k in DetectionConfig.__dataclass_fields__}
    result = identify_two_minute_intervals(**args, offline=offline, config=DetectionConfig(**settings))
    print(f'{len(result.candidates)} selected padded intervals; review: {result.review_html}')
    return result


if __name__=='__main__':
    main()
