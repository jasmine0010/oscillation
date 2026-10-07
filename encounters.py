"""Perihelion-centered encounter batches using the existing scientific video API.

Mission dates below identify encounters; they are NOT measurement timestamps.
Every available encounter is centered using an interior minimum of reconstructed
SPICE radius. Unreleased products and ephemerides remain explicit pending rows.
"""
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen
from urllib.error import HTTPError
import argparse
import csv
import importlib.metadata
import json
import math
import re
import numpy as np

from .synopsis_api import _RUN_LOCK
from .config import PROJECT, make_config, utc
from .data import Archive, daily_spec
from .video import atomic_replace, digest, file_hash, find_perihelion, generate_video, schedule, write_json

CATALOG_SOURCE = 'https://parkersolarprobe.jhuapl.edu/The-Mission/index.php#Timeline'
# JHU/APL mission timeline, retrieved 2026-09-06. Search +/- two days
# accommodates a civil-date/time-zone difference; only SPICE sets the final time.
ENCOUNTER_DATES = dict(zip(range(10,30), (
    '2021-11-21','2022-02-25','2022-06-01','2022-09-06','2022-12-11',
    '2023-03-17','2023-06-22','2023-09-27','2023-12-29','2024-03-30',
    '2024-06-30','2024-09-30','2024-12-24','2025-03-22','2025-06-19',
    '2025-09-15','2025-12-13','2026-03-11','2026-06-08','2026-09-04')))


@dataclass(frozen=True)
class EncounterBatchResult:
    output_dir: Path
    manifest_path: Path
    summary_path: Path
    encounters: tuple

    @property
    def video_paths(self):
        return {row['encounter']: Path(row['video_path']) for row in self.encounters
                if row['status']=='complete'}


def encounter_numbers(values):
    if isinstance(values,(int,str)): values=[values]
    result=[]
    for value in values:
        if isinstance(value,bool) or not re.fullmatch(r'(?:[Ee])?\d+',str(value)):
            raise ValueError(f'Invalid encounter number: {value!r}')
        number=int(str(value).lstrip('Ee'))
        if number not in ENCOUNTER_DATES:
            raise ValueError('Supported encounter catalog is E10 through E29 inclusive.')
        if number in result: raise ValueError(f'Duplicate encounter E{number}.')
        result.append(number)
    if not result: raise ValueError('Select at least one encounter.')
    return result


def centered_interval(perihelion, *, trajectory_hours=48, window_hours=4, step_minutes=5):
    """Nearest UTC step-grid anchor, with the true perihelion kept separately."""
    trajectory=float(trajectory_hours)*3600; window=float(window_hours)*3600
    step=float(step_minutes)*60
    if not all(math.isfinite(v) for v in (trajectory,window,step)):
        raise ValueError('Durations must be finite.')
    if step<=0 or step%5 or window<300 or window%10 or trajectory<=window:
        raise ValueError('Require trajectory > window >= 5 min, 10 s window and 5 s step alignment.')
    # Whole-minute half-windows match the existing trajectory-padding API.
    if window%120 or trajectory%120 or (trajectory-window)%(2*step):
        raise ValueError('Half durations must be whole minutes; centers must be symmetric on the step grid.')
    step_ns=round(step*1e9); p=int(utc(perihelion).astype('int64'))
    anchor=np.datetime64(((p+step_ns//2)//step_ns)*step_ns,'ns')
    reach=np.timedelta64(round((trajectory-window)/2),'s')
    start,end=anchor-reach,anchor+reach
    centers=schedule(start,end,step_minutes)
    return dict(center_start_utc=str(start),center_end_utc=str(end),
                anchor_utc=str(anchor),perihelion_time_utc=str(utc(perihelion)),
                anchor_offset_seconds=float((anchor-utc(perihelion))/np.timedelta64(1,'s')),
                trajectory_start_utc=str(anchor-np.timedelta64(round(trajectory/2),'s')),
                trajectory_end_utc=str(anchor+np.timedelta64(round(trajectory/2),'s')),
                frame_count=len(centers))


class ProductCatalog:
    """List each official directory once per batch; never cache a negative result across runs."""
    def __init__(self,data_dir,offline):
        self.data_dir=Path(data_dir); self.offline=offline; self.listings={}

    def check(self,kind,day):
        if kind=='mag_full':
            from .magnetic import quarter_spec
            files=[];urls=[]
            for hour in (0,6,12,18):
                base,stem=quarter_spec(day+np.timedelta64(hour,'h'))
                expected=stem+'02.cdf'
                cached=list(self.data_dir.glob(stem+'*.cdf'))
                if (self.data_dir/expected).exists() or (self.data_dir/'magnetic_audit'/expected).exists():name=expected
                elif self.offline:
                    if not cached:return dict(product=kind,day_utc=str(day),status='missing',reason='Full-cadence block not cached: '+expected)
                    name=max((p.name for p in cached),key=lambda n:int(n.rsplit('_v',1)[1][:-4]))
                else:
                    if base not in self.listings:
                        with urlopen(base,timeout=60) as response:self.listings[base]=response.read().decode()
                    names=set(re.findall(re.escape(stem)+r'\d+\.cdf',self.listings[base]))
                    if not names:return dict(product=kind,day_utc=str(day),status='missing',reason='No full-cadence block: '+stem)
                    name=expected if expected in names else max(names,key=lambda n:int(n.rsplit('_v',1)[1][:-4]))
                files.append(name);urls.append(base+name)
            return dict(product=kind,day_utc=str(day),status='cached' if self.offline else 'published',file=files,url=urls)
        base,stem,preferred=daily_spec(kind,day)
        expected=stem+preferred+'.cdf'
        cached=list(self.data_dir.glob(stem+'*.cdf'))
        row=dict(product=kind,day_utc=str(day),directory=base)
        # Match Archive.daily's version selection, including preferred pinned files.
        if (self.data_dir/expected).exists():
            return dict(row,status='cached',file=expected,url=base+expected)
        version=lambda name:tuple(map(int,re.findall(r'\d+',name.rsplit('_v',1)[1])))
        if self.offline:
            if cached:
                name=max((p.name for p in cached),key=version)
                return dict(row,status='cached',file=name,url=base+name)
            return dict(row,status='missing',reason='Not in the offline data cache.')
        if base not in self.listings:
            try:
                with urlopen(base,timeout=60) as response:
                    self.listings[base]=response.read().decode('utf8')
            except HTTPError as error:
                if error.code==404:
                    self.listings[base]=''
                elif error.code in (401,403):
                    self.listings[base]=dict(status='unavailable',
                        reason=f'Official directory returned HTTP {error.code}; public access unavailable.')
                else:
                    raise RuntimeError(f'Cannot check {base}: HTTP {error.code}') from error
        if isinstance(self.listings[base],dict):
            return dict(row,**self.listings[base])
        names=set(re.findall(re.escape(stem)+r'[\d.]+\.cdf',self.listings[base]))
        if not names:
            return dict(row,status='missing',reason='No daily product in the official directory.')
        name=expected if expected in names else max(names,key=version)
        return dict(row,status='published',file=name,url=base+name)


def resolve_encounter(number,data_dir,offline):
    seed=utc(ENCOUNTER_DATES[number]); pad=np.timedelta64(2,'D')
    cfg=make_config(seed-pad,seed+pad,data_dir=data_dir,offline=offline,
                    context_padding_hours=0,trajectory_padding_hours=0,label=f'E{number}')
    with _RUN_LOCK:
        archive=Archive(cfg)
        try:
            archive.prepare_kernels()
            peri=find_perihelion(archive,seed-pad,seed+pad-np.timedelta64(60,'s'))
            return peri,list(archive.sources.values())
        finally:
            archive.close()


def required_days(interval,window_hours,context_padding_hours):
    half=np.timedelta64(round(window_hours*1800),'s')
    cfg=make_config(utc(interval['center_start_utc'])-half,utc(interval['center_end_utc'])+half,
                    context_padding_hours=context_padding_hours,trajectory_padding_hours=0)
    begin=min(utc(interval['trajectory_start_utc']),cfg.context_start-np.timedelta64(1,'h'))
    end=max(utc(interval['trajectory_end_utc']),cfg.context_end+np.timedelta64(1,'h'))
    return np.arange(begin.astype('datetime64[D]'),
                     (end-np.timedelta64(1,'ns')).astype('datetime64[D]')+np.timedelta64(1,'D'))


def completed_receipt(path,request_key,data_dir):
    """Only skip a finished run if settings, code, versions, sources and outputs agree."""
    try:
        record=json.loads(path.read_text(encoding='utf8'))
        if record['request_key']!=request_key: return None
        for name,sha in record['artifacts'].items():
            if file_hash(path.parent/name)!=sha: return None
        manifest=json.loads((path.parent/record['manifest']).read_text(encoding='utf8'))
        for source in manifest['sources']:
            if file_hash(Path(data_dir)/source['file'])!=source['sha256']: return None
        return record
    except (OSError,KeyError,ValueError):
        return None


def generate_encounter_videos(encounters=range(10,30),*,output_dir=None,data_dir=None,
        trajectory_hours=48,window_hours=4,step_minutes=5,analysis_fps=6,output_fps=30,
        context_padding_hours=2,beta_convention='cdf',offline=False,workers=2,
        preflight_only=False,pilot_only=False,renderer='persistent',legacy_cache_snapshot=None,
        resume_from=None,spectrogram_color_scale='dynamic',spectrogram_percentile=99.5,
        magnetic_product='full'):
    """Produce one video per encounter; report unavailable encounters without substitution.

    Default centers span +/-22 h around reconstructed perihelion rounded to the
    nearest five minutes. The actual SPICE minimum is the plotted marker. All
    encounters are preflighted before rendering; failures never shorten a video
    or prevent later encounters from running. Rerun to retry pending encounters
    and resume interrupted frame caches. Completed outputs are checksum-verified.
    preflight_only checks ephemeris and daily product publication, not CDF samples.
    pilot_only renders three checkpoints per available encounter, not full videos.
    """
    from .colors import color_settings
    render_settings=color_settings(spectrogram_color_scale,spectrogram_percentile)
    if magnetic_product=='reduced':raise ValueError('Reduced MAG cannot support anti-aliased 8 Hz spectra.')
    if magnetic_product not in ('auto','reduced','full'):
        raise ValueError('Unknown magnetic product selection.')
    numbers=encounter_numbers(encounters)
    if context_padding_hours is None:
        context_padding_hours=float(window_hours)/2
    centered_interval(ENCOUNTER_DATES[numbers[0]],trajectory_hours=trajectory_hours,
                      window_hours=window_hours,step_minutes=step_minutes)
    if (not isinstance(workers,int) or isinstance(workers,bool) or workers<1 or
        any(not isinstance(v,int) or isinstance(v,bool) or v<=0 for v in (analysis_fps,output_fps)) or
        output_fps%analysis_fps):
        raise ValueError('Positive integer workers/fps required; output_fps must divide evenly by analysis_fps.')
    if preflight_only and pilot_only: raise ValueError('Choose preflight_only or pilot_only, not both.')
    # Validate beta and context settings before any network or output mutation.
    make_config('2023-09-27','2023-09-28',context_padding_hours=context_padding_hours,beta_convention=beta_convention)
    destination=Path(output_dir).resolve() if output_dir else PROJECT/'output'/'encounter_videos'
    data_dir=Path(data_dir).resolve() if data_dir else PROJECT/'data'
    destination.mkdir(parents=True,exist_ok=True)
    mode='preflight' if preflight_only else ('pilot' if pilot_only else 'batch')
    manifest_path=destination/f'{mode}_manifest.json'; summary_path=destination/f'{mode}_summary.csv'
    options=dict(magnetic_product=magnetic_product,trajectory_hours=trajectory_hours,window_hours=window_hours,step_minutes=step_minutes,
                 analysis_fps=analysis_fps,output_fps=output_fps,context_padding_hours=context_padding_hours,
                 beta_convention=beta_convention,pilot_only=pilot_only)
    code={p.name:file_hash(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
    versions={p:importlib.metadata.version(p) for p in ('numpy','scipy','matplotlib','pycwt','cdflib','spiceypy')}
    rows=[dict(encounter=f'E{number}',seed_date=ENCOUNTER_DATES[number],status='pending') for number in numbers]
    preserved=set()
    if resume_from is not None:
        resume_number=encounter_numbers(resume_from)[0]
        if resume_number not in numbers: raise ValueError('resume_from must be among requested encounters.')
        previous=json.loads(manifest_path.read_text(encoding='utf8'))
        if previous.get('rendering',{}).get('color_settings')!=render_settings:
            raise ValueError('Cannot preserve completed renders when spectrogram color settings change.')
        if previous['settings']!=options:
            raise ValueError('Cannot preserve completed videos while changing batch scientific/playback settings.')
        previous_rows={row['encounter']:row for row in previous['encounters']}
        for index,number in enumerate(numbers[:numbers.index(resume_number)]):
            label=f'E{number}'; old=previous_rows[label]
            if old['status']=='complete':
                receipt_path=destination/label.lower()/'batch_receipt.json'
                receipt=json.loads(receipt_path.read_text(encoding='utf8'))
                if completed_receipt(receipt_path,receipt['request_key'],data_dir) is None:
                    raise ValueError(f'Cannot preserve {label}: completed output/input checksums do not match.')
            elif not old['status'].startswith('blocked'):
                raise ValueError(f'Cannot skip unfinished {label} when resuming.')
            rows[index]=old; preserved.add(label)
    catalog=ProductCatalog(data_dir,offline)
    def save():
        write_json(manifest_path,dict(updated_utc=datetime.now(timezone.utc).isoformat(),
            catalog_source=CATALOG_SOURCE,catalog_retrieved='2026-09-06',settings=options,
            code_sha256=code,versions=versions,data_dir=str(data_dir),encounters=rows,
            rendering=dict(renderer=renderer,color_settings=render_settings,resume_from=resume_from,preserved_encounters=sorted(preserved))))
        columns=['encounter','status','perihelion_time_utc','center_start_utc','center_end_utc',
                 'frame_count','video_path','reason']
        temporary=summary_path.with_suffix('.partial.csv')
        with temporary.open('w',newline='',encoding='utf8') as stream:
            writer=csv.DictWriter(stream,fieldnames=columns,extrasaction='ignore')
            writer.writeheader(); writer.writerows(rows)
        atomic_replace(temporary,summary_path)
    save()
    for number,row in zip(numbers,rows):
        if row['encounter'] in preserved: continue
        row['status']='checking'; save()
        print(f'E{number}: checking reconstructed perihelion and required daily products',flush=True)
        try:
            peri,sources=resolve_encounter(number,data_dir,offline)
            row['perihelion_sources']=sources
            row.update(centered_interval(peri,trajectory_hours=trajectory_hours,
                                         window_hours=window_hours,step_minutes=step_minutes))
        except FileNotFoundError as error:
            row.update(status='blocked_ephemeris',reason=str(error)); save(); continue
        except Exception as error:
            row.update(status='error',reason=f'{type(error).__name__}: {error}'); save(); continue
        try:
            row['products']=[catalog.check(kind,day) for day in required_days(row,window_hours,context_padding_hours)
                             for kind in (('mag_full' if magnetic_product in ('full','auto') else 'mag'),'spi','qtn')]
            if magnetic_product=='auto':
                row['products']=[catalog.check('mag_full',np.datetime64(p['day_utc']))
                    if p.get('product')=='mag' and p['status'] in ('missing','unavailable') else p for p in row['products']]
            missing=[p for p in row['products'] if p['status'] in ('missing','unavailable')]
            if missing:
                row.update(status='blocked_data',reason='Unavailable daily products: '+
                           ', '.join(p['product']+' '+p['day_utc']+' ('+p.get('reason','missing')+')' for p in missing))
            else:
                row['status']='ready'
        except Exception as error:
            row.update(status='error',reason=f'{type(error).__name__}: {error}')
        save(); print(f'E{number}: {row["status"]}',flush=True)
    if not preflight_only:
        for row in rows:
            if row['status']!='ready': continue
            folder=destination/row['encounter'].lower()
            request_key=digest(dict(options=options,interval={k:row[k] for k in (
                'encounter','center_start_utc','center_end_utc','perihelion_time_utc')},code=code,versions=versions,
                products=[{k:p.get(k) for k in ('product','day_utc','file','url')} for p in row['products']],
                perihelion_sources=row['perihelion_sources'],render_settings=render_settings))
            receipt_path=folder/('pilot_receipt.json' if pilot_only else 'batch_receipt.json')
            receipt=completed_receipt(receipt_path,request_key,data_dir)
            if receipt:
                row.update(status='pilot_complete' if pilot_only else 'complete',
                           video_path=str(folder/receipt['video']),resumed_complete=True)
                save(); print(f'{row["encounter"]}: verified completed video',flush=True); continue
            row['status']='running'; save()
            try:
                result=generate_video(row['center_start_utc'],row['center_end_utc'],
                    output_dir=folder,data_dir=data_dir,window_hours=window_hours,step_minutes=step_minutes,
                    analysis_fps=analysis_fps,output_fps=output_fps,context_padding_hours=context_padding_hours,
                    trajectory_padding_hours=window_hours/2,beta_convention=beta_convention,label=row['encounter'],
                    perihelion_time=row['perihelion_time_utc'],offline=offline,workers=workers,pilot_only=pilot_only,
                    renderer=renderer,legacy_cache_snapshot=legacy_cache_snapshot,
                    magnetic_product=magnetic_product,**render_settings)
                artifacts=[result.video_path,result.metrics_path,result.manifest_path,result.representative_path]
                write_json(receipt_path,dict(request_key=request_key,video=result.video_path.name,
                    manifest=result.manifest_path.name,artifacts={p.name:file_hash(p) for p in artifacts}))
                row.update(status='pilot_complete' if pilot_only else 'complete',video_path=str(result.video_path),
                           manifest_path=str(result.manifest_path),resumed_complete=False)
            except KeyboardInterrupt:
                row.update(status='interrupted',reason='Graceful user interruption; completed calculations/images preserved.')
                save()
                raise
            except Exception as error:
                row.update(status='error',reason=f'{type(error).__name__}: {error}')
            save()
    (destination/f'{mode}_README.md').write_text(
        'PSP encounter batch\n\nEach encounter has its own eight-panel movie and fixed axes. '
        f"Spectrogram coloring: {render_settings['spectrogram_color_scale']}; percentile: {render_settings['spectrogram_percentile']:g}. "
        'Scales are not necessarily equal across encounters. The exact reconstructed perihelion '
        'is marked; the schedule is centered on its nearest UTC step-grid time. '
        'The cyan selection reaches the beginning and end of the fixed trajectory.\n\n'
        'ready means required daily files are published/cached; sample gaps are checked by the video generator. '
        'blocked_data/blocked_ephemeris means no video was fabricated. error includes its explicit cause. '
        'pilot_complete denotes only three checkpoints with provisional scales. '
        'Only complete denotes the full video. Re-run the same command to retry missing releases and resume.\n\n'
        'Existing window-specific FFT/CWT, COI masks, physical proton beta, QTN interpolation and inferred '
        'cross-helicity averaging are retained. Right-axis rectified spectra are normalized per window; '
        'overlapping windows are not independent observations. No magnetic gaps are interpolated. '
        'See each video README and manifest for the methods, data hashes and full-decode validation.\n\n'
        f'Encounter seed dates: {CATALOG_SOURCE}\n',encoding='utf8')
    return EncounterBatchResult(destination,manifest_path,summary_path,tuple(rows))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--encounters',nargs='+',default=list(range(10,30)),help='E10 ... E29 or integer numbers')
    parser.add_argument('--output-dir'); parser.add_argument('--data-dir')
    parser.add_argument('--trajectory-hours',type=float,default=48)
    parser.add_argument('--window-hours',type=float,default=4)
    parser.add_argument('--step-minutes',type=float,default=5)
    parser.add_argument('--analysis-fps',type=int,default=6); parser.add_argument('--output-fps',type=int,default=30)
    parser.add_argument('--context-padding-hours',type=float,default=2)
    parser.add_argument('--beta-convention',choices=['author','cdf'],default='cdf')
    parser.add_argument('--offline',action='store_true'); parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--renderer',choices=['persistent','original'],default='persistent')
    parser.add_argument('--legacy-cache-snapshot')
    parser.add_argument('--spectrogram-color-scale',choices=['dynamic','fixed'],default='dynamic')
    parser.add_argument('--spectrogram-percentile',type=float,default=99.5)
    parser.add_argument('--magnetic-product',choices=['auto','reduced','full'],default='full')
    parser.add_argument('--resume-from',help='Preserve verified completed encounters before this encounter')
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--preflight-only',action='store_true'); modes.add_argument('--pilot-only',action='store_true')
    result=generate_encounter_videos(**vars(parser.parse_args(argv)))
    print(result.summary_path)
    return 2 if any(r['status'].startswith('blocked') or r['status']=='error' for r in result.encounters) else 0


if __name__=='__main__': raise SystemExit(main())
