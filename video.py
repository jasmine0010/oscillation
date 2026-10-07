"""Resumable interval-to-video API and command line entry point.

Times are analysis-window centers, inclusive. Computation is independent for each
selected/context window; only the trajectory and source measurements are shared.
"""
from dataclasses import dataclass, replace
from pathlib import Path
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import numpy as np
from matplotlib.ticker import MaxNLocator
from scipy.optimize import minimize_scalar
from .synopsis_api import _RUN_LOCK
from .config import PROJECT, make_config, utc
from .data import Archive, bin_mean
from .magnetic import magnetic_mean, WEIGHTS
from .spectra import compute_spectrum, plt
from .timeseries import load_series, scalogram
from .resampling import spectral_samples, SPECTRAL_DT, PREPROCESSING
from .cache_io import save_arrays
from .trajectory import compute_trajectory
from .synopsis_plotting import plot_figure
from .cache_identity import science_identity, find_compatible_caches, import_calculation
from .animation_renderer import PersistentRenderer
from .colors import color_settings, invariant_axes


@dataclass(frozen=True)
class VideoResult:
    video_path: Path
    output_dir: Path
    metrics_path: Path
    manifest_path: Path
    representative_path: Path

    @property
    def representative_pdf_path(self):
        return self.representative_path.with_suffix('.pdf')


def schedule(start,end,step_minutes=5):
    start,end=utc(start),utc(end)
    step=float(step_minutes)*60
    if not math.isfinite(step) or step<=0 or step%5:
        raise ValueError('step_minutes must be positive and align to five-second samples.')
    span=int((end-start)/np.timedelta64(1,'ns'))
    step_ns=int(step*1e9)
    if span<0 or span%step_ns:
        raise ValueError('End must be at or after start and exactly on the frame-step grid.')
    return start+np.arange(span//step_ns+1)*np.timedelta64(step_ns,'ns')


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def clean(value):
    if isinstance(value,dict): return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)): return [clean(v) for v in value]
    if isinstance(value,np.ndarray): return clean(value.tolist())
    if isinstance(value,np.generic): return clean(value.item())
    if isinstance(value,float) and not math.isfinite(value): return None
    return value


def atomic_replace(temporary,path):
    """Tolerate brief Windows/OneDrive locks without exposing a partial file."""
    for attempt in range(7):
        try:
            Path(temporary).replace(path)
            return
        except PermissionError:
            if attempt==6: raise
            time.sleep(.1*2**attempt)


def write_json(path,value):
    path=Path(path); tmp=path.with_suffix('.partial.json')
    tmp.write_text(json.dumps(clean(value),indent=2,allow_nan=False),encoding='utf8')
    atomic_replace(tmp,path)


def trim_raw(raw,start,end):
    result={}
    for time_key,fields in [('spectral_t',['spectral_b']),('bt',['b']),('st',['v','temp','tensor','scv','spi_r']),('qt',['ne'])]:
        if time_key not in raw:continue
        times=raw[time_key]
        # Keep surrounding QTN observations for interpolation across a boundary.
        lo=max(0,np.searchsorted(times,start)-1)
        hi=min(len(times),np.searchsorted(times,end,side='right')+1)
        if time_key=='bt':fields=fields+[k for k in WEIGHTS if k in raw]
        for key in [time_key,*fields]: result[key]=raw[key][lo:hi]
    return result


class PositionLookup:
    """Exact precomputed positions, so numeric workers never call shared SPICE."""
    def __init__(self,t,xyz):
        self.t=t; self.xyz=xyz

    def positions(self,t):
        indices=np.searchsorted(self.t,t)
        if np.any(indices>=len(self.t)) or not np.array_equal(self.t[indices],t):
            raise ValueError('Requested frame positions do not align with the precomputed five-second grid.')
        return self.xyz[indices]


def frame_metrics(cfg,series,half,spectrum):
    selected=(series['t']>=cfg.start)&(series['t']<cfg.end)
    ma=np.divide(series['V'][:,0],series['Va'],out=np.full(len(selected),np.nan),where=series['Va']>0)
    valid=selected&np.isfinite(ma)&(series['V'][:,0]>0)
    result=dict(center_utc=str(cfg.start+(cfg.end-cfg.start)//2),start_utc=str(cfg.start),end_utc_exclusive=str(cfg.end),
                median_M_A=float(np.median(ma[valid])) if valid.any() else None,
                fraction_M_A_below_one=float(np.mean(ma[valid]<1)) if valid.any() else None,
                valid_M_A_samples=int(valid.sum()),selected_plasma_samples=int(selected.sum()),
                min_R_Rsun=float(np.nanmin(series['R'][selected])),
                spectral_spacing_seconds=SPECTRAL_DT,missing_context_magnetic_bins=int((~np.isfinite(half).all(axis=1)).sum()),
                missing_context_density_bins=int((~np.isfinite(series['ne'])).sum()),
                spectrum_available=spectrum is not None,scalogram_available=bool(np.isfinite(half).all()))
    if spectrum is not None:
        result.update(spectrum['stats'])
    else:
        for key in ['peak_period_s','midpoint_period_s','peak_frequency_hz','midpoint_frequency_hz',
                    'q25_hz','q75_hz','coi50_grid_cutoff_hz','integrated_wavelet_power_nT2','peak_rectified_power_nT2']:
            result[key]=None
    return result


def calculate_frame(raw,cfg,archive):
    subset=trim_raw(raw,cfg.context_start-np.timedelta64(1,'h'),cfg.context_end+np.timedelta64(1,'h'))
    series,half,meta=load_series(subset,cfg,archive,export=False,strict=False)
    selected=spectral_samples(subset,cfg.start,cfg.end)
    spectral=None
    if np.isfinite(selected).all():
        try:
            spectral=compute_spectrum(subset,cfg,export=False,samples=selected)
        except ValueError as error:
            meta['spectrum_error']=str(error)
    wave=scalogram(half,cfg,cache_enabled=False) if np.isfinite(half).all() else None
    metrics=frame_metrics(cfg,series,half,spectral)
    metrics['missing_selected_magnetic_bins']=int((~np.isfinite(selected).all(axis=1)).sum())
    return dict(series=series,half=half,spectrum=spectral,wavelet=wave,meta=meta,metrics=metrics)


def save_calculation(path,payload,key):
    arrays={'half':payload['half']}
    for group in ['series','spectrum','wavelet','plotting']:
        for name,value in (payload.get(group) or {}).items():
            if isinstance(value,np.ndarray): arrays[group+'__'+name]=value
    metadata={k:payload[k] for k in ['metrics','meta']}
    metadata['spectrum_stats']=None if payload['spectrum'] is None else payload['spectrum']['stats']
    metadata['spectrum_meta']=None if payload['spectrum'] is None else payload['spectrum']['meta']
    metadata['group_metadata']={group:{name:value for name,value in (payload.get(group) or {}).items()
        if not isinstance(value,np.ndarray) and name not in ('stats','meta','wavelet')}
        for group in ('series','spectrum','wavelet')}
    if 'plotting_meta' in payload: metadata['plotting_meta']=payload['plotting_meta']
    temporary=path.with_suffix('.partial.npz')
    save_arrays(temporary,arrays); temporary.replace(path)
    from .cache_identity import digest
    receipt=clean(dict(key=key,sha256=file_hash(path),**metadata))
    write_json(path.with_suffix('.json'),dict(receipt,metadata_sha256=digest(receipt)))


def load_calculation(path,key):
    try:
        meta=json.loads(path.with_suffix('.json').read_text())
        if 'metadata_sha256' in meta:
            from .cache_identity import digest
            checksum=meta.pop('metadata_sha256')
            if digest(meta)!=checksum:return None
        if meta['key']!=key or meta['sha256']!=file_hash(path): return None
        with np.load(path,allow_pickle=False) as archive:
            arrays=dict(archive)
        groups={group:{k.split('__',1)[1]:v for k,v in arrays.items() if k.startswith(group+'__')} for group in ['series','spectrum','wavelet','plotting']}
        for group,values in meta.get('group_metadata',{}).items():groups[group].update(values)
        if groups['spectrum']:
            groups['spectrum'].update(stats=meta['spectrum_stats'],meta=meta['spectrum_meta'])
        result=dict(series=groups['series'],half=arrays['half'],spectrum=groups['spectrum'] or None,
                    wavelet=groups['wavelet'] or None,meta=meta['meta'],metrics=meta['metrics'])
        if 'plotting_meta' in meta: result.update(plotting=groups['plotting'],plotting_meta=meta['plotting_meta'])
        return result
    except (OSError,ValueError,KeyError):
        return None


def extend_range(base,values,log=False):
    values=np.asarray(values); values=values[np.isfinite(values)]
    if log: values=values[values>0]
    if not values.size: return list(base)
    lo,hi=float(values.min()),float(values.max())
    if log:
        return [min(base[0],lo/1.03),max(base[1],hi*1.03)]
    pad=max((hi-lo)*.03,abs(hi)*.005,1e-6)
    return [min(base[0],lo-pad),max(base[1],hi+pad)]


def initial_limits(trajectory,series,half,window_seconds):
    x=np.r_[-22.5,10,trajectory['x_Rsun'],trajectory['red_x_Rsun']]
    y=np.r_[-13,19.5,trajectory['y_Rsun'],trajectory['red_y_Rsun']]
    x=x[np.isfinite(x)]; y=y[np.isfinite(y)]
    span=max(np.ptp(x),np.ptp(y))*1.03
    cx,cy=(x.min()+x.max())/2,(y.min()+y.max())/2
    result=dict(trajectory_x=[cx-span/2,cx+span/2],trajectory_y=[cy-span/2,cy+span/2],
                wind_color=extend_range([100,600],trajectory['Vr_km_s']),
                frequency=[min(4.2e-5,.7/window_seconds),1.6],spectrum=[.2,3e9],
                magnetic=extend_range([-800,850],np.r_[half.ravel(),np.linalg.norm(half,axis=1)]),
                velocity=extend_range([0,740],np.r_[series['V'][:,0],series['Va']]),
                beta=extend_range([.01,120],series['beta'],True),
                density=extend_range([1000,6500],series['ne']),
                longitude=extend_range([144,174],series['longitude']),
                advection=extend_range([2.8,30],series['tau'],True),
                radius=extend_range([11.45,13.25],series['R']),
                period=[1,max(5500,window_seconds*.4)],wavelet_color_max=90000.)
    result['wind_color'][0]=max(0,result['wind_color'][0])
    return result


def update_spectral_limits(limits,payload):
    spectrum=payload['spectrum']
    if spectrum is not None:
        f,p=spectrum['f'],spectrum['p']
        good=(f>=limits['frequency'][0])&(f<=limits['frequency'][1])
        reliable=good&(f>=spectrum['stats']['coi50_grid_cutoff_hz'])
        fft_visible=(spectrum['ff']>=limits['frequency'][0])&(spectrum['ff']<=limits['frequency'][1])
        values=np.r_[spectrum['pf'][fft_visible],p[good],100*f[reliable]*p[reliable]]
        limits['spectrum']=extend_range(limits['spectrum'],values,True)
    wl=payload['wavelet']
    if wl is not None:
        displayed=(wl['period']>=1)&(wl['period']<=limits['period'][1])
        limits['wavelet_color_max']=max(limits['wavelet_color_max'],float(np.nanmax(wl['power_nT2'][displayed])))


def freeze_ticks(limits):
    def ticks(bounds,n=4):
        return [float(x) for x in MaxNLocator(n).tick_values(*bounds) if bounds[0]<=x<=bounds[1]]
    for key in ['magnetic','velocity','density','longitude','radius']:
        limits[key+'_ticks']=ticks(limits[key])
    for key in ['spectrum','beta','advection','period']:
        lo,hi=limits[key]
        powers=list(range(math.ceil(math.log10(lo)),math.floor(math.log10(hi))+1))
        stride=max(1,math.ceil(len(powers)/6))
        limits[key+'_ticks']=[10.**p for p in powers[::stride]]
    limits['advection_ticks']=[v for p in range(-3,6) for v in [1*10.**p,2*10.**p,3*10.**p,5*10.**p]
                                if limits['advection'][0]<=v<=limits['advection'][1]]
    limits['trajectory_xticks']=ticks(limits['trajectory_x'],6)
    limits['trajectory_yticks']=ticks(limits['trajectory_y'],6)
    limits['wind_ticks']=ticks(limits['wind_color'],5)
    limits['wavelet_ticks']=ticks([0,limits['wavelet_color_max']],4)
    return limits


def resolve_encoder():
    encoder=shutil.which('ffmpeg')
    if not encoder:
        try:
            import imageio_ffmpeg
            encoder=imageio_ffmpeg.get_ffmpeg_exe()
        except (ImportError,RuntimeError) as error:
            raise RuntimeError('FFmpeg is required. Install requirements.txt or put ffmpeg on PATH.') from error
    subprocess.run([encoder,'-version'],check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    return encoder


def encode(encoder,frames_dir,count,destination,analysis_fps,output_fps):
    temporary=destination.with_suffix('.partial.mp4')
    command=[encoder,'-hide_banner','-loglevel','error','-y','-framerate',str(analysis_fps),
             '-i',str(frames_dir/'frame_%05d.png'),'-frames:v',str(count*output_fps//analysis_fps),
             '-vf',f'fps={output_fps}','-c:v','libx264','-preset','medium','-crf','18',
             '-threads','4','-pix_fmt','yuv420p','-an','-movflags','+faststart',str(temporary)]
    process=subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    if process.returncode:
        raise RuntimeError('FFmpeg encoding failed: '+process.stderr[-4000:])
    verification=verify_video(encoder,temporary,count*output_fps//analysis_fps,count/analysis_fps,output_fps)
    temporary.replace(destination)
    return command,verification


def verify_video(encoder,path,expected_frames,expected_duration,fps):
    process=subprocess.run([encoder,'-hide_banner','-v','info','-i',str(path),'-map','0:v:0','-an',
                            '-progress','pipe:1','-f','null','-'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    if process.returncode: raise RuntimeError('Video decode failed: '+process.stderr[-2000:])
    frames=[int(x) for x in re.findall(r'^frame=(\d+)',process.stdout,re.M)]
    durations=[int(x)/1e6 for x in re.findall(r'^out_time_us=(\d+)',process.stdout,re.M)]
    stream=re.search(r'Video: h264[^\n]+',process.stderr)
    line=stream.group(0) if stream else ''
    if not frames or frames[-1]!=expected_frames or not durations or abs(durations[-1]-expected_duration)>1/fps+.01:
        raise RuntimeError(f'Encoded video timing mismatch: frames={frames[-1:]}, seconds={durations[-1:]}')
    if '2800x2016' not in line or 'yuv420p' not in line or f'{fps} fps' not in line:
        raise RuntimeError('Unexpected encoded video format: '+line)
    if re.search(r'Stream[^\n]+Audio:',process.stderr): raise RuntimeError('Unexpected audio stream.')
    return dict(decoded_frames=frames[-1],duration_seconds=durations[-1],width=2800,height=2016,
                codec='h264',pixel_format='yuv420p',fps=fps,audio=False,full_decode_passed=True)


def find_perihelion(archive,start,end):
    t=np.arange(start,end+np.timedelta64(60,'s'),np.timedelta64(60,'s'))
    r=np.linalg.norm(archive.positions(t),axis=1); index=int(np.argmin(r))
    if index in (0,len(t)-1):
        raise ValueError('No interior perihelion minimum in the requested center interval; supply a timestamp or omit the marker.')
    origin=t[index]
    objective=lambda sec:float(np.linalg.norm(archive.positions(np.array([origin+np.timedelta64(round(sec*1000),'ms')]))[0]))
    fit=minimize_scalar(objective,bounds=(-60,60),method='bounded',options={'xatol':.05})
    return origin+np.timedelta64(round(fit.x*1000),'ms')


def generate_video(start,end,*,window_hours=4,step_minutes=5,analysis_fps=5,output_fps=30,
                   output_dir=None,data_dir=None,offline=False,context_padding_hours=None,
                   trajectory_padding_hours=12,beta_convention='cdf',label='PSP',
                   perihelion_time=None,pilot_centers=None,pilot_only=False,workers=2,
                   renderer='persistent',legacy_cache_snapshot=None,
                   spectrogram_color_scale='dynamic',spectrogram_percentile=99.5,
                   magnetic_product='full'):
    """Generate an H.264 video for inclusive analysis-window center times.

    Defaults: four-hour windows, five-minute steps, eight-hour scrolling context,
    fixed trajectory padded 12 h around the first/last centers, 2800x2016 pixels.
    Encoded frames repeat exactly; output_fps must be a multiple of analysis_fps.
    perihelion_time accepts a UTC time, 'auto' (interior SPICE radius minimum), or
    None. No encounter-specific dates are hardcoded. pilot_only renders and encodes
    selected checkpoints with provisional spectral scales; the full run freezes
    scales after scanning every window. Caches are shared between pilot/full runs.
    """
    render_settings=color_settings(spectrogram_color_scale,spectrogram_percentile)
    centers=schedule(start,end,step_minutes)
    if renderer not in ('persistent','original'):
        raise ValueError("renderer must be 'persistent' or 'original'.")
    if not isinstance(workers,int) or workers<1:
        raise ValueError('workers must be a positive integer.')
    if any(not isinstance(x,int) or x<=0 for x in [analysis_fps,output_fps]) or output_fps%analysis_fps:
        raise ValueError('Frame rates must be positive integers with output_fps divisible by analysis_fps.')
    seconds=float(window_hours)*3600
    if not math.isfinite(seconds) or seconds<300 or seconds%10:
        raise ValueError('window_hours must describe at least five minutes and a multiple of ten seconds.')
    if not math.isfinite(float(trajectory_padding_hours)) or trajectory_padding_hours<window_hours/2:
        raise ValueError('Trajectory padding must cover at least half the analysis window.')
    half=np.timedelta64(int(seconds/2),'s')
    slug=str(centers[0].astype('datetime64[s]')).replace(':','').replace('-','')+'_'+str(centers[-1].astype('datetime64[s]')).replace(':','').replace('-','')
    destination=Path(output_dir).resolve() if output_dir else PROJECT/'output'/(slug+'_video')
    pad=int(math.ceil(float(trajectory_padding_hours)*3600))
    tr0,tr1=centers[0]-np.timedelta64(pad,'s'),centers[-1]+np.timedelta64(pad,'s')
    reference=tr0.astype('datetime64[D]')+np.timedelta64(int(math.ceil(float((tr0-tr0.astype('datetime64[D]'))/np.timedelta64(1,'h'))/8))*8,'h')
    configs=[replace(make_config(c-half,c+half,output_dir=destination,data_dir=data_dir,
                    context_padding_hours=context_padding_hours,trajectory_padding_hours=0,formats=('png',),
                    offline=offline,beta_convention=beta_convention,paper_limits=True,label=label,
                    magnetic_product=magnetic_product),
                    trajectory_start_override=tr0,trajectory_end_override=tr1,reference_override=reference) for c in centers]
    aggregate=replace(configs[0],end=configs[-1].end)
    encoder=resolve_encoder()
    with _RUN_LOCK,plt.rc_context():
        archive=Archive(aggregate)
        persistent=None
        try:
            began=time.monotonic()
            print(f'Preflight: {len(centers)} windows; {centers[0]} to {centers[-1]} UTC',flush=True)
            raw=archive.load(); archive.prepare_kernels()
            peri=find_perihelion(archive,centers[0],centers[-1]) if isinstance(perihelion_time,str) and perihelion_time=='auto' else (utc(perihelion_time) if perihelion_time is not None else None)
            if peri is not None and not tr0<=peri<=tr1: raise ValueError('Perihelion marker is outside the trajectory overview.')
            trajectory,trmeta=compute_trajectory(raw,aggregate,archive,export=False)
            global_series,global_half,global_meta=load_series(raw,aggregate,archive,export=False,strict=False)
            positions=PositionLookup(global_series['t'],archive.positions(global_series['t']))
            limits=initial_limits(trajectory,global_series,global_half,seconds)
            sources=list(archive.sources.values())
            versions={p:importlib.metadata.version(p) for p in ['numpy','scipy','matplotlib','pycwt','cdflib','spiceypy']}
            settings=dict(center_start_utc=str(centers[0]),center_end_utc=str(centers[-1]),window_hours=window_hours,
                          step_minutes=step_minutes,analysis_fps=analysis_fps,output_fps=output_fps,frame_count=len(centers),
                          context_padding_hours=configs[0].context_padding_seconds/3600,
                          trajectory_start_utc=str(tr0),trajectory_end_utc=str(tr1),
                          label=label,beta_convention=beta_convention,perihelion_time_utc=str(peri) if peri is not None else None,
                          versions=versions,size=[2800,2016],magnetic_product=magnetic_product,
                          magnetic_product_selected=archive.magnetic_metadata['product'],
                          spectral_preprocessing=PREPROCESSING)
            code={p.name:file_hash(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
            identity=science_identity(settings,sources)
            key=digest(identity)
            cache=PROJECT/'work'/'video_cache'/key[:24]
            donors=find_compatible_caches(cache.parent,identity,aggregate.data_dir,legacy_cache_snapshot)
            cache.mkdir(parents=True,exist_ok=True); destination.mkdir(parents=True,exist_ok=True)
            write_json(cache/'settings.json',dict(settings=settings,sources=sources,code=code,key=key,science_identity=identity))
            write_json(cache/'migration_provenance.json',dict(science_identity=identity,
                verified_donors=[dict(directory=str(p),key=k) for p,k in donors],
                legacy_snapshot=str(legacy_cache_snapshot) if legacy_cache_snapshot else None))
            checkpoints={0,len(centers)-1,len(centers)//2}
            if pilot_centers:
                for point in pilot_centers:
                    match=np.flatnonzero(centers==utc(point))
                    if not len(match): raise ValueError('Each pilot center must occur on the requested frame grid.')
                    checkpoints.add(int(match[0]))
            indices=sorted(checkpoints) if pilot_only else list(range(len(centers)))
            rows_by_index={}; cached_count=0
            def get_calculation(index):
                path=cache/f'calculation_{index:05d}.npz'
                payload=load_calculation(path,key)
                if payload is None:
                    payload=import_calculation(donors,index,cache,key,load_calculation,write_json)
                reused=payload is not None
                if payload is None:
                    payload=calculate_frame(raw,configs[index],positions)
                    save_calculation(path,payload,key)
                return index,payload,reused
            with ThreadPoolExecutor(max_workers=workers) as pool:
                todo=iter(indices)
                pending={pool.submit(get_calculation,index) for index in [next(todo,None) for _ in range(workers)] if index is not None}
                while pending:
                    done,pending=wait(pending,return_when=FIRST_COMPLETED)
                    for future in done:
                        index,payload,reused=future.result(); cached_count+=int(reused)
                        update_spectral_limits(limits,payload)
                        rows_by_index[index]=dict(frame_index=index,**payload['metrics'])
                        complete=len(rows_by_index)
                        if complete%10==0 or complete in (1,len(indices)):
                            print(f'Calculated {complete}/{len(indices)} windows ({cached_count} reused); elapsed {time.monotonic()-began:.1f}s',flush=True)
                        following=next(todo,None)
                        if following is not None: pending.add(pool.submit(get_calculation,following))
            rows=[rows_by_index[index] for index in indices]
            limits=freeze_ticks(limits)
            style_key=digest(dict(calculations=key,limits=limits,pilot=pilot_only,frame_indices=indices,render_settings=render_settings,
                                 code=code,renderer=renderer,size=settings['size'],
                                 perihelion_time=settings['perihelion_time_utc'],matplotlib=versions['matplotlib']))
            if renderer=='persistent':
                persistent=PersistentRenderer(archive,trajectory,limits,peri,**render_settings)
            frames=cache/('pilot_frames' if pilot_only else 'frames'); frames.mkdir(exist_ok=True)
            axes_reference=None; render_reused=0
            for sequence,(index,row) in enumerate(zip(indices,rows)):
                png=frames/f'frame_{sequence:05d}.png'; record=png.with_suffix('.json')
                info=None
                if png.exists() and record.exists():
                    try:
                        old=json.loads(record.read_text())
                        if old['style_key']==style_key and old['frame_index']==index and old['sha256']==file_hash(png): info=old
                    except (ValueError,KeyError): pass
                if info is None:
                    payload=load_calculation(cache/f'calculation_{index:05d}.npz',key)
                    if payload is None: raise RuntimeError('Calculation cache changed during rendering.')
                    ma='unavailable' if row['median_M_A'] is None else f"{row['median_M_A']:.2f}"
                    fraction='unavailable' if row['fraction_M_A_below_one'] is None else f"{100*row['fraction_M_A_below_one']:.0f}%"
                    subtitle=f'Frame {index+1}/{len(centers)} | Median $M_A$ = {ma} | Valid time $M_A<1$: {fraction}'
                    if persistent is not None:
                        fig=persistent.render(configs[index],payload,subtitle)
                    else:
                        fig=plot_figure(configs[index],archive,payload['series'],payload['half'],payload['meta'],payload['wavelet'],
                                        spectrum=payload['spectrum'],trajectory=trajectory,
                                        video=dict(limits=limits,subtitle=subtitle,perihelion_time=peri,color_settings=render_settings),save=False)
                    temporary=png.with_suffix('.partial.png')
                    png_options={'pil_kwargs':{'compress_level':1}} if persistent is not None else {}
                    fig.savefig(temporary,dpi=2800 / fig.get_figwidth(),facecolor='white',**png_options); atomic_replace(temporary,png)
                    if persistent is None: plt.close(fig)
                    info=dict(style_key=style_key,sha256=file_hash(png),frame_index=index,
                              start_utc=str(configs[index].start),end_utc=str(configs[index].end),axes=payload['meta']['video_axes'],
                              spectrogram_colors=payload['meta']['spectrogram_colors'])
                    write_json(record,info)
                else: render_reused+=1
                axes=invariant_axes(info['axes'])
                if axes_reference is None: axes_reference=axes
                if axes!=axes_reference: raise AssertionError('Axis bounds/ticks changed between video frames.')
                for field in ('vmin','vmax','saturated_fraction'):
                    row['spectrogram_'+field]=info['spectrogram_colors'][field]
                if sequence%10==0 or sequence==len(indices)-1:
                    print(f'Rendered {sequence+1}/{len(indices)} frames ({render_reused} reused); elapsed {time.monotonic()-began:.1f}s',flush=True)
            name='pilot' if pilot_only else 'evolution'
            video_path=destination/f'{name}.mp4'
            print(f'Encoding and decoding {name} video for validation...',flush=True)
            command,verification=encode(encoder,frames,len(indices),video_path,1 if pilot_only else analysis_fps,output_fps)
            representative_index=min(range(len(indices)),key=lambda j:abs(int((centers[indices[j]]-(peri if peri is not None else centers[len(centers)//2]))/np.timedelta64(1,'s'))))
            # Export the representative still in both formats; encoded frames
            # keep their original dimensions and do not each get a PDF.
            from .figure_export import save_figure
            still_index = indices[representative_index]
            payload = load_calculation(cache/f'calculation_{still_index:05d}.npz',key)
            if payload is None:
                raise RuntimeError('Representative calculation cache failed verification.')
            still = plot_figure(configs[still_index],archive,payload['series'],payload['half'],payload['meta'],payload['wavelet'],
                spectrum=payload['spectrum'],trajectory=trajectory,
                video=dict(limits=limits,subtitle='',perihelion_time=peri,color_settings=render_settings),save=False)
            still_files = save_figure(still,destination/name)
            plt.close(still)
            from .synopsis_api import _save_plot_bundle
            _save_plot_bundle(replace(configs[still_index], output_dir=destination), archive, payload, trajectory, name=name+'_plotting_data',
                video=dict(limits=limits, subtitle='', perihelion_time=peri, color_settings=render_settings),
                calculation_identity=identity)
            representative = still_files['png']
            metrics_path=destination/f'{name}_metrics.csv'
            with metrics_path.open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
            manifest=destination/f'{name}_manifest.json'
            write_json(manifest,dict(settings=settings,pilot_only=pilot_only,sources=sources,code_sha256=code,
                                     cache_key=key,cache_directory=str(cache),fixed_limits=limits,fixed_axes=axes_reference,
                                     science_identity=identity,render_style_key=style_key,renderer=renderer,render_settings=render_settings,
                                     preflight=global_meta,trajectory=trmeta,validation=verification,
                                     magnetic_input=archive.magnetic_metadata,
                                     missing_spectrum_frames=sum(not r['spectrum_available'] for r in rows),
                                     missing_scalogram_frames=sum(not r['scalogram_available'] for r in rows),
                                     calculation_cache_hits=cached_count,render_cache_hits=render_reused,
                                     ffmpeg_command=command,video_sha256=file_hash(video_path),elapsed_seconds=time.monotonic()-began,
                                     representative_files={ext:str(path) for ext,path in still_files.items()},
                                     representative_sha256={ext:file_hash(path) for ext,path in still_files.items()},
                                     representative_width_inches=7.2))
            (destination/'README.md').write_text(video_methods(settings,render_settings),encoding='utf8')
            print(f'Completed {video_path} ({verification["duration_seconds"]:.2f} s)',flush=True)
            return VideoResult(video_path,destination,metrics_path,manifest,representative)
        except KeyboardInterrupt:
            if 'cache' in locals():
                write_json(destination/'interruption.json',dict(label=label,cache_directory=str(cache),
                    calculations=len(list(cache.glob('calculation_*.npz'))),
                    images=len(list((cache/'frames').glob('*.png'))),
                    reason='Graceful KeyboardInterrupt; active executor workers drained before cleanup.'))
            raise
        finally:
            if persistent is not None: persistent.close()
            archive.close()


def video_methods(settings,render_settings=None):
    colors=color_settings(**{}) if render_settings is None else render_settings
    coloring=(f"Spectrogram colors use a linear 0-to-{colors['spectrogram_percentile']:g}th-percentile scale per frame, "
              "from finite nonnegative physical powers in the displayed time/period ranges of the full scrolling context, before COI shading. "
              "Higher powers saturate visually; identical colors can represent different powers in different frames. "
              "A zero percentile with positive power uses the positive maximum; entirely zero power uses a 0â€“1 display fallback. "
              if colors['spectrogram_color_scale']=='dynamic' else
              "Spectrogram colors use the previous fixed sequence-wide linear physical-power scale. ")
    coloring+="Power arrays are unchanged, with no temporal smoothing or measurement normalization. Missing spectrograms have no numeric colorbar. Units are nTÂ²; per-frame limits and saturation fractions are recorded in metrics and image metadata."
    return f'''# PSP sliding-window video

The center of each {settings['window_hours']}-hour analysis window advances by {settings['step_minutes']} minutes,
from {settings['center_start_utc']} through {settings['center_end_utc']} UTC (inclusive).
The right column scrolls with the context; trajectory coloring and all measurement, spatial, frequency and period scales remain fixed.
{coloring}
The purple diamond and dotted vertical line mark the supplied/reconstructed perihelion, when enabled.

The subtitle reports median Vr/Va and the fraction of valid five-second samples below one within the selected interval.
This is a local plasma diagnostic, not identification of a global spherical Alfven surface. Radius alone is not used to classify it.

Each FFT and Morlet-6 transform is calculated on its own selected/context window at 0.125-second cadence (8 Hz).
Official full-resolution RTN measurements are regularized within contiguous native runs, filtered with a
centered symmetric Kaiser FIR (3 Hz passband, 3.5 Hz cutoff, 4 Hz stopband, 90 dB design), then sampled
on the exact UTC 8 Hz grid. No filter crosses invalid samples, native gaps, or cadence changes.
Incomplete filter support is discarded; gaps consequently include a short filter-support margin.
Overlapping native-file halos prevent artificial gaps at six-hour and midnight boundaries.
Transforms are evaluated in scale batches using PyCWT with the same Morlet parameters, padding and COI.
One-sided wavelet powers retain the physical 2*dt normalization. Nyquist is 4 Hz; the existing displayed
frequency and period ranges are retained. Power near 3–4 Hz lies in the filter transition band.
The scalogram displays two-second averages of physical f*PSD; the logarithmic rectified spectral curve retains
the author's inferred factor-of-100 display offset. The right spectral axis is normalized to each window's reliable peak.
Overlapping windows are not independent observations. No interpolation is used between analysis images.

QTN density gaps are linearly interpolated between valid observations, following the paper; no extrapolation is used.
Missing magnetic bins suppress the affected spectrum/scalogram and are counted in the metrics CSV.
MAG selection: {settings.get('magnetic_product','reduced')}; effective product: {settings.get('magnetic_product_selected','reduced')}.
Full is the default; auto also requires full-resolution RTN. Reduced MAG cannot support this 8 Hz pipeline.
Full-cadence inputs retain exact component sums/counts and independent raw-magnitude sums/counts
at 0.5 seconds, preserving raw-sample-weighted 5/60-second diagnostics. Native regularization and
post-filter sampling interpolate only within continuous valid runs, never across magnetic gaps.
Source, filtering and cadence changes invalidate scientific caches independently of coloring.
Beta convention: {settings['beta_convention']}; default 'cdf' computes physical proton beta using TEMP=trace(T_tensor)/3 directly. Explicit legacy 'author' divides physical beta by three again.
Cross-helicity uses a ten-minute background and one-minute energy average.
These reconstruction assumptions are documented in docs/METHODS.md at the project root.

The full movie uses {settings['analysis_fps']} analysis images per second, repeated to {settings['output_fps']} encoded fps,
2800x2016 H.264/yuv420p, without audio. A pilot movie, when present, shows selected checkpoints at one image per second
with provisional spectral scales; it is not the continuous full sequence.

The metrics CSV, manifest, source checksums, code hashes, fixed scales, and complete-decoding validation accompany the video.
Calculation and frame caches live under work/video_cache and can resume only when their fingerprints and checksums match.

Figure design/methods: Huang et al. (2024), ApJL 977 L12, DOI 10.3847/2041-8213/ad9271 (CC BY 4.0).
Measurements: PSP FIELDS/SWEAP and NASA. Ephemeris: PSP Mission Operations, NASA SPDF, and NASA/JPL NAIF.
'''


def main():
    parser=argparse.ArgumentParser(description='Animate PSP windows; start/end are inclusive window centers in UTC.')
    parser.add_argument('start'); parser.add_argument('end')
    parser.add_argument('--window-hours',type=float,default=4); parser.add_argument('--step-minutes',type=float,default=5)
    parser.add_argument('--analysis-fps',type=int,default=5); parser.add_argument('--output-fps',type=int,default=30)
    parser.add_argument('--output-dir'); parser.add_argument('--data-dir'); parser.add_argument('--offline',action='store_true')
    parser.add_argument('--context-padding-hours',type=float); parser.add_argument('--trajectory-padding-hours',type=float,default=12)
    parser.add_argument('--beta-convention',choices=['author','cdf'],default='cdf'); parser.add_argument('--label',default='PSP')
    parser.add_argument('--perihelion-time',help="UTC timestamp or 'auto'; omitted by default")
    parser.add_argument('--pilot-only',action='store_true'); parser.add_argument('--pilot-centers',nargs='*')
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--renderer',choices=['persistent','original'],default='persistent')
    parser.add_argument('--legacy-cache-snapshot')
    parser.add_argument('--spectrogram-color-scale',choices=['dynamic','fixed'],default='dynamic')
    parser.add_argument('--spectrogram-percentile',type=float,default=99.5)
    parser.add_argument('--magnetic-product',choices=['auto','reduced','full'],default='full')
    print(generate_video(**vars(parser.parse_args())))


if __name__=='__main__': main()
