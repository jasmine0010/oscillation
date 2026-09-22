"""Best-effort reproducible Figure 5 survey from Huang et al. (2024)."""
from dataclasses import dataclass, asdict
from pathlib import Path
from datetime import datetime, timezone
import argparse, csv, hashlib, importlib.metadata, inspect, json, math
import numpy as np
import cdflib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter
import pycwt
from pycwt.helpers import fft, fft_kwargs
from scipy.ndimage import uniform_filter1d
from scipy.integrate import cumulative_trapezoid
from urllib.error import HTTPError

from .cache_identity import sha
from .config import PROJECT, utc, make_config
from .data import Archive, R_SUN_KM
from .video import find_perihelion
from .spectra import wavelet_psd, energy_stats
from .wavelets import cwt_batches
from .detection.core import runs

METHOD = 'huang_figure5_streaming_window_local_coi_v1'
RENDER_METHOD = 'huang_figure5_published_style_v4'
LEGACY_COMPLETE_IMPLEMENTATION_SHA256 = 'facaad5d805ae38c813e44043b628d452f513ac416cd588e2a97583be4cc7acb'
LEGACY_CALCULATION_IDENTITIES = {
    'b32d44f10ebed3d815d482c63facd41e75dcf08f13f4614b084453f82f4599e1',
}
RADIAL_BIN_CENTERS = np.array([12.3,14.0,16.0,18.3,21.0,24.0,27.5,31.3,35.9,41.0,47.0,53.7,61.5,70.2])
ADVECTION_BIN_CENTERS = np.array([5.94,6.92,8.03,9.35,10.86,12.65,14.69,17.11,19.87,23.14,26.88,31.30,36.46,42.34,49.31])
ENCOUNTER_DATES = dict(zip(range(1, 20), (
    '2018-11-06','2019-04-04','2019-09-01','2020-01-29','2020-06-07',
    '2020-09-27','2021-01-17','2021-04-29','2021-08-09','2021-11-21',
    '2022-02-25','2022-06-01','2022-09-06','2022-12-11','2023-03-17',
    '2023-06-22','2023-09-27','2023-12-29','2024-03-30')))
CORONAL_HOLE_INTERVALS = {
    'E10': dict(start='2021-11-17T00:00:00',end='2021-11-21T00:00:00',
        color='#1f77b4',certainty='inferred',
        basis='Badman et al. (2023) identifies the November 17-20 inbound fast wind as one coronal-hole source.'),
    'E12': dict(start='2022-05-26T02:15:00',end='2022-06-01T21:45:00',
        color='#ff7f0e',certainty='published',
        basis='Huang et al. (2024, 3-minute study) publishes these inbound E12 limits.'),
}
UNCERTAINTIES = [
    'The paper reports 26,625 initial windows, whereas literal +/-7 days, 4 h windows and 15 min steps yield 25,251 possible windows.',
    'Exact source-product versions and quality masks used by the authors are unpublished.',
    'The paper does not define delta(t_adv)/mean(t_adv); this implementation uses the within-window standard deviation divided by the absolute mean.',
    'The exact cross-helicity detrending, averaging and per-window reduction are unpublished; this implementation uses centered 1 h backgrounds, 60 s Elsasser-energy smoothing and the mean sigma_c in each window.',
    'QTN coverage is measured on a 1 minute grid before interpolation, with a bin covered when it contains a valid quality-filtered QTN sample.',
    'Published bin edges and whether means/errors were evaluated in linear or log space are unpublished; raster-inferred fixed geometric bin centers and log-space mean +/- one sample standard deviation are used.',
    'The E12 coronal-hole limits are published elsewhere by Huang et al.; the Letter does not print E10 endpoints, so E10 uses 2021-11-17 through 2021-11-20 based on Badman et al. (2023) and is labeled inferred in provenance.',
    'An unavailable daily MAG, SPAN or QTN product is retained as an explicit gap; only windows requiring that measurement are excluded.',
    'A continuous transform is streamed once per valid magnetic segment; each 4 h window applies its own scale-dependent CoI support. Representative windows are checked against independent transforms.',
]


@dataclass(frozen=True)
class Figure5Config:
    encounters: tuple = tuple(range(1, 20))
    days_each_side: float = 7.0
    window_hours: float = 4.0
    step_minutes: float = 15.0
    magnetic_dt_seconds: float = 1.0
    dj: float = 1/12
    adv_variability_low: float = .005
    adv_variability_high: float = .2
    sigma_threshold: float = .75
    qtn_coverage_threshold: float = .5
    radial_bins: int = 14
    advection_bins: int = 14

    def validate(self):
        if tuple(self.encounters) != tuple(range(1, 20)):
            raise ValueError('The paper reproduction is E1-E19 inclusive.')
        if (self.window_hours, self.step_minutes) != (4., 15.):
            raise ValueError('Figure 5 requires four-hour windows and 15-minute steps.')
        if self.magnetic_dt_seconds != 1.:
            raise ValueError('The dedicated survey cadence is fixed at one second.')


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.partial')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf8')
    temp.replace(path)


def file_identity(paths):
    return [dict(file=Path(p).name, sha256=sha(p)) for p in sorted(map(Path, paths))]


def resolve_figure5_perihelion(number, data, offline):
    """Resolve E1-E19 without changing the E10-E29 video encounter catalog."""
    day=np.datetime64(ENCOUNTER_DATES[number])
    start=day-np.timedelta64(2,'D'); end=day+np.timedelta64(3,'D')
    cfg=make_config(start,end,output_dir=PROJECT/'work/figure5_e1_e19',data_dir=data,
                    context_padding_hours=0,trajectory_padding_hours=0,offline=offline)
    archive=Archive(cfg)
    try:
        archive.prepare_kernels()
        peri=find_perihelion(archive,start,end)
        sources=list(archive.sources.values())
    finally:
        archive.close()
    return peri,sources


def _unavailable(error):
    return isinstance(error,FileNotFoundError) or (isinstance(error,HTTPError) and error.code in (401,403,404))


def _read_day(archive, day, missing):
    """Read one UTC day; unavailable products become documented hard gaps."""
    try:
        mag = archive.daily('mag', day)
    except (FileNotFoundError,HTTPError) as error:
        if not _unavailable(error):raise
        bt=np.empty(0,dtype='datetime64[ns]');b=np.empty((0,3))
        missing.append(dict(product='mag',day_utc=str(day),reason=str(error)))
    else:
        bt = cdflib.cdfepoch.to_datetime(mag.varget('epoch_mag_RTN_4_Sa_per_Cyc')).astype('datetime64[ns]')
        b = mag.varget('psp_fld_l2_mag_RTN_4_Sa_per_Cyc').astype(float)
        b[np.abs(b)>65536] = np.nan
    try:
        spi = archive.daily('spi', day)
    except (FileNotFoundError,HTTPError) as error:
        if not _unavailable(error):raise
        st=np.empty(0,dtype='datetime64[ns]');v=np.empty((0,3));radius=np.empty(0)
        missing.append(dict(product='spi',day_utc=str(day),reason=str(error)))
    else:
        st = cdflib.cdfepoch.to_datetime(spi.varget('Epoch')).astype('datetime64[ns]')
        v = spi.varget('VEL_RTN_SUN').astype(float); v[np.abs(v)>10000] = np.nan
        radius = spi.varget('SUN_DIST').astype(float)/R_SUN_KM
    try:
        qtn = archive.daily('qtn', day)
    except (FileNotFoundError,HTTPError) as error:
        if not _unavailable(error):raise
        qt=np.empty(0,dtype='datetime64[ns]');ne=np.empty(0)
        missing.append(dict(product='qtn',day_utc=str(day),reason=str(error)))
    else:
        qt = cdflib.cdfepoch.to_datetime(qtn.varget('Epoch')).astype('datetime64[ns]')
        ne = qtn.varget('electron_density').astype(float)
        good = np.isfinite(ne)&(ne>=.1)&(ne<=99999.9)
        if 'density_quality_flag' in qtn.cdf_info().zVariables:
            good &= np.isin(qtn.varget('density_quality_flag'), [1,2,4])
        qt,ne=qt[good],ne[good]
    return bt,b,st,v,radius,qt,ne


def _bin(t, values, grid, seconds):
    edges = np.r_[grid.astype('datetime64[ns]').astype('int64'),
                  int((grid[-1]+np.timedelta64(seconds,'s')).astype('datetime64[ns]').astype('int64'))]
    index = np.searchsorted(edges, t.astype('datetime64[ns]').astype('int64'), side='right')-1
    values = np.asarray(values)
    if values.ndim == 2:
        return np.column_stack([_bin(t, values[:,j], grid, seconds) for j in range(values.shape[1])])
    good = (index>=0)&(index<len(grid))&np.isfinite(values)
    count = np.bincount(index[good], minlength=len(grid))
    total = np.bincount(index[good], weights=values[good], minlength=len(grid))
    return np.divide(total,count,out=np.full(len(grid),np.nan),where=count>0)


def _moving_mean(x, samples):
    good = np.isfinite(x)
    total = uniform_filter1d(np.where(good,x,0.), samples, axis=0, mode='constant')
    weight = uniform_filter1d(good.astype(float), samples, axis=0, mode='constant')
    return np.divide(total, weight, out=np.full_like(total,np.nan), where=weight>.5)


def plasma_series(st, velocity, radius, bt, b, qt, ne, start, end):
    step = 60
    grid = np.arange(start, end, np.timedelta64(step,'s'))
    vr = _bin(st, velocity[:,0], grid, step)
    vv = _bin(st, velocity, grid, step)
    rr = _bin(st, radius, grid, step)
    bb = _bin(bt, b, grid, step)
    density = _bin(qt, ne, grid, step)
    qtn_covered = np.isfinite(density)
    known=np.flatnonzero(qtn_covered)
    if len(known)>1:
        density=np.interp(np.arange(len(density)),known,density[known],left=np.nan,right=np.nan)
    adv = np.divide((rr-1)*R_SUN_KM, vr*3600, out=np.full(len(grid),np.nan), where=vr>0)
    # Inferred reconstruction of the unpublished statistical sigma_c settings.
    vb = vv-_moving_mean(vv,60)
    bmean = bb-_moving_mean(bb,60)
    db = bmean*1e-9/np.sqrt(4e-7*np.pi*1.67262192595e-27*density[:,None]*1e6)/1e3
    valid=np.isfinite(vb).all(axis=1)&np.isfinite(db).all(axis=1)
    ep=np.full(len(grid),np.nan);em=np.full(len(grid),np.nan)
    ep[valid]=np.sum((vb[valid]+db[valid])**2,axis=1)
    em[valid]=np.sum((vb[valid]-db[valid])**2,axis=1)
    sigma=np.divide(_moving_mean(ep,1)-_moving_mean(em,1),_moving_mean(ep,1)+_moving_mean(em,1),
                    out=np.full(len(grid),np.nan),where=np.isfinite(ep+em)&((ep+em)>0))
    return dict(times=grid+np.timedelta64(30,'s'), radius=rr, vr=vr, adv=adv,
                sigma=sigma, qtn_covered=qtn_covered)


def window_schedule(start, end, config):
    width=np.timedelta64(round(config.window_hours*3600),'s')
    step=np.timedelta64(round(config.step_minutes*60),'s')
    return np.arange(start, end-width+np.timedelta64(1,'s'), step), width


def _stats(f,p,coverage):
    try:return energy_stats(f,p,coverage)
    except ValueError:return None


def _mean(values):
    values=np.asarray(values,dtype=float)
    finite=values[np.isfinite(values)]
    return None if not len(finite) else float(finite.mean())


def streaming_spectra(samples, starts, search_start, config):
    """Sum a continuous CWT inside each window's own local CoI."""
    dt=config.magnetic_dt_seconds; width=round(config.window_hours*3600/dt)
    offsets=np.rint((starts-search_start)/np.timedelta64(1,'s')/dt).astype(int)
    mother=pycwt.Morlet(6)
    s0=2*dt/mother.flambda()
    target_count=int(np.round(np.log2(width*dt/s0)/config.dj))+1
    target_f=1/(mother.flambda()*(s0*2**(np.arange(target_count)*config.dj)))
    total=np.zeros((target_count,len(starts))); counts=np.zeros((target_count,len(starts)))
    complete=np.isfinite(samples).all(axis=1)
    eligible=np.array([complete[o:o+width].all() for o in offsets])
    for run_start,run_stop in runs(complete):
        if run_stop-run_start<width:continue
        relevant=np.flatnonzero(eligible&(offsets>=run_start)&(offsets+width<=run_stop))
        if not len(relevant):continue
        local_offsets=offsets[relevant]-run_start
        for component in samples[run_start:run_stop].T:
            cursor=0
            for w,scales,f in _survey_cwt_batches(component,dt,config.dj,target_count):
                keep=min(len(scales),target_count-cursor)
                if keep<=0:break
                squared=np.abs(w[:keep])**2
                cumulative=np.pad(np.cumsum(squared,axis=1),((0,0),(1,0)))
                for j,scale in enumerate(scales[:keep]):
                    edge=int(np.floor(scale/(mother.flambda()*mother.coi()*dt)))+1
                    if 2*edge>=width:
                        continue
                    left=local_offsets+edge;right=local_offsets+width-edge
                    count=right-left
                    total[cursor+j,relevant] += cumulative[j,right]-cumulative[j,left]
                    counts[cursor+j,relevant] = count
                cursor += keep
    power=np.divide(total,counts,out=np.full_like(total,np.nan),where=counts>0)*2*dt
    coverage=counts/width
    return target_f,power,coverage


def _survey_cwt_batches(component,dt,dj,count,batch_size=2):
    """PyCWT-equivalent filters generated on demand to bound 14-day memory."""
    mother=pycwt.Morlet(6);s0=2*dt/mother.flambda()
    scales=s0*2**(np.arange(count)*dj);frequencies=1/(mother.flambda()*scales)
    n=(fft_kwargs(component) or {}).get('n',len(component))
    signal_ft=fft.fft(component,**fft_kwargs(component))
    angular=2*np.pi*fft.fftfreq(n,dt)
    for start in range(0,count,batch_size):
        sj=scales[start:start+batch_size,None]
        weights=(sj*angular[1]*n)**.5*np.conjugate(mother.psi_ft(sj*angular))
        w=fft.ifft(signal_ft*weights,axis=1,**fft_kwargs(signal_ft,overwrite_x=True))
        yield w[:,:len(component)],scales[start:start+batch_size],frequencies[start:start+batch_size]


def summarize_windows(starts,width,plasma,f,power,coverage,config):
    rows=[]
    for i,start in enumerate(starts):
        end=start+width
        use=(plasma['times']>=start)&(plasma['times']<end)
        adv=plasma['adv'][use]
        finite_adv=adv[np.isfinite(adv)]
        relative_variability=None
        if len(finite_adv)>1 and finite_adv.mean()!=0:
            candidate=float(finite_adv.std()/abs(finite_adv.mean()))
            relative_variability=candidate if np.isfinite(candidate) else None
        row=dict(start_utc=str(start),end_utc_exclusive=str(end),
                 heliocentric_distance_Rsun=_mean(plasma['radius'][use]),
                 radial_speed_km_s=_mean(plasma['vr'][use]),
                 advection_hours=_mean(adv),
                 advection_relative_variability=relative_variability,
                 sigma_c=_mean(plasma['sigma'][use]),
                 qtn_coverage_fraction=float(np.mean(plasma['qtn_covered'][use])))
        stats=_stats(f,power[:,i],coverage[:,i])
        if stats:row.update(stats)
        rows.append(row)
    return rows


def exact_check(samples, starts, search_start, f, power, coverage, config):
    choices=np.unique(np.linspace(0,len(starts)-1,min(3,len(starts))).round().astype(int))
    results=[]; n=round(config.window_hours*3600/config.magnetic_dt_seconds)
    for index in choices:
        offset=round(float((starts[index]-search_start)/np.timedelta64(1,'s'))/config.magnetic_dt_seconds)
        ef,ep,ec,_,_=wavelet_psd(samples[offset:offset+n],dt=config.magnetic_dt_seconds,dj=config.dj)
        if not np.allclose(ef,f,rtol=1e-12,atol=0):raise ValueError('Independent and streaming frequency grids differ.')
        a=_stats(f,power[:,index],coverage[:,index]); b=_stats(ef,ep,ec)
        results.append(dict(index=int(index),start_utc=str(starts[index]),streaming=a,independent=b,
            midpoint_relative_difference=None if not a or not b else abs(a['midpoint_period_s']/b['midpoint_period_s']-1),
            peak_relative_difference=None if not a or not b else abs(a['peak_period_s']/b['peak_period_s']-1)))
    return results


def encounter(number, config, output, data, offline):
    peri,sources=resolve_figure5_perihelion(number,data,offline)
    start=(peri-np.timedelta64(round(config.days_each_side*86400),'s')).astype('datetime64[m]').astype('datetime64[ns]')
    end=(peri+np.timedelta64(round(config.days_each_side*86400),'s')).astype('datetime64[m]').astype('datetime64[ns]')
    starts,width=window_schedule(start,end,config)
    cfg=make_config(start,end,output_dir=output,data_dir=data,context_padding_hours=0,
                    trajectory_padding_hours=0,offline=offline,magnetic_product='full')
    archive=Archive(cfg)
    arrays=[[] for _ in range(7)]
    missing=[]
    try:
        days=np.arange(start.astype('datetime64[D]'),end.astype('datetime64[D]')+np.timedelta64(1,'D'))
        for day in days:
            values=_read_day(archive,day,missing)
            for target,value in zip(arrays,values):target.append(value)
    finally: archive.close()
    bt,b,st,v,r,qt,ne=[np.concatenate(x) for x in arrays]
    grid=np.arange(start,end,np.timedelta64(1,'s'))
    magnetic=_bin(bt,b,grid,1)
    plasma=plasma_series(st,v,r,bt,b,qt,ne,start,end)
    f,p,c=streaming_spectra(magnetic,starts,start,config)
    rows=summarize_windows(starts,width,plasma,f,p,c,config)
    for row in rows:row['encounter']=f'E{number}'
    checks=exact_check(magnetic,starts,start,f,p,c,config)
    return rows,dict(encounter=f'E{number}',perihelion_utc=str(peri),search_start_utc=str(start),
        search_end_utc_exclusive=str(end),possible_windows=len(starts),sources=list(archive.sources.values()),
        perihelion_sources=sources,
        unavailable_daily_products=missing,streaming_validation=checks,
        missing_magnetic_seconds=int((~np.isfinite(magnetic).all(axis=1)).sum()))


def clean(rows,config):
    spectral=[r for r in rows if 'midpoint_period_s' in r and r['advection_relative_variability'] is not None]
    cleaned=[r for r in spectral if config.adv_variability_low<r['advection_relative_variability']<config.adv_variability_high]
    alfvenic=[r for r in cleaned if r['sigma_c'] is not None and np.isfinite(r['sigma_c']) and abs(r['sigma_c'])>config.sigma_threshold
              and r['qtn_coverage_fraction']>config.qtn_coverage_threshold]
    return spectral,cleaned,alfvenic


def _edges_from_centers(centers):
    logarithms=np.log(np.asarray(centers,dtype=float))
    middle=.5*(logarithms[:-1]+logarithms[1:])
    return np.exp(np.r_[logarithms[0]-(middle[0]-logarithms[0]),middle,
                        logarithms[-1]+(logarithms[-1]-middle[-1])])


def binned(rows,key,centers,minimum_count=1):
    x=np.array([np.nan if r.get(key) is None else r[key] for r in rows],dtype=float)
    y=np.array([r['midpoint_period_s']/60 for r in rows],dtype=float)
    good=np.isfinite(x)&np.isfinite(y)&(x>0)&(y>0);x=x[good];y=y[good]
    if not len(x): return np.empty((0,5))
    centers=np.asarray(centers,dtype=float);edges=_edges_from_centers(centers);result=[]
    for center,lo,hi in zip(centers,edges[:-1],edges[1:]):
        use=(x>=lo)&(x<hi)
        if use.sum()>=minimum_count:
            logs=np.log(y[use]);spread=logs.std(ddof=1) if use.sum()>1 else 0.
            result.append((center,float(np.exp(logs.mean())),float(np.exp(logs.mean()-spread)),
                           float(np.exp(logs.mean()+spread)),int(use.sum())))
    return np.array(result)


def _track_rows(rows,label,intervals=None):
    limits=(intervals or CORONAL_HOLE_INTERVALS)[label]
    start=np.datetime64(limits['start']);end=np.datetime64(limits['end'])
    selected=[]
    for row in rows:
        if row['encounter']!=label:continue
        left=np.datetime64(row['start_utc']);right=np.datetime64(row['end_utc_exclusive'])
        center=left+(right-left)//2
        if start<=center<=end:selected.append(row)
    return sorted(selected,key=lambda row:row['heliocentric_distance_Rsun'])


def plot(rows,alfvenic,config,path,*,track_rows=None,track_intervals=None,
         minimum_bin_count=1):
    text_size=10;title_label_size=11;panel_label_size=14
    style={'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
           'font.size':text_size,'axes.titlesize':text_size,'axes.labelsize':text_size,
           'xtick.labelsize':text_size,'ytick.labelsize':text_size,
           'legend.fontsize':text_size,'axes.linewidth':.65,'axes.edgecolor':'.28',
           'mathtext.fontset':'dejavusans','xtick.major.width':.6,'ytick.major.width':.6,
           'xtick.minor.width':.45,'ytick.minor.width':.45,'savefig.facecolor':'white'}
    intervals=track_intervals or CORONAL_HOLE_INTERVALS
    tracks={label:_track_rows(track_rows if track_rows is not None else rows,label,intervals)
            for label in intervals}
    with plt.rc_context(style):
        fig,axes=plt.subplots(2,2,figsize=(9.16,7.59),sharey=True)
        specs=[(rows,'heliocentric_distance_Rsun','(a)',RADIAL_BIN_CENTERS,False),
               (alfvenic,'heliocentric_distance_Rsun','(b)',RADIAL_BIN_CENTERS,True),
               (rows,'advection_hours','(c)',ADVECTION_BIN_CENTERS,False),
               (alfvenic,'advection_hours','(d)',ADVECTION_BIN_CENTERS,True)]
        for ax,(subset,key,label,centers,show_tracks) in zip(axes.flat,specs):
            x=np.array([np.nan if r.get(key) is None else r[key] for r in subset],dtype=float)
            y=np.array([r['midpoint_period_s']/60 for r in subset],dtype=float)
            ax.scatter(x,y,s=14,facecolors='none',edgecolors=(0,0,0,.15),linewidths=.50,
                       rasterized=True,zorder=1)
            track_handles=[]
            if show_tracks:
                for track_label,track in tracks.items():
                    tx=np.array([r[key] for r in track],dtype=float)
                    ty=np.array([r['midpoint_period_s']/60 for r in track],dtype=float)
                    handle,=ax.plot(tx,ty,'o--',color=intervals[track_label]['color'],
                                    lw=.75,ms=1.35,mew=0,alpha=.9,label=track_label,zorder=2)
                    track_handles.append(handle)
            summary=binned(subset,key,centers,minimum_bin_count)
            mean_handle=None
            if len(summary):
                mean_handle=ax.errorbar(summary[:,0],summary[:,1],
                    yerr=[summary[:,1]-summary[:,2],summary[:,3]-summary[:,1]],
                    fmt='o--',color='#d62728',lw=.85,elinewidth=.85,ms=2.6,
                    capsize=2.6,capthick=.85,label='Binned Mean',zorder=4)
            limit=ax.axhline(13,color='black',ls='-.',lw=.8,label='4Hr-Win Limit: 13 min',zorder=3)
            for value in (3,5):ax.axhline(value,color='.48',ls='--',lw=.7,zorder=0)
            ax.set_xscale('log');ax.set_yscale('log');ax.set_ylim(1,23)
            yticks=[1,2,3,5,10,20]
            ax.yaxis.set_major_locator(FixedLocator(yticks))
            ax.yaxis.set_major_formatter(FixedFormatter(list(map(str,yticks))))
            if key=='heliocentric_distance_Rsun':
                xticks=[10,20,30,40,50,60,70,80];ax.set_xlim(10,80)
            else:
                xticks=[5,6,7,8,9,10,20,30,40,50];ax.set_xlim(5,55)
            ax.xaxis.set_major_locator(FixedLocator(xticks))
            ax.xaxis.set_major_formatter(FixedFormatter(list(map(str,xticks))))
            ax.text(.025,.965,label,transform=ax.transAxes,ha='left',va='top',fontsize=panel_label_size)
            handles=[];labels=[]
            if mean_handle is not None:
                handles.append(Line2D([],[],color='#d62728',ls='--',lw=.85,
                                      marker='o',markersize=2.6))
                labels.append('Binned Mean')
            if show_tracks:
                handles.extend(track_handles);labels.extend(intervals)
            handles.append(limit);labels.append('4Hr-Win Limit: 13 min')
            ax.legend(handles,labels,frameon=False,fontsize=text_size,loc='lower right',
                      handlelength=2.15,borderpad=.25,labelspacing=.32,handletextpad=.6)
            ax.tick_params(which='major',direction='out',length=3,width=.6,labelsize=text_size,
                           colors='.18',labelleft=True,pad=2)
            ax.tick_params(which='minor',direction='out',length=1.7,width=.45,colors='.18')
        axes[0,0].set_title(f'4-Hour Sliding Window, N={len(rows)}',fontsize=title_label_size,pad=3)
        axes[0,1].set_title(r'$|\sigma_c|>0.75$ & $\eta_{QTN}>50\%$, N='+str(len(alfvenic)),fontsize=title_label_size,pad=3)
        axes[0,0].set_ylabel(r'$1/f_{mid}$ [min]',fontsize=title_label_size)
        axes[1,0].set_ylabel(r'$1/f_{mid}$ [min]',fontsize=title_label_size)
        axes[0,0].set_xlabel(r'$R[R_{\odot}]$',fontsize=title_label_size,labelpad=1)
        axes[0,1].set_xlabel(r'$R[R_{\odot}]$',fontsize=title_label_size,labelpad=1)
        axes[1,0].set_xlabel(r'$\tau_{adv}$ [Hr]',fontsize=title_label_size,labelpad=1)
        axes[1,1].set_xlabel(r'$\tau_{adv}$ [Hr]',fontsize=title_label_size,labelpad=1)
        fig.subplots_adjust(left=.062,right=.982,bottom=.064,top=.964,wspace=.10,hspace=.15)
        fig.savefig(path,dpi=200)
        plt.close(fig)


def write_methods(output,manifest):
    counts=manifest['counts'];paper=manifest['paper_counts']
    lines=['# Figure 5 reproduction (E1-E19)','',
        'This is an independent best-effort reconstruction of Huang et al. (2024), Figure 5.',
        'It uses official PSP FIELDS reduced survey MAG, SPAN-i L3 moments, QTN density, and reconstructed SPICE perihelia.', '',
        '## Result counts','',
        f"- Possible scheduled windows: {counts['possible']} (paper initial: {paper['initial']})",
        f"- Windows with spectra: {counts['spectral']}",
        f"- After advection-time variability filter: {counts['cleaned']} (paper: {paper['cleaned']})",
        f"- Alfvénic/QTN subset: {counts['alfvenic']} (paper: {paper['alfvenic']})",'',
        '## Method uncertainties','']
    lines += ['- '+item for item in manifest['uncertainties']]
    lines += ['', '## Highlighted coronal-hole streams','',
        '- E10 is the dashed blue track. Its 2021-11-17 00:00 through 2021-11-21 00:00 UTC limits are inferred from the published November 17-20 source interval because the Letter does not print exact endpoints.',
        '- E12 is the dashed orange track. It uses the published 2022-05-26 02:15 through 2022-06-01 21:45 UTC limits.',
        '- Both tracks use the same cleaned four-hour-window records as the gray population and are ordered by heliocentric distance.',
        '', 'Exact numerical records and source provenance are in manifest.json and the three CSV tables.']
    (output/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


def export_csv(path,rows):
    fields=sorted(set().union(*(r.keys() for r in rows))) if rows else ['encounter']
    with path.open('w',newline='',encoding='utf8') as stream:
        writer=csv.DictWriter(stream,fields);writer.writeheader();writer.writerows(rows)


def _cached_sources_valid(record,data):
    try:
        groups=(record['meta'].get('sources',[]),record['meta'].get('perihelion_sources',[]))
        return all(sha(data/source['file'])==source['sha256'] for group in groups for source in group)
    except (OSError,KeyError,TypeError):
        return False


def calculation_identity():
    """Hash numerical code separately from plotting and export presentation."""
    scientific_functions=(resolve_figure5_perihelion,_unavailable,_read_day,_bin,
        _moving_mean,plasma_series,window_schedule,_stats,_mean,streaming_spectra,
        _survey_cwt_batches,summarize_windows,exact_check,encounter)
    dependencies=('config.py','data.py','video.py','spectra.py','wavelets.py')
    payload={
        'method':METHOD,
        'encounter_dates':ENCOUNTER_DATES,
        'functions':[inspect.getsource(function) for function in scientific_functions],
        'dependencies':{name:sha(Path(__file__).with_name(name)) for name in dependencies},
        'versions':{name:importlib.metadata.version(name) for name in ('numpy','scipy','pycwt','cdflib')},
    }
    encoded=json.dumps(payload,sort_keys=True,separators=(',',':')).encode('utf8')
    return hashlib.sha256(encoded).hexdigest()


def verified_cache_record(saved,serial_config,data):
    """Return a verified cache and migrate the one known compatible legacy build."""
    if not saved.exists():return None
    try:record=json.loads(saved.read_text(encoding='utf8'))
    except (OSError,json.JSONDecodeError):return None
    common=(record.get('config')==serial_config and _cached_sources_valid(record,data))
    current=(common and record.get('method')==METHOD
             and record.get('calculation_identity')==calculation_identity())
    prior_identity=(common and record.get('method')==METHOD
                    and record.get('calculation_identity') in LEGACY_CALCULATION_IDENTITIES)
    legacy=(common and record.get('method')==METHOD
            and record.get('implementation_sha256')==LEGACY_COMPLETE_IMPLEMENTATION_SHA256)
    if not (current or prior_identity or legacy):return None
    if (prior_identity or legacy) and not current:
        migrated=dict(record)
        migrated['calculation_identity']=calculation_identity()
        migrated.pop('implementation_sha256',None)
        write_json(saved,migrated)
        record=migrated
    return record


def write_calculation_cache(saved,serial_config,rows,meta):
    write_json(saved,dict(method=METHOD,config=serial_config,
        calculation_identity=calculation_identity(),rows=rows,meta=meta))


def generate(output_dir=None,data_dir=None,offline=False,resume=True):
    config=Figure5Config();config.validate()
    output=Path(output_dir or PROJECT/'output/figure5_e1_e19').resolve();output.mkdir(parents=True,exist_ok=True)
    data=Path(data_dir or PROJECT/'data').resolve();cache=PROJECT/'work/figure5_e1_e19';cache.mkdir(parents=True,exist_ok=True)
    all_rows=[];encounters=[]
    write_json(output/'run_status.json',dict(status='running'))
    for number in config.encounters:
        saved=cache/f'e{number:02d}.json'
        try:
            serial_config=json.loads(json.dumps(asdict(config)))
            record=verified_cache_record(saved,serial_config,data) if resume else None
            if record:
                rows=record['rows'];meta=record['meta']
            else:
                print(f'E{number}: Figure 5 statistics',flush=True)
                rows,meta=encounter(number,config,output,data,offline)
                write_calculation_cache(saved,serial_config,rows,meta)
            all_rows.extend(rows);encounters.append(dict(meta,status='complete'))
        except Exception as error:
            encounters.append(dict(encounter=f'E{number}',status='error',error_type=type(error).__name__,reason=str(error)))
            print(f'E{number}: ERROR {type(error).__name__}: {error}',flush=True)
        write_json(output/'progress.json',dict(encounters=encounters))
    spectral,cleaned,alfvenic=clean(all_rows,config)
    export_csv(output/'all_windows.csv',all_rows);export_csv(output/'cleaned_windows.csv',cleaned);export_csv(output/'alfvenic_windows.csv',alfvenic)
    plot(cleaned,alfvenic,config,output/'figure5_reproduction.png')
    manifest=dict(status='complete' if all(r['status']=='complete' for r in encounters) else 'completed_with_errors',
        method=METHOD,calculation_identity=calculation_identity(),render_method=RENDER_METHOD,
        rendering=dict(style='Huang et al. Figure 5',coronal_hole_tracks=CORONAL_HOLE_INTERVALS),
        config=asdict(config),uncertainties=UNCERTAINTIES,encounters=encounters,
        counts=dict(possible=sum(r.get('possible_windows',0) for r in encounters),spectral=len(spectral),cleaned=len(cleaned),alfvenic=len(alfvenic)),
        paper_counts=dict(initial=26625,cleaned=25643,alfvenic=7237),
        source_pdf='Huang_2024_ApJL_977_L12.pdf',generated_utc=datetime.now(timezone.utc).isoformat(),
        versions={n:importlib.metadata.version(n) for n in ('numpy','scipy','pycwt','cdflib','matplotlib')})
    write_methods(output,manifest)
    manifest['outputs']={name:sha(output/name) for name in
        ('all_windows.csv','cleaned_windows.csv','alfvenic_windows.csv','figure5_reproduction.png','README.md')}
    write_json(output/'manifest.json',manifest)
    write_json(output/'run_status.json',dict(status=manifest['status'],manifest='manifest.json'))
    return output


def main(argv=None):
    parser=argparse.ArgumentParser();parser.add_argument('--output-dir');parser.add_argument('--data-dir')
    parser.add_argument('--offline',action='store_true');parser.add_argument('--no-resume',action='store_true')
    args=parser.parse_args(argv);print(generate(args.output_dir,args.data_dir,args.offline,not args.no_resume),flush=True)


if __name__=='__main__':main()
