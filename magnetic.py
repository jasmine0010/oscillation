"""Full-cadence MAG input and exact, bounded-memory bin sufficient statistics."""
import re
from urllib.error import HTTPError
from urllib.request import urlopen
import numpy as np
import cdflib
from .data import bin_mean
from .resampling import filtered_grid, HALO_SECONDS, PREPROCESSING

MAGNETIC_PRODUCTS=('auto','reduced','full')
WEIGHTS=('mag_sum','mag_count','mag_norm_sum','mag_norm_count')

def quarter_spec(time):
    stamp=str(np.datetime64(time,'h')).replace('-','').replace('T','')
    return (f'https://spdf.gsfc.nasa.gov/pub/data/psp/fields/l2/mag_rtn/{stamp[:4]}/',
            f'psp_fld_l2_mag_rtn_{stamp}_v')

def read_full(archive,time):
    base,stem=quarter_spec(time)
    if archive.cfg.offline and not (archive.cfg.data_dir/(stem+'02.cdf')).exists() and not (archive.cfg.data_dir/'magnetic_audit'/(stem+'02.cdf')).exists():
        cached=list(archive.cfg.data_dir.glob(stem+'*.cdf'))
        if cached:
            name=max((p.name for p in cached),key=lambda n:int(n.rsplit('_v',1)[1][:-4]))
            return cdflib.CDF(archive.fetch(base+name))
    try:return cdflib.CDF(archive.fetch(base+stem+'02.cdf'))
    except HTTPError as error:
        if error.code!=404:raise
    with urlopen(base,timeout=60) as response:listing=response.read().decode()
    names=set(re.findall(re.escape(stem)+r'\d+\.cdf',listing))
    if not names:raise FileNotFoundError(f'No official full-cadence MAG product for {time}: {base}')
    return cdflib.CDF(archive.fetch(base+max(names,key=lambda n:int(n.rsplit('_v',1)[1][:-4]))))

def utc_ticks(cdf,epoch):
    values=cdf.varget(epoch)
    if not len(values):raise ValueError('Empty full-cadence MAG timestamp array.')
    if cdf.varinq(epoch).Data_Type==33:
        indices=np.unique([0,len(values)//2,len(values)-1])
        offsets=cdflib.cdfepoch.to_datetime(values[indices]).astype('int64')-values[indices]
        if np.all(offsets==offsets[0]):return values+offsets[0]
    # Retain the general converter for another epoch type or a leap boundary.
    return cdflib.cdfepoch.to_datetime(values).astype('int64')

def accumulate(ticks,b,start,n):
    """Exact sums/counts at 0.5 s, retaining raw |B| independently of mean B."""
    idx=(ticks-int(start.astype('int64')))//500_000_000
    inside=(idx>=0)&(idx<n)
    b=np.asarray(b,dtype=float)
    good=np.isfinite(b)&(np.abs(b)<=65536)
    sums=np.column_stack([np.bincount(idx[inside&good[:,j]],weights=b[inside&good[:,j],j],minlength=n) for j in range(3)])
    counts=np.column_stack([np.bincount(idx[inside&good[:,j]],minlength=n) for j in range(3)])
    valid=inside&good.all(axis=1)
    norms=np.linalg.norm(b[valid],axis=1)
    return dict(mag_sum=sums,mag_count=counts,
        mag_norm_sum=np.bincount(idx[valid],weights=norms,minlength=n),
        mag_norm_count=np.bincount(idx[valid],minlength=n))

def load_full(archive,begin,end):
    n=int((end-begin)/np.timedelta64(500,'ms'))
    if n<=0 or begin.astype('int64')%500_000_000 or end.astype('int64')%500_000_000:
        raise ValueError('Full-cadence bin bounds must align to half seconds.')
    padded=begin-np.timedelta64(HALO_SECONDS,'s')
    q=padded.astype('datetime64[D]')+np.timedelta64(int((padded-padded.astype('datetime64[D]'))/np.timedelta64(6,'h'))*6,'h')
    total=None;previous=None;files=0;tail_t=np.array([],dtype=np.int64);tail_b=np.empty((0,3))
    spectral_t=np.arange(begin,end,np.timedelta64(125,'ms'))
    spectral_b=np.full((len(spectral_t),3),np.nan)
    while q<end+np.timedelta64(HALO_SECONDS,'s'):
        c=read_full(archive,q);var='psp_fld_l2_mag_RTN'
        ticks=utc_ticks(c,c.varattsget(var)['DEPEND_0'])
        if np.any(np.diff(ticks)<=0) or (previous is not None and ticks[0]<=previous):
            raise ValueError('Overlapping/nonmonotonic full-cadence MAG timestamps.')
        previous=ticks[-1]
        values=c.varget(var)
        parts=accumulate(ticks,values,begin,n)
        if total is None:total=parts
        else:
            for key in WEIGHTS:total[key]+=parts[key]
        inside=(ticks>=(begin-np.timedelta64(HALO_SECONDS,'s')).astype('int64'))&(ticks<(end+np.timedelta64(HALO_SECONDS,'s')).astype('int64'))
        joined_t=np.r_[tail_t,ticks[inside]];joined_b=np.concatenate([tail_b,values[inside]])
        if len(joined_t):
            lo=max(int(begin.astype('int64')),int((joined_t[0]+124_999_999)//125_000_000*125_000_000))
            hi=min(int(end.astype('int64')),int(joined_t[-1]//125_000_000*125_000_000+125_000_000))
            if hi>lo:
                filtered=filtered_grid(joined_t,joined_b,np.datetime64(lo,'ns'),np.datetime64(hi,'ns'))
                index=(lo-int(begin.astype('int64')))//125_000_000
                valid=np.isfinite(filtered).all(axis=1)
                spectral_b[index:index+len(filtered)][valid]=filtered[valid]
            tail=joined_t>=joined_t[-1]-HALO_SECONDS*1_000_000_000
            tail_t=joined_t[tail].copy();tail_b=joined_b[tail].copy()
        files+=1;print(f'Loaded and anti-alias filtered full-cadence MAG block {q}',flush=True)
        q+=np.timedelta64(6,'h')
    total['bt']=begin+np.arange(n)*np.timedelta64(500,'ms')+np.timedelta64(250,'ms')
    total['b']=np.divide(total['mag_sum'],total['mag_count'],out=np.full((n,3),np.nan),where=total['mag_count']>0)
    total.update(spectral_t=spectral_t,spectral_b=spectral_b)
    return total,dict(product='full',blocks=files,bin_seconds=.5,
        spectral_preprocessing=PREPROCESSING,missing_125ms_spectral_samples=int((~np.isfinite(spectral_b).all(axis=1)).sum()),
        aggregation='Raw component sums/counts and independent raw-magnitude sums/counts; no interpolation.',
        missing_half_second_bins=int((~np.isfinite(total['b']).all(axis=1)).sum()))

def magnetic_mean(raw,dt,begin,end,*,magnitude=False):
    if 'mag_sum' not in raw:
        return bin_mean(raw['bt'],np.linalg.norm(raw['b'],axis=1) if magnitude else raw['b'],dt,begin,end)
    if any(int(t.astype('int64'))%500_000_000 for t in (begin,end)) or dt<.5 or dt%.5:
        raise ValueError('Magnetic aggregate bins must align to the 0.5 s input grid.')
    sums=raw['mag_norm_sum'] if magnitude else raw['mag_sum']
    counts=raw['mag_norm_count'] if magnitude else raw['mag_count']
    n=int(np.ceil(float((end-begin)/np.timedelta64(1,'s'))/dt))
    idx=(raw['bt'].astype('int64')-begin.astype('int64'))//round(dt*1e9)
    good=(idx>=0)&(idx<n)
    def aggregate(values):return np.bincount(idx[good],weights=values[good],minlength=n)
    if sums.ndim==2:
        a=np.column_stack([aggregate(v) for v in sums.T]);c=np.column_stack([aggregate(v) for v in counts.T])
    else:a,c=aggregate(sums),aggregate(counts)
    return np.divide(a,c,out=np.full_like(a,np.nan),where=c>0)
