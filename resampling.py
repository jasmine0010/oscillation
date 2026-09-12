"""Gap-preserving native MAG low-pass filtering and UTC-aligned 8 Hz sampling."""
from functools import lru_cache
import numpy as np
from scipy.signal import firwin, kaiserord, oaconvolve

SPECTRAL_DT = 0.125
HALO_SECONDS = 10
PREPROCESSING = dict(version=1, sample_rate_hz=8, spacing_seconds=SPECTRAL_DT,
    filter='odd symmetric Kaiser-window FIR, centered convolution',
    passband_hz=3.0, stopband_hz=4.0, cutoff_hz=3.5, design_attenuation_db=90,
    native_time_regularization='linear within contiguous valid native runs only',
    output_grid='UTC integer multiples of 125000000 ns; linear sampling after FIR',
    gaps='split at invalid vectors, missing native samples, and cadence changes; discard incomplete FIR support',
    diagnostics='unfiltered raw-sample-weighted means, including independent mean magnitude')

@lru_cache(maxsize=64)
def kernel(cadence_ns):
    fs=1e9/cadence_ns
    if fs<=8:raise ValueError(f'Full MAG sampling rate {fs:g} Hz cannot support 8 Hz anti-aliased output.')
    count,beta=kaiserord(PREPROCESSING['design_attenuation_db'],1/(fs/2))
    count=count if count%2 else count+1
    return firwin(count,3.5,window=('kaiser',beta),fs=fs)

def filtered_grid(ticks,b,begin,end):
    """Filter only complete contiguous runs; never interpolate across a gap.

    Small spacecraft-clock jitter is regularized at native cadence before FIR.
    A >40% adjacent spacing change splits runs (including any missing sample).
    Symmetric FIR support is discarded at run edges rather than padded. Callers
    supply overlapping ten-second halos to avoid artificial CDF boundaries.
    """
    begin=int(np.datetime64(begin,'ns').astype('int64'))
    end=int(np.datetime64(end,'ns').astype('int64'))
    grid=np.arange(begin,end,125_000_000,dtype=np.int64)
    out=np.full((len(grid),3),np.nan)
    ticks=np.asarray(ticks,dtype=np.int64);b=np.asarray(b,dtype=float)
    if len(ticks)<3:return out
    d=np.diff(ticks)
    if np.any(d<=0):raise ValueError('Native MAG epochs must be strictly increasing.')
    good=np.isfinite(b).all(axis=1)&(np.abs(b)<=65536).all(axis=1)
    breaks=~good[:-1]|~good[1:]
    jumps=(d[1:]/d[:-1]>1.4)|(d[1:]/d[:-1]<1/1.4)
    breaks[:-1]|=jumps;breaks[1:]|=jumps
    edges=np.r_[0,np.flatnonzero(breaks)+1,len(ticks)]
    for lo,hi in zip(edges[:-1],edges[1:]):
        if hi-lo<3 or not good[lo:hi].all():continue
        times=ticks[lo:hi];cadence=int(np.median(np.diff(times)))
        if np.max(np.abs(np.diff(times)/cadence-1))>.1:
            raise ValueError('Unresolved irregular native MAG cadence; refusing to bridge samples.')
        h=kernel(cadence);radius=(len(h)-1)//2
        t=(times-times[0])*1e-9
        uniform=np.arange(int(np.floor((times[-1]-times[0])/cadence))+1)*cadence*1e-9
        if len(uniform)<len(h):continue
        target=(grid-times[0])*1e-9
        inside=(target>=uniform[radius])&(target<=uniform[-radius-1])
        if not inside.any():continue
        valid_time=uniform[radius:-radius]
        for j in range(3):
            native=np.interp(uniform,t,b[lo:hi,j])
            filtered=oaconvolve(native,h,mode='valid')
            out[inside,j]=np.interp(target[inside],valid_time,filtered)
    return out

def spectral_samples(raw,begin,end):
    """Extract an exact 8 Hz slice; no fallback to reduced or bin-mean data."""
    if 'spectral_t' not in raw or 'spectral_b' not in raw:
        raise ValueError('8 Hz spectra require full-resolution MAG anti-alias preprocessing.')
    grid=np.arange(begin,end,np.timedelta64(125,'ms')).astype('datetime64[ns]')
    indices=np.searchsorted(raw['spectral_t'],grid)
    out=np.full((len(grid),3),np.nan)
    inside=indices<len(raw['spectral_t'])
    match=np.zeros(len(grid),dtype=bool)
    match[inside]=raw['spectral_t'][indices[inside]]==grid[inside]
    out[match]=raw['spectral_b'][indices[match]]
    return out
