"""Measured-context CWT, averaged only over fixed event-centered coefficients.

This is a new method, with an isolated cache identity. Legacy interval-only
wavelet spectra and video scientific identities are deliberately unchanged.
"""
from pathlib import Path
from dataclasses import replace
import hashlib,json,importlib.metadata
import numpy as np
import pycwt
from .config import utc,PROJECT
from .resampling import SPECTRAL_DT
from .wavelets import cwt_batches
from .spectra import DJ,energy_stats,smooth_fft
from .cache_identity import sha,digest,calculation_methods

METHOD='measured_time_padding_fixed_interval_cwt_v3'
DEFAULT_SUPPORT_PERIOD_S=(0.25,180.)


class InsufficientWaveletCoverage(ValueError):
    pass


def analysis_range(period_range):
    bounds=tuple(float(v) for v in period_range)
    if len(bounds)!=2 or not np.isfinite(bounds).all() or not 2*SPECTRAL_DT<=bounds[0]<bounds[1]:
        raise ValueError('Wavelet analysis periods must be increasing and >=0.25 seconds.')
    return bounds


def required_padding_seconds(period_range):
    """Conservative strict Fourier-period CoI support, rounded up to 10 s.

    This also supports the retained, slightly less restrictive author scale mask.
    Extra one-sample margin avoids accepting an equality on the CoI boundary.
    """
    _,longest=analysis_range(period_range)
    mother=pycwt.Morlet(6)
    return int(np.ceil((longest/(mother.flambda()*mother.coi())+SPECTRAL_DT)/10)*10)


def padded_config(cfg,period_range):
    return replace(cfg,context_padding_seconds=max(cfg.context_padding_seconds,required_padding_seconds(period_range)))


def compute_padded_spectrum(samples,context_start,start,end,period_range,*,cache_dir=None):
    """Strict gap preservation; no shifting, interpolation or partial averaging."""
    bounds=analysis_range(period_range)
    cs,start,end=utc(context_start),utc(start),utc(end)
    x=np.asarray(samples)
    if x.ndim!=2 or x.shape[1]!=3 or len(x)%16:
        raise ValueError('Padded input must have three components and whole two-second blocks at 8 Hz.')
    offsets=[(t-cs)/np.timedelta64(125,'ms') for t in (start,end)]
    if any(not float(v).is_integer() for v in offsets):raise ValueError('Event boundaries must align with measured 8 Hz samples.')
    a,b=map(int,offsets)
    if not 0<=a<b<=len(x):raise InsufficientWaveletCoverage('Identified interval is not fully covered by padded magnetic input.')
    if not np.isfinite(x).all():
        n=int((~np.isfinite(x).all(axis=1)).sum())
        raise InsufficientWaveletCoverage(f'Padded wavelet input contains {n} missing/invalid magnetic samples; no interpolation or boundary shift is allowed.')
    ce=cs+np.timedelta64(len(x)*125,'ms')
    padding=required_padding_seconds(bounds)
    if min(float((start-cs)/np.timedelta64(1,'s')),float((ce-end)/np.timedelta64(1,'s')))<padding:
        raise InsufficientWaveletCoverage(f'Insufficient measured context: require at least {padding} seconds on each side for {bounds} s analysis periods.')
    identity=dict(method=METHOD,period_range_s=list(bounds),context_start=str(cs),context_end=str(ce),
        event_start=str(start),event_end=str(end),samples_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
        dt=SPECTRAL_DT,dj=DJ,coi_average='author_scale',padding_support='strict_fourier_period',
        event_samples_sha256=hashlib.sha256(x[a:b].tobytes()).hexdigest(),
        sample_dtype=x.dtype.str,methods=calculation_methods(),implementation_sha256=sha(Path(__file__)),
        versions={n:importlib.metadata.version(n) for n in ('numpy','scipy','pycwt')})
    key=digest(identity);root=Path(cache_dir) if cache_dir else PROJECT/'work/two_minute_detection/padded_wavelets'
    root.mkdir(parents=True,exist_ok=True);path=root/(key+'.npz');receipt=path.with_suffix('.json')
    result=None
    if path.exists() and receipt.exists():
        saved=json.loads(receipt.read_text())
        if saved.get('identity')==identity and saved.get('key')==key and sha(path)==saved.get('sha256'):
            with np.load(path,allow_pickle=False) as arrays:result=dict(arrays)
            if energy_stats(result['f'],result['p'],result['coverage'])!=saved['stats']:
                raise ValueError('Padded wavelet cache statistics do not match its numerical arrays.')
    if result is None:
        event=x[a:b]
        ff=np.fft.rfftfreq(len(event),SPECTRAL_DT)
        pf=np.sum(np.abs(np.fft.rfft(event,axis=0))**2,axis=1)*2*SPECTRAL_DT/len(event)
        fs,ps=smooth_fft(ff,pf)
        # Retain exactly the unpadded event's scale grid. The support range
        # controls measured TIME padding, never a frequency-band truncation.
        mother=pycwt.Morlet(6)
        scale_count=int(np.round(np.log2((b-a)*SPECTRAL_DT/(2*SPECTRAL_DT/mother.flambda()))/DJ))+1
        total=None;strict_total=None;display=None
        for component in x.T:
            values=[];strict_values=[];grids=[];powers=[];display_f=[];cover=[];strict_cover=[];offset=0
            for w,scales,f,coi in cwt_batches(component,SPECTRAL_DT,DJ):
                squared=np.abs(w)**2
                powers.append((squared*(2*SPECTRAL_DT)*f[:,None]).reshape(len(f),-1,16).mean(axis=2))
                display_f.append(f)
                required=(1/f>=bounds[0]*(1-1e-12))&(1/f<=bounds[1]*(1+1e-12))
                if np.any(required) and not (coi[None,a:b]>1/f[required,None]).all():
                    raise InsufficientWaveletCoverage('Actual transform CoI lacks requested period support inside the identified interval.')
                use=np.arange(offset,offset+len(f))<scale_count
                offset+=len(f)
                if not use.any():continue
                valid=coi[None,a:b]>scales[use,None]
                strict=coi[None,a:b]>(1/f[use,None])
                counts=valid.sum(axis=1);strict_counts=strict.sum(axis=1)
                values.append(np.divide((squared[use,a:b]*valid).sum(axis=1),counts,
                    out=np.full(use.sum(),np.nan),where=counts>0)*2*SPECTRAL_DT)
                strict_values.append(np.divide((squared[use,a:b]*strict).sum(axis=1),strict_counts,
                    out=np.full(use.sum(),np.nan),where=strict_counts>0)*2*SPECTRAL_DT)
                grids.append(f[use]);cover.append(valid.mean(axis=1));strict_cover.append(strict.mean(axis=1))
            if not values:raise ValueError('Analysis range contains no available wavelet scales.')
            p=np.concatenate(values);q=np.concatenate(powers)
            total=p if total is None else total+p
            sp=np.concatenate(strict_values)
            strict_total=sp if strict_total is None else strict_total+sp
            display=q if display is None else display+q
        result=dict(ff=ff,pf=pf,fs=fs,ps=ps,f=np.concatenate(grids),p=total,
            coverage=np.concatenate(cover),strict_p=strict_total,strict_coverage=np.concatenate(strict_cover),
            display_period=1/np.concatenate(display_f),power_nT2=display.astype('float32'),
            actual_coi_period_s=coi.reshape(-1,16).min(axis=1))
        stats=energy_stats(result['f'],result['p'],result['coverage'])
        temporary=path.with_suffix('.partial.npz');np.savez_compressed(temporary,**result);temporary.replace(path)
        record=dict(key=key,identity=identity,sha256=sha(path),stats=stats)
        temp=receipt.with_suffix('.json.partial');temp.write_text(json.dumps(record,indent=2),encoding='utf8');temp.replace(receipt)
    stats=energy_stats(result['f'],result['p'],result['coverage'])
    meta=dict(method=METHOD,event_start_utc=str(start),event_end_utc_exclusive=str(end),
        transform_start_utc=str(cs),transform_end_utc_exclusive=str(ce),analysis_period_range_s=list(bounds),
        included_grid_period_range_s=[float(1/result['f'].max()),float(1/result['f'].min())],
        required_padding_seconds=padding,selected_samples=b-a,transform_samples=len(x),
        all_selected_coefficients_supported_in_requested_range=True,fft_window='identified_interval_only',
        spectral_grid='unchanged event-length Morlet scale grid; support range does not truncate PSD',
        spectral_coverage='author scale mask evaluated over event-centered coefficients; energy_stats retains >=50% coverage',
        wavelet_average='only coefficient centers inside [event_start,event_end)',
        coi_plot='actual padded-transform Fourier-period CoI; minimum within each 2 s display block',
        cache=str(path),cache_sha256=sha(path),cache_key=key,identity=identity)
    day=cs.astype('datetime64[D]').astype('datetime64[ns]')
    wave=dict(hours=(cs-day)/np.timedelta64(1,'h')+(np.arange(len(x)//16)*2+1)/3600,
        period=result['display_period'],power_nT2=result['power_nT2'],
        actual_coi_period_s=result['actual_coi_period_s'],analysis_period_range_s=list(bounds))
    return dict(**result,stats=stats,meta=meta,wavelet=wave)


def export_padded_spectrum(result,cfg):
    """Keep standard export names and physical FFT/WL columns for plotting."""
    root=cfg.output_dir;root.mkdir(parents=True,exist_ok=True)
    f,p,coverage=result['f'],result['p'],result['coverage'];stats=result['stats']
    (root/'provenance.json').write_text(json.dumps(dict(results=stats,method=result['meta']),indent=2),encoding='utf8')
    np.savetxt(root/'spectrum_wavelet.csv',np.column_stack([f,p,f*p,100*f*p,f*p/stats['peak_rectified_power_nT2'],coverage,result['strict_p']]),delimiter=',',
        header='frequency_Hz,PSD_WL_nT2_per_Hz,f_PSD_WL_nT2,log_display_100_times_f_PSD,linear_display_normalized,valid_fraction_author_convention,PSD_WL_strict_period_CoI',comments='')
    np.savetxt(root/'spectrum_fft.csv',np.column_stack([result['ff'][1:],result['pf'][1:]]),delimiter=',',header='frequency_Hz,PSD_FFT_nT2_per_Hz',comments='')
    np.savetxt(root/'spectrum_fft_smoothed.csv',np.column_stack([result['fs'],result['ps']]),delimiter=',',header='mean_frequency_Hz,PSD_FFT_smoothed_nT2_per_Hz',comments='')
