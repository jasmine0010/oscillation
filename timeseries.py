"""Context plasma diagnostics and frequency-rectified trace scalogram."""
import csv
import json
import hashlib
import numpy as np
import pycwt
from scipy.constants import mu_0, proton_mass, elementary_charge
from scipy.ndimage import uniform_filter1d
from .data import bin_mean as _bin_mean, R_SUN_KM
from .magnetic import magnetic_mean
from .resampling import spectral_samples, SPECTRAL_DT
from .wavelets import cwt_batches
DT=5.0

def moving_mean(x, samples):
    """Centered, missing-aware boxcar mean, with shortened windows at edges."""
    good = np.isfinite(x)
    total = uniform_filter1d(np.where(good, x, 0.), samples, axis=0,
                             mode='constant', cval=0.)
    weight = uniform_filter1d(good.astype(float), samples, axis=0,
                              mode='constant', cval=0.)
    return np.divide(total, weight, out=np.full_like(total, np.nan), where=weight>0)



def cross_helicity(raw, start, end, density):
    """Ten-minute background, then a 60-second Elsasser-energy average."""
    pad0, pad1 = start-np.timedelta64(10,'m'), end+np.timedelta64(10,'m')
    bp = magnetic_mean(raw,DT,pad0,pad1)
    vp = _bin_mean(raw['st'],raw['v'],DT,pad0,pad1)
    trim = slice(120, -120)
    db = (bp-moving_mean(bp,120))[trim]*1e-9/np.sqrt(mu_0*proton_mass*density[:,None]*1e6)/1e3
    dv = (vp-moving_mean(vp,120))[trim]
    ep = np.sum((dv+db)**2, axis=1)
    em = np.sum((dv-db)**2, axis=1)
    raw_sigma = (ep-em)/(ep+em)
    epm, emm = moving_mean(ep,12), moving_mean(em,12)
    return (epm-emm)/(epm+emm), raw_sigma


def load_series(raw,cfg,archive,*,export=True,strict=True):
    ROOT, START, END = cfg.output_dir, cfg.context_start, cfg.context_end
    seconds = lambda t: (t-START)/np.timedelta64(1,'s')
    def bin_mean(t,y,dt,begin=START,end=END):
        return _bin_mean(t,y,dt,begin,end)
    bt,b,st,velocity,temp,tensor,sc_velocity,qt,ne = [raw[k] for k in ['bt','b','st','v','temp','tensor','scv','qt','ne']]
    half = spectral_samples(raw,START,END)
    if strict and not np.isfinite(half).all():
        raise ValueError('Context interval has invalid or empty 0.125 s filtered magnetic samples (including incomplete filter support); shorten the context or review data gaps.')
    selected=(st>=START)&(st<END)&np.isfinite(temp)
    if strict and not np.any(selected):
        raise ValueError('No valid SPAN-i temperatures in the context interval.')
    temp_error=np.nanmax(np.abs(temp[selected]-tensor[selected,:3].mean(axis=1))) if np.any(selected) else float('nan')
    t = START+np.arange(int((END-START)/np.timedelta64(1,'s')/DT))*np.timedelta64(5, 's')+np.timedelta64(2500,'ms')
    density = np.interp(seconds(t), seconds(qt), ne, left=np.nan, right=np.nan)
    if strict and not np.isfinite(density).all():
        raise ValueError('Valid QTN data do not bracket the full context interval; reduce context padding. Density is not extrapolated.')
    bv = magnetic_mean(raw,DT,START,END)
    bm = magnetic_mean(raw,DT,START,END,magnitude=True)
    v = bin_mean(st, velocity, DT)
    temperature = bin_mean(st, temp, DT)
    va = bm*1e-9/np.sqrt(mu_0*proton_mass*density*1e6)/1e3
    # TEMP is already tr(T)/3 in this official CDF; do not divide by 3 again.
    beta_physical = 2*mu_0*density*1e6*elementary_charge*temperature/(bm*1e-9)**2
    # Explicit legacy 'author' mode alone reproduces the extra TEMP/3 division.
    # Physical beta uses the scalar CDF temperature directly, including its export.
    beta = beta_physical/3 if cfg.beta_convention=='author' else beta_physical
    xyz = archive.positions(t)
    r = np.linalg.norm(xyz, axis=1)
    lon = np.degrees(np.arctan2(xyz[:,1], xyz[:,0]))%360
    tau = np.divide((r-1)*R_SUN_KM, v[:,0]*3600, out=np.full(len(r),np.nan), where=v[:,0]>0)
    vphi = bin_mean(st, sc_velocity[:,1], DT)
    contamination_period = 3*1700*r/np.abs(vphi)
    sigma, raw_sigma = cross_helicity(raw, START, END, density)
    if strict and not np.isfinite(sigma).any():
        raise ValueError('No valid velocity/magnetic fluctuation pairs for cross-helicity.')
    if np.isfinite(sigma).any():
        assert np.nanmax(np.abs(sigma)) <= 1+1e-12
    series = dict(t=t, B=bv, Bmag=bm, V=v, ne=density, Temp_eV=temperature,
                  Va=va, beta=beta, beta_physical=beta_physical,
                  sigma=sigma, sigma_instantaneous=raw_sigma,
                  R=r, longitude=lon, tau=tau, contamination_period=contamination_period)
    names = ['Br_nT','Bt_nT','Bn_nT','mean_B_nT','Vr_km_s','Vt_km_s','Vn_km_s',
             'ne_QTN_cm3','Tproton_eV','Va_km_s','beta_plotted',
             'beta_author_convention','beta_CDF_temperature','sigma_c_60s_energy',
             'sigma_c_instantaneous','R_Rsun','Carrington_longitude_deg',
             'advection_hours','contamination_period_s']
    matrix = np.column_stack([bv,bm,v,density,temperature,va,beta,beta_physical/3,beta_physical,sigma,raw_sigma,
                              r,lon,tau,contamination_period])
    if export:
        with (ROOT/'timeseries_5s.csv').open('w', newline='') as f:
            writer=csv.writer(f); writer.writerow(['UTC_bin_midpoint',*names])
            writer.writerows([str(ti),*row] for ti,row in zip(t,matrix))
    sel = (t>=cfg.start)&(t<cfg.end)
    meta = dict(context_start_utc=str(START),context_end_utc_exclusive=str(END),
                plasma_cadence_s=DT, wavelet_cadence_s=SPECTRAL_DT,
                cross_helicity_background_s=600,cross_helicity_energy_average_s=60,
                cross_helicity_sign='positive correlation of delta_V and delta_B/sqrt(mu0*rho)',
                cross_helicity_settings_status='10-minute background; 60-second energy average retained',
                temperature_definition='CDF TEMP = trace(T_TENSOR_INST)/3',
                plotted_beta_temperature='TEMP/3' if cfg.beta_convention=='author' else 'TEMP',
                physical_beta_export='beta_CDF_temperature uses TEMP without further division',
                max_temperature_vs_tensor_mean_difference_eV=float(temp_error),
                selected_median_beta=float(np.nanmedian(beta[sel])),
                selected_median_beta_CDF_temperature=float(np.nanmedian(beta_physical[sel])),
                selected_median_cross_helicity=float(np.nanmedian(sigma[sel])),
                missing_5s_velocity_bins=int(np.sum(~np.isfinite(v[:,0]))),
                missing_125ms_magnetic_samples=int(np.sum(~np.isfinite(half).all(axis=1))))
    return series, half, meta


def scalogram(half,cfg,*,cache_enabled=True):
    ROOT = cfg.output_dir
    cache=ROOT/'wavelet_scalogram_2s.npz'
    signature=hashlib.sha256(half.tobytes()+str(cfg.context_start).encode()+b'Morlet6-dj1/12-dt0.125-2dt-normalization').hexdigest()
    if cache_enabled and cache.exists():
        cached=dict(np.load(cache))
        if str(cached.get('input_125ms_sha256','')) == signature:
            return cached
    if cache_enabled:
        print('Computing context scalogram...',flush=True)
    power=None
    for component in half.T:
        chunks=[]
        frequencies=[]
        for w,scales,frequency,coi in cwt_batches(component,SPECTRAL_DT):
            # Physical one-sided rectification includes 2*dt at every cadence.
            p=np.abs(w)**2*(2*SPECTRAL_DT)*frequency[:,None]
            chunks.append(p.reshape(len(frequency),-1,16).mean(axis=2))
            frequencies.append(frequency)
        p=np.concatenate(chunks);frequency=np.concatenate(frequencies)
        power=p if power is None else power+p
    # Only a display reduction, by averaging powers in consecutive 2-second blocks.
    out=dict(hours=cfg.hours(cfg.context_start)+(np.arange(len(half)//16)*2+1)/3600,
             period=1/frequency,power_nT2=power.astype('float32'),
             input_125ms_sha256=np.array(signature))
    if cache_enabled:
        np.savez_compressed(cache,**out)
    return out

