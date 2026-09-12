"""Trace FFT and Morlet spectra, preserving the Huang reproduction conventions."""
import csv
import json
import numpy as np
import pycwt
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator, LogFormatterMathtext, NullFormatter
from scipy.integrate import cumulative_trapezoid
from .data import bin_mean
from .resampling import spectral_samples, SPECTRAL_DT, PREPROCESSING
from .wavelets import cwt_batches
DT = SPECTRAL_DT
DJ = 1/12

def wavelet_psd(x, dt=DT, dj=DJ):
    """Trace PSD, matching the author's public scale > CoI mask convention.

    PyCWT uses zero padding to the next power of two with its scipy backend.
    Mean removal has no effect on nonzero FFT bins; the input is left as measured
    for CWT, matching the author's public routine.
    """
    mother = pycwt.Morlet(6)
    power = None
    strict_power = None
    for component in x.T:
        parts=[]
        for w,scales,f,coi in cwt_batches(component,dt,dj):
            valid = coi[None, :] > scales[:, None]
            strict = coi[None, :] > (1 / f)[:, None]
            counts = valid.sum(axis=1)
            strict_counts = strict.sum(axis=1)
            squared=np.abs(w)**2
            p = np.divide(np.sum(squared * valid, axis=1), counts,
                          out=np.full(len(f), np.nan), where=counts > 0) * 2 * dt
            ps = np.divide(np.sum(squared * strict, axis=1), strict_counts,
                           out=np.full(len(f), np.nan), where=strict_counts > 0) * 2 * dt
            parts.append((f,p,counts,ps,strict_counts))
        f,p,counts,ps,strict_counts=[np.concatenate(a) for a in zip(*parts)]
        power = p if power is None else power + p
        strict_power = ps if strict_power is None else strict_power + ps
    return f, power, counts / len(x), strict_power, strict_counts / len(x)


def energy_stats(f, p, coverage):
    valid = np.isfinite(p) & (coverage >= 0.5)
    if np.sum(valid)<2:
        raise ValueError('Too few reliable wavelet scales for energy statistics.')
    fa, pa = f[valid][::-1], p[valid][::-1]
    cumulative = cumulative_trapezoid(pa, fa, initial=0)
    energy = cumulative[-1]
    if not np.isfinite(energy) or energy<=0:
        raise ValueError('Reliable wavelet spectrum has no positive integrated energy.')
    cumulative /= energy
    # Linear interpolation in frequency of the cumulative trapezoidal integral.
    q25, q75 = np.interp([0.25, 0.75], cumulative, fa)
    peak_index = np.nanargmax(np.where(valid, f * p, np.nan))
    return dict(peak_period_s=float(1 / f[peak_index]),
                peak_frequency_hz=float(f[peak_index]),
                midpoint_period_s=float(1 / np.sqrt(q25 * q75)),
                midpoint_frequency_hz=float(np.sqrt(q25 * q75)),
                q25_hz=float(q25), q75_hz=float(q75),
                coi50_grid_cutoff_hz=float(fa[0]),
                integrated_wavelet_power_nT2=float(energy),
                peak_rectified_power_nT2=float(np.nanmax(np.where(valid, f*p, np.nan))))


def smooth_fft(f, p):
    """Arithmetic averages in forward [f, 2*f) windows, plotted at mean f.

    Reproduces the author's smoothing_function second/third return values.
    Its bisection finds the lower bracketing index, excluded from the mean.
    """
    i = np.arange(len(f))
    end = np.searchsorted(f, 2 * f, side='right') - 1
    good = (2 * f < f[-1]) & (end > i)
    i, end = i[good], end[good]
    fp, pp = np.r_[0, np.cumsum(f)], np.r_[0, np.cumsum(p)]
    return (fp[end] - fp[i]) / (end - i), (pp[end] - pp[i]) / (end - i)


def draw(ff, pf, fs, ps, f, p, stats, fig=None, rect=None, save=True):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12,
                         'mathtext.fontset': 'dejavusans', 'axes.linewidth': .8,
                         'svg.fonttype': 'none', 'pdf.fonttype': 42,
                         'path.simplify': False})
    # Square plotting area, matching the original panel's proportions.
    if fig is None:
        fig = plt.figure(figsize=(6.7, 6.35))
    ax = fig.add_axes(rect if rect is not None else [.145, .12, .75, .79])
    twin = ax.twinx()
    ax.set(xscale='log', yscale='log', xlim=(4.2e-5, 1.6), ylim=(.2, 3e9))
    twin.set_ylim(0, 1)
    ax.axvspan(4.2e-5, stats['coi50_grid_cutoff_hz'], color='0.65', alpha=.10, lw=0)
    ax.axvspan(stats['q25_hz'], stats['q75_hz'], color='C2', alpha=.075, lw=0)
    ax.plot(ff[1:], pf[1:], color='C0', alpha=.62, lw=.65)
    ax.plot(fs, ps, '--', color='C2', alpha=.8, lw=1.3)
    # The published log-log rectified curve is offset by approximately 100.
    # This is a display factor only; the CSV always contains physical f*PSD.
    reliable = f >= stats['coi50_grid_cutoff_hz']
    ax.plot(f[reliable], (100 * f * p)[reliable], '--', color='C1', alpha=.65, lw=1.35)
    ax.plot(f, p, color='C1', alpha=.8, lw=1.15)
    twin.plot(f[reliable], (f * p / stats['peak_rectified_power_nT2'])[reliable], '-.', color='0.45',
              alpha=.8, lw=1.15)
    ax.axvline(stats['midpoint_frequency_hz'], color='r', ls='--', lw=1.25, alpha=.8)
    ax.axvline(stats['peak_frequency_hz'], color='k', ls='--', lw=1.25)
    ax.set_xlabel('Frequency [Hz]', labelpad=1)
    ax.set_ylabel(r'PSD [$nT^2\,\cdot\,Hz^{-1}$]', labelpad=2)
    ax.set_xticks(10.**np.arange(-4, 1))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
    ax.set_yticks(10.**np.arange(1, 10, 2))
    ax.yaxis.set_major_formatter(LogFormatterMathtext())
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=100))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(which='major', length=3, width=.7, pad=2)
    ax.tick_params(which='minor', length=1.6, width=.5)
    twin.set_yticks(np.arange(0, 1.01, .2))
    twin.tick_params(length=3, width=.7, pad=2)
    handles = [Line2D([], [], color='C0', alpha=.65),
               Line2D([], [], color='C2', ls='--', alpha=.8),
               Line2D([], [], color='C1', ls='--', alpha=.65),
               Line2D([], [], color='C1', alpha=.8),
               Line2D([], [], color='r', ls='--', alpha=.8),
               Line2D([], [], color='k', ls='--')]
    labels = [r'$PSD_{FFT}$', r'$PSD_{FFT,\,smoothed}$', r'$f\cdot PSD_{WL}$',
              r'$PSD_{WL}$',
              r'$1/f_{mid} = %d\ s$' % round(stats['midpoint_period_s']),
              r'$1/f_{peak} = %d\ s$' % round(stats['peak_period_s'])]
    ax.legend(handles, labels, loc='lower left', fontsize=9, framealpha=.83,
              edgecolor='.8', borderpad=.4, labelspacing=.3, handlelength=2)
    twin.legend([Patch(facecolor='.65', alpha=.15), Patch(facecolor='C2', alpha=.09),
                 Line2D([], [], color='.45', ls='-.', lw=1.2)],
                [r'$>50\%$ out of COI', r'$25\%-75\%$ Power', r'$P(f)\cdot f$'],
                loc='upper right', fontsize=9, framealpha=.85, edgecolor='.8',
                borderpad=.4, labelspacing=.3, handlelength=2)
    ax.text(.985, .025, '(b)', ha='right', va='bottom', transform=ax.transAxes, fontsize=16)
    # No additional title inside the panel: interval and scaling are documented
    # in METHODS.md to retain the original panel formatting.
    return ax, twin



def compute_spectrum(raw, cfg, *, export=True, samples=None):
    ROOT, START, END = cfg.output_dir, cfg.start, cfg.end
    x = spectral_samples(raw,START,END) if samples is None else samples
    if not np.isfinite(x).all():
        raise ValueError('Selected interval has empty or invalid 0.125 s filtered magnetic samples (including incomplete filter support); review gaps before computing spectra.')
    meta = dict(start_utc=str(START), end_utc_exclusive=str(END), dt_seconds=DT,
                resampled_samples=len(x), empty_bins=0)
    ff = np.fft.rfftfreq(len(x), DT)
    pf = np.sum(np.abs(np.fft.rfft(x, axis=0))**2, axis=1) * 2 * DT / len(x)
    fs, ps = smooth_fft(ff, pf)
    if export:
        print('Computing three-component Morlet spectra...', flush=True)
    f, p, coverage, strict_p, strict_coverage = wavelet_psd(x)
    stats = energy_stats(f, p, coverage)
    # Physically exact endpoint weights for Parseval check (plot follows author).
    check = pf.copy()
    check[[0, -1]] *= .5
    variance_fft = np.sum(check[1:]) * (ff[1] - ff[0])
    variance_time = np.var(x, axis=0).sum()
    assert np.isclose(variance_fft, variance_time, rtol=1e-10)
    checks = dict(parseval_variance_fft_nT2=float(variance_fft),
                  variance_time_nT2=float(variance_time),
                  relative_error=float(abs(variance_fft/variance_time - 1)),
                  strict_fourier_period_coi=energy_stats(f, strict_p, strict_coverage))
    meta.update(method=dict(morlet_omega0=6, dj=DJ, fft_window='boxcar',
                            resampling=PREPROCESSING,
                            coi_mask='pycwt_coi > wavelet_scale',
                            rectified_log_display_factor=100,
                            rectified_linear_normalization='peak'),
                results=stats, validation=checks,
                published_comparison=dict(peak_period_s=136, midpoint_period_s=116) if cfg.label=='E17' else None)
    if not export:
        return dict(ff=ff,pf=pf,fs=fs,ps=ps,f=f,p=p,coverage=coverage,
                    strict_p=strict_p,stats=stats,meta=meta)
    (ROOT / 'provenance.json').write_text(json.dumps(meta, indent=2), encoding='utf8')
    np.savetxt(ROOT / 'spectrum_wavelet.csv',
               np.column_stack([f, p, f*p, 100*f*p,
                                f*p/stats['peak_rectified_power_nT2'], coverage,
                                strict_p]), delimiter=',',
               header='frequency_Hz,PSD_WL_nT2_per_Hz,f_PSD_WL_nT2,log_display_100_times_f_PSD,linear_display_normalized,valid_fraction_author_convention,PSD_WL_strict_period_CoI', comments='')
    np.savetxt(ROOT / 'spectrum_fft.csv', np.column_stack([ff[1:], pf[1:]]),
               delimiter=',', header='frequency_Hz,PSD_FFT_nT2_per_Hz', comments='')
    np.savetxt(ROOT / 'spectrum_fft_smoothed.csv', np.column_stack([fs, ps]),
               delimiter=',', header='mean_frequency_Hz,PSD_FFT_smoothed_nT2_per_Hz', comments='')
    with (ROOT / 'magnetic_field_125ms.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['UTC_sample_time', 'Br_nT', 'Bt_nT', 'Bn_nT'])
        for i, row in enumerate(x):
            writer.writerow([str(START + np.timedelta64(i * 125, 'ms')), *row])
    return stats
