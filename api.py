"""Public interval-to-figure API."""
from dataclasses import dataclass
from pathlib import Path
import json
import threading
from .config import make_config
from .data import Archive
from .spectra import compute_spectrum, plt
from .trajectory import compute_trajectory
from .timeseries import load_series, scalogram
from .plotting import plot_figure

_RUN_LOCK=threading.RLock()  # Matplotlib and SPICE share process-level state.


@dataclass(frozen=True)
class FigureResult:
    output_dir: Path
    files: dict[str,Path]
    spectrum: dict


def generate_figure(start, end, *, output_dir=None, data_dir=None,
                    context_padding_hours=None, trajectory_padding_hours=20,
                    formats=('png','pdf','svg'), offline=False,
                    beta_convention='author', paper_limits=None, label=None, review_overlay=None,
                    wavelet_support_period_s=None, export_data=True):
    """Compute and save all eight panels for a UTC interval [start, end).

    start/end: ISO timestamps, datetime, or numpy.datetime64. Naive times are UTC;
    explicit timezone offsets are converted to UTC. Endpoints must be on ten-second
    boundaries relative to each other and five-second UTC boundaries, with a minimum
    duration of five minutes. Example: generate_figure('2023-09-27T14:45Z',
    '2023-09-27T18:45Z').

    output_dir defaults to output/<start>_<end> within this project. Each call
    recomputes the selected spectra and diagnostics; the context wavelet cache is
    checked against input bytes, start time, and wavelet parameters. Existing files
    for the same output directory are replaced. Source CDFs and reconstructed SPICE
    kernels are shared in data_dir (default: project/data).

    Legacy context padding defaults to half the interval length on either side. The
    trajectory extends 20 hours on each side. offline=True prohibits downloads.
    Missing MAG bins are errors rather than silently interpolated spectrum inputs.
    Density gaps are linearly interpolated only within valid QTN coverage.

    wavelet_support_period_s=(0.25,180) opts into measured TIME padding for
    complete CoI support across that period range. Event boundaries and FFT stay
    fixed. The CWT uses padded data but averages only event-centered coefficients
    on the original event scale grid. None retains the legacy method. The range
    sets required time padding, not a spectral passband. Missing context is an
    explicit coverage error; it is never interpolated or silently shortened.
    In this mode, omitted context_padding_hours uses only the Morlet-derived
    minimum (250 seconds per side through 180 s), not half the interval length.
    Explicit larger context is honored; smaller requests are raised to the minimum.

    beta_convention='author' preserves the prior reproduction's TEMP/3 convention;
    'cdf' uses the archived scalar temperature directly. Both beta values are exported.
    paper_limits defaults to True only for the published four-hour interval; other
    intervals receive data-dependent bounds. label controls the title prefix.

    export_data=False skips duplicate CSV exports and passes arrays directly to
    the renderer. Compact provenance and verified numerical caches remain.

    Returns a FigureResult containing output paths and recomputed spectral statistics.
    Requires official FIELDS, SPAN-i, QTN, and reconstructed ephemeris coverage.
    """
    context_padding=0 if wavelet_support_period_s is not None and context_padding_hours is None else context_padding_hours
    cfg=make_config(start,end,output_dir,data_dir,context_padding,
                    trajectory_padding_hours,formats,offline,beta_convention,paper_limits,label)
    if wavelet_support_period_s is not None:
        from .padded_wavelet import padded_config,compute_padded_spectrum,export_padded_spectrum
        cfg=padded_config(cfg,wavelet_support_period_s)
    cfg.output_dir.mkdir(parents=True,exist_ok=True)
    with _RUN_LOCK, plt.rc_context():
        before=set(plt.get_fignums())
        archive=Archive(cfg)
        try:
            print(f'PSP interval {cfg.start} to {cfg.end} UTC',flush=True)
            raw=archive.load()
            archive.prepare_kernels()
            if wavelet_support_period_s is None:
                spectrum=compute_spectrum(raw,cfg,export=export_data)
                stats=spectrum if export_data else spectrum['stats']
                if not export_data:
                    (cfg.output_dir/'provenance.json').write_text(json.dumps(spectrum['meta'],indent=2),encoding='utf8')
                padded=None
            else:
                from .resampling import spectral_samples
                padded=compute_padded_spectrum(spectral_samples(raw,cfg.context_start,cfg.context_end),
                    cfg.context_start,cfg.start,cfg.end,wavelet_support_period_s)
                if export_data:
                    export_padded_spectrum(padded,cfg)
                else:
                    (cfg.output_dir/'provenance.json').write_text(json.dumps(dict(results=padded['stats'],method=padded['meta']),indent=2),encoding='utf8')
                spectrum=padded
                stats=padded['stats']
            trajectory=None
            if export_data:
                compute_trajectory(raw,cfg,archive)
            else:
                trajectory,trajectory_meta=compute_trajectory(raw,cfg,archive,export=False)
                (cfg.output_dir/'trajectory_provenance.json').write_text(json.dumps(trajectory_meta,indent=2),encoding='utf8')
            series,half,meta=load_series(raw,cfg,archive,export=export_data)
            wl=scalogram(half,cfg) if padded is None else padded['wavelet']
            if padded is not None:meta['padded_wavelet']=padded['meta']
            render_inputs={} if export_data else dict(spectrum=spectrum,trajectory=trajectory)
            files=plot_figure(cfg,archive,series,half,meta,wl,review_overlay=review_overlay,**render_inputs)
            parameters=dict(start=str(cfg.start),end=str(cfg.end),
                            context_padding_hours=cfg.context_padding_seconds/3600,
                            trajectory_padding_hours=cfg.trajectory_padding_seconds/3600,
                            beta_convention=cfg.beta_convention,paper_limits=cfg.paper_limits,
                            label=cfg.label,formats=list(cfg.formats),
                            wavelet_support_period_s=wavelet_support_period_s,export_data=export_data)
            (cfg.output_dir/'run_parameters.json').write_text(json.dumps(parameters,indent=2))
            if export_data:
                files.update({p.stem:p for p in cfg.output_dir.glob('*.csv')})
            files['provenance']=cfg.output_dir/'figure1_provenance.json'
            print('Saved',cfg.output_dir,flush=True)
            return FigureResult(cfg.output_dir,files,stats)
        finally:
            archive.close()
            for number in set(plt.get_fignums())-before:
                plt.close(number)
