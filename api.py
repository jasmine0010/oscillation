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
                    beta_convention='author', paper_limits=None, label=None):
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

    Context padding defaults to half the interval length on either side. The
    trajectory extends 20 hours on each side. offline=True prohibits downloads.
    Missing MAG bins are errors rather than silently interpolated spectrum inputs.
    Density gaps are linearly interpolated only within valid QTN coverage.

    beta_convention='author' preserves the prior reproduction's TEMP/3 convention;
    'cdf' uses the archived scalar temperature directly. Both beta values are exported.
    paper_limits defaults to True only for the published four-hour interval; other
    intervals receive data-dependent bounds. label controls the title prefix.

    Returns a FigureResult containing output paths and recomputed spectral statistics.
    Requires official FIELDS, SPAN-i, QTN, and reconstructed ephemeris coverage.
    """
    cfg=make_config(start,end,output_dir,data_dir,context_padding_hours,
                    trajectory_padding_hours,formats,offline,beta_convention,paper_limits,label)
    cfg.output_dir.mkdir(parents=True,exist_ok=True)
    with _RUN_LOCK, plt.rc_context():
        before=set(plt.get_fignums())
        archive=Archive(cfg)
        try:
            print(f'PSP interval {cfg.start} to {cfg.end} UTC',flush=True)
            raw=archive.load()
            archive.prepare_kernels()
            stats=compute_spectrum(raw,cfg)
            compute_trajectory(raw,cfg,archive)
            series,half,meta=load_series(raw,cfg,archive)
            wl=scalogram(half,cfg)
            files=plot_figure(cfg,archive,series,half,meta,wl)
            parameters=dict(start=str(cfg.start),end=str(cfg.end),
                            context_padding_hours=cfg.context_padding_seconds/3600,
                            trajectory_padding_hours=cfg.trajectory_padding_seconds/3600,
                            beta_convention=cfg.beta_convention,paper_limits=cfg.paper_limits,
                            label=cfg.label,formats=list(cfg.formats))
            (cfg.output_dir/'run_parameters.json').write_text(json.dumps(parameters,indent=2))
            files.update({p.stem:p for p in cfg.output_dir.glob('*.csv')})
            files['provenance']=cfg.output_dir/'figure1_provenance.json'
            print('Saved',cfg.output_dir,flush=True)
            return FigureResult(cfg.output_dir,files,stats)
        finally:
            archive.close()
            for number in set(plt.get_fignums())-before:
                plt.close(number)
