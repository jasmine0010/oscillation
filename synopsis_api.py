"""Public interval-to-figure API."""
from dataclasses import dataclass, asdict
from pathlib import Path
import json
import threading
import hashlib
import inspect
import numpy as np
from .config import make_config
from .data import Archive
from .spectra import compute_spectrum, plt
from .trajectory import compute_trajectory
from .timeseries import load_series, scalogram
from .synopsis_plotting import plot_figure

_RUN_LOCK=threading.RLock()  # Matplotlib and SPICE share process-level state.


def _context_wavelet(half, cfg):
    """Display-only CWT; invalid two-second blocks split measured runs."""
    import pycwt
    from .resampling import SPECTRAL_DT
    from .spectra import DJ
    from .wavelets import cwt_batches
    mother = pycwt.Morlet(6)
    count = int(np.round(np.log2(len(half)*mother.flambda()/2)/DJ))+1
    period = 2*SPECTRAL_DT*2**(np.arange(count)*DJ)
    blocks = len(half)//16
    power = np.full((count, blocks), np.nan, dtype='float32')
    boundary = np.full(blocks, np.nan)
    good = np.isfinite(half).all(axis=1).reshape(-1,16).all(axis=1)
    edges = np.flatnonzero(np.diff(np.r_[False,good,False]))
    for lo, hi in zip(edges[::2], edges[1::2]):
        if hi-lo < 2:
            continue
        total = np.zeros((count, hi-lo))
        for component in half[lo*16:hi*16].T:
            offset = 0
            for w, scales, frequency, coi in cwt_batches(component, SPECTRAL_DT, DJ):
                values = (np.abs(w)**2*(2*SPECTRAL_DT)*frequency[:,None]).reshape(len(frequency),-1,16).mean(axis=2)
                total[offset:offset+len(frequency)] += values
                offset += len(frequency)
            boundary[lo:hi] = coi.reshape(-1,16).min(axis=1)
        power[:offset,lo:hi] = total[:offset]
    return dict(hours=cfg.hours(cfg.context_start)+(np.arange(blocks)*2+1)/3600,
                period=period, power_nT2=power, actual_coi_period_s=boundary,
                independent_display=True)


def _spectrum_digest(spectrum):
    """Identity of the preserved numerical spectrum, independent of its display."""
    from .cache_identity import digest
    from .video import clean
    arrays = {name: hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
              for name,value in spectrum.items() if isinstance(value,np.ndarray)}
    return digest(dict(arrays=arrays, stats=clean(spectrum['stats']), meta=clean(spectrum['meta'])))


def _expand_plot_context(path, cfg, payload, metadata):
    """Extend plotting inputs while retaining the verified selected spectrum."""
    from dataclasses import replace
    from .cache_identity import digest
    original_digest = _spectrum_digest(payload['spectrum'])
    display_cfg = replace(cfg, context_padding_seconds=int(cfg.duration_seconds/2), output_dir=path.parent)
    archive = Archive(display_cfg)
    try:
        raw = archive.load()
        archive.prepare_kernels()
        series, half, meta = load_series(raw, display_cfg, archive, export=False, strict=False)
        # Keep every diagnostic in the original overlap exactly as saved.
        old = payload['series']
        overlap = (old['t'] >= series['t'][0]) & (old['t'] <= series['t'][-1])
        indices = np.searchsorted(series['t'],old['t'][overlap])
        if not np.array_equal(series['t'][indices],old['t'][overlap]):
            raise ValueError('Display context does not align with the saved diagnostic grid')
        for name, values in old.items():
            if isinstance(values,np.ndarray) and values.ndim and len(values)==len(old['t']):
                series[name][indices] = values[overlap]
        a = int((cfg.start-display_cfg.context_start)/np.timedelta64(125,'ms'))
        b = a+int(cfg.duration_seconds*8)
        old_a = int((cfg.start-cfg.context_start)/np.timedelta64(125,'ms'))
        if not np.array_equal(half[a:b],payload['half'][old_a:old_a+b-a],equal_nan=True):
            raise ValueError('Selected magnetic samples changed while extending display context')
        print(f'Computing display context {display_cfg.context_start} to {display_cfg.context_end} UTC', flush=True)
        wavelet = _context_wavelet(half, display_cfg)
        meta = dict(payload['meta'], **meta)
        for name,value in payload['meta'].items():
            if name.startswith('selected_'):
                meta[name] = value
        meta['display_context'] = dict(
            padding_seconds=display_cfg.context_padding_seconds,
            spectrum_sha256=original_digest,
            spectrum_context_start_utc=str(cfg.context_start),
            spectrum_context_end_utc_exclusive=str(cfg.context_end),
            method=digest(inspect.getsource(_context_wavelet)),
            meaning='Independent context scalogram; selected spectrum and original diagnostic values preserved')
        meta['scalogram'] = dict(CWT_window_hours=display_cfg.duration_seconds/1800,
            Morlet_omega0=6, dj=1/12, power_definition='2*dt*frequency*sum(abs(W_RTN)**2)',
            display_time_average_seconds=2, coi='actual display-context Fourier-period CoI; separate at gaps',
            note='Context CWT is shown outside the interval; selected CWT and its CoI are rendered inside. PSD is unchanged.')
        trajectory = {n.removeprefix('trajectory_'):v for n,v in payload['plotting'].items()
                      if n.startswith('trajectory_')}
        overlay = metadata['overlay']
        if overlay is not None:
            overlay = dict(overlay, **{n.removeprefix('overlay_'):v for n,v in payload['plotting'].items()
                                      if n.startswith('overlay_')})
        prepared = dict(payload, series=series, half=half, meta=meta, wavelet=wavelet)
        if _spectrum_digest(prepared['spectrum']) != original_digest:
            raise ValueError('Display context changed the numerical spectrum')
        _save_plot_bundle(display_cfg, archive, prepared, trajectory, review_overlay=overlay,
                          name=path.stem, calculation_identity=metadata['calculation_identity'])
    finally:
        archive.close()


def _save_plot_bundle(cfg, archive, payload, trajectory, *, review_overlay=None, video=None,
                      name='plotting_data', calculation_identity=None):
    """Reuse the frame-cache codec for exact synopsis/evolution plotting inputs."""
    from importlib.metadata import version
    from .cache_identity import sha, digest, science_identity, SCIENCE_VERSIONS
    from .video import save_calculation
    sources = list(archive.sources.values())
    for source in sources:
        if sha(cfg.data_dir / source['file']) != source['sha256']:
            raise ValueError('Plotting source checksum mismatch: ' + source['file'])
    times = np.r_[np.arange(cfg.start, cfg.end, np.timedelta64(60, 's')), cfg.end]
    markers = np.arange(cfg.reference, cfg.trajectory_end, np.timedelta64(8, 'h'))
    times = np.r_[times, markers if len(markers) else [cfg.start]]
    if video and video.get('perihelion_time') is not None:
        times = np.r_[times, video['perihelion_time']]
    times = np.unique(times.astype('datetime64[ns]'))
    arrays = dict(position_t=times, position_xyz=archive.positions(times))
    arrays.update({'trajectory_' + n: np.asarray(v) for n, v in trajectory.items()})
    if review_overlay:
        arrays.update({'overlay_' + n: np.asarray(review_overlay[n]) for n in ('times', 'period', 'labels')})
    config = json.loads(json.dumps(asdict(cfg), default=str))
    settings = {n: v for n, v in config.items() if n not in ('output_dir', 'data_dir', 'offline', 'formats')}
    settings.update(cross_helicity_background_s=600, cross_helicity_energy_average_s=60)
    settings['versions'] = {n: version(n) for n in SCIENCE_VERSIONS}
    identity = science_identity(settings, sources)
    metadata = dict(schema=1, config=config, science_identity=identity,
                    calculation_identity=calculation_identity, sources=sources,
                    video=json.loads(json.dumps(video, default=str)) if video else None,
                    overlay={n: review_overlay[n] for n in ('target_band', 'show_outlines') if n in review_overlay}
                            if review_overlay else None)
    prepared = dict(payload, plotting=arrays, plotting_meta=metadata)
    prepared.setdefault('metrics', {})
    path = cfg.output_dir / (name + '.npz')
    save_calculation(path, prepared, digest(metadata))
    return path


def render_saved_figure(bundle_path, *, output_dir=None, name='figure1', display_context=True, formats=('png','pdf')):
    """Redraw saved arrays; build half-interval synopsis context once if needed.

    Context expansion uses verified local inputs and never recomputes the selected
    spectrum. Subsequent renders use the saved arrays without CDF or SPICE access.
    Evolution figures retain their cached time range.
    """
    from .cache_identity import digest, calculation_methods, SCIENCE_VERSIONS
    from .config import Config, utc
    from .video import load_calculation
    from .figure_export import save_figure
    from importlib.metadata import version
    from types import SimpleNamespace
    path = Path(bundle_path).resolve()
    receipt = json.loads(path.with_suffix('.json').read_text())
    if 'metadata_sha256' not in receipt:
        raise ValueError('Plotting metadata checksum missing; rebuild verified bundle')
    metadata = receipt['plotting_meta']
    identity = metadata['science_identity']
    if (metadata['schema'] != 1 or identity['methods'] != calculation_methods() or
            identity['sources'] != sorted(metadata['sources'], key=lambda s: s['file']) or
            any(identity['versions'][n] != version(n) for n in SCIENCE_VERSIONS)):
        raise ValueError('Plotting bundle scientific provenance changed; rebuild from verified inputs')
    payload = load_calculation(path, digest(metadata))
    if payload is None:
        raise ValueError('Plotting bundle checksum/identity mismatch')
    padded = (payload['spectrum'] or {}).get('meta', {}).get('identity')
    if padded and 'implementation_sha256' in padded:
        from .cache_identity import sha
        if padded['implementation_sha256'] != sha(Path(__file__).with_name('padded_wavelet.py')):
            raise ValueError('Padded-wavelet method changed; rebuild verified bundle')
    config = dict(metadata['config'])
    for field in ('start', 'end', 'trajectory_start_override', 'trajectory_end_override', 'reference_override'):
        if config[field] is not None: config[field] = utc(config[field])
    config['data_dir'] = Path(config['data_dir'])
    config['output_dir'] = Path(output_dir).resolve() if output_dir is not None else path.parent
    config['formats'] = tuple(formats)
    cfg = Config(**config)
    context = payload['meta'].get('display_context')
    if context is not None:
        if (context['method'] != digest(inspect.getsource(_context_wavelet)) or
                context['spectrum_sha256'] != _spectrum_digest(payload['spectrum'])):
            raise ValueError('Display context method or preserved spectrum changed')
    if display_context and metadata['video'] is None and cfg.context_padding_seconds != int(cfg.duration_seconds/2):
        with _RUN_LOCK:
            _expand_plot_context(path, cfg, payload, metadata)
        return render_saved_figure(path, output_dir=output_dir, name=name, display_context=False, formats=formats)
    arrays = payload['plotting']
    def positions(times):
        requested = np.asarray(times).astype('datetime64[ns]')
        indices = np.searchsorted(arrays['position_t'], requested)
        if np.any(indices >= len(arrays['position_t'])) or not np.array_equal(arrays['position_t'][indices], requested):
            raise ValueError('Uncached plotting position requested; rebuild bundle')
        return arrays['position_xyz'][indices]
    archive = SimpleNamespace(sources={s['file']: s for s in metadata['sources']}, positions=positions)
    trajectory = {n.removeprefix('trajectory_'): v for n, v in arrays.items() if n.startswith('trajectory_')}
    overlay = metadata['overlay']
    if overlay is not None:
        overlay = dict(overlay, **{n.removeprefix('overlay_'): v for n, v in arrays.items() if n.startswith('overlay_')})
    video = metadata['video']
    if video and video.get('perihelion_time') is not None:
        video['perihelion_time'] = utc(video['perihelion_time'])
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    wavelet = dict(payload['wavelet']) if payload['wavelet'] is not None else None
    if not video and wavelet is not None:
        wavelet.pop('actual_coi_period_s', None)
    with _RUN_LOCK:
        fig = plot_figure(cfg, archive, payload['series'], payload['half'], payload['meta'], wavelet,
                          spectrum=payload['spectrum'], trajectory=trajectory, video=video,
                          review_overlay=overlay, save=False)
        try:
            return save_figure(fig, cfg.output_dir / name, formats=cfg.formats)
        finally:
            plt.close(fig)


@dataclass(frozen=True)
class FigureResult:
    output_dir: Path
    files: dict[str,Path]
    spectrum: dict


def generate_figure(start, end, *, output_dir=None, data_dir=None,
                    context_padding_hours=None, trajectory_padding_hours=20,
                    formats=('png','pdf'), offline=False,
                    beta_convention='cdf', paper_limits=None, label=None, review_overlay=None,
                    wavelet_support_period_s=None, export_data=True, display_context=True):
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
    display_context=True shows half the selected duration on each side in the
    diagnostic panels. The spectrogram uses one continuous context CWT with the same selected-window
    CoI overlay and gray shading as evolution figures. The PSD and its padding remain unchanged.

    beta_convention='cdf' (default) uses the archived scalar proton temperature
    TEMP=trace(T_tensor)/3 directly for physical proton beta. Explicit 'author'
    retains the legacy extra division by three; both values are exported.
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
            display_wl=dict(wl)
            display_wl.pop('actual_coi_period_s', None)
            if padded is not None:meta['padded_wavelet']=padded['meta']
            render_inputs={} if export_data else dict(spectrum=spectrum,trajectory=trajectory)
            files=plot_figure(cfg,archive,series,half,meta,display_wl,review_overlay=review_overlay,**render_inputs)
            if export_data:
                tr = np.genfromtxt(cfg.output_dir/'trajectory_plasma_1min.csv', delimiter=',', names=True,
                                   dtype=None, encoding='utf8')
                trajectory = {n: tr[n] for n in tr.dtype.names}
                trajectory['UTC_bin_midpoint'] = trajectory['UTC_bin_midpoint'].astype('datetime64[ns]')
                if padded is None:
                    ff, pf = np.loadtxt(cfg.output_dir/'spectrum_fft.csv', delimiter=',', skiprows=1).T
                    fs, ps = np.loadtxt(cfg.output_dir/'spectrum_fft_smoothed.csv', delimiter=',', skiprows=1).T
                    f, p = np.loadtxt(cfg.output_dir/'spectrum_wavelet.csv', delimiter=',', skiprows=1)[:, :2].T
                    spectrum = dict(ff=np.r_[0, ff], pf=np.r_[0, pf], fs=fs, ps=ps, f=f, p=p, stats=stats,
                                    meta=json.loads((cfg.output_dir/'provenance.json').read_text()))
            bundle = _save_plot_bundle(cfg, archive, dict(series=series, half=half, meta=meta, wavelet=wl,
                spectrum=spectrum), trajectory, review_overlay=review_overlay)
            if padded is not None and display_context:
                files.update(render_saved_figure(bundle, output_dir=cfg.output_dir,
                              display_context=True, formats=cfg.formats))
                updated_meta = json.loads(bundle.with_suffix('.json').read_text())['meta']
                (cfg.output_dir/'figure1_provenance.json').write_text(json.dumps(updated_meta,indent=2))
            parameters=dict(start=str(cfg.start),end=str(cfg.end),
                            context_padding_hours=cfg.context_padding_seconds/3600,
                            display_context_padding_hours=cfg.duration_seconds/7200 if padded is not None and display_context else cfg.context_padding_seconds/3600,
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
