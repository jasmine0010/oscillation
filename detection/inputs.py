"""Read verified video inputs, or official full-cadence MAG for a new interval."""
from pathlib import Path
from types import SimpleNamespace
import csv,json,importlib.metadata
import numpy as np
from ..cache_identity import calculation_methods,digest,sha,science_identity,SCIENCE_VERSIONS
from ..config import utc,make_config
from ..resampling import PREPROCESSING
from ..timeseries import scalogram
from .core import runs


def json_write(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.partial')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf8')
    temporary.replace(path)


class VerifiedVideoSource:
    """Fail closed on stale methods, dependencies, inputs, or individual NPZs."""
    def __init__(self,manifest_path,data_dir):
        self.path=Path(manifest_path).resolve()
        self.manifest=json.loads(self.path.read_text())
        m=self.manifest;identity=m['science_identity']
        if digest(identity)!=m['cache_key'] or identity['methods']!=calculation_methods():
            raise ValueError('Video scientific identity/methods do not match; no cache bypass is allowed.')
        if set(identity['versions'])!=set(SCIENCE_VERSIONS) or not identity['sources']:
            raise ValueError('Incomplete scientific dependencies or input provenance.')
        if science_identity(m['settings'],identity['sources'])!=identity:
            raise ValueError('Manifest settings differ from the verified scientific settings.')
        for name,version in identity['versions'].items():
            if importlib.metadata.version(name)!=version:
                raise ValueError(f'Incompatible scientific dependency: {name}')
        if identity['settings'].get('spectral_preprocessing')!=PREPROCESSING:
            raise ValueError('Video cache does not use the current full-resolution, anti-aliased 8 Hz inputs.')
        for s in identity['sources']:
            if Path(s['file']).name!=s['file'] or sha(Path(data_dir)/s['file'])!=s['sha256']:
                raise ValueError('Official input checksum mismatch: '+s['file'])
        settings=m['settings']
        self.half_context=np.timedelta64(round((settings['window_hours']/2+settings['context_padding_hours'])*3600),'s')
        with (self.path.parent/'evolution_metrics.csv').open(newline='') as f:
            self.frames=[(utc(r['center_utc']),int(r['frame_index'])) for r in csv.DictReader(f)]
        self.used={};self.last=None
        self.provenance=dict(kind='verified_video_cache',manifest=str(self.path),science_identity=identity,
                             cache_key=m['cache_key'],all_official_source_checksums_verified=True)

    def context(self,begin,end,config):
        center=begin+(end-begin)//2
        choices=[(abs(c-center),c,i) for c,i in self.frames if c-self.half_context<=begin and c+self.half_context>=end]
        if not choices:raise ValueError(f'No cached context covers {begin} to {end}; use official MAG input mode for this range.')
        _,c,i=min(choices)
        p=Path(self.manifest['cache_directory'])/f'calculation_{i:05d}.npz'
        if self.last is not None and self.last[0]==p:return self.last[1]
        from ..video import load_calculation
        payload=load_calculation(p,self.manifest['cache_key'])
        if payload is None:raise ValueError(f'Missing/corrupt calculation cache: {p}. This is not classified as missing magnetic data.')
        info=json.loads(p.with_suffix('.json').read_text())
        start=utc(payload['meta']['context_start_utc'])
        half=payload['half'];finish=start+np.timedelta64(len(half)*125,'ms')
        if start!=c-self.half_context or finish!=c+self.half_context or half.ndim!=2 or half.shape[1]!=3:
            raise ValueError('Cached context bounds/sample shape do not match the saved settings.')
        # The color/image receipt is deliberately irrelevant to numerical reuse.
        if payload['wavelet'] is not None and not np.isfinite(half).all():
            raise ValueError('Cached wavelet has invalid magnetic inputs.')
        result=(start,finish,half,payload['wavelet'])
        self.used[str(p)]=dict(sha256=info['sha256'],context_start=str(start),context_end=str(finish))
        self.last=(p,result)
        return result


class OfficialMagneticSource:
    """Load/filter once over the requested search plus context padding."""
    def __init__(self,start,end,data_dir,offline,config,work):
        from ..data import Archive
        from ..magnetic import load_full
        pad=np.timedelta64(round(config.context_hours*3600),'s')
        self.start=start-pad;self.end=end+pad
        cfg=make_config(start,end,output_dir=work,data_dir=data_dir,offline=offline)
        archive=Archive(cfg)
        raw,meta=load_full(archive,self.start,self.end)
        self.half=raw['spectral_b'];self.used={}
        self.provenance=dict(kind='official_full_cadence_MAG',sources=list(archive.sources.values()),
                             methods=calculation_methods(),preprocessing=meta,
                             versions={n:importlib.metadata.version(n) for n in ('numpy','scipy','pycwt','cdflib')})

    def context(self,begin,end,config):
        center=begin+(end-begin)//2
        # UTC ten-second alignment ensures compatible two-second display bins.
        center=center.astype('datetime64[s]').astype('datetime64[ns]')
        center=np.datetime64(int(int(center.astype('int64'))//10_000_000_000*10_000_000_000),'ns')
        start=center-np.timedelta64(round(config.context_hours*1800),'s')
        finish=start+np.timedelta64(round(config.context_hours*3600),'s')
        a=int((start-self.start)/np.timedelta64(125,'ms'));b=int((finish-self.start)/np.timedelta64(125,'ms'))
        if not 0<=a<b<=len(self.half):raise ValueError('Insufficient official magnetic context.')
        return start,finish,self.half[a:b],None


def wavelet_times(wavelet,context_start):
    day=context_start.astype('datetime64[D]').astype('datetime64[ns]')
    return day+np.rint(wavelet['hours']*3600*1e9).astype('timedelta64[ns]')


def valid_wavelets(start,half,cached_wavelet,work):
    """Yield complete transforms of valid segments; never fill magnetic gaps.

    Cache identity depends on numerical inputs and methods, not detector rules.
    Segment edges are trimmed inward to two-second UTC boundaries.
    """
    if cached_wavelet is not None:
        yield start,start+np.timedelta64(len(half)*125,'ms'),cached_wavelet
        return
    work=Path(work);work.mkdir(parents=True,exist_ok=True)
    for a,b in runs(np.isfinite(half).all(axis=1)):
        seg0=start+np.timedelta64(a*125,'ms');seg1=start+np.timedelta64(b*125,'ms')
        quantum=2_000_000_000
        lo=(int(seg0.astype('int64'))+quantum-1)//quantum*quantum
        hi=int(seg1.astype('int64'))//quantum*quantum
        # Shorter segments cannot provide useful context for this detector.
        if hi-lo<300*1_000_000_000:continue
        seg0=np.datetime64(lo,'ns');seg1=np.datetime64(hi,'ns')
        a=int((seg0-start)/np.timedelta64(125,'ms'));b=int((seg1-start)/np.timedelta64(125,'ms'))
        x=half[a:b]
        import hashlib
        identity=dict(start=str(seg0),end=str(seg1),input_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                      methods=calculation_methods(),versions={n:importlib.metadata.version(n) for n in ('numpy','scipy','pycwt')})
        key=digest(identity);path=work/(key+'.npz');receipt=path.with_suffix('.json')
        if path.exists() and receipt.exists() and (saved:=json.loads(receipt.read_text())).get('key')==key and saved.get('identity')==identity and sha(path)==saved.get('sha256'):
            with np.load(path,allow_pickle=False) as z:wave=dict(z)
        else:
            day=seg0.astype('datetime64[D]').astype('datetime64[ns]')
            cfg=SimpleNamespace(context_start=seg0,output_dir=work,hours=lambda t:(t-day)/np.timedelta64(1,'h'))
            wave=scalogram(x,cfg,cache_enabled=False)
            temporary=path.with_suffix('.partial.npz');np.savez_compressed(temporary,**wave);temporary.replace(path)
            json_write(receipt,dict(key=key,sha256=sha(path),identity=identity))
        yield seg0,seg1,wave
