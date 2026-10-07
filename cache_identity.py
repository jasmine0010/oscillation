"""Separate scientific payload identity from rendering and playback identity.

Legacy migration requires a source snapshot matching every hash in its manifest.
Comparing the calculation AST against that verified snapshot proves method
equivalence; a matching label or manually supplied cache key is never sufficient.
"""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import os

SCIENCE_VERSIONS=('numpy','scipy','pycwt','cdflib','spiceypy')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def calculation_methods(directory=None):
    directory=Path(directory) if directory else Path(__file__).parent
    signatures={}
    selections={'data.py':None,'magnetic.py':None,'resampling.py':None,'wavelets.py':None,'config.py':None,'timeseries.py':None,
                'spectra.py':{'exclude':{'draw'}},
                'trajectory.py':{'exclude':{'draw_trajectory','draw_solar_grid','draw_sun_symbol'}},
                'video.py':{'include':{'trim_raw','PositionLookup','frame_metrics','calculate_frame'}}}
    for name,selection in selections.items():
        tree=ast.parse((directory/name).read_text(encoding='utf8'))
        if selection:
            if 'include' in selection:
                bindings={'np','bin_mean','magnetic_mean','WEIGHTS','compute_spectrum','load_series','scalogram','spectral_samples','SPECTRAL_DT','PREPROCESSING'}
                wiring=[node for node in tree.body if isinstance(node,(ast.Import,ast.ImportFrom)) and
                        any((alias.asname or alias.name.split('.')[0]) in bindings for alias in node.names)]
                definitions=[node for node in tree.body if getattr(node,'name',None) in selection['include']]
                if {node.name for node in definitions}!=selection['include']:
                    raise ValueError(f'Missing calculation definitions in {name}')
                tree.body=wiring+definitions
            else:
                tree.body=[node for node in tree.body if getattr(node,'name',None) not in selection['exclude']]
        signatures[name]=hashlib.sha256(ast.dump(tree,include_attributes=False).encode()).hexdigest()
    return signatures


def science_identity(settings,sources,methods=None):
    values={k:v for k,v in settings.items() if k not in ('analysis_fps','output_fps','size','versions','perihelion_time_utc')}
    return dict(schema=1,settings=values,
                versions={k:settings['versions'][k] for k in SCIENCE_VERSIONS},
                sources=sorted(sources,key=lambda row:row['file']),
                methods=calculation_methods() if methods is None else methods)


def verified_legacy_identity(record,snapshot):
    """Fail closed unless actual legacy source bytes reproduce its recorded hashes."""
    snapshot=Path(snapshot)
    for name,expected in record['code'].items():
        if sha(snapshot/name)!=expected:
            raise ValueError(f'Legacy source snapshot does not match recorded {name}')
    expected=digest(dict(settings=record['settings'],sources=record['sources'],code=record['code']))
    if record['key']!=expected:
        raise ValueError('Legacy manifest key does not match its content')
    return science_identity(record['settings'],record['sources'],calculation_methods(snapshot))


def verified_performance_equivalence(record,identity):
    """Accept only a measured, source-verified performance-only implementation.

    Scientific settings, source checksums and dependencies must already match.
    The certificate pins both complete method identities, the archived source
    bytes, and a bitwise numerical/render comparison report. It cannot bless a
    different cadence, filter, padding, input product or dependency version.
    """
    other=record.get('science_identity',{})
    if dict(other,methods=identity['methods'])!=identity:return False
    root=Path(__file__).resolve().parent.parent
    certificate=json.loads(Path(__file__).with_name('verified_equivalence.json').read_text())
    if certificate['schema']!=1 or certificate['old_methods']!=other['methods'] or certificate['new_methods']!=identity['methods']:return False
    if certificate['versions']!=identity['versions']:return False
    from pycwt.helpers import fft,fft_kwargs
    padding={str(n):(fft_kwargs(range(n)) or {}).get('n',n) for n in (1000,115200,230400)}
    if certificate['fft_backend']!=fft.__name__ or certificate['padding_lengths']!=padding:return False
    snapshot=root/certificate['old_snapshot']
    if record['code']!=certificate['old_source_sha256']:return False
    if any(sha(snapshot/name)!=value for name,value in certificate['old_source_sha256'].items()):return False
    if calculation_methods(snapshot)!=certificate['old_methods'] or calculation_methods()!=certificate['new_methods']:return False
    if sha(Path(__file__).with_name('wavelets.py'))!=certificate['new_wavelets_sha256']:return False
    evidence=root/certificate['validation']['path']
    if sha(evidence)!=certificate['validation']['sha256']:return False
    report=json.loads(evidence.read_text())
    return all(report.get(k) is True for k in ('all_arrays_bitwise_equal','npz_member_bytes_equal','render_pixels_identical','padding_unchanged'))


def find_compatible_caches(root,identity,data_dir,legacy_snapshot=None):
    """Validate source files once, and return only proven-equivalent cache donors."""
    for source in identity['sources']:
        if sha(Path(data_dir)/source['file'])!=source['sha256']:
            raise ValueError(f'Input checksum changed: {source["file"]}')
    matches=[]
    for path in sorted(Path(root).glob('*/settings.json')):
        try:
            record=json.loads(path.read_text(encoding='utf8'))
            if 'science_identity' in record:
                other=record['science_identity']
                if record['key']!=digest(other): continue
            elif legacy_snapshot is not None:
                other=verified_legacy_identity(record,legacy_snapshot)
            else: continue
            if other==identity or verified_performance_equivalence(record,identity): matches.append((path.parent,record['key']))
        except (OSError,ValueError,KeyError):
            continue
    return matches


def import_calculation(donors,index,destination,key,load,save_record):
    """Validate NPZ and metadata using the donor key before copying immutable bytes."""
    target=destination/f'calculation_{index:05d}.npz'
    for directory,old_key in donors:
        original=directory/target.name
        if original==target: continue
        payload=load(original,old_key)
        if payload is None: continue
        temporary=target.with_suffix('.partial.npz')
        # A previous interrupted link may already point at the immutable donor;
        # remove only this owned partial path, never overwrite a donor inode.
        if temporary.exists() or temporary.is_symlink():temporary.unlink()
        try:os.link(original,temporary)
        except OSError:shutil.copyfile(original,temporary)
        temporary.replace(target)
        record=json.loads(original.with_suffix('.json').read_text())
        if sha(target)!=record['sha256']:
            raise ValueError('Calculation changed during cache import')
        record.update(key=key,migrated_from=dict(directory=str(directory),key=old_key))
        record.pop('metadata_sha256',None)
        record['metadata_sha256']=digest(record)
        save_record(target.with_suffix('.json'),record)
        return payload
    return None
