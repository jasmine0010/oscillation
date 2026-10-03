"""Official daily CDF downloads and date-selected reconstructed SPICE kernels."""
import hashlib
import re
import os
from urllib.request import urlopen
from urllib.error import HTTPError
import numpy as np
import cdflib


def _spice():
    """Load CSPICE only for operations that actually require ephemerides.

    Importing data readers and numerical helpers must not execute an optional
    native DLL. This also lets Figure 5 use Horizons without CSPICE.
    """
    import spiceypy
    return spiceypy

R_SUN_KM=695700.0
SPK_URL='https://spdf.gsfc.nasa.gov/pub/data/psp/ephemeris/spice/reconstructed_ephemeris/'


def daily_spec(kind, day):
    """Official directory, filename stem, and reproducibility-preferred version."""
    date=str(np.datetime64(day,'D')).replace('-',''); year=date[:4]; month=date[4:6]
    if kind=='mag':
        return (f'https://research.ssl.berkeley.edu/data/psp/data/sci/fields/l2/mag_RTN_4_Sa_per_Cyc/{year}/{month}/',
                f'psp_fld_l2_mag_RTN_4_Sa_per_Cyc_{date}_v','02')
    if kind=='spi':
        return (f'https://spdf.gsfc.nasa.gov/pub/data/psp/sweap/spi/l3/spi_sf00_l3_mom/{year}/',
                f'psp_swp_spi_sf00_l3_mom_{date}_v','04')
    if kind=='qtn':
        return (f'https://research.ssl.berkeley.edu/data/psp/data/sci/fields/l3/sqtn_rfs_V1V2/{year}/{month}/',
                f'psp_fld_l3_sqtn_rfs_V1V2_{date}_v','2.0')
    raise ValueError(f'Unknown PSP product: {kind}')


def bin_mean(t,y,dt,begin,end):
    n=int(np.ceil(float((end-begin)/np.timedelta64(1,'s'))/dt))
    idx=np.floor((t-begin)/np.timedelta64(1,'s')/dt).astype(int)
    y=np.asarray(y)
    if y.ndim==2:
        return np.column_stack([bin_mean(t,col,dt,begin,end) for col in y.T])
    good=(idx>=0)&(idx<n)&np.isfinite(y)
    count=np.bincount(idx[good],minlength=n)
    total=np.bincount(idx[good],weights=y[good],minlength=n)
    return np.divide(total,count,out=np.full(n,np.nan),where=count>0)


class Archive:
    def __init__(self,cfg):
        self.cfg=cfg
        self.sources={}
        self.kernels=[]
        cfg.data_dir.mkdir(parents=True,exist_ok=True)

    def fetch(self,url):
        path=self.cfg.data_dir/url.rsplit('/',1)[-1]
        audited=self.cfg.data_dir/'magnetic_audit'/path.name
        if not path.exists() and audited.exists():
            # Existing official files are linked, never trusted by filename alone.
            import json
            receipt=json.loads(audited.with_suffix('.source.json').read_text())
            if receipt['url']!=url or hashlib.sha256(audited.read_bytes()).hexdigest()!=receipt['sha256']:
                raise ValueError('Audited magnetic input checksum/URL mismatch: '+str(audited))
            os.link(audited,path)
        if not path.exists():
            if self.cfg.offline:
                raise FileNotFoundError(f'Missing cached PSP file: {path}. Run with offline=False to download it.')
            print('Downloading',path.name,flush=True)
            with urlopen(url,timeout=120) as response:
                content=response.read()
            temporary=path.with_suffix(path.suffix+'.part')
            temporary.write_bytes(content)
            temporary.replace(path)
        if path.name not in self.sources:
            self.sources[path.name]=dict(file=path.name,url=url,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        return path

    def daily(self,kind,day):
        base,stem,preferred=daily_spec(kind,day)
        name=stem+preferred+'.cdf'
        if (self.cfg.data_dir/name).exists():
            return cdflib.CDF(self.fetch(base+name))
        cached=list(self.cfg.data_dir.glob(stem+'*.cdf'))
        version=lambda x:tuple(map(int,re.findall(r'\d+',x.rsplit('_v',1)[1])))
        if self.cfg.offline:
            if cached:
                return cdflib.CDF(self.fetch(base+max((p.name for p in cached),key=version)))
            return cdflib.CDF(self.fetch(base+name))
        try:
            return cdflib.CDF(self.fetch(base+name))
        except HTTPError as error:
            if error.code!=404:
                raise
        with urlopen(base,timeout=60) as response:
            listing=response.read().decode('utf8')
        names=set(re.findall(re.escape(stem)+r'[\d.]+\.cdf',listing))
        if not names:
            raise FileNotFoundError(f'No official {kind} product available for {day}: {base}')
        return cdflib.CDF(self.fetch(base+max(names,key=version)))

    def load(self):
        cfg=self.cfg
        begin=min(cfg.trajectory_start,cfg.context_start-np.timedelta64(1,'h'))
        end=max(cfg.trajectory_end,cfg.context_end+np.timedelta64(1,'h'))
        keys=['bt','b','st','v','temp','tensor','scv','spi_r','qt','ne']
        raw={key:[] for key in keys}
        reduced_unavailable=False
        days=np.arange(begin.astype('datetime64[D]'),(end-np.timedelta64(1,'ns')).astype('datetime64[D]')+np.timedelta64(1,'D'))
        for day in days:
            if cfg.magnetic_product=='reduced':
                try:c=self.daily('mag',day)
                except (FileNotFoundError,HTTPError) as error:
                    if cfg.magnetic_product!='auto' or (isinstance(error,HTTPError) and error.code not in (401,403,404)):raise
                    reduced_unavailable=True
                else:
                    bt=cdflib.cdfepoch.to_datetime(c.varget('epoch_mag_RTN_4_Sa_per_Cyc'))
                    b=c.varget('psp_fld_l2_mag_RTN_4_Sa_per_Cyc').astype(float)
                    b[np.abs(b)>65536]=np.nan
                    raw['bt'].append(bt); raw['b'].append(b)
            c=self.daily('spi',day)
            st=cdflib.cdfepoch.to_datetime(c.varget('Epoch'))
            v=c.varget('VEL_RTN_SUN').astype(float); v[np.abs(v)>10000]=np.nan
            temp=c.varget('TEMP').astype(float); temp[(temp<=0)|(temp>10000)]=np.nan
            for key,value in [('st',st),('v',v),('temp',temp),('tensor',c.varget('T_TENSOR_INST').astype(float)),
                              ('scv',c.varget('SC_VEL_RTN_SUN').astype(float)),('spi_r',c.varget('SUN_DIST').astype(float))]:
                raw[key].append(value)
            c=self.daily('qtn',day)
            qt=cdflib.cdfepoch.to_datetime(c.varget('Epoch'))
            ne=c.varget('electron_density').astype(float)
            good=np.isfinite(ne)&(ne>=.1)&(ne<=99999.9)
            if 'density_quality_flag' in c.cdf_info().zVariables:
                good &= np.isin(c.varget('density_quality_flag'),[1,2,4])
            raw['qt'].append(qt[good]); raw['ne'].append(ne[good])
        raw={key:np.concatenate(value) for key,value in raw.items() if value}
        use_full=cfg.magnetic_product in ('full','auto') or reduced_unavailable
        missing=0
        if cfg.magnetic_product=='reduced' and not reduced_unavailable:
            selected=bin_mean(raw['bt'],raw['b'],.5,cfg.context_start,cfg.context_end)
            missing=int((~np.isfinite(selected).all(axis=1)).sum())
            use_full=missing>0
        self.magnetic_metadata=dict(requested=cfg.magnetic_product,product='reduced',
            reduced_product_unavailable=reduced_unavailable,reduced_missing_context_bins=missing)
        if use_full:
            from .magnetic import load_full
            magnetic,meta=load_full(self,begin,end)
            raw.update(magnetic);self.magnetic_metadata.update(meta)
        for key in ['bt','st','qt']:
            if len(raw[key])<2 or np.any(np.diff(raw[key])<=np.timedelta64(0,'ns')):
                raise ValueError(f'Insufficient or nonmonotonic {key} timestamps; review source products.')
        return raw

    def prepare_kernels(self):
        spice=_spice()
        begin=min(self.cfg.trajectory_start,self.cfg.context_start)
        end=max(self.cfg.trajectory_end,self.cfg.context_end)
        pattern=r'spp_recon_(\d{8})_(\d{8})_v(\d+)\.bsp'
        def candidates(names):
            found=[]
            for name in names:
                m=re.fullmatch(pattern,name)
                if m:
                    parse=lambda s:np.datetime64(s[:4]+'-'+s[4:6]+'-'+s[6:8],'ns')
                    a,b=parse(m[1]),parse(m[2])+np.timedelta64(1,'D')
                    if a<=end and b>begin:
                        found.append((a,b,int(m[3]),name))
            return found
        found=candidates(p.name for p in self.cfg.data_dir.glob('spp_recon_*.bsp'))
        def covered(items):
            cursor=begin
            for a,b,_,_ in sorted(items):
                if a>cursor: break
                cursor=max(cursor,b)
            return cursor>=end
        if not covered(found):
            if self.cfg.offline:
                raise FileNotFoundError('Cached reconstructed SPICE kernels do not cover the requested interval and trajectory context.')
            with urlopen(SPK_URL,timeout=60) as response:
                listing=response.read().decode('utf8')
            found=candidates(set(re.findall(r'spp_recon_\d{8}_\d{8}_v\d+\.bsp',listing)))
        if not covered(found):
            raise FileNotFoundError('No reconstructed PSP ephemeris covers the requested interval.')
        latest={}
        for a,b,version,name in sorted(found):
            latest[a,b]=name
        urls=['https://naif.jpl.nasa.gov/pub/naif/generic_kernels/lsk/naif0012.tls',
              'https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/pck00011.tpc']
        urls += [SPK_URL+name for name in latest.values()]
        for url in urls:
            path=str(self.fetch(url)); spice.furnsh(path); self.kernels.append(path)

    def positions(self,t):
        spice=_spice()
        et=np.array([spice.str2et(str(ti.astype('datetime64[ms]'))) for ti in t])
        p,_=spice.spkpos('-96',et,'IAU_SUN','NONE','SUN')
        return np.asarray(p)/R_SUN_KM

    def close(self):
        spice=_spice()
        for path in reversed(self.kernels):
            spice.unload(path)
        self.kernels.clear()
