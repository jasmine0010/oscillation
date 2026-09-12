"""Persistent Matplotlib artists for scientific video frames.

The reference plotter creates each topology once (spectrum/scalogram available or
missing). Subsequent frames update data, moving annotations and time ticks while
retaining the figure, axes, trajectory guides, legends, colorbars and meshes.
"""
import numpy as np
import pycwt
from matplotlib.ticker import FixedLocator, FuncFormatter
from matplotlib.transforms import Affine2D
from .plotting import plot_figure, display_time
from .spectra import plt
from .colors import color_settings, spectrogram_colors, apply_colors
from copy import deepcopy


class PersistentRenderer:
    def __init__(self,archive,trajectory,limits,perihelion_time,*,
                 spectrogram_color_scale='dynamic',spectrogram_percentile=99.5):
        self.archive=archive; self.trajectory=trajectory; self.limits=limits
        self.peri=perihelion_time; self.templates={}
        self.colors=color_settings(spectrogram_color_scale,spectrogram_percentile)

    def render(self,cfg,payload,subtitle):
        topology=(payload['spectrum'] is not None,payload['wavelet'] is not None)
        if topology not in self.templates:
            fig=plot_figure(cfg,self.archive,payload['series'],payload['half'],payload['meta'],payload['wavelet'],
                spectrum=payload['spectrum'],trajectory=self.trajectory,
                video=dict(limits=self.limits,subtitle=subtitle,perihelion_time=self.peri,color_settings=self.colors),save=False)
            self.templates[topology]=_Template(fig,cfg,payload,self.peri)
        template=self.templates[topology]
        template.update(cfg,payload,subtitle,self.archive,self.limits,self.colors)
        return template.fig

    def close(self):
        for template in self.templates.values(): plt.close(template.fig)
        self.templates.clear()


class _Template:
    def __init__(self,fig,cfg,payload,peri):
        self.fig=fig; self.peri=peri
        self.axb,self.spec_twin,self.axa=fig.axes[:3]
        self.axes=fig.axes[4:10]
        self.bf,self.bg,self.bh=fig.axes[11:14]
        self.fixed_axes=payload['meta']['video_axes']
        self.layout=payload['meta']['layout']; self.scalogram=payload['meta']['scalogram']
        self.cyan=self.axa.lines[-1]
        self.magnetic=self.axes[0].lines[:4]
        self.vel=self.axes[2].lines[:2]
        self.sigma=self.axes[3].lines[0]; self.density=self.axes[4].lines[0]; self.tau=self.axes[5].lines[0]
        self.spans=[axis.patches[0] for axis in self.axes]
        ad=self.axes[1]
        has_spectrum=payload['spectrum'] is not None
        has_wavelet=payload['wavelet'] is not None
        self.mesh=ad.collections[0] if has_wavelet else None
        self.coi_fill=ad.collections[1] if has_wavelet else None
        self.coi_line=ad.lines[0] if has_wavelet else None
        offset=int(has_wavelet)
        self.reference_lines=ad.lines[offset:offset+2] if has_spectrum else []
        self.contamination=ad.lines[offset+2*int(has_spectrum)]
        self.wavelet_start=float(cfg.hours(cfg.context_start))
        self.peri_lines=[]
        if peri is not None:
            for axis in self.axes:
                existing=[line for line in axis.lines if line.get_color()=='#7b3294']
                line=existing[0] if existing else axis.axvline(0,color='#7b3294',lw=.9,ls=':',alpha=.8,zorder=6)
                self.peri_lines.append(line)

    def update(self,cfg,payload,subtitle,archive,limits,colors):
        series,half,wl,spectrum=payload['series'],payload['half'],payload['wavelet'],payload['spectrum']
        x0,x1,s0,s1=[float(cfg.hours(t)) for t in (cfg.context_start,cfg.context_end,cfg.start,cfg.end)]
        steps=np.array([.25,.5,1,2,3,6,12,24,48,96,168])
        step=steps[np.argmin(abs((x1-x0)/steps-8))]
        major=np.arange(np.ceil(x0/step)*step,x1+1e-9,step)
        minor=np.arange(x0,x1+1e-9,step/4)
        multi_day=cfg.context_start.astype('datetime64[D]')!=cfg.context_end.astype('datetime64[D]')
        def label(value,pos):
            text=str((cfg.day+np.timedelta64(round(value*3600),'s')).astype('datetime64[m]'))
            return text[5:10]+'\n'+text[11:16] if multi_day else text[11:16]
        for axis,span in zip(self.axes,self.spans):
            axis.set_xlim(x0,x1)
            axis.xaxis.set_major_locator(FixedLocator(major))
            axis.xaxis.set_minor_locator(FixedLocator(minor))
            axis.xaxis.set_major_formatter(FuncFormatter(label))
            span.set_x(s0); span.set_width(s1-s0)
        t=x0+(series['t']-cfg.context_start)/np.timedelta64(1,'s')/3600
        th=x0+np.arange(len(half))*.125/3600
        for i,line in enumerate(self.magnetic[:3]): line.set_data(th,half[:,i])
        self.magnetic[3].set_data(th,np.linalg.norm(half,axis=1))
        for line,values in zip(self.vel,(series['V'][:,0],series['Va'])): line.set_data(t,values)
        for line,values in ((self.sigma,series['sigma']),(self.bf.lines[0],series['beta']),
                            (self.density,series['ne']),(self.bg.lines[0],series['longitude']),
                            (self.tau,series['tau']),(self.bh.lines[0],series['R'])):
            line.set_data(t,values)
        self.axes[0].set_title(f'{cfg.label}: {display_time(cfg.start)} --> {display_time(cfg.end)}, Length = {cfg.duration_seconds/3600:.2f} Hr\n'+subtitle,
                               loc='left',fontsize=11,pad=34)
        stream_t=np.r_[np.arange(cfg.start,cfg.end,np.timedelta64(60,'s')),cfg.end]
        positions=archive.positions(stream_t)
        self.cyan.set_data(positions[:,0],positions[:,1])
        self.contamination.set_data(t,series['contamination_period'])
        if self.peri is not None:
            when=float(cfg.hours(self.peri))
            for line in self.peri_lines:
                line.set_xdata([when,when]); line.set_visible(x0<=when<=x1)
        if wl is not None:
            self.mesh.set_array(wl['power_nT2'])
            # The grid is identical within a sequence; translate its time origin.
            self.mesh.set_transform(Affine2D().translate(x0-self.wavelet_start,0)+self.axes[1].transData)
            dist=np.maximum(0,np.minimum((wl['hours']-s0)*3600,(s1-wl['hours'])*3600))
            mother=pycwt.Morlet(6)
            boundary=np.maximum(1,mother.flambda()**2*mother.coi()*dist)
            self.coi_fill.set_data(wl['hours'],boundary,limits['period'][1])
            inside=(wl['hours']>=s0)&(wl['hours']<=s1)
            self.coi_line.set_data(wl['hours'][inside],boundary[inside])
        if spectrum is not None:
            stats=spectrum['stats']; f,p=spectrum['f'],spectrum['p']
            reliable=f>=stats['coi50_grid_cutoff_hz']
            values=[(spectrum['ff'][1:],spectrum['pf'][1:]),(spectrum['fs'],spectrum['ps']),
                    (f[reliable],(100*f*p)[reliable]),(f,p)]
            for line,(xx,yy) in zip(self.axb.lines[:4],values): line.set_data(xx,yy)
            for line,key in zip(self.axb.lines[4:6],('midpoint_frequency_hz','peak_frequency_hz')):
                line.set_xdata([stats[key],stats[key]])
            self.spec_twin.lines[0].set_data(f[reliable],(f*p/stats['peak_rectified_power_nT2'])[reliable])
            self.axb.patches[0].set_width(stats['coi50_grid_cutoff_hz']-4.2e-5)
            self.axb.patches[1].set_x(stats['q25_hz']); self.axb.patches[1].set_width(stats['q75_hz']-stats['q25_hz'])
            texts=self.axb.get_legend().texts
            texts[4].set_text(r'$1/f_{mid} = %d\ s$'%round(stats['midpoint_period_s']))
            texts[5].set_text(r'$1/f_{peak} = %d\ s$'%round(stats['peak_period_s']))
            for line,key in zip(self.reference_lines,('peak_period_s','midpoint_period_s')):
                line.set_ydata([stats[key],stats[key]])
        record=spectrogram_colors(wl,(x0,x1),limits['period'],limits['wavelet_color_max'],**colors)
        apply_colors(self.fig._spectrogram_mappable,self.fig._spectrogram_colorbar,record)
        payload['meta']['spectrogram_colors']=record
        payload['meta']['video_axes']=deepcopy(self.fixed_axes)
        payload['meta']['video_axes']['scalogram']['clim']=list(self.fig._spectrogram_mappable.get_clim())
        payload['meta']['layout']=self.layout
        payload['meta']['scalogram']=self.scalogram
