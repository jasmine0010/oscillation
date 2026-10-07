"""Eight-panel scientific figure; no date-specific measurement loading."""
import json
import numpy as np
import pycwt
from matplotlib.ticker import LogLocator, NullFormatter, FixedLocator, FuncFormatter, MaxNLocator
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from .spectra import draw, plt
from .trajectory import draw_trajectory
from .colors import spectrogram_colors, apply_colors


def display_time(t):
    return str(t.astype('datetime64[m]')).replace('T',' ')


def draw_scalogram_panel(fig,ad,cfg,wl,series,t,stats,*,x0,x1,s0,s1,period_max,color_max,video,meta,color_record=None):
    """Shared animation/standalone spectrogram artists; stats=None hides period lines."""
    if wl is not None:
        mesh=ad.pcolormesh(wl['hours'],wl['period'],wl['power_nT2'],cmap='coolwarm',
                       vmin=0,vmax=color_max,shading='nearest',rasterized=True)
    else:
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import Normalize
        mesh=ScalarMappable(norm=Normalize(0,color_max),cmap='coolwarm')
        ad.set_facecolor('.94')
        ad.text(.5,.5,'Scalogram unavailable: missing magnetic samples in context',
                ha='center',va='center',transform=ad.transAxes,fontsize=10)
    ad.set(yscale='log',ylim=(1,period_max),ylabel='Period [s]')
    ad.set_yticks([1,10,100,1000])
    ad.yaxis.set_minor_locator(FixedLocator([]))
    ad.yaxis.set_minor_formatter(NullFormatter())
    # CoI belongs to the transform actually displayed, in Fourier-period units.
    mother=pycwt.Morlet(6)
    coi_hours=wl['hours'] if wl is not None else np.linspace(x0,x1,1000)
    actual_coi=wl is not None and 'actual_coi_period_s' in wl
    if actual_coi:
        boundary=np.maximum(1,wl['actual_coi_period_s'])
    else:
        dist=np.maximum(0,np.minimum((coi_hours-s0)*3600,(s1-coi_hours)*3600))
        boundary=np.maximum(1,mother.flambda()**2*mother.coi()*dist)
    if wl is not None:
        ad.fill_between(coi_hours,np.minimum(boundary,period_max),period_max,color='.2',alpha=.22,lw=0,zorder=3)
        inside=np.ones(len(coi_hours),bool) if actual_coi else (coi_hours>=s0)&(coi_hours<=s1)
        ad.plot(coi_hours[inside],boundary[inside],'k--',alpha=.8,zorder=4)
    if stats is not None:
        ad.axhline(stats['peak_period_s'],color='k',ls='--',alpha=.8,zorder=5)
        ad.axhline(stats['midpoint_period_s'],color='r',ls='--',alpha=.75,zorder=5)
    ad.plot(t,series['contamination_period'],color='#b5e2b5',ls='--',alpha=1,zorder=5)
    box=ad.get_position()
    cbax=fig.add_axes([box.x1+.006,box.y0,.010,box.height])
    color_ticks=video['limits']['wavelet_ticks'] if video else ([20000,40000,60000,80000] if cfg.paper_limits else
        [float(value) for value in MaxNLocator(5).tick_values(0,color_max) if 0 <= value <= color_max])
    cb=fig.colorbar(mesh,cax=cbax,ticks=color_ticks)
    cb.ax._absolute_power_ticks = True
    meta['spectrogram_colorbar_format'] = 'absolute'
    cb.set_label(r'$P(f)\cdot f$',labelpad=6); cb.ax.tick_params(length=2,labelsize=10,pad=2)
    if video:
        apply_colors(mesh,cb,color_record)
        fig._spectrogram_mappable=mesh
        fig._spectrogram_colorbar=cb
        meta['spectrogram_colors']=color_record
    return mesh


def plot_figure(cfg,archive,series,half,meta,wl,*,spectrum=None,trajectory=None,video=None,save=True,review_overlay=None):
    from .style import RC, DPI, LABEL_SIZE, THIN_LINE_WIDTH, COLORBAR_TITLE_PAD, apply_style, interval_title
    plt.rcParams.update(RC)
    ROOT=cfg.output_dir
    x0,x1,s0,s1=[float(cfg.hours(t)) for t in [cfg.context_start,cfg.context_end,cfg.start,cfg.end]]
    seconds=lambda t: (t-cfg.context_start)/np.timedelta64(1,'s')
    steps=np.array([.25,.5,1,2,3,6,12,24,48,96,168])
    step=steps[np.argmin(abs((x1-x0)/steps-8))]
    major_ticks=np.arange(np.ceil(x0/step)*step,x1+1e-9,step)
    minor_ticks=np.arange(x0,x1+1e-9,step/4)
    multi_day=cfg.context_start.astype('datetime64[D]') != cfg.context_end.astype('datetime64[D]')
    def time_label(value,pos):
        t=cfg.day+np.timedelta64(round(value*3600),'s')
        text=str(t.astype('datetime64[m]'))
        return text[5:10]+'\n'+text[11:16] if multi_day else text[11:16]
    period_max=5500 if cfg.paper_limits else max(30,cfg.duration_seconds*.4)
    visible=None if wl is None else (wl['period']>=1)&(wl['period']<=period_max)
    color_max=90000 if cfg.paper_limits or wl is None else max(float(np.nanpercentile(wl['power_nT2'][visible],99.5)),1.)
    if video:
        period_max=video['limits']['period'][1]
        color_max=video['limits']['wavelet_color_max']
        color_record=spectrogram_colors(wl,(x0,x1),video['limits']['period'],color_max,
                                       **video.get('color_settings',{}))
        color_max=color_record['vmax'] or 1.
    # Left boxes remain square at their previous physical size.
    width,height=17.5,12.6
    fig=Figure(figsize=(7.2,5.184))
    fig._geometry_scale = .4114285714
    FigureCanvasAgg(fig)
    rect=lambda x,y,w,h:[x/width,y/height,w/width,h/height]
    if spectrum is None and not video:
        ff,pf=np.loadtxt(ROOT/'spectrum_fft.csv',delimiter=',',skiprows=1).T
        fs,ps=np.loadtxt(ROOT/'spectrum_fft_smoothed.csv',delimiter=',',skiprows=1).T
        spec=np.loadtxt(ROOT/'spectrum_wavelet.csv',delimiter=',',skiprows=1)
        stats=json.loads((ROOT/'provenance.json').read_text())['results']
    elif spectrum is not None:
        ff,pf=spectrum['ff'][1:],spectrum['pf'][1:]
        fs,ps=spectrum['fs'],spectrum['ps']
        spec=np.column_stack([spectrum['f'],spectrum['p']]); stats=spectrum['stats']
    else:
        stats=None
    if stats is not None:
        axb,b_twin=draw(np.r_[0,ff],np.r_[0,pf],fs,ps,spec[:,0],spec[:,1],stats,
                   fig=fig,rect=rect(1.05,.75,5.025,5.025),save=False)
    else:
        axb=fig.add_axes(rect(1.05,.75,5.025,5.025)); b_twin=axb.twinx()
        axb.set(xscale='log',yscale='log',xlabel='Frequency [Hz]',ylabel=r'PSD [$nT^2\,Hz^{-1}$]')
        b_twin.set_ylim(0,1)
        axb.text(.5,.5,'Spectrum unavailable\nMissing magnetic samples',ha='center',va='center',transform=axb.transAxes)
        axb.text(.985,.025,'(b)',ha='right',transform=axb.transAxes,fontsize=16)
    tr=trajectory if trajectory is not None else np.genfromtxt(ROOT/'trajectory_plasma_1min.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
    axa=draw_trajectory(fig,rect(1.05,6.55,5.025,5.025),rect(1.22,11.96,4.69,.21),
                        tr['UTC_bin_midpoint'].astype('datetime64[ns]'),tr['x_Rsun'],tr['y_Rsun'],
                        tr['red_x_Rsun'],tr['red_y_Rsun'],tr['Vr_km_s'],cfg=cfg,archive=archive,
                        limits=video['limits'] if video else None)
    # c,d are taller than e-h, matching the paper's relative row heights.
    left,rwidth,bottom,top=7.70,8.15,.75,11.575
    if video is not None:
        left, rwidth = 7.55, 8.30
    gap=.14
    unit=(top-bottom-5*gap)/6.5
    heights=np.array([1.25,1.25,1,1,1,1])*unit
    axes=[]; y=top
    for panel,h in zip('cdefgh',heights):
        y-=h
        ax=fig.add_axes(rect(left,y,rwidth,h),sharex=axes[0] if axes else None)
        ax.set_xlim(x0,x1)
        ax.axvspan(s0,s1,facecolor='tab:red',edgecolor='tab:red',alpha=.05 if video else .09)
        ax.tick_params(which='major',length=3,pad=2,labelbottom=panel=='h')
        ax.tick_params(which='minor',length=1.5)
        if panel != 'h':
            ax.tick_params(axis='x', which='both', bottom=False, top=False)
        ax.text(.988,.94,f'({panel})',transform=ax.transAxes,ha='right',va='top',fontsize=16,zorder=15)
        ax.xaxis.set_major_locator(FixedLocator(major_ticks))
        ax.xaxis.set_minor_locator(FixedLocator(minor_ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(time_label))
        axes.append(ax); y-=gap
    t=x0+seconds(series['t'])/3600
    ac,ad,ae,af,ag,ah=axes
    th=x0+np.arange(len(half))*.125/3600
    for i,color in enumerate(['C0','C1','C2']):
        ac.plot(th,half[:,i],color=color,lw=THIN_LINE_WIDTH,alpha=.48)
    ac.plot(th,np.linalg.norm(half,axis=1),color='black',alpha=.8)
    from matplotlib.lines import Line2D
    magnetic_legend = ac.legend([Line2D([],[],color=c,alpha=a) for c,a in [('k',.8),('C0',.5),('C1',.5),('C2',.5)]],
               [r'$|B|$',r'$B_r$',r'$B_t$',r'$B_n$'],ncol=4,frameon=False,loc='lower left',
               bbox_to_anchor=(0,1))
    magnetic_legend._outside_plot = True
    ac.set_ylabel('B [nT]'); ac.set_ylim(-800,850); ac.set_yticks([-500,0,500])
    title=interval_title(cfg.label,cfg.start,cfg.end)
    ac.set_title(title,loc='left',fontsize=8.65,pad=COLORBAR_TITLE_PAD)
    mesh=draw_scalogram_panel(fig,ad,cfg,wl,series,t,stats,x0=x0,x1=x1,s0=s0,s1=s1,
                             period_max=period_max,color_max=color_max,video=video,meta=meta,
                             color_record=color_record if video else None)
    ae.plot(t,series['V'][:,0],color='C2',alpha=.6,label=r'$V_{r,SPAN}$')
    ae.plot(t,series['Va'],color='C0',alpha=.72,label=r'$V_A$')
    ae.set(ylim=(0,740),ylabel='V [km/s]'); ae.set_yticks([0,200,400,600])
    ae.legend(loc='upper left',frameon=False,ncol=2)
    af.plot(t,series['sigma'],color='C0',alpha=.75)
    af.set(ylim=(-1.05,1.05),ylabel=r'$\sigma_c$'); af.set_yticks([-1,0,1])
    bf=af.twinx(); bf.plot(t,series['beta'],color='k',alpha=.85)
    bf.set(yscale='log',ylim=(.01,120),ylabel=r'Plasma $\beta$')
    bf.set_yticks([.1,10]); bf.yaxis.set_minor_formatter(NullFormatter())
    ag.plot(t,series['ne'],color='k',alpha=.85)
    ag.set(ylim=(1000,6500),ylabel=r'$N_{p,QTN}$ [cm$^{-3}$]'); ag.set_yticks([2000,4000,6000])
    bg=ag.twinx(); bg.plot(t,series['longitude'],color='C1',alpha=.7)
    bg.set(ylim=(144,174),ylabel='Carrington\nLongitude [deg]'); bg.set_yticks([150,160,170])
    ah.plot(t,series['tau'],color='red',alpha=.65)
    ah.set(yscale='log',ylim=(2.8,30),ylabel=r'$\tau_{adv}$ [Hr]')
    ah.set_yticks([3,5,10,20]); ah.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:g}'))
    ah.yaxis.set_minor_locator(LogLocator(base=10,subs=np.arange(2,10))); ah.yaxis.set_minor_formatter(NullFormatter())
    bh=ah.twinx(); bh.plot(t,series['R'],color='k',alpha=.85)
    bh.set(ylim=(11.45,13.25),ylabel='Heliocentric\nDistance [$R_\\odot$]'); bh.set_yticks([11.5,12,12.5,13])
    for twin in [bf,bg,bh]:
        twin.tick_params(which='major',length=3,pad=2)
        twin.tick_params(which='minor',length=1.5)
        twin.yaxis.label.set_size(11)
    if video:
        limits=video['limits']
        mapping={'spectrum':axb,'magnetic':ac,'velocity':ae,'beta':bf,'density':ag,
                 'longitude':bg,'advection':ah,'radius':bh}
        for key,axis in mapping.items():
            axis.set_ylim(limits[key]); axis.yaxis.set_major_locator(FixedLocator(limits[key+'_ticks']))
        axb.set_xlim(limits['frequency'])
        ad.set_ylim(limits['period'])
        ad.yaxis.set_major_locator(FixedLocator(limits['period_ticks']))
        peri=video.get('perihelion_time')
        if peri is not None:
            position=archive.positions(np.array([peri]))[0]
            axa.scatter(position[0],position[1],marker='D',s=25,color='#7b3294',zorder=9)
            old=axa.get_legend()
            axa.legend(list(old.legend_handles)+[Line2D([],[],color='#7b3294',marker='D',ls='none',markersize=4)],
                       [v.get_text() for v in old.texts]+['Perihelion'],loc='upper right',frameon=False)
        meta['video_axes']={key:dict(ylim=list(axis.get_ylim()),ticks=list(axis.get_yticks())) for key,axis in mapping.items()}
        meta['video_axes']['trajectory']={'xlim':list(axa.get_xlim()),'ylim':list(axa.get_ylim())}
        meta['video_axes']['scalogram']={'ylim':list(ad.get_ylim()),'clim':list(mesh.get_clim())}
    elif not cfg.paper_limits:
        for ax,values,positive in [(ac,np.r_[half.ravel(),np.linalg.norm(half,axis=1)],False),(ae,np.r_[series['V'][:,0],series['Va']],True),
                                   (ag,series['ne'],True),(bg,series['longitude'],False),
                                   (bh,series['R'],True),(bf,series['beta'],True),
                                   (ah,series['tau'],True)]:
            values=np.asarray(values); values=values[np.isfinite(values)]
            if positive: values=values[values>0]
            if not len(values): continue
            lo,hi=values.min(),values.max()
            if ax.get_yscale()=='log':
                ax.set_ylim(max(lo/1.3,1e-10),max(hi*1.3,lo*2))
                ax.yaxis.set_major_locator(LogLocator(base=10))
            else:
                pad=max((hi-lo)*.08,abs(hi)*.01,1e-6)
                ax.set_ylim(max(0,lo-pad) if positive else lo-pad,hi+pad)
                ax.yaxis.set_major_locator(MaxNLocator(4))
        axb.set_xlim(max(ff[0]*.7,1e-12),1.6)
        valid=spec[:,1][np.isfinite(spec[:,1]) & (spec[:,1]>0)]
        axb.set_ylim(max(valid.min()/20,1e-12),valid.max()*30)
        axb.yaxis.set_major_locator(LogLocator(base=10,numticks=6))
    for ax in [axa,axb]:
        p=ax.get_position(); assert abs(p.width*width-p.height*height)<1e-8
    meta['layout']={'figure_inches':[width,height],'left_panel_square_inches':5.025,
                    'right_column_panels':'c,d,e,f,g,h','solar_wind_rays_per_eight_hours':14}
    meta['scalogram']={'CWT_window_hours':float(x1-x0),'Morlet_omega0':6,'dj':1/12,
                       'power_definition':'2*dt*frequency*sum(abs(W_RTN)**2)',
                       'display_time_average_seconds':2,'selected_interval_COI_hours':cfg.duration_seconds/3600,
                       'coi':'Selected-window boundary overlay, matching evolution; context CWT remains continuous',
                       'note':'Displayed CoI uses selected-window limits rather than the larger context transform limits. PSD calculation is unchanged.'}
    if wl is not None and 'actual_coi_period_s' in wl:
        meta['scalogram'].pop('selected_interval_COI_hours')
        if wl.get('independent_display', False):
            meta['scalogram'].update(coi='actual display-context Fourier-period CoI; separate at gaps',
                note='Display CWT uses half-interval context on each side; PSD retains its original numerical padding and selected coefficients.')
        else:
            meta['scalogram'].update(coi='actual padded-transform Fourier-period CoI',
                support_period_s=wl['analysis_period_range_s'],
                note='PSD averages only fixed-interval coefficients from this padded CWT; FFT uses fixed interval only.')
    meta['sources']=list(archive.sources.values())
    meta['start_utc']=str(cfg.start); meta['end_utc_exclusive']=str(cfg.end)
    meta['beta_convention']=cfg.beta_convention
    meta['paper_limits']=cfg.paper_limits
    if review_overlay is not None:
        from .detection.islands import draw_outlines
        overlay_times=review_overlay['times']
        use=(overlay_times>=cfg.context_start)&(overlay_times<cfg.context_end)
        if use.sum()>1:
            draw_outlines(ad,cfg.hours(overlay_times[use]),review_overlay['period'],
                          review_overlay['labels'][:,use],review_overlay['target_band'],
                          show_outlines=review_overlay.get('show_outlines',False))
        meta['packet_outlines_visible']=bool(review_overlay.get('show_outlines',False))
        meta['detection_overlay']='Connected islands from the fixed search-context normalization; synopsis colors and transform context may differ.'
    apply_style(fig)
    if video is not None:
        from .style import apply_evolution_style
        apply_evolution_style(fig)
    legend_top = ac.get_legend().get_window_extent(fig.canvas.get_renderer()).y1
    title_y = ac.transAxes.inverted().transform((0, legend_top))[1]
    ac.set_title(title, loc='left', y=title_y,
                 fontsize=ac._left_title.get_fontsize(),
                 pad=getattr(fig, '_evolution_title_pad', COLORBAR_TITLE_PAD)).set_verticalalignment('bottom')
    if not save:
        return fig
    (ROOT/'figure1_provenance.json').write_text(json.dumps(meta,indent=2))
    from .figure_export import save_figure
    paths = save_figure(fig, ROOT/'figure1', formats=cfg.formats)
    plt.close(fig)
    return paths
