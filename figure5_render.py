"""Calculation-independent renderer for Huang-style Figure 5 tables."""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter
import numpy as np


RADIAL_BIN_CENTERS = np.array([12.3,14.0,16.0,18.3,21.0,24.0,27.5,31.3,35.9,41.0,47.0,53.7,61.5,70.2])
ADVECTION_BIN_CENTERS = np.array([5.94,6.92,8.03,9.35,10.86,12.65,14.69,17.11,19.87,23.14,26.88,31.30,36.46,42.34,49.31])
SAVE_DPI = 200
ONE_PIXEL_POINTS = 72.0 / SAVE_DPI


def _thicker(width: float) -> float:
    """Add one output pixel to a Matplotlib width expressed in points."""
    return width + ONE_PIXEL_POINTS


@dataclass(frozen=True)
class Figure5Config:
    radial_centers: tuple[float, ...] = tuple(RADIAL_BIN_CENTERS)
    advection_centers: tuple[float, ...] = tuple(ADVECTION_BIN_CENTERS)
    axis_mode: str = "fixed"
    radial_limits: tuple[float, float] = (10.0,80.0)
    advection_limits: tuple[float, float] = (5.0,55.0)
    period_limits: tuple[float, float] = (1.0,26.0)
    axis_margin_fraction: float = 0.05
    extend_bins_to_data: bool = False
    omit_first_summary_panels: tuple[str, ...] = ()


def _padded_log_limits(rows, key, margin_fraction=0.05):
    """Return positive data limits padded in logarithmic display space."""
    values=np.asarray([row.get(key,np.nan) for row in rows],float)
    values=values[np.isfinite(values)&(values>0)]
    if not len(values): return (1.0,10.0)
    low,high=np.log10([values.min(),values.max()])
    span=high-low
    if span==0: span=0.1
    return tuple(10**np.array([low-margin_fraction*span,high+margin_fraction*span]))


def _extended_centers(centers, rows, key):
    """Extend the published logarithmic bins until every positive value is covered."""
    centers=np.asarray(centers,float)
    values=np.asarray([row.get(key,np.nan) for row in rows],float)
    values=values[np.isfinite(values)&(values>0)]
    if not len(values): return centers
    lower_ratio=centers[1]/centers[0]
    upper_ratio=centers[-1]/centers[-2]
    while values.min()<_edges(centers)[0]:
        centers=np.r_[centers[0]/lower_ratio,centers]
    while values.max()>=_edges(centers)[-1]:
        centers=np.r_[centers,centers[-1]*upper_ratio]
    return centers


def write_json(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.partial')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False,default=str),encoding='utf8')
    temporary.replace(path)


def export_csv(path,rows):
    fields=sorted(set().union(*(row.keys() for row in rows))) if rows else ['encounter']
    with Path(path).open('w',newline='',encoding='utf8') as stream:
        writer=csv.DictWriter(stream,fields);writer.writeheader();writer.writerows(rows)


def _edges(centers):
    centers=np.asarray(centers,float); logs=np.log(centers)
    middle=(logs[:-1]+logs[1:])/2
    return np.exp(np.r_[logs[0]-(middle[0]-logs[0]),middle,logs[-1]+(logs[-1]-middle[-1])])


def binned(rows,key,centers,minimum_count=1):
    x=np.array([np.nan if row.get(key) is None else row[key] for row in rows],float)
    y=np.array([row['midpoint_period_s']/60 for row in rows],float)
    good=np.isfinite(x)&np.isfinite(y)&(x>0)&(y>0);x=x[good];y=y[good]
    result=[]
    for center,lo,hi in zip(centers,_edges(centers)[:-1],_edges(centers)[1:]):
        use=(x>=lo)&(x<hi)
        if use.sum()>=minimum_count:
            logs=np.log(y[use]); spread=logs.std(ddof=1) if use.sum()>1 else 0
            result.append((center,np.exp(logs.mean()),np.exp(logs.mean()-spread),np.exp(logs.mean()+spread),use.sum()))
    return np.asarray(result,float)


def _tracks(rows,label,intervals):
    limits=intervals[label]; start=np.datetime64(limits['start']); end=np.datetime64(limits['end'])
    selected=[]
    for row in rows:
        if row['encounter']!=label: continue
        left=np.datetime64(row['start_utc']);right=np.datetime64(row['end_utc_exclusive']);center=left+(right-left)//2
        if start<=center<=end:selected.append(row)
    return sorted(selected,key=lambda row:row['heliocentric_distance_Rsun'])


def plot(rows,alfvenic,config,path,*,track_rows=None,track_intervals=None,minimum_bin_count=1):
    intervals={} if track_intervals is None else track_intervals
    tracks={label:_tracks(track_rows if track_rows is not None else rows,label,intervals) for label in intervals}
    text_size=10; title_size=11; panel_size=14
    style={'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':text_size,
        'axes.titlesize':text_size,'axes.labelsize':text_size,'xtick.labelsize':text_size,'ytick.labelsize':text_size,
        'legend.fontsize':text_size,'axes.linewidth':_thicker(.65),'axes.edgecolor':'.28','mathtext.fontset':'dejavusans',
        'xtick.major.width':_thicker(.6),'ytick.major.width':_thicker(.6),
        'xtick.minor.width':_thicker(.45),'ytick.minor.width':_thicker(.45),
        'savefig.facecolor':'white'}
    with plt.rc_context(style):
        fig,axes=plt.subplots(2,2,figsize=(9.16,7.59),sharey=False)
        specs=[(rows,'heliocentric_distance_Rsun','(a)',config.radial_centers,False),
               (alfvenic,'heliocentric_distance_Rsun','(b)',config.radial_centers,True),
               (rows,'advection_hours','(c)',config.advection_centers,False),
               (alfvenic,'advection_hours','(d)',config.advection_centers,True)]
        for ax,(subset,key,label,centers,show_tracks) in zip(axes.flat,specs):
            x=np.array([np.nan if row.get(key) is None else row[key] for row in subset],float)
            y=np.array([row['midpoint_period_s']/60 for row in subset],float)
            ax.scatter(x,y,s=14,facecolors='none',edgecolors=(0,0,0,.10),linewidths=_thicker(.5),rasterized=True,zorder=1)
            track_handles=[]
            if show_tracks:
                for track_label,track in tracks.items():
                    handle,=ax.plot([row[key] for row in track],[row['midpoint_period_s']/60 for row in track],
                        'o--',color=intervals[track_label]['color'],lw=_thicker(.75),ms=1.35,
                        mew=_thicker(0),alpha=.9,label=track_label,zorder=2)
                    track_handles.append(handle)
            summary_centers=_extended_centers(centers,subset,key) if config.extend_bins_to_data else centers
            summary=binned(subset,key,summary_centers,minimum_bin_count)
            if label in config.omit_first_summary_panels and len(summary):
                summary=summary[1:]
            mean=None
            if len(summary):
                mean=ax.errorbar(summary[:,0],summary[:,1],yerr=[summary[:,1]-summary[:,2],summary[:,3]-summary[:,1]],
                    fmt='o--',color='#d62728',lw=_thicker(.85),elinewidth=_thicker(.85),
                    markeredgewidth=_thicker(1.0),ms=2.6,capsize=2.6,capthick=_thicker(.85),zorder=4)
            limit=ax.axhline(13,color='black',ls='-.',lw=_thicker(.8),zorder=3)
            for value in (3,5):ax.axhline(value,color='.48',ls='--',lw=_thicker(.7),zorder=0)
            ax.set_xscale('log');ax.set_yscale('log')
            if config.axis_mode=="fixed":
                ax.set_ylim(config.period_limits)
            elif config.axis_mode=="adaptive":
                axis_rows=[dict(row,midpoint_period_minutes=row['midpoint_period_s']/60) for row in subset]
                ax.set_ylim(_padded_log_limits(axis_rows,'midpoint_period_minutes',config.axis_margin_fraction))
            else:
                raise ValueError(f"Unknown Figure 5 axis mode: {config.axis_mode}")
            yticks=[1,2,3,5,10,20];ax.yaxis.set_major_locator(FixedLocator(yticks));ax.yaxis.set_major_formatter(FixedFormatter(list(map(str,yticks))))
            ax.yaxis.set_minor_formatter(NullFormatter())
            if key=='heliocentric_distance_Rsun':
                xticks=[10,20,30,40,50,60,70,80]
                fixed_limits=config.radial_limits
            else:
                xticks=[4,5,6,7,8,9,10,20,30,40,50,60]
                fixed_limits=config.advection_limits
            limits=fixed_limits if config.axis_mode=="fixed" else _padded_log_limits(subset,key,config.axis_margin_fraction)
            ax.set_xlim(limits);ax.xaxis.set_major_locator(FixedLocator(xticks));ax.xaxis.set_major_formatter(FixedFormatter(list(map(str,xticks))))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.text(.025,.965,label,transform=ax.transAxes,ha='left',va='top',fontsize=panel_size)
            handles=[];labels=[]
            if mean is not None:handles.append(Line2D([],[],color='#d62728',ls='--',lw=_thicker(.85),
                marker='o',markersize=2.6,markeredgewidth=_thicker(1.0)));labels.append('Binned Mean')
            if show_tracks:handles.extend(track_handles);labels.extend(intervals)
            handles.append(limit);labels.append('4Hr-Win Limit: 13 min')
            ax.legend(handles,labels,frameon=False,loc='lower right',handlelength=2.15,borderpad=.25,labelspacing=.32,handletextpad=.6)
            ax.tick_params(which='major',direction='out',length=3,width=_thicker(.6),labelleft=True,pad=2,colors='.18')
            ax.tick_params(which='minor',direction='out',length=1.7,width=_thicker(.45),colors='.18')
        axes[0,0].set_title(f'4-Hour Sliding Window, N={len(rows)}',fontsize=title_size,pad=3)
        axes[0,1].set_title(r'$|\sigma_c|>0.75$ & $\eta_{QTN}>50\%$, N='+str(len(alfvenic)),fontsize=title_size,pad=3)
        for ax in axes[:,0]:ax.set_ylabel(r'$1/f_{mid}$ [min]',fontsize=title_size)
        for ax in axes[0,:]:ax.set_xlabel(r'$R[R_{\odot}]$',fontsize=title_size,labelpad=1)
        for ax in axes[1,:]:ax.set_xlabel(r'$\tau_{adv}$ [Hr]',fontsize=title_size,labelpad=1)
        fig.subplots_adjust(left=.062,right=.982,bottom=.064,top=.964,wspace=.10,hspace=.15)
        fig.savefig(path,dpi=SAVE_DPI);plt.close(fig)
