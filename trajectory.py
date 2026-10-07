"""Carrington trajectory and Mach-number display."""
import csv
import json
import numpy as np
from scipy.constants import mu_0, proton_mass
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from .spectra import plt
from .data import bin_mean as _bin_mean, R_SUN_KM
from .magnetic import magnetic_mean

def draw_solar_grid(ax, grid_end):
    """Shared synopsis decoration: discrete points and dashed major rings."""
    from .style import LINE_WIDTH
    dot_angles = np.deg2rad(np.arange(0, 360, 5))
    for rr in np.arange(2, grid_end, max(1,int(np.ceil(grid_end/150)))):
        if rr % 10 == 0:
            ax.add_patch(Circle((0, 0), rr, fill=False, edgecolor='0.65',
                                linewidth=LINE_WIDTH, linestyle='--', alpha=1, zorder=0))
        else:
            ax.plot(rr*np.cos(dot_angles), rr*np.sin(dot_angles),
                    linewidth=LINE_WIDTH, linestyle='none', marker='o', markersize=1.25,
                    markeredgewidth=0, color='0.65', alpha=1, zorder=0)


def draw_sun_symbol(ax, *, zorder=8):
    """Shared stylized solar-center symbol, independent of measurements."""
    ax.add_patch(Circle((0, 0), 2, facecolor='white', edgecolor='none', zorder=zorder))
    ax.add_patch(Circle((0, 0), 1, facecolor='white', edgecolor='black', zorder=zorder+1))
    ax.add_patch(Circle((0, 0), .55, facecolor='black', edgecolor='black', zorder=zorder+2))


def draw_trajectory(fig, rect, cbar_rect, t, x, y, xr, yr, vr, *, cfg, archive, limits=None):
    from .style import THIN_LINE_WIDTH
    T1, STREAM0, STREAM1, REFERENCE = cfg.trajectory_end, cfg.start, cfg.end, cfg.reference
    ax = fig.add_axes(rect)
    ax.set_aspect('equal')
    ax.set_xlim(-22.5, 10)
    ax.set_ylim(-13, 19.5)
    ax.set_xlabel(r'$X[R_{\odot}]$', labelpad=0)
    ax.set_ylabel(r'$Y[R_{\odot}]$', labelpad=0)
    ax.set_xticks(np.arange(-20, 11, 5))
    ax.set_yticks(np.arange(-10, 16, 5))
    ax.tick_params(length=3, pad=2)
    # Discrete dots every 5 degrees match the paper's sparse circular guides.
    # Keep the heavier dashed circles every 10 Rs unchanged.
    grid_end=41 if limits is None else int(np.ceil(max(abs(v) for k in ['trajectory_x','trajectory_y'] for v in limits[k])))+2
    draw_solar_grid(ax, grid_end)
    # The same dots delineate the 5-degree radial guides. Do not join them
    # with densely dotted spokes, which would obscure the paper's point grid.
    cmap = plt.get_cmap('inferno')
    norm = Normalize(*(limits['wind_color'] if limits else (100,600)), clip=True)
    # Exactly 14 evenly spaced ray times inside each eight-hour marker interval.
    # Center samples between bin edges so no ray coincides with a black dot.
    step = 8*3600/14
    relative = (t-REFERENCE)/np.timedelta64(1, 's')
    k = np.arange(np.floor(relative.min()/step), np.ceil(relative.max()/step))
    rt = (k+.5)*step
    rt = rt[(rt >= relative.min()) & (rt <= relative.max())]
    rv = np.interp(rt, relative, vr)
    points = np.column_stack([np.interp(rt, relative, x), np.interp(rt, relative, y)])
    good = np.isfinite(rv)
    rv, points = rv[good], points[good]
    rays = np.stack([np.zeros_like(points), points], axis=1)
    collection = LineCollection(rays, cmap=cmap, norm=norm, linewidths=THIN_LINE_WIDTH, alpha=.7,
                                zorder=1)
    collection.set_array(rv)
    ax.add_collection(collection)
    ax.plot(xr, yr, color='red', alpha=.75, zorder=2)
    ax.plot(x, y, color='black', zorder=3)
    # Include exact stream endpoints, not just the 1-minute grid centers.
    stream_t = np.r_[np.arange(STREAM0, STREAM1, np.timedelta64(60, 's')),STREAM1]
    stream = archive.positions(stream_t)
    ax.plot(stream[:, 0], stream[:, 1], color='cyan', lw=1.25, zorder=5)
    marker_t = np.arange(REFERENCE, T1, np.timedelta64(8, 'h'))
    if len(marker_t) == 0:
        marker_t = np.array([cfg.start])
    marks = archive.positions(marker_t)
    ax.scatter(marks[:, 0], marks[:, 1], s=15, c='black', zorder=6)
    ax.scatter(marks[0, 0], marks[0, 1], s=22, c='green', zorder=7)
    # Stylized solar-center symbol, as in the paper.
    draw_sun_symbol(ax)
    ax.legend([Line2D([], [], color='cyan', lw=1.25),
               Line2D([], [], color='red'),
               Line2D([], [], marker='o', color='green', ls='none', markersize=3)],
              ['Selected Stream', r'$R\cdot\sqrt{M_A}$', f'{cfg.label}: {str(REFERENCE.astype("datetime64[m]")).replace("T"," ")}'],
              loc='upper right', frameon=False)
    ax.text(.98, .025, '(a)', ha='right', va='bottom', transform=ax.transAxes, fontsize=16)
    cax = fig.add_axes(cbar_rect)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                      orientation='horizontal', ticks=np.arange(100, 601, 100) if limits is None else limits['wind_ticks'])
    cb.ax.set_title('Solar Wind Speed [km/s]', fontsize=11, pad=5)
    cb.ax.tick_params(length=2, labelsize=9, pad=2)
    if limits is not None:
        from matplotlib.ticker import FixedLocator
        ax.set_xlim(limits['trajectory_x']); ax.set_ylim(limits['trajectory_y'])
        ax.xaxis.set_major_locator(FixedLocator(limits['trajectory_xticks']))
        ax.yaxis.set_major_locator(FixedLocator(limits['trajectory_yticks']))
    elif not cfg.paper_limits:
        # Square extent for any Carrington quadrant; include Sun and trajectory.
        finite = np.isfinite(xr) & np.isfinite(yr)
        xx = np.r_[-2,2, x, xr[finite]]; yy = np.r_[-2,2, y, yr[finite]]
        cx, cy = (xx.min()+xx.max())/2, (yy.min()+yy.max())/2
        span = max(np.ptp(xx), np.ptp(yy), 4)*1.1
        ax.set_xlim(cx-span/2, cx+span/2); ax.set_ylim(cy-span/2, cy+span/2)
        from matplotlib.ticker import MaxNLocator
        ax.xaxis.set_major_locator(MaxNLocator(7)); ax.yaxis.set_major_locator(MaxNLocator(7))
    return ax



def compute_trajectory(inputs,cfg,archive,*,export=True):
    ROOT, T0, T1 = cfg.output_dir, cfg.trajectory_start, cfg.trajectory_end
    STREAM0, STREAM1, REFERENCE = cfg.start, cfg.end, cfg.reference
    CADENCE = 60
    vr_raw = inputs['v'][:,0].copy()
    vr_raw[(vr_raw<=0)|(vr_raw>10000)] = np.nan
    raw = dict(spi_t=inputs['st'], vr=vr_raw, spi_r=inputs['spi_r'],
               mag_t=inputs['bt'], mag=np.linalg.norm(inputs['b'],axis=1),
               qtn_t=inputs['qt'], ne=inputs['ne'])
    def bin_mean(t,y,grid):
        return _bin_mean(t,y,CADENCE,T0,T1)
    grid = np.arange(T0, T1, np.timedelta64(CADENCE, 's'))
    t = grid + np.timedelta64(CADENCE // 2, 's')
    vr = bin_mean(raw['spi_t'], raw['vr'], grid)
    b = magnetic_mean(inputs,CADENCE,T0,T1,magnitude=True)
    # Interpolate valid QTN densities in time, as described in Section 2.2.
    sec = (raw['qtn_t'] - T0) / np.timedelta64(1, 's')
    target = (t - T0) / np.timedelta64(1, 's')
    ne = np.interp(target, sec, raw['ne'], left=np.nan, right=np.nan)
    va = b * 1e-9 / np.sqrt(mu_0 * proton_mass * ne * 1e6) / 1e3
    ma = vr / va
    xyz = archive.positions(t)
    radius = np.linalg.norm(xyz, axis=1)
    # Equatorial Cartesian projection of the actual 3-D Carrington trajectory.
    x, y = xyz[:, 0], xyz[:, 1]
    xr, yr = x * np.sqrt(ma), y * np.sqrt(ma)
    lon = np.degrees(np.arctan2(y, x)) % 360
    spi_radius = bin_mean(raw['spi_t'], raw['spi_r'], grid) / R_SUN_KM
    discrepancy = np.abs(radius - spi_radius)
    meta = dict(
        context_start_utc=str(T0), context_end_utc_exclusive=str(T1),
        context_padding_hours=cfg.trajectory_padding_seconds/3600, context_window_status='configurable; default inferred from published extent',
        selected_stream_start_utc=str(STREAM0), selected_stream_end_utc=str(STREAM1),
        reference_marker_utc=str(REFERENCE), cadence_seconds=CADENCE,
        display=dict(solar_wind_rays_per_eight_hours=14,
                     solar_wind_ray_spacing_seconds=8*3600/14,
                     circular_minor_grid='round dots every 5 degrees',
                     circular_major_grid='dashed circles every 10 solar radii'),
        frame='SPICE IAU_SUN, geometric Sun-centered, equatorial x-y projection',
        solar_radius_km=R_SUN_KM,
        radial_velocity='SPAN-i VEL_RTN_SUN[:,0], Sun frame, minute means',
        magnetic_strength='minute mean of instantaneous vector magnitude',
        density='linear interpolation of valid QTN electron density, n_p=n_e',
        qtn_quality_filter='accepted flags 1,2,4 when available',
        missing_vr_bins=int(np.sum(~np.isfinite(vr))),
        missing_magnetic_bins=int(np.sum(~np.isfinite(b))),
        missing_density_bins=int(np.sum(~np.isfinite(ne))),
        median_spice_vs_span_radius_difference_Rsun=float(np.nanmedian(discrepancy)),
        max_spice_vs_span_radius_difference_Rsun=float(np.nanmax(discrepancy)),
        sources=list(archive.sources.values()))
    select = (t >= STREAM0) & (t <= STREAM1)
    meta['selected_stream'] = dict(
        radius_range_Rsun=[float(radius[select].min()), float(radius[select].max())],
        longitude_range_deg=[float(lon[select].min()), float(lon[select].max())],
        median_vr_km_s=float(np.nanmedian(vr[select])),
        median_va_km_s=float(np.nanmedian(va[select])),
        median_M_A=float(np.nanmedian(ma[select])))
    if not export:
        return dict(UTC_bin_midpoint=t, x_Rsun=x, y_Rsun=y, z_Rsun=xyz[:,2],
                    R_Rsun=radius, Carrington_longitude_deg=lon, Vr_km_s=vr,
                    mean_B_nT=b, ne_QTN_cm3=ne, Va_km_s=va, M_A=ma,
                    red_x_Rsun=xr, red_y_Rsun=yr),meta
    (ROOT / 'trajectory_provenance.json').write_text(json.dumps(meta, indent=2), encoding='utf8')
    with (ROOT / 'trajectory_plasma_1min.csv').open('w', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['UTC_bin_midpoint', 'x_Rsun', 'y_Rsun', 'z_Rsun', 'R_Rsun',
                         'Carrington_longitude_deg', 'Vr_km_s', 'mean_B_nT',
                         'ne_QTN_cm3', 'Va_km_s', 'M_A', 'R_sqrt_MA_Rsun',
                         'red_x_Rsun', 'red_y_Rsun'])
        for i in range(len(t)):
            writer.writerow([str(t[i]), *xyz[i], radius[i], lon[i], vr[i], b[i],
                             ne[i], va[i], ma[i], radius[i]*np.sqrt(ma[i]), xr[i], yr[i]])

