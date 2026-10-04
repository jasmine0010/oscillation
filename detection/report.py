"""Small review plots and a plain HTML index; detection never uses these colors."""
from pathlib import Path
import html
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
import matplotlib.dates as mdates
from matplotlib.ticker import LogLocator, FuncFormatter, NullFormatter
from ..colors import spectrogram_colors, apply_colors


def band_guide(fig, spectrogram_axis, config):
    """Review-only highlighted period bands, without tinting physical Q colors."""
    box = spectrogram_axis.get_position()
    guide = fig.add_axes([0.879, box.y0, 0.025, box.height])
    guide.set(yscale='log',ylim=spectrogram_axis.get_ylim(),xlim=(0,1))
    guide.set_xticks([])
    guide.set_yticks([])
    guide.set_yticks([],minor=True)
    guide.set_facecolor('#f4f4f4')
    handles = []
    for name,bounds,color in (
        ('Shorter comparison',config.shorter_period_band_s,'#4c78a8'),
        ('Target',config.period_band_s,'#59a14f'),
        ('Longer comparison',config.longer_period_band_s,'#e39c35'),
    ):
        handles.append(guide.axhspan(*bounds,color=color,alpha=.7,
            label=f'{name}: {bounds[0]:g}–{bounds[1]:g} s'))
    guide.set_title('Bands',fontsize=8)
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.997),
               ncol=3,frameon=False)
    return guide


def diagnostic_power(times, power, normalization):
    """Display saved detection ratios; do not recompute percentiles or decisions."""
    times = np.asarray(times)
    scale = np.full(len(times), np.nan)
    local = normalization.get('context') == 'local_eight_hour_fixed_UTC_ownership'
    if local:
        owners = np.zeros(len(times), dtype=int)
        for context in normalization['local_contexts']:
            use = ((times >= np.datetime64(context['start_utc'])) &
                   (times < np.datetime64(context['end_utc_exclusive'])))
            owners[use] += 1
            maximum = context['colors']['vmax']
            if maximum is not None:
                if not np.isfinite(maximum) or maximum <= 0:
                    raise ValueError('Invalid saved diagnostic normalization.')
                scale[use] = maximum
        if not np.all(owners == 1):
            raise ValueError('Diagnostic columns must have exactly one saved context owner.')
    elif normalization['vmax'] is not None:
        scale[:] = normalization['vmax']
    return np.asarray(power, dtype=float) / scale[None, :], local


def review_plot(path,times,period,power,evidence,candidates,config,label,*,islands=None):
    from ..style import RC, DPI, apply_style
    from matplotlib import rcParams
    rcParams.update(RC)
    fig = Figure(figsize=(14, 8))
    FigureCanvasAgg(fig)
    axes = fig.subplots(4, 1, sharex=True, height_ratios=[2.5, 1, 1, 1])
    fig.subplots_adjust(left=.08,right=.87,bottom=.13,top=.93,hspace=.15)
    dates = mdates.date2num(times.astype('datetime64[ms]').astype(object))
    wave = dict(hours=np.arange(len(times)), period=period, power_nT2=power)
    period_limits = (config.shorter_period_band_s[0] * 2 / 3, config.longer_period_band_s[1] * 5 / 3)
    colors = spectrogram_colors(wave, (0, len(times)), period_limits, 1)
    if islands is not None:
        colors = islands['normalization']
        period_limits = config.island_period_range_s
    shown = power
    normalized = islands is not None
    local = False
    if normalized:
        local = colors.get('context') == 'local_eight_hour_fixed_UTC_ownership'
        if local:
            contexts = [c for c in colors['local_contexts']
                        if np.datetime64(c['start_utc']) <= times[0]
                        and np.datetime64(c['end_utc_exclusive']) > times[-1]]
            if len(contexts) != 1:
                raise ValueError('Physical-power diagnostics require one saved scale per panel.')
            colors = contexts[0]['colors']
    ax = axes[0]
    mesh = ax.pcolormesh(dates, period, shown, cmap='coolwarm', shading='nearest', vmin=0, vmax=colors['vmax'] or 1)
    ax.set(yscale='log',ylim=period_limits,ylabel='Period [s]')
    if islands is not None:
        from .islands import draw_outlines
        draw_outlines(ax,dates,period,islands['labels'],config.period_band_s)
    ticks = sorted(set([*period_limits, *config.period_band_s, *config.shorter_period_band_s, *config.longer_period_band_s]))
    ax.set_yticks(ticks)
    ax.set_yticklabels([f'{v:g}' for v in ticks],fontsize=8)
    ax.yaxis.set_minor_formatter(NullFormatter())
    for bound in config.period_band_s:
        ax.axhline(bound,color='black',ls='--')
    for band in (config.shorter_period_band_s,config.longer_period_band_s):
        for bound in band:
            ax.axhline(bound,color='.3',ls=':')
    ax.set_title(f'{label}: provisional detection diagnostics (not confirmed waves)',loc='left',fontsize=12)
    band_guide(fig,ax,config)
    box = ax.get_position()
    cb = fig.colorbar(mesh, cax=fig.add_axes([0.925, box.y0, 0.012, box.height]))
    apply_colors(mesh,cb,colors)
    cb.set_label(r'$fP(f,t)$ [nT$^2$]')
    if normalized and colors['vmax'] is not None:
        cutoff = config.island_power_threshold * colors['vmax']
        cb.ax.axhline(cutoff, color='black')
        cb.ax.set_title(f'{config.island_power_threshold:.0%} cutoff\n{cutoff:.3g} nT²', fontsize=8, pad=7)
    ratios = np.r_[evidence['shorter_contrast'], evidence['longer_contrast']]
    finite = ratios[np.isfinite(ratios)]
    top = max(4, float(finite.max()) * 1.05) if len(finite) else 4
    for key,color,label_text in [('shorter_contrast','tab:blue','vs shorter band'),('longer_contrast','tab:orange','vs longer band')]:
        values = evidence[key]
        axes[1].plot(dates,np.minimum(values,top),color=color,label=label_text)
        # An infinite ratio means positive target Q with exactly zero neighbor Q.
        axes[1].scatter(dates[np.isposinf(values)],np.full(np.isposinf(values).sum(),top),s=9,marker='^',color=color)
    axes[1].set(yscale='log',ylim=(.1,top),ylabel='Mean Q\ncontrast')
    axes[1].legend(loc='upper right',ncol=2,frameon=False)
    axes[1].yaxis.set_major_locator(LogLocator(numticks=4))
    axes[1].yaxis.set_major_formatter(FuncFormatter(lambda value,_:f'{value:g}'))
    axes[1].yaxis.set_minor_formatter(NullFormatter())
    axes[2].plot(dates,evidence['ridge_period_s'],color='.5',label='Strongest peak in comparison range')
    axes[2].plot(dates,evidence['target_peak_period_s'],color='tab:green',label='Strongest target-local peak')
    axes[2].axhspan(*config.period_band_s,color='tab:blue',alpha=.13)
    axes[2].set(yscale='log',ylim=(period_limits[0],config.longer_period_band_s[1]*1.03),ylabel='Peak\nperiod [s]')
    axes[2].legend(loc='upper right',ncol=2,frameon=False)
    axes[3].plot(dates,evidence['local_band_fraction'],color='black')
    axes[3].scatter(dates[evidence['active']],evidence['local_band_fraction'][evidence['active']],s=3,color='tab:blue')
    axes[3].set(ylim=(0,1),ylabel='Target energy /\n45–360 s energy',xlabel='UTC')
    # The denominator follows custom settings, too.
    axes[3].set_ylabel(f'Target energy /\n{config.shorter_period_band_s[0]:g}–{config.longer_period_band_s[1]:g} s energy')
    from .core import runs
    for axis in axes:
        for a,b in runs(~evidence['assessed']):
            axis.axvspan(dates[a]-1/86400,dates[b-1]+1/86400,color='.5',alpha=.22)
        for r in candidates:
            start = mdates.date2num(np.datetime64(r['start_utc']).astype('datetime64[ms]').astype(object))
            end = mdates.date2num(np.datetime64(r['end_utc_exclusive']).astype('datetime64[ms]').astype(object))
            axis.axvspan(start,end,color='tab:orange',alpha=.12)
        axis.set_xlim(dates[0]-1/86400,dates[-1]+1/86400)
    axes[-1].xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4,maxticks=9))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%m-%d\n%H:%M'))
    color_note = 'One fixed search-wide color scale | Turquoise: islands' if islands is not None else 'Colors scale independently'
    if normalized:
        color_note = ('Local' if local else 'Search-wide (legacy run)') + ' physical-power scale; cutoff marked | Turquoise: islands'
    fig.text(.08,.018,'Orange: proposed intervals | Blue: active evidence | Gray: unassessed | '+color_note,fontsize=9)
    temporary = Path(path).with_suffix('.partial.png')
    apply_style(fig)
    fig.savefig(temporary,dpi=DPI)
    temporary.replace(path)


COI_NOTE = ('Dotted lines delimit the selected interval; the dashed curve marks the CoI. '
            'Wavelets use 250 s of measured context on each side; spectral averaging and FFTs use the selected interval.')


def figure_error(row):
    """An intentionally omitted short audit figure is not a rendering failure."""
    error = row.get('full_figure_error', '')
    if error == 'Below five-minute figure API floor.' and row.get('duration_seconds', 0) < 300:
        return ''
    return error


def display_value(value, field=''):
    """Presentation only; exported numerical values retain their precision."""
    if value is None:
        return 'unavailable'
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return str(value)
    if isinstance(value, (int, float, np.number)) and not isinstance(value, bool):
        if 'fraction' in field or field == 'occupancy':
            return f'{value:.1%}'
        if 'period' in field or field.endswith('_s'):
            return f'{value:.1f}'
        if isinstance(value, (float, np.floating)):
            return f'{value:.3g}'
    if field in ('start_utc', 'end_utc_exclusive'):
        return str(value).replace('T', ' ').split('.')[0]
    return str(value)


def review_table(rows, columns):
    escape = lambda value: html.escape(str(value), quote=True)
    header = ''.join(f'<th>{escape(name)}</th>' for name in columns)
    body = ''.join('<tr>' + ''.join(
        '<td>' + escape(display_value(row.get(name, ''), name)) + '</td>' for name in columns
    ) + '</tr>' for row in rows)
    return '<div class="scroll"><table><tr>' + header + '</tr>' + body + '</table></div>'


def synopsis_content(output, row, title):
    escape = lambda value: html.escape(str(value), quote=True)
    if row.get('full_figure'):
        link = escape(Path(row['full_figure']).relative_to(output).as_posix())
        return f'<a href="{link}"><img src="{link}" loading="lazy" alt="{escape(title)} eight-panel synopsis"></a>'
    error = figure_error(row)
    if error:
        return '<p>Figure error: ' + escape(error) + '</p>'
    note = row.get('full_figure_note') or row.get('full_figure_error') or 'Audit plot not requested.'
    return '<p>Not generated — ' + escape(note) + '</p>'


def interval_flags(row, packets):
    """Keep short-duration evidence visible without exposing width diagnostics."""
    flags = set(filter(None, row.get('quality_flags', '').split(';')))
    for packet in packets:
        if (packet.get('start_utc') and packet.get('end_utc_exclusive')
                and np.datetime64(packet['start_utc']) < np.datetime64(row['end_utc_exclusive'])
                and np.datetime64(packet['end_utc_exclusive']) > np.datetime64(row['start_utc'])):
            flags.update(filter(None, packet.get('quality_flags', '').split(';')))
    return '; '.join(sorted(flags))


def write_index(output,candidates,plots,coverage,config,label,audit=(),*,packets=(),islands=None,manual=(),final_candidates=(),selection_complete=False,export_timeline_csv=False):
    from .core import active_fraction_definition
    from .final_selection import SELECTION_NOTE
    output = Path(output)
    escape = lambda value: html.escape(str(value), quote=True)
    complete = selection_complete or bool(final_candidates)
    originals = {row.get('id'): row for row in candidates}
    finals = list(final_candidates)
    results = list(audit) if audit else list(candidates)
    rows = []
    accepted_figures = []
    for index, selected in enumerate(finals, 1):
        # Boundaries, spectra and fractions always come from final selection.
        title = f'Interval {index}'
        flags = interval_flags({**originals.get(selected.get('id'), {}), **selected}, packets)
        duration = selected.get('duration_seconds')
        if duration is None:
            duration = float((np.datetime64(selected['end_utc_exclusive']) - np.datetime64(selected['start_utc'])) / np.timedelta64(1, 's'))
        rows.append({
            'Interval': title,
            'Selected start (UTC)': display_value(selected['start_utc'], 'start_utc'),
            'Selected end (UTC)': display_value(selected['end_utc_exclusive'], 'end_utc_exclusive'),
            'Duration (h)': f'{duration/3600:.2f}',
            '1/f_mid (s)': display_value(selected.get('midpoint_period_s'), 'midpoint_period_s'),
            '1/f_peak (s)': display_value(selected.get('peak_period_s'), 'peak_period_s'),
            'Packets': selected.get('packet_count', 'unavailable'),
            'Active-time fraction': display_value(selected.get('active_power_fraction'), 'active_power_fraction'),
            'Review flags': flags or '—',
        })
        caption = (f'{title} — {display_value(selected["start_utc"], "start_utc")} to '
                   f'{display_value(selected["end_utc_exclusive"], "end_utc_exclusive")} UTC | '
                   f'1/f_mid = {display_value(selected.get("midpoint_period_s"), "midpoint_period_s")} s; '
                   f'1/f_peak = {display_value(selected.get("peak_period_s"), "peak_period_s")} s')
        if flags:
            caption += ' | ' + flags
        accepted_figures.append('<figure><figcaption><strong>' + escape(caption) + '</strong></figcaption>'
            + synopsis_content(output, selected, title) + '<p class="figure-note">' + COI_NOTE + '</p></figure>')
    columns = ['Interval','Selected start (UTC)','Selected end (UTC)','Duration (h)',
               '1/f_mid (s)','1/f_peak (s)','Packets','Active-time fraction','Review flags']
    summary = review_table(rows, columns) if rows else '<p>No accepted intervals.</p>' if complete else '<p>Final selection pending; original detector results are retained in the audit.</p>'
    final_links = '<p><a href="final_intervals.csv">Final intervals CSV</a> · <a href="final_selection.json">Selection audit</a></p>' if complete else ''
    normalization = (f'Detector brightness is {config.island_power_threshold:.0%} of the search-wide '
        f'{config.island_percentile:g}th percentile of finite nonnegative Q=fP over '
        f'{config.island_period_range_s[0]:g}–{config.island_period_range_s[1]:g} s, before CoI shading. '
        'Synopsis figures are colored independently using their displayed context. Red in a synopsis therefore does not necessarily meet the detector threshold; outlines use the search-wide detection evidence.')
    if islands and islands.get('normalization', {}).get('context') == 'local_eight_hour_fixed_UTC_ownership':
        normalization = (f'Detector brightness is {config.island_power_threshold:.0%} of the local eight-hour '
            f'{config.island_percentile:g}th percentile of finite nonnegative Q=fP before CoI masking. '
            'Fixed two-hour UTC ownership slots start at 01:30, 03:30, etc.; overlapping contexts never duplicate samples. '
            'Scales are constant within each slot, without temporal smoothing. Scale changes can alter patch connections. '
            'Gapped contexts pool independent valid-segment transforms; exclusions remain barriers. '
            'Detailed diagnostics show physical Q in nT² using each panel’s saved local percentile as its color limit. '
            f'The {config.island_power_threshold:.0%} cutoff is marked in physical units; higher powers saturate. '
            'Compare colorbar values across panels. Synopsis figures retain physical power and their own displayed context, '
            'so red pixels need not coincide with detector outlines. Context scales and period ranges are in islands.json.')
    detail_columns = ['id','kind','related_group_id','decision','reason','start_utc','end_utc_exclusive',
        'duration_seconds','packet_count','active_power_fraction','retained_packet_cycles',
        'midpoint_period_s','peak_period_s','median_shorter_contrast','median_longer_contrast',
        'target_energy_fraction','median_peak_width_octaves','middle50_width_octaves','quality_flags']
    audit_columns = ['trial_id','parent_trial_id','decision','reason','start_utc','end_utc_exclusive',
        'packet_count','midpoint_period_s','peak_period_s','split_gap_seconds','split_left_end_utc',
        'split_right_start_utc','stop_reason','spectral_note']
    audit_figures = []
    for row in results:
        caption = f'{row.get("id", row.get("trial_id", "Trial"))} — {row.get("kind", "trial")} / {row.get("decision", "candidate")}'
        audit_figures.append('<figure><figcaption>'+escape(caption)+'</figcaption>'
                            +synopsis_content(output,row,row.get('id','Original interval'))+'</figure>')
    packet_table = review_table(packets, ['patch_id','interval_id','start_utc','end_utc_exclusive',
        'active_seconds','cycles','persistent_cycles','median_period_s','occupancy','quality_flags',
        'median_patch_width_octaves','max_patch_width_octaves'])
    patch_table = '' if islands is None else '<details><summary>Full patch audit</summary>' + review_table(islands['patches'],
        ['patch_id','start_utc','end_utc_exclusive','decision','reason','period_min_s','period_max_s',
         'target_peak_fraction','localized_peak_fraction','median_patch_width_octaves','max_patch_width_octaves',
         'persistent_cycles','quality_flags']) + '</details>'
    manual_table = '' if not manual else '<details><summary>Manual references: comparison, not ground truth</summary>' + review_table(manual,
        ['row','start_utc','end_utc_exclusive','status','assessed_fraction','packet_overlap_fraction',
         'accepted_interval_overlap_fraction','midpoint_period_s','peak_period_s','manual_spectrum_passes','note']) + '</details>'
    diagnostic_figures = ''.join(f'<figure><a href="{escape(p)}"><img src="{escape(p)}" loading="lazy" alt="Detection diagnostics"></a></figure>' for p in plots)
    timeline_link = ' · <a href="timeline.csv">Optional timeline CSV</a>' if export_timeline_csv else ''
    text = f"""<!doctype html><meta charset="utf-8"><title>{escape(label)} detection review</title>
<style>body{{font:16px system-ui;margin:28px auto;max-width:1450px;padding:0 20px;color:#222}}table{{border-collapse:collapse;font-size:13px}}td,th{{border:1px solid #ddd;padding:7px;text-align:left}}img{{width:100%}}figure{{margin:24px 0}}.scroll{{overflow:auto}}pre{{white-space:pre-wrap}}summary{{cursor:pointer;font-weight:600;padding:12px 0}}.figure-note{{font-size:14px;color:#444}}</style>
<h1>{escape(label)}: final two-minute intervals</h1>
{summary}
<h2>Accepted interval plots ({len(finals)})</h2>
{''.join(accepted_figures)}
{final_links}
<p><strong>Endpoints were selected for two-minute dominance.</strong> Passing padded variations minimize the joint log-distance of the two characteristic periods from 120 s. This is exploratory selection, not independent proof of oscillations.</p>
<p>{escape(normalization)}</p>
<p><strong>Active-time fraction:</strong> {escape(active_fraction_definition(config))} Short-duration evidence (two to fewer than three active cycles) and 30–60-minute interval flags remain visible above. Assessed search coverage: {coverage['assessed_fraction']:.1%}; missing or CoI-excluded data are not negative detections.</p>
<details class="audit"><summary>Original detector results and audit</summary>
<p>These are the original detector boundaries and interval-only spectra, before padded boundary selection. Internal IDs below map to the exact numerical exports; the table and accepted figures above use final selected results.</p>
<p><a href="candidates.csv">Original accepted intervals CSV</a> · <a href="all_results.csv">All grouping trials CSV</a> · <a href="packets.csv">Packet CSV</a> · <a href="timeline.npz">Compressed per-time evidence</a>{timeline_link} · <a href="coverage.csv">Coverage</a> · <a href="manifest.json">Provenance</a></p>
<h2>All grouping trials — accepted and rejected</h2>{review_table(results,detail_columns)}
<details><summary>Merge/split and rejection audit ({len(audit)} trials)</summary><p><a href="merge_audit.csv">All trials CSV</a> · <a href="merge_audit.json">Full audit JSON</a> · <a href="rejected_intervals.csv">Rejected intervals CSV</a></p>{review_table(audit,audit_columns)}</details>
<details><summary>Original and rejected interval plots</summary>{''.join(audit_figures)}</details>
<details><summary>Individual packets (before interval acceptance)</summary>{packet_table}</details>
{patch_table}{manual_table}
<!-- boundary-audit -->
<details><summary>Methods and explicit settings</summary>
<p>Provisional groups join across at most {config.max_interval_gap_s/60:g} minutes of assessed quiet time. Passing groups are accepted intact; spectral failures split at the largest actual inter-packet quiet gap, earliest on ties. Missing or CoI-excluded data block joins.</p>
<p>Intervals require {config.min_interval_seconds/60:g} minutes and {config.min_interval_cycles:g} combined active cycles, at least {config.min_interval_packets} packet, and both characteristic periods in {config.period_band_s[0]:g}–{config.period_band_s[1]:g} s with reliable target coverage. Packets require {config.island_min_cycles:g} persistent active cycles and {config.island_min_peak_fraction:.0%} target-local-peak occupancy. Width and contrast never gate acceptance. No power-law background is fitted.</p>
<p>{escape(SELECTION_NOTE)}</p><p>Connectedness is not phase coherence. These visual-brightness criteria are not statistical significance or published Huang thresholds. Overlapping trials are not independent observations.</p><pre>{escape(config.to_dict())}</pre></details>
</details>
<details class="diagnostics"><summary>Detailed diagnostics ({len(plots)} images)</summary>
<p>Investigation only: shorter/longer-band contrasts, the strongest comparison-range peak, target-energy fraction and width diagnostics are not acceptance conditions. Target-energy fraction differs from active-time fraction.</p>{diagnostic_figures}</details>"""
    (output/'review.html').write_text(text, encoding='utf8')


def save_review(output,report):
    import html, re, json
    from ..video import atomic_replace
    sections = []
    for row in report:
        label = row['encounter']
        prefix = label.lower() + '/'
        sections.append(f'<h1>{html.escape(label)} — {html.escape(row["status"])}</h1>')
        if row['status']=='complete':
            page = (output / prefix / 'review.html').read_text(encoding='utf8')
            body = page[page.index('<h1>'):]
            body = re.sub('(href|src)="([^"]+)"', lambda m: f'{m[1]}="{prefix}{m[2]}"', body)
            sections.append(body)
        elif row.get('reason'):
            sections.append('<p>'+html.escape(row['reason'])+'</p>')
    text='''<!doctype html><meta charset="utf-8"><title>Encounter detection review</title>
<style>body{font:16px system-ui;max-width:1450px;margin:28px auto;padding:0 20px}img{width:100%}figure{margin:24px 0}.scroll{overflow:auto}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ddd;padding:7px}pre{white-space:pre-wrap}summary{cursor:pointer;font-weight:600;padding:12px 0}.figure-note{font-size:14px;color:#444}</style>
<h1>Two-minute detection: packets and enclosing intervals</h1>
<p>Reload to see newly completed encounters. Each encounter shows final selected results first; original records and detailed diagnostics are collapsed below them. Overlapping views are not independent detections.</p>'''+''.join(sections)
    for name,value in [('batch_report.json',json.dumps(report,indent=2)),('review.html',text)]:
        temp = output / (name + '.partial')
        temp.write_text(value,encoding='utf8')
        atomic_replace(temp,output/name)

