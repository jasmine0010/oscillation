"""Shared presentation only; no numerical calculations or axis limits."""
import re
import numpy as np
from matplotlib.text import Text
from matplotlib.lines import Line2D
from matplotlib.collections import PathCollection
from matplotlib.legend import Legend
from matplotlib.ticker import ScalarFormatter
from matplotlib.transforms import ScaledTranslation

WIDTH_INCHES = 7.2
DPI = 300
GENERAL_SIZE = 8
TICK_SIZE = 7
LABEL_SIZE = 8
LEGEND_SIZE = 6.5
PANEL_SIZE = 8
FONT_SIZES = dict(ticks=TICK_SIZE, labels=LABEL_SIZE, titles=LABEL_SIZE,
                  legends=LEGEND_SIZE, panels=PANEL_SIZE)
LINE_WIDTH = .5
THIN_LINE_WIDTH = .3
COLORBAR_THICKNESS = .16
AXIS_LABEL_PAD = 3
COLORBAR_TITLE_PAD = 4.27
PLOT_INNER_PAD = 6.8
BOXED_LEGEND_PAD = 4
TICK_LABEL_PAD = 2
RC = {
    'font.family': 'Arial', 'font.size': GENERAL_SIZE,
    'axes.titlesize': LABEL_SIZE, 'axes.labelsize': LABEL_SIZE,
    'axes.titlepad': COLORBAR_TITLE_PAD,
    'xtick.labelsize': TICK_SIZE, 'ytick.labelsize': TICK_SIZE,
    'legend.fontsize': LEGEND_SIZE,
    'legend.borderpad': 3 / LEGEND_SIZE, 'legend.borderaxespad': PLOT_INNER_PAD / LEGEND_SIZE,
    'legend.labelspacing': .35, 'legend.handletextpad': .6,
    'legend.handlelength': 2, 'legend.handleheight': .7,
    'legend.columnspacing': 1,
    'lines.linewidth': THIN_LINE_WIDTH, 'lines.markeredgewidth': THIN_LINE_WIDTH,
    'patch.linewidth': LINE_WIDTH, 'axes.linewidth': LINE_WIDTH,
    'xtick.major.width': LINE_WIDTH, 'ytick.major.width': LINE_WIDTH,
    'xtick.minor.width': LINE_WIDTH, 'ytick.minor.width': LINE_WIDTH,
    'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial',
    'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold',
    'pdf.fonttype': 42, 'svg.fonttype': 'none', 'savefig.dpi': DPI,
}


def interval_title(label, start, end):
    def stamp(value):
        return str(np.datetime64(value, 'm')).replace('T', ' ')
    return f'{label} | {stamp(start)} → {stamp(end)} UTC'


def axis_label(text):
    """Add a space before brackets and keep units upright in math labels."""
    text = re.sub(r'(?<!\s)\[', ' [', text)
    match = re.fullmatch(r'\$(.*?)\s*\[(.*?)\]\$', text)
    if match:
        quantity = match[1].rstrip().removesuffix('\\').rstrip()
        text = '$' + quantity + '$ [$' + match[2] + '$]'
    text = text.replace('nT^2', r'\mathrm{nT}^{2}').replace('Hz^{-1}', r'\mathrm{Hz}^{-1}')
    return text


def format_colorbar(colorbar):
    ax = colorbar.ax
    fig = ax.figure
    width, height = fig.get_size_inches()
    geometry_scale = getattr(fig, "_geometry_scale", 1.0)
    box = ax.get_position()
    parent = getattr(colorbar.mappable, 'axes', None)
    if colorbar.orientation == 'vertical':
        left = parent.get_position().x1 + .10 * geometry_scale / width if parent is not None else box.x0
        ax.set_position([left, box.y0, COLORBAR_THICKNESS * geometry_scale / width, box.height])
        ax.yaxis.set_offset_position('right')
    else:
        bottom = parent.get_position().y1 + .50 * geometry_scale / height if parent is not None else box.y0
        ax.set_position([box.x0, bottom, box.width, COLORBAR_THICKNESS * geometry_scale / height])
    formatter = colorbar.formatter
    if isinstance(formatter, ScalarFormatter):
        if getattr(ax, '_absolute_power_ticks', False):
            formatter.set_scientific(False)
            formatter.set_useOffset(False)
            formatter.set_useMathText(False)
        else:
            formatter.set_useMathText(True)
            formatter.set_powerlimits((-2, 4))
        colorbar.update_ticks()
    ax.tick_params(which='major', labelsize=TICK_SIZE, length=2,
                   width=LINE_WIDTH, pad=TICK_LABEL_PAD)
    ax.tick_params(which='minor', labelsize=TICK_SIZE, length=1,
                   width=LINE_WIDTH, pad=TICK_LABEL_PAD)
    ax.xaxis.label.set_size(LABEL_SIZE)
    ax.yaxis.label.set_size(LABEL_SIZE)
    ax.yaxis.labelpad = AXIS_LABEL_PAD
    for axis in (ax.xaxis, ax.yaxis):
        axis.get_offset_text().set_fontfamily('Arial')
        axis.get_offset_text().set_fontsize(TICK_SIZE)


def apply_evolution_style(fig):
    """Evolution-only settings; all sizes and gaps below are in points."""
    general_size = 7
    tick_size = 5.5
    label_size = 3
    panel_size = 7
    legend_size = 5
    axis_label_pad = 2
    title_pad = 3.27
    tick_label_pad = 1
    plot_inner_pad = 3
    boxed_legend_outer_pad = 3
    boxed_legend_inner_pad = 2
    legend_handle_length = 10
    legend_handle_text_gap = 1.7
    legend_column_gap = 3.5
    legend_row_gap = .575

    fig._evolution_title_pad = title_pad
    for text in fig.findobj(match=Text):
        text.set_fontsize(general_size)
    if fig._suptitle is not None:
        fig._suptitle.set_fontsize(label_size)
    for ax in fig.axes + [child for ax in fig.axes for child in ax.child_axes]:
        ax.xaxis.label.set_fontsize(label_size)
        ax.yaxis.label.set_fontsize(label_size)
        ax.xaxis.labelpad = axis_label_pad
        ax.yaxis.labelpad = axis_label_pad
        ax.tick_params(which='both', pad=tick_label_pad, labelsize=tick_size)
        for axis in (ax.xaxis, ax.yaxis):
            axis.get_offset_text().set_fontsize(tick_size)
        for loc in ('center', 'left', 'right'):
            ax.set_title(ax.get_title(loc=loc), loc=loc,
                         fontsize=label_size, pad=title_pad)
        for text in ax.texts:
            if re.fullmatch(r'\([a-h]\)', text.get_text()):
                text.set_fontsize(panel_size)
                left = text.get_horizontalalignment() == 'left'
                bottom = text.get_verticalalignment() == 'bottom'
                text.set_transform(ax.transAxes + ScaledTranslation(
                    plot_inner_pad * (1 if left else -1) / 72,
                    plot_inner_pad * (1 if bottom else -1) / 72,
                    fig.dpi_scale_trans))
    for legend in fig.findobj(match=Legend):
        pad = title_pad if getattr(legend, '_outside_plot', False) else (
            boxed_legend_outer_pad if legend.get_frame_on() else plot_inner_pad)
        legend._fontsize = legend_size
        legend.prop.set_size(legend_size)
        legend.handlelength = legend_handle_length / legend_size
        legend.handletextpad = legend_handle_text_gap / legend_size
        legend.columnspacing = legend_column_gap / legend_size
        legend.labelspacing = legend_row_gap / legend_size
        title = legend.get_title().get_text()
        legend._init_legend_box(legend.legend_handles, [text.get_text() for text in legend.get_texts()])
        legend.set_title(title)
        legend._set_loc(legend._loc)
        legend.borderaxespad = pad / legend_size
        legend._legend_box.pad = boxed_legend_inner_pad if legend.get_frame_on() else 0
    fig.canvas.draw()


def apply_style(fig):
    """Assign sizes by role directly, including inset and colourbar text."""
    fig.canvas.draw()
    for text in fig.findobj(match=Text):
        text.set_fontfamily('Arial')
        text.set_fontsize(GENERAL_SIZE)
    if fig._suptitle is not None:
        fig._suptitle.set_fontsize(LABEL_SIZE)
    axes = fig.axes + [child for ax in fig.axes for child in ax.child_axes]
    for ax in axes:
        for title in (ax.title, ax._left_title, ax._right_title):
            title.set_fontsize(LABEL_SIZE)
        for loc in ('center', 'left', 'right'):
            ax.set_title(ax.get_title(loc=loc), loc=loc, fontsize=LABEL_SIZE, pad=COLORBAR_TITLE_PAD)
        ax.set_xlabel(axis_label(ax.get_xlabel()), fontsize=LABEL_SIZE)
        ax.set_ylabel(axis_label(ax.get_ylabel()), fontsize=LABEL_SIZE)
        for spine in ax.spines.values():
            spine.set_linewidth(LINE_WIDTH)
            spine.set_alpha(1)
            spine.set_edgecolor('black')
        ax.patch.set_alpha(1)
        for axis in (ax.xaxis, ax.yaxis):
            axis.get_offset_text().set_fontsize(TICK_SIZE)
        for text in ax.texts:
            if re.fullmatch(r'\(?[a-h](?:[1-4])?\)?', text.get_text()):
                bare = not text.get_text().startswith('(')
                letter = text.get_text().strip('()')
                text.set_text('(' + text.get_text().strip('()') + ')')
                text.set_color('black')
                text.set_fontweight('normal')
                text.set_fontsize(PANEL_SIZE)
                if bare:
                    text.set_position((.02 if letter.startswith('d') else .98, .025 if letter == 'a' else .94))
                    text.set_horizontalalignment('left' if letter.startswith('d') else 'right')
                    text.set_verticalalignment('bottom' if letter == 'a' else 'top')
                left = text.get_horizontalalignment() == 'left'
                bottom = text.get_verticalalignment() == 'bottom'
                text.set_position((0 if left else 1, 0 if bottom else 1))
                text.set_transform(ax.transAxes + ScaledTranslation(
                    (PLOT_INNER_PAD if left else -PLOT_INNER_PAD) / 72,
                    (PLOT_INNER_PAD if bottom else -PLOT_INNER_PAD) / 72, fig.dpi_scale_trans))
        colorbar = getattr(ax, '_colorbar', None)
        if colorbar is not None:
            format_colorbar(colorbar)
    for legend in fig.findobj(match=Legend):
        legend._legend_box.pad = 3 if legend.get_frame_on() else 0
        legend.borderaxespad = (BOXED_LEGEND_PAD if legend.get_frame_on() else PLOT_INNER_PAD) / LEGEND_SIZE
        if getattr(legend, '_outside_plot', False):
            legend.borderaxespad = COLORBAR_TITLE_PAD / LEGEND_SIZE
        for text in legend.get_texts():
            text.set_fontsize(LEGEND_SIZE)
        for handle in legend.legend_handles:
            if isinstance(handle, Line2D):
                handle.set_linewidth(LINE_WIDTH)
        legend.get_frame().set_linewidth(LINE_WIDTH)
        legend.get_frame().set_alpha(None)
        legend.get_frame().set_facecolor((1, 1, 1, .5))
        legend.get_frame().set_edgecolor((0, 0, 0, .3))
    # Retain marker sizes from the original layouts; widths and legend spacing
    # are direct shared settings, never multiplied by this geometry factor.
    geometry_scale = getattr(fig, '_geometry_scale', 1.0)
    if not getattr(fig, '_geometry_styled', False):
        for artist in fig.findobj():
            if isinstance(artist, Line2D):
                artist.set_markersize(artist.get_markersize() * geometry_scale)
            elif isinstance(artist, PathCollection):
                artist.set_sizes(artist.get_sizes() * geometry_scale ** 2)
        fig._geometry_styled = True
    for ax in axes:
        ax.tick_params(which='major', length=2, width=LINE_WIDTH,
                       pad=TICK_LABEL_PAD, labelsize=TICK_SIZE)
        ax.tick_params(which='minor', length=1, width=LINE_WIDTH,
                       pad=TICK_LABEL_PAD, labelsize=TICK_SIZE)
        for axis in (ax.xaxis, ax.yaxis):
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                for artist in (tick.tick1line, tick.tick2line, tick.label1, tick.label2):
                    artist.set_alpha(1)
                    artist.set_color('black')
            for line in axis.get_gridlines():
                line.set_alpha(1)
                line.set_color('black')
        ax.xaxis.labelpad = AXIS_LABEL_PAD
        ax.yaxis.labelpad = AXIS_LABEL_PAD
        colorbar = getattr(ax, '_colorbar', None)
        if colorbar is not None and colorbar.orientation == 'horizontal':
            ax.set_title(ax.get_title(), fontsize=LABEL_SIZE, pad=COLORBAR_TITLE_PAD)
    fig.patch.set_alpha(1)
    for text in fig.findobj(match=Text):
        if text.get_bbox_patch() is not None:
            text.get_bbox_patch().set_alpha(1)
            text.get_bbox_patch().set_edgecolor('black')
    fig.canvas.draw()
