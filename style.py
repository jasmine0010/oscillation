"""Shared presentation only; no numerical calculations or axis limits."""
import re
import numpy as np
from matplotlib.text import Text
from matplotlib.lines import Line2D
from matplotlib.collections import PathCollection
from matplotlib.legend import Legend
from matplotlib.ticker import ScalarFormatter

WIDTH_INCHES = 7.2
DPI = 300
GENERAL_SIZE = 7
TICK_SIZE = 7
LABEL_SIZE = 7
TITLE_SIZE = 7
LEGEND_SIZE = 5.5
PANEL_SIZE = 8
FONT_SIZES = dict(ticks=TICK_SIZE, labels=LABEL_SIZE, titles=TITLE_SIZE,
                  legends=LEGEND_SIZE, panels=PANEL_SIZE)
LINE_WIDTH = .8
THIN_LINE_WIDTH = .4
COLORBAR_THICKNESS = .16
AXIS_LABEL_PAD = 2.85
COLORBAR_TITLE_PAD = 4.27
RC = {
    'font.family': 'Arial', 'font.size': GENERAL_SIZE,
    'axes.titlesize': TITLE_SIZE, 'axes.labelsize': LABEL_SIZE,
    'xtick.labelsize': TICK_SIZE, 'ytick.labelsize': TICK_SIZE,
    'legend.fontsize': LEGEND_SIZE,
    'legend.borderpad': .3, 'legend.borderaxespad': .35,
    'legend.labelspacing': .35, 'legend.handletextpad': .6,
    'legend.handlelength': 2, 'legend.handleheight': .7,
    'legend.columnspacing': 1,
    'lines.linewidth': LINE_WIDTH, 'lines.markeredgewidth': LINE_WIDTH,
    'patch.linewidth': LINE_WIDTH, 'axes.linewidth': LINE_WIDTH,
    'xtick.major.width': LINE_WIDTH, 'ytick.major.width': LINE_WIDTH,
    'xtick.minor.width': .6, 'ytick.minor.width': .6,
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
    ax.tick_params(which='both', labelsize=TICK_SIZE, length=3 * geometry_scale,
                   width=LINE_WIDTH, pad=2 * geometry_scale)
    ax.xaxis.label.set_size(LABEL_SIZE)
    ax.yaxis.label.set_size(LABEL_SIZE)
    ax.yaxis.labelpad = AXIS_LABEL_PAD
    for axis in (ax.xaxis, ax.yaxis):
        axis.get_offset_text().set_fontfamily('Arial')
        axis.get_offset_text().set_fontsize(TICK_SIZE)


def apply_style(fig):
    """Assign sizes by role directly, including inset and colourbar text."""
    fig.canvas.draw()
    for text in fig.findobj(match=Text):
        text.set_fontfamily('Arial')
        text.set_fontsize(GENERAL_SIZE)
    if fig._suptitle is not None:
        fig._suptitle.set_fontsize(TITLE_SIZE)
    axes = fig.axes + [child for ax in fig.axes for child in ax.child_axes]
    for ax in axes:
        for title in (ax.title, ax._left_title, ax._right_title):
            title.set_fontsize(TITLE_SIZE)
        ax.set_xlabel(axis_label(ax.get_xlabel()), fontsize=LABEL_SIZE)
        ax.set_ylabel(axis_label(ax.get_ylabel()), fontsize=LABEL_SIZE)
        for spine in ax.spines.values():
            spine.set_linewidth(LINE_WIDTH)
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
        colorbar = getattr(ax, '_colorbar', None)
        if colorbar is not None:
            format_colorbar(colorbar)
    for legend in fig.findobj(match=Legend):
        for text in legend.get_texts():
            text.set_fontsize(LEGEND_SIZE)
        legend.get_frame().set_linewidth(LINE_WIDTH)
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
        ax.tick_params(which='major', length=3 * geometry_scale, width=LINE_WIDTH,
                       pad=2 * geometry_scale, labelsize=TICK_SIZE)
        ax.tick_params(which='minor', length=1.7 * geometry_scale, width=.6,
                       pad=2 * geometry_scale, labelsize=TICK_SIZE)
        ax.xaxis.labelpad = AXIS_LABEL_PAD
        ax.yaxis.labelpad = AXIS_LABEL_PAD
        colorbar = getattr(ax, '_colorbar', None)
        if colorbar is not None and colorbar.orientation == 'horizontal':
            ax.set_title(ax.get_title(), fontsize=TITLE_SIZE, pad=COLORBAR_TITLE_PAD)
    fig.canvas.draw()
