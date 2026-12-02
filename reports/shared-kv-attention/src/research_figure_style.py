"""Shared typography, colors and panel treatment for research report figures."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

INK = '#192126'
COLORS = ['#657482', '#427aa3', '#27846d', '#c4773b', '#80629f']

def apply():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 11,
        'text.color': INK, 'axes.labelcolor': INK,
        'xtick.color': INK, 'ytick.color': INK,
        'axes.edgecolor': INK, 'axes.titleweight': 'bold',
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': False, 'axes.linewidth': 1.2,
        'figure.facecolor': 'white', 'savefig.facecolor': 'white',
        'pdf.fonttype': 42, 'svg.fonttype': 'none',
    })

def panels(figure):
    for axis in figure.axes:
        axis.add_patch(FancyBboxPatch(
            (-.02, -.02), 1.04, 1.04, transform=axis.transAxes,
            boxstyle='round,pad=0.012,rounding_size=0.025',
            facecolor='white', edgecolor=INK, linewidth=1.5,
            clip_on=False, zorder=-10))
