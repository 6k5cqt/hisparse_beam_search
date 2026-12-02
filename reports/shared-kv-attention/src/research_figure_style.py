"""Shared typography and colors for method figures."""
import matplotlib.pyplot as plt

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
