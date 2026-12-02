"""Render report charts using the same visual style as the method figures."""
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.patches import Rectangle, FancyBboxPatch
import render_large_de
import render_large_eval
from research_figure_style import apply, panels, COLORS, INK

save_original = render_large_de.save
save_background = render_large_eval.save

def style_chart(figure):
    for axis in figure.axes:
        axis.set_title(axis.get_title(), fontweight='bold', color=INK)
        axis.grid(False)
        for bar in axis.patches:
            if isinstance(bar, Rectangle):
                bar.set_facecolor(to_rgba(bar.get_facecolor(), .45))
                bar.set_edgecolor(INK)
                bar.set_linewidth(.9)
    figure.tight_layout(pad=1.5)
    figure.canvas.draw()
    bounds = figure.get_tightbbox(figure.canvas.get_renderer())
    width, height = figure.get_size_inches()
    figure.add_artist(FancyBboxPatch(
        ((bounds.x0-.12)/width, (bounds.y0-.12)/height),
        (bounds.width+.24)/width, (bounds.height+.24)/height,
        transform=figure.transFigure,
        boxstyle='round,pad=0,rounding_size=0.015',
        edgecolor=INK, facecolor='white', linewidth=1.5, zorder=-10))

def export(figure, folder, name):
    for extension in ('png', 'pdf', 'svg'):
        figure.savefig(folder / f'{name}.{extension}', dpi=300, bbox_inches='tight')
    plt.close(figure)

def save_report_figure(figure, name):
    if name == 'output-parity-abcde':
        handles, labels = figure.axes[0].get_legend_handles_labels()
        for axis in figure.axes:
            axis.get_legend().remove()
        figure.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5,-.05),
                      ncol=3, frameon=False, fontsize=10)
    style_chart(figure)
    export(figure, render_large_de.ROOT / 'figures', name)

def save_background_figure(figure, name):
    if name == 'quality-memory':
        style_chart(figure)
        export(figure, render_large_eval.OUT, name)
    else:
        plt.close(figure)

if __name__ == '__main__':
    apply()
    render_large_de.COLORS = COLORS
    render_large_de.save = save_report_figure
    render_large_de.main()
    render_large_eval.COLORS = dict(zip('abc', COLORS))
    render_large_eval.save = save_background_figure
    render_large_eval.main()
