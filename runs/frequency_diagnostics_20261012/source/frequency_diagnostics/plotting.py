"""Scientific figure exports without unrelated search-analysis dependencies."""
import matplotlib
import matplotlib.pyplot as plt


def save_figure(fig, output, name):
    for extension in ('png', 'pdf', 'svg'):
        fig.savefig(output / f'{name}.{extension}', dpi=240, bbox_inches='tight')
    fig.set_size_inches(7.2, 4.8)
    for text in fig.findobj(matplotlib.text.Text):
        text.set_fontsize(max(7.5, min(10, text.get_fontsize() * .8)))
    for axis in fig.axes:
        for line in axis.lines:
            line.set_linewidth(min(line.get_linewidth(), 1.3))
            line.set_markersize(min(line.get_markersize(), 3.5))
    for extension in ('png', 'pdf', 'svg'):
        fig.savefig(output / f'{name}_paper.{extension}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def style_axis(axis):
    axis.spines[['top', 'right']].set_visible(False)
    axis.grid(axis='y', alpha=.2, linewidth=.6)
    axis.set_axisbelow(True)
