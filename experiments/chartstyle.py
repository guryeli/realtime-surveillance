import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
C1, C2, C3, C4, C5 = '#1f4e79', '#c55a11', '#548235', '#7f6000', '#7030a0'
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'DejaVu Serif'],
                     'font.size': 9, 'axes.linewidth': 0.8, 'savefig.dpi': 300,
                     'axes.grid': True, 'grid.color': '#dddddd', 'grid.linewidth': 0.6,
                     'legend.fontsize': 7.5, 'legend.framealpha': 0.9})
def num(x, lang, d=1):
    s = f'{x:.{d}f}'
    return s.replace('.', ',') if lang == 'tr' else s
from matplotlib.ticker import FuncFormatter
def comma_axes(ax, which='both'):
    f = FuncFormatter(lambda v, p: (f'{v:g}').replace('.', ','))
    if which in ('both', 'y'): ax.yaxis.set_major_formatter(f)
    if which in ('both', 'x'): ax.xaxis.set_major_formatter(f)
