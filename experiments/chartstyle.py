"""Common style for the article figures (Springer: Arial/Helvetica, vector PDF + 600 dpi PNG)."""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

C1, C2, C3, C4, C5 = '#1f4e79', '#c55a11', '#548235', '#7f6000', '#7030a0'
_avail = {f.name for f in font_manager.fontManager.ttflist}
SANS = [f for f in ('Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans') if f in _avail] or ['DejaVu Sans']
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': SANS,
                     'font.size': 9, 'axes.linewidth': 0.8, 'savefig.dpi': 600,
                     'pdf.fonttype': 42, 'ps.fonttype': 42,          # embed TrueType fonts (journal requirement)
                     'axes.grid': True, 'grid.color': '#dddddd', 'grid.linewidth': 0.6,
                     'legend.fontsize': 7.5, 'legend.framealpha': 0.9})


def save(fig, name, out_dir='fig'):
    """Writes <name>.pdf (vector) and <name>.png (600 dpi)."""
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, name)
    fig.savefig(base + '.pdf', bbox_inches='tight', pad_inches=0.02)
    fig.savefig(base + '.png', dpi=600, bbox_inches='tight', pad_inches=0.02)
    return base


def num(x, lang, d=1):
    s = f'{x:.{d}f}'
    return s.replace('.', ',') if lang == 'tr' else s


from matplotlib.ticker import FuncFormatter


def comma_axes(ax, which='both'):
    f = FuncFormatter(lambda v, p: (f'{v:g}').replace('.', ','))
    if which in ('both', 'y'): ax.yaxis.set_major_formatter(f)
    if which in ('both', 'x'): ax.xaxis.set_major_formatter(f)
