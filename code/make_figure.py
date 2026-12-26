"""Figure 1 of the manuscript, drawn from the archived certificate charts.
Floating-point visualization only (no interval arithmetic): the covering panels show
numerical images of the archived h-sets, in the coordinates of the archived target charts.
Usage (from code/): python make_figure.py [--out ../figures/fig1_horseshoes.pdf]
"""
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

HERE = Path(__file__).resolve().parent
INK, INK2, GRID = '#191919', '#666666', '#d9d9d9'
C_U, C_S = '#f47230', '#257de0'          # unstable (orange), stable (blue)
C_IMG, C_EDGE = '#00b894', '#00785f'     # image of the source h-set, image of its exit edges


# ---------------------------------------------------------------- float maps and inverses
def twist(tau):
    k = 1/(1 + tau)
    def g(x): return 1.3*(np.cos(x) - 1 - np.sin(2*x)/3 - (np.cos(3*x) - 1)/9)
    def f(z):
        x, y = z[..., 0], z[..., 1]; w2 = y + g(x); ph = 1.2 - .2/(1 + x*x + w2*w2)
        return np.stack([np.cos(ph)*x - np.sin(ph)*w2, np.sin(ph)*x + np.cos(ph)*w2], -1)*k
    def finv(z):
        u, v = z[..., 0]/k, z[..., 1]/k; ph = 1.2 - .2/(1 + u*u + v*v)    # |T w| = |w|
        x = np.cos(ph)*u + np.sin(ph)*v; w2 = -np.sin(ph)*u + np.cos(ph)*v
        return np.stack([x, w2 - g(x)], -1)
    return f, finv


def gauss(a=2.0, b=0.994009):
    def f(z): return np.stack([z[..., 1], a*np.exp(-z[..., 1]**2) - b*z[..., 0]], -1)
    def finv(z): return np.stack([(a*np.exp(-z[..., 0]**2) - z[..., 1])/b, z[..., 0]], -1)
    return f, finv


def jac(f, z, h=1e-7):
    return np.column_stack([(f(z + h*e) - f(z - h*e))/(2*h) for e in np.eye(2)])


def iterate(f, z, n):
    for _ in range(n): z = f(z)
    return z


# ---------------------------------------------------------------- invariant manifolds
def manifold(f, p0, p, v, lam, nper, delta=1e-7, npts=400000, box=None):
    """Branch(es) of a 1D invariant manifold of the period-p orbit through p0:
    fundamental domain [delta, delta*lam] along v, iterated nper times under f^p,
    with all intermediate iterates (all orbit points)."""
    s = delta*np.exp(np.linspace(0, np.log(abs(lam)), npts))
    curves = []
    for sg in (1, -1):
        z = p0 + sg*np.outer(s, v)
        for j in range(nper*p):
            z = f(z); curves.append(z.copy())
    out = []
    for c in curves:
        if box is not None:
            bad = (c[:, 0] < box[0]) | (c[:, 0] > box[1]) | (c[:, 1] < box[2]) | (c[:, 1] > box[3])
            c = c.copy(); c[bad] = np.nan
        jump = np.r_[False, np.linalg.norm(np.diff(c, axis=0), axis=1) > 0.15]
        c = c.copy(); c[jump] = np.nan
        out.append(c)
    return out


def saddle_data(f, p0, p):
    J = np.eye(2); z = np.array(p0, float)
    for _ in range(p): J = jac(f, z) @ J; z = f(z)
    ev, Q = np.linalg.eig(J); i = np.argsort(-abs(ev)); return ev[i].real, Q[:, i].real


# ---------------------------------------------------------------- h-set geometry
def corners(s): c, B = np.array(s['c']), np.array(s['B']); return np.array([c + B @ [a, b] for a, b in [(-1, -1), (1, -1), (1, 1), (-1, 1)]])


def boundary(s, n=600):
    c, B = np.array(s['c']), np.array(s['B']); t = np.linspace(-1, 1, n)
    edges = {'L': np.column_stack([-np.ones(n), t]), 'B': np.column_stack([t, -np.ones(n)]),
             'R': np.column_stack([np.ones(n), t[::-1]]), 'T': np.column_stack([t[::-1], np.ones(n)])}
    return {k: c + e @ B.T for k, e in edges.items()}


def tex(name): return '$N$' if name == 'N' else '$H_{%s}$' % name[1:]


def chart(M, z): return (np.asarray(z) - np.array(M['c'])) @ np.linalg.inv(np.array(M['B'])).T


def cover_panel(ax, f, sets, src, tgt, m, extra=None):
    S, M = sets[src], sets[tgt]; bd = boundary(S)
    img = {k: chart(M, iterate(f, v, m)) for k, v in bd.items()}
    poly = np.vstack([img[k] for k in ['L', 'B', 'R', 'T']])
    ax.add_patch(Polygon(poly, closed=True, fc=C_IMG, ec=C_IMG, alpha=.28, lw=0, zorder=2))
    ax.plot(*poly.T, color=C_IMG, lw=.7, zorder=3)
    for k in ('L', 'R'): ax.plot(*img[k].T, color=C_EDGE, lw=1.8, solid_capstyle='round', zorder=4)
    for name in [tgt] + ([extra] if extra else []):
        q = chart(M, corners(sets[name])); ax.add_patch(Polygon(q, closed=True, fill=False, ec=INK, lw=.9, zorder=5))
    return poly


def style(ax):
    for sp in ax.spines.values(): sp.set_color('#9c9c9c'); sp.set_linewidth(.6)
    ax.tick_params(colors=INK2, labelsize=7, width=.6, length=2.5)
    ax.grid(color=GRID, lw=.4, zorder=0); ax.set_axisbelow(True)


def label(ax, s, loc='left'):
    ax.set_title(s, fontsize=8.5, color=INK, loc=loc, pad=4)


# ---------------------------------------------------------------- figure
def main(out):
    plt.rcParams.update({'text.usetex': True, 'font.family': 'serif', 'font.size': 8,
                         'text.latex.preamble': r'\usepackage{amsmath}', 'axes.labelcolor': INK,
                         'pdf.fonttype': 42})
    T = json.loads((HERE/'twist_0.01.json').read_text()); G = json.loads((HERE/'gauss_0.0.json').read_text())
    ft, fti = twist(0.01); fg, fgi = gauss()
    fig = plt.figure(figsize=(6.6, 5.25))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.55, 1], hspace=.42, wspace=.55, left=.075, right=.985, top=.955, bottom=.085)
    axa = fig.add_subplot(gs[0, :2]); axb = fig.add_subplot(gs[0, 2:])
    for ax, D, f, fi, p, nu, ns, dl, box, lims in [
            (axa, T, ft, fti, 5, 4, 4, 1e-4, (-8, 8, -8, 8), (-6.4, 6.4, -5.2, 6.2)),
            (axb, G, fg, fgi, 3, 9, 9, 1e-4, (-2, 3, -2, 3), (-1.25, 2.3, -1.25, 2.3))]:
        p0 = np.array(D['p0']); ev, Q = saddle_data(f, p0, p)
        for c in manifold(fi, p0, p, Q[:, 1], 1/ev[1], ns, delta=dl, box=box): ax.plot(*c.T, color=C_S, lw=.55, zorder=2)
        for c in manifold(f, p0, p, Q[:, 0], ev[0], nu, delta=dl, box=box): ax.plot(*c.T, color=C_U, lw=.55, zorder=3)
        orb = [p0]
        for _ in range(p - 1): orb.append(f(orb[-1]))
        orb = np.array(orb); cen = np.array([s['c'] for k, s in D['sets'].items() if k != 'N'])
        ax.plot(*cen.T, 'o', ms=2.6, mfc=INK, mec='white', mew=.4, zorder=6)
        ax.plot(*orb.T, 'D', ms=5, mfc='white', mec=INK, mew=.9, zorder=7)
        ax.annotate(r'$p_0$', p0, xytext=(-11, 6) if p == 5 else (-17, 3), textcoords='offset points', fontsize=8, color=INK)
        ax.set_xlim(lims[:2]); ax.set_ylim(lims[2:]); ax.set_aspect('equal', adjustable='box'); style(ax)
    axa.set_xlabel(r'$x$'); axa.set_ylabel(r'$y$', labelpad=1)
    axb.set_xlabel(r'$x_{n-1}$'); axb.set_ylabel(r'$x_n$', labelpad=1)
    label(axa, r'(a) bounded kicked twist, $\tau=0.01$'); label(axb, r'(b) Gaussian map, $a=2$, $b=0.994009$')
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=C_U, lw=1.2, label=r'$W^u$'), Line2D([], [], color=C_S, lw=1.2, label=r'$W^s$'),
          Line2D([], [], ls='', marker='D', ms=4.5, mfc='white', mec=INK, label='saddle orbit'),
          Line2D([], [], ls='', marker='o', ms=3, mfc=INK, mec='white', label='h-set centers')]
    axa.legend(handles=hs, loc='lower left', fontsize=7, frameon=True, framealpha=.92, edgecolor=GRID, handlelength=1.4, borderpad=.4)

    # covering panels, all in the coordinates (X, Y) of the archived target chart (Appendix B)
    tS, gS = T['sets'], G['sets']
    panels = [(r'(c) $N\overset{f_\tau^5}{\Longrightarrow}N,\ H_0$', ft, tS, 'N', 'N', 5, 'H0', (-19, 19), (-1.6, 1.6)),
              (r'(d) $H_{16}\overset{f_\tau}{\Longrightarrow}H_{17}$', ft, tS, 'H16', 'H17', 1, None, (-2.6, 2.6), (-1.6, 1.6)),
              (r'(e) $N\overset{F_G^6}{\Longrightarrow}N,\ H_{24}$', fg, gS, 'N', 'N', 6, 'H24', (-16, 16), (-1.6, 1.6)),
              (r'(f) $H_{30}\overset{F_G^{13}}{\Longrightarrow}H_{43}$', fg, gS, 'H30', 'H43', 13, None, (-2.6, 2.6), (-1.6, 1.6))]
    for i, (ttl, f, S, src, tgt, m, extra, xl, yl) in enumerate(panels):
        ax = fig.add_subplot(gs[1, i]); cover_panel(ax, f, S, src, tgt, m, extra)
        ax.axvspan(-1, 1, color='#f3f3f3', zorder=1, lw=0)
        ax.set_xlim(xl); ax.set_ylim(yl); style(ax); ax.set_xlabel(r'$X$', labelpad=1)
        if i == 0: ax.set_ylabel(r'$Y$', labelpad=1)
        ax.set_title(ttl, fontsize=7.2, color=INK, pad=4, loc='left')
        ax.text(1.12, 1.08, tex(tgt), fontsize=7, color=INK, ha='left', va='bottom')
        if extra:
            q = chart(S[tgt], corners(S[extra]))
            ax.text(q[:, 0].mean(), q[:, 1].max() + .12, tex(extra), fontsize=7, color=INK, ha='center', va='bottom')
    fig.savefig(out); print('saved', out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default=str(HERE.parent/'figures'/'fig1_horseshoes.pdf'))
    main(ap.parse_args().out)
