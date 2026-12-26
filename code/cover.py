"""Covering relations N =>(f^n) M between parallelogram h-sets {c + B(xi,eta): |xi|,|eta| <= 1}, u = s = 1.
Sufficient conditions [Zgliczynski-Gidea 2004], with (X,Y) = B_M^{-1}(f^n(p) - c_M):
  (i)  X < -1 on f^n(left edge) and X > 1 on f^n(right edge), or the reverse (orient = -1);
  (ii) |Y| < 1 on f^n(N).
f is a homeomorphism of the plane, so f^n(N) is bounded by f^n(dN) and (ii) is checked on the edges.
Each edge piece is enclosed by the mean-value form; optionally the centers drift linearly with a
parameter t in [tlo, thi], c(t) = c + (t - tc) c', and the mean-value form is taken in (xi, eta, t)."""
import numpy as np
from fractions import Fraction as Fr
from ia import I, sym, up, dn
def mm(A, B): return [[A[i][0]*B[0][j] + A[i][1]*B[1][j] for j in range(2)] for i in range(2)]
def mv(A, v): return [A[0][0]*v[0] + A[0][1]*v[1], A[1][0]*v[0] + A[1][1]*v[1]]
def inv2(B):
    b = [[I(B[i, j]) for j in range(2)] for i in range(2)]; q = (b[0][0]*b[1][1] - b[0][1]*b[1][0]).recip()
    return [[b[1][1]*q, -b[0][1]*q], [-b[1][0]*q, b[0][0]*q]]
def image(N, M, Mi, xm, xr, em, er, n, mp, drift=None):
    """enclosure of (X,Y) over the piece xi in xm+-xr, eta in em+-er (and t in the drift interval).
       mp: map at the expansion point; drift = (mpI, tc, tlo, thi) with mpI the map over [tlo,thi]."""
    B = [[I(N['B'][i, j]) for j in range(2)] for i in range(2)]
    dxi, deta = sym(xr), sym(er)
    if drift is None:
        cN = [I(N['c'][i]) for i in range(2)]; cM = [I(M['c'][i]) for i in range(2)]; mpI = mp
    else:
        mpI, tc, tlo, thi = drift; te = (Fr(tlo) + Fr(thi))/2; e = I.const(te - Fr(tc))
        dt = I.const(Fr(tlo) - te).hull(I.const(Fr(thi) - te))
        cN = [I(N['c'][i]) + I(N['cp'][i])*e for i in range(2)]
        cM = [I(M['c'][i]) + I(M['cp'][i])*e for i in range(2)]
    c = [cN[i] + B[i][0]*I(xm) + B[i][1]*I(em) for i in range(2)]          # expansion point
    W = [c[i] + B[i][0]*dxi + B[i][1]*deta for i in range(2)]               # hull of the piece
    J = B
    if drift is not None:
        W = [W[i] + I(N['cp'][i])*dt for i in range(2)]; w = [I(N['cp'][i]) for i in range(2)]
    for k in range(n):
        D = mpI.Df(*W); Wn = list(mpI.f(*W))
        if drift is not None:                                                # d/dt of f_t^n(c(t)+...)
            w = mv(D, w); dt_ = mpI.dtau(*Wn); w = [w[i] + dt_[i] for i in range(2)]
        J = mm(D, J); W = Wn; c = list(mp.f(*c))
    d = [c[i] - cM[i] for i in range(2)]; J = mm(Mi, J)
    X = Mi[0][0]*d[0] + Mi[0][1]*d[1] + J[0][0]*dxi + J[0][1]*deta
    Y = Mi[1][0]*d[0] + Mi[1][1]*d[1] + J[1][0]*dxi + J[1][1]*deta
    if drift is not None:
        jt = mv(Mi, [w[i] - I(M['cp'][i]) for i in range(2)]); X = X + jt[0]*dt; Y = Y + jt[1]*dt
    return X, Y
def verify(N, M, n, mp, orient=1, drift=None, K=32, maxdepth=10):
    """True if N =>(f^n) M is verified; also returns the smallest margins found."""
    Mi = inv2(M['B']); xmin = ymin = np.inf
    for name, fixed, val in [('L', 'xi', -1.), ('R', 'xi', 1.), ('B', 'eta', -1.), ('T', 'eta', 1.)]:
        t = np.linspace(-1, 1, K + 1); lo, hi = t[:-1], t[1:]
        for depth in range(maxdepth):
            m = 0.5*(lo + hi); r = up(np.maximum(m-lo,hi-m)); v = np.full_like(m, val); z = np.zeros_like(m)
            X, Y = image(N, M, Mi, v, z, m, r, n, mp, drift) if fixed == 'xi' else \
                   image(N, M, Mi, m, r, v, z, n, mp, drift)
            ym = np.minimum(dn(1 - Y.hi), dn(1 + Y.lo)); ok = ym > 0
            if name == 'L':   xm = dn(-1 - X.hi) if orient > 0 else dn(X.lo - 1)
            elif name == 'R': xm = dn(X.lo - 1) if orient > 0 else dn(-1 - X.hi)
            else:             xm = np.full_like(m, np.inf)
            ok &= xm > 0
            if ok.any(): xmin = min(xmin, xm[ok].min()); ymin = min(ymin, ym[ok].min())
            if ok.all(): break
            lo, hi = lo[~ok], hi[~ok]; md = 0.5*(lo + hi); lo, hi = np.r_[lo, md], np.r_[md, hi]
        else:
            return False, xmin, ymin
    return True, xmin, ymin
def disjoint(N, H, drift=None):
    """smallest xi_N-coordinate of the vertices of H (>1 means H lies beyond N's right edge)"""
    Bi = inv2(N['B']); out = np.inf
    dt = I(0.) if drift is None else I.const(Fr(drift[2]) - Fr(drift[1])).hull(I.const(Fr(drift[3]) - Fr(drift[1])))
    for sx in (-1, 1):
        for sy in (-1, 1):
            d = [I(H['c'][i]) - I(N['c'][i]) + (I(H.get('cp', [0, 0])[i]) - I(N.get('cp', [0, 0])[i]))*dt
                 + I(H['B'][i, 0])*sx + I(H['B'][i, 1])*sy for i in range(2)]
            out = min(out, float((Bi[0][0]*d[0] + Bi[0][1]*d[1]).lo))
    return out
