"""Minimal rigorous interval arithmetic on numpy arrays (outward rounding by one ulp
after every round-to-nearest IEEE operation; elementary functions by Taylor series
with explicit remainder; no use of libm sin/cos)."""
import numpy as np, math
from fractions import Fraction
INF=np.inf
def dn(x): return np.nextafter(x,-INF)
def up(x): return np.nextafter(x,INF)
class I:
    __slots__=('lo','hi')
    def __init__(s,lo,hi=None):
        lo=np.asarray(lo,float); hi=lo if hi is None else np.asarray(hi,float)
        s.lo,s.hi=np.broadcast_arrays(lo,hi)
    @staticmethod
    def const(v):   # enclosure of a real constant given as str/Fraction/int
        if isinstance(v,str): v=Fraction(v)
        f=float(v)
        q=Fraction(v)
        if Fraction(f)==q: return I(f,f)
        lo=hi=f
        while Fraction(float(lo))>q: lo=dn(lo)
        while Fraction(float(hi))<q: hi=up(hi)
        return I(lo,hi)
    def __add__(s,o):
        o=_c(o); return I(dn(s.lo+o.lo),up(s.hi+o.hi))
    __radd__=__add__
    def __neg__(s): return I(-s.hi,-s.lo)
    def __sub__(s,o):
        o=_c(o); return I(dn(s.lo-o.hi),up(s.hi-o.lo))
    def __rsub__(s,o): return _c(o)-s
    def __mul__(s,o):
        o=_c(o); p=np.stack([s.lo*o.lo,s.lo*o.hi,s.hi*o.lo,s.hi*o.hi])
        return I(dn(p.min(0)),up(p.max(0)))
    __rmul__=__mul__
    def recip(s):
        assert np.all((s.lo>0)|(s.hi<0)), "division by interval containing 0"
        return I(dn(1.0/s.hi),up(1.0/s.lo))
    def __truediv__(s,o):
        o=_c(o); return s*o.recip()
    def __rtruediv__(s,o): return _c(o)*s.recip()
    def sqr(s):
        a=np.abs(s.lo); b=np.abs(s.hi); mx=np.maximum(a,b); mn=np.where((s.lo<=0)&(s.hi>=0),0.0,np.minimum(a,b))
        return I(np.where(mn==0,0.0,dn(mn*mn)),up(mx*mx))
    def mid(s): return 0.5*(s.lo+s.hi)
    def rad(s): m=s.mid(); return up(np.maximum(s.hi-m,m-s.lo))
    def hull(s,o): o=_c(o); return I(np.minimum(s.lo,o.lo),np.maximum(s.hi,o.hi))
    def __getitem__(s,k): return I(s.lo[k],s.hi[k])
    def __repr__(s): return f"I({s.lo},{s.hi})"
def _c(o): return o if isinstance(o,I) else I.const(o) if isinstance(o,(str,Fraction)) else I(o,o)
def sym(r): r=np.asarray(r,float); return I(-r,r)
# --- constants
def atan_bounds(q, n=30):
    # Alternating series at 1/q, with the exact first omitted term.
    a=sum((Fraction((-1)**j,(2*j+1)*q**(2*j+1)) for j in range(n)),Fraction(0))
    b=a+Fraction((-1)**n,(2*n+1)*q**(2*n+1))
    return min(a,b),max(a,b)
_a,_b=atan_bounds(5); _c0,_d=atan_bounds(239)
# Machin identity: pi = 16 atan(1/5) - 4 atan(1/239).
PI=I(I.const(16*_a-4*_d).lo,I.const(16*_b-4*_c0).hi)
TWOPI=PI*2
_J=16
_SINC=[I.const(Fraction((-1)**j,math.factorial(2*j+1))) for j in range(_J)]
_COSC=[I.const(Fraction((-1)**j,math.factorial(2*j))) for j in range(_J)]
def pow_nonnegative(x,n):
    # Each multiplication is outward rounded; no library power operation.
    y=I(1.)
    for _ in range(n): y=y*x
    return y

def _sincos_point(m):
    """rigorous enclosures of sin(m), cos(m) for float array m (|m|<1e3)."""
    m=np.asarray(m,float); k=np.round(m/(2*math.pi))
    y=I(m)-TWOPI*I(k)                      # exact real m - 2 pi k enclosed
    ya=np.maximum(np.abs(y.lo),np.abs(y.hi)); assert np.all(ya<3.3)
    y2=y.sqr(); S=I(np.zeros_like(m)); Cc=I(np.zeros_like(m)); p=I(np.ones_like(m))
    for j in range(_J):
        Cc=Cc+_COSC[j]*p; S=S+_SINC[j]*(p*y); p=p*y2
    # remainders: |y|^(2J)/(2J)! and |y|^(2J+1)/(2J+1)!
    Rc=(pow_nonnegative(I(ya),2*_J)*I.const(Fraction(1,math.factorial(2*_J)))).hi
    Rs=(pow_nonnegative(I(ya),2*_J+1)*I.const(Fraction(1,math.factorial(2*_J+1)))).hi
    return S+sym(Rs), Cc+sym(Rc)
def _clip(X): return I(np.maximum(X.lo,-1.0),np.minimum(X.hi,1.0))
def sincos(X):
    m=X.mid(); r=X.rad(); S,C=_sincos_point(m); h=sym(r); h2=sym(up(0.5*up(r*r)))
    return _clip(S+C*h+h2), _clip(C-S*h+h2)
def isin(X): return sincos(X)[0]
def icos(X): return sincos(X)[1]
# --- exponential (monotone): rigorous endpoint values by Taylor series after reduction x = n + r
_es=sum((Fraction(1,math.factorial(k)) for k in range(40)),Fraction(0))
# Tail bounded by a geometric series with ratio <=1/41.
_E=I(I.const(_es).lo,I.const(_es+Fraction(2,math.factorial(40))).hi)
_EXPC=[I.const(Fraction(1,math.factorial(k))) for k in range(22)]
def _exp_point(x):
    x=np.asarray(x,float); n=np.round(x); r=I(x)-I(n)                # |r| <= 1/2 (+ulp)
    S=I(np.zeros_like(x)); p=I(np.ones_like(x))
    for k in range(22): S=S+_EXPC[k]*p; p=p*r
    ra=np.maximum(np.abs(r.lo),np.abs(r.hi)); assert np.all(ra<=1)
    # exp(|r|) <= e < 3; all arithmetic in the remainder is interval arithmetic.
    R=(pow_nonnegative(I(ra),22)*I.const(Fraction(3,math.factorial(22)))).hi
    S=S+sym(R)                                                          # remainder <= |r|^22/22! * e^{1/2}
    outlo=np.empty_like(x); outhi=np.empty_like(x)
    for nv in np.unique(n):
        m=n==nv; k=int(abs(nv)); base=_E if nv>=0 else _E.recip(); P=I(1.0)
        for _ in range(k): P=P*base
        Sm=I(S.lo[m],S.hi[m])*P; outlo[m]=Sm.lo; outhi[m]=Sm.hi
    return I(outlo,outhi)
def iexp(X):
    return I(_exp_point(X.lo).lo, _exp_point(X.hi).hi)
