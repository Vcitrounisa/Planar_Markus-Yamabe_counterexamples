"""Interval enclosures of the two maps and of their Jacobians (exact data as decimal strings)."""
from ia import I, sincos, iexp
C = I.const
class KickedTwist:
    """f_tau(z) = T_*(S_g z)/(1+tau),  T_*(w) = w exp(i Phi(|w|^2)),  Phi(s) = 1.2 - 0.2/(1+s),
       S_g(x,y) = (x, y+g(x)),  g(x) = 1.3[cos x - sin(2x)/3 - cos(3x)/9 - 8/9];
       tau is a decimal string or an interval [tlo, thi] of decimal strings."""
    A, P2, P12 = C('1.3'), C('0.2'), C('1.2')
    C89, C13, C19, C23 = C('8/9'), C('1/3'), C('1/9'), C('2/3')
    def __init__(self, tlo, thi=None):
        t = C(tlo) if thi is None else C(tlo).hull(C(thi))
        self.k = (C(1) + t).recip()                       # 1/(1+tau)
    def _g(self, X):
        s1, c1 = sincos(X); s2, c2 = sincos(X*2); s3, c3 = sincos(X*3)
        return (self.A*(c1 - s2*self.C13 - c3*self.C19 - self.C89),
                self.A*(-s1 - c2*self.C23 + s3*self.C13))
    def f(self, X, Y):
        g, _ = self._g(X); Y2 = Y + g; s = X.sqr() + Y2.sqr()
        sn, c = sincos(self.P12 - self.P2/(s + 1))
        return (c*X - sn*Y2)*self.k, (sn*X + c*Y2)*self.k
    def Df(self, X, Y):
        g, gp = self._g(X); Y2 = Y + g; s = X.sqr() + Y2.sqr(); q = (s + 1).recip()
        sn, c = sincos(self.P12 - self.P2*q); P = self.P2*q.sqr()*2   # 2 Phi'(s)
        j0 = -(sn*X) - c*Y2; j1 = c*X - sn*Y2                       # J R(Phi) w
        a = c + P*j0*X; b = -sn + P*j0*Y2; cc = sn + P*j1*X; d = c + P*j1*Y2
        k = self.k
        return [[(a + b*gp)*k, b*k], [(cc + d*gp)*k, d*k]]
    def dtau(self, FX, FY):                               # d f_tau / d tau = -f_tau/(1+tau)
        return [-(FX*self.k), -(FY*self.k)]
class Gauss:
    """F_G(u,v) = (v, a exp(-v^2) - b u),  a = 2,  b = 0.997^2 = 0.994009 (recurrence form)."""
    a, b = C('2'), C('0.994009')
    def f(self, U, V):
        return V*1, self.a*iexp(-V.sqr()) - self.b*U
    def Df(self, U, V):
        z = U*0
        return [[z, z + 1], [z - self.b, -(self.a*V*iexp(-V.sqr())*2)]]
