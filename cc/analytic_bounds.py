"""Interval check of the numerical constants used in the analytical proofs (Appendix A).
Each claim is an exact inequality between reals; it is accepted only if the outward-rounded
enclosure from ia.py proves it. Usage (from code/): python analytic_bounds.py [--out analytic_verified.json]
"""
import argparse, json
from pathlib import Path
from ia import I, isin, icos, iexp
C = I.const
HERE = Path(__file__).resolve().parent


def lt(a, b): return float(_i(a).hi) < float(_i(b).lo)      # rigorous a < b
def _i(x): return x if isinstance(x, I) else C(x)


def checks():
    one, onetwo = C('1'), C('1.2')
    s1, c1, s12, c12 = isin(one), icos(one), isin(onetwo), icos(onetwo)
    out = []
    def claim(name, ok, lhs, rhs):
        lhs, rhs = _i(lhs), _i(rhs)
        out.append(dict(claim=name, ok=bool(ok), lhs=[float(lhs.lo), float(lhs.hi)], rhs=[float(rhs.lo), float(rhs.hi)]))
    # Eq. (alphabound): alpha >= 2cos1.2 - [0.4 sin1.2 - 2(cos1 - cos1.2)]_+^2 / (1.6 sin1.2) > 0.7245
    br = C('0.4')*s12 - (c1 - c12)*2
    claim('bracket 0.4 sin1.2 - 2(cos1-cos1.2) > 0 (so [.]_+ = [.])', lt(0, br), 0, br)
    alo = c12*2 - br.sqr()/(C('1.6')*s12)
    claim('alpha lower bound > 0.7245', lt('0.7245', alo), alo, '0.7245')
    claim('alpha <= 2cos1 < 1.0807', lt(c1*2, '1.0807'), c1*2, '1.0807')
    # Eq. (betabound)
    claim('0 < sin1 - 0.1', lt(0, s1 - C('0.1')), s1 - C('0.1'), 0)
    bup = s12 + C('0.05')*(1 + c1)
    claim('sin1.2 + 0.05(1+cos1) < 1.0091', lt(bup, '1.0091'), bup, '1.0091')
    # trace: alpha - beta g', with -13/15 <= g' <= 2.6, beta > 0 (rational arithmetic on the rounded constants)
    tup = C('1.0807') + C('1.0091')*C('13/15'); tlo = C('0.7245') - C('1.0091')*C('2.6')
    claim('trace upper 1.0807 + 1.0091*13/15 < 1.96', lt(tup, '1.96'), tup, '1.96')
    claim('trace lower 0.7245 - 1.0091*2.6 > -1.90', lt('-1.90', tlo), tlo, '-1.90')
    # Eq. (fixineq): -2 tan(1/2) < -1.09
    h = C('1/2'); t2 = isin(h)/icos(h)*2
    claim('2 tan(1/2) > 1.09', lt('1.09', t2), t2, '1.09')
    # Eq. (twistabsorb): |g| <= 1.3(2+1/3+2/9) < 3.33
    gb = C('1.3')*(C('2') + C('1/3') + C('2/9'))
    claim('1.3(2+1/3+2/9) < 3.33', lt(gb, '3.33'), gb, '3.33')
    # Eq. (shearnorm): q(s) = sqrt(1+s^2/4)+|s|/2 < Q  <=>  Q > |s|/2 and 1+s^2/4 < (Q-|s|/2)^2
    def q_below(name, s, Q):
        s, Q = C(s) if isinstance(s, str) else s, C(Q); r = Q - s*C('1/2')
        claim(name, lt(0, r) and lt(1 + s.sqr()*C('1/4'), r.sqr()), 1 + s.sqr()*C('1/4'), r.sqr())
    q_below('q(0.1) < 1.0513', '0.1', '1.0513')
    q_below('q(2.6) < 2.9402', '2.6', '2.9402')
    claim('1.0513*2.9402 < 3.1 (so ||Df_0|| < 3.1)', lt(C('1.0513')*C('2.9402'), '3.1'), C('1.0513')*C('2.9402'), '3.1')
    # Gaussian, Eqs. (gaussjac), (gaussbalanced): mu_G = a sqrt(2/e), a = 2, k = 0.997, b = k^2
    k, b = C('0.997'), C('0.994009'); mu2 = C('8')*iexp(C('-1'))          # mu_G^2 = 8/e
    claim('b = 0.997^2 exactly', float((k.sqr() - b).lo) <= 0 <= float((k.sqr() - b).hi), k.sqr(), b)
    claim('a^2/(2e) < b (nonreal eigenvalues)', lt(C('2')*iexp(C('-1')), b), C('2')*iexp(C('-1')), b)
    sk2 = mu2/b                                                              # (mu_G/k)^2
    claim('mu_G/k < T = 1.721', lt(sk2, C('1.721').sqr()), sk2, C('1.721').sqr())
    q_below('q(mu_G/k) <= q(1.721) < L = 2.18', C('1.721'), '2.18')   # q is increasing and mu_G/k < 1.721
    # Corollary (renewal bound): h_{l1,l2} is the root of e^{-l1 h} + e^{-l2 h} = 1; the left side
    # decreases in h, so e^{-l1 h0} + e^{-l2 h0} > 1 proves h_{l1,l2} > h0.
    for l1, l2, h0 in [(5, 40, '0.04173'), (6, 40, '0.03911')]:
        phi = iexp(C(str(-l1))*C(h0)) + iexp(C(str(-l2))*C(h0))
        claim(f'h_{{{l1},{l2}}} > {h0}  (e^-{l1}h+e^-{l2}h > 1 at h={h0})', lt(1, phi), phi, 1)
    # Table (entropy): gamma >= h - ln k with h = 0.04173 (twist, k = 1/1.01) and 0.03911 (Gaussian, k = 0.997)
    claim('ln(1.01) > 0.05168 - 0.04173 = 0.00995', lt(iexp(C('0.00995')), '1.01'), iexp(C('0.00995')), '1.01')
    claim('-ln(0.997) > 0.04211 - 0.03911 = 0.003', lt('0.997', iexp(C('-0.003'))), '0.997', iexp(C('-0.003')))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default=str(HERE/'analytic_verified.json')); a = ap.parse_args()
    res = checks()
    for r in res: print(('PASS ' if r['ok'] else 'FAIL ') + r['claim'], flush=True)
    assert all(r['ok'] for r in res), 'some analytic constant failed'
    print('PASS', len(res), 'analytic constants'); Path(a.out).write_text(json.dumps(res, indent=2) + '\n')
