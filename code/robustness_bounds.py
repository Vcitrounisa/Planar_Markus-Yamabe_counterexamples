"""Outward-rounded global and covering tolerances from the stored verified data.
Run fixed-parameter verification first to regenerate *_verified.json.
All decimal constants are exact; output floats are outward enclosures.
"""
import json
from pathlib import Path
from ia import I
C=I.const
HERE=Path(__file__).resolve().parent

def bound(stem,k,L,T,A,eta,dlim,alimit,rceil,rholim,balanced=False):
    data=json.loads((HERE/(stem+'.json')).read_text())
    result=json.loads((HERE/(stem+'_verified.json')).read_text())
    k,L,T,A,eta=map(C,(k,L,T,A,eta));D=L+1/L
    E=D*eta+eta.sqr()
    assert (k.sqr()*(1+E)).hi<C(rholim).sqr().lo
    assert E.hi<(1/k.sqr()-1).lo
    assert ((D+T)*eta+2*eta.sqr()).hi<(1-T.sqr()/4).lo
    assert (eta*L).hi<1 and (k*(1+eta)).hi<1
    R=0.;dmax=float('inf');anchoredmax=float('inf')
    for rel,rec in zip(data['relations'],result['details']):
        assert rel['source']==rec['source'] and rel['target']==rec['target']
        s=data['sets'][rel['source']];m=rel['steps'];r=I(0.)
        for i in range(2):
            terms=I(abs(s['c'][i]))+I(abs(s['B'][i][0]))+I(abs(s['B'][i][1]))
            r=r+(k*terms if balanced and i==0 else terms)
        r=r+(m-1)*A;R=max(R,float(r.hi))
        rad=min(float((I(rec['unstable_margin'])/I(rec['row_norm_u_upper'])).lo),float((I(rec['stable_margin'])/I(rec['row_norm_s_upper'])).lo))
        for key,q in [('bounded',k*L),('anchored',k*(L+eta))]:
            sm=I(0.);v=I(1.)
            for _ in range(m):sm=sm+v;v=v*q
            rr=float((I(rad)/sm).lo)
            if key=='bounded':dmax=min(dmax,rr)
            else:anchoredmax=min(anchoredmax,rr)
    assert R<C(rceil).lo
    assert C(dlim).hi<dmax and (C(alimit)*C(rceil)).hi<anchoredmax
    assert C(alimit).hi<(k*eta).lo
    return dict(stem=stem,orbit_norm_upper=R,radial_upper_used=rceil,displacement_tolerance_lower=dmax,anchored_effective_displacement_lower=anchoredmax,rounded_displacement_tolerance=dlim,rounded_anchored_norm_tolerance=alimit,spectral_radius_bound=rholim)
if __name__=='__main__':
    out=[bound('twist_0.01','100/101','3.1','1.96','333/101','0.0058','2e-7','1e-8','19','0.999895'),bound('gauss_0.0','0.997','2.18','1.721','2','0.0022','9.3e-10','3.5e-11','26','0.999893',True)]
    print(json.dumps(out,indent=2));(HERE/'robustness_verified.json').write_text(json.dumps(out,indent=2)+'\n')
