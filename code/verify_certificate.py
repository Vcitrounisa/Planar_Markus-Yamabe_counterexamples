"""Verify fixed-parameter covering data (exact binary64 centers and charts)."""
import argparse,json
from pathlib import Path
import numpy as np
from ia import I
from maps import KickedTwist,Gauss
from cover import verify,disjoint,inv2

def normupper(a):
    # Sum of absolute coordinate bounds is an upper bound on Euclidean norm.
    s=I(0.)
    for x in a:s=s+I(max(abs(float(x.lo)),abs(float(x.hi))))
    return float(s.hi)

def check(data,maxdepth=13,K=32):
    kind=data['kind'];tau=data['tau'];mp=KickedTwist(tau) if kind=='twist' else Gauss()
    sets={name:{'c':np.array(v['c'],dtype=float),'B':np.array(v['B'],dtype=float)} for name,v in data['sets'].items()}
    n,h=data['branch'];dis=disjoint(sets[n],sets[h]);assert dis>1, f'branch not disjoint: {dis}'
    print('branch separation in N coordinate >',dis,flush=True)
    mU=mS=float('inf');radius=float('inf');rows=[];k=I.const('1')/(I.const('1')+I.const(tau)) if kind=='twist' else I.const('0.997');L=I.const('3.1') if kind=='twist' else I.const('2.18')
    for r in data['relations']:
        n,h,m,o=r['source'],r['target'],r['steps'],r['orient'];M=sets[h];a,u,s=verify(sets[n],M,m,mp,orient=o,K=K,maxdepth=maxdepth)
        print(f'{n:>4} -> {h:<4} n={m:2d}: {a} margin {u:.8g} {s:.8g}',flush=True)
        if not a:raise RuntimeError(f'failed relation {n} -> {h}')
        mU=min(mU,float(u));mS=min(mS,float(s));Mi=inv2(M['B'])
        # Gaussian charts are in recurrence coordinates: convert row norms to balanced coordinates.
        if kind=='gauss':Mi=[[row[0]/k,row[1]] for row in Mi]
        rU,rS=map(normupper,Mi);q=k*L;sm=I(0.);v=I(1.)
        for _ in range(m):sm=sm+v;v=v*q
        rad=float((I(min(float((I(u)/I(rU)).lo),float((I(s)/I(rS)).lo)))/sm).lo)
        radius=min(radius,rad)
        rows.append(dict(source=n,target=h,steps=m,unstable_margin=float(u),stable_margin=float(s),row_norm_u_upper=rU,row_norm_s_upper=rS,displacement_bound_lower=rad))
    rel=data['relations'];assert rel[0]['source']==rel[0]['target']==data['branch'][0];assert rel[1]['source']==rel[0]['source'] and rel[1]['target']==data['branch'][1] and rel[1]['steps']==rel[0]['steps'];assert rel[-1]['target']==rel[0]['source'];assert all(a['target']==b['source'] for a,b in zip(rel[1:],rel[2:]));short=rel[0]['steps'];exc=sum(r['steps'] for r in rel[1:]);nshift=exc if exc%short==0 else exc+short
    summary=dict(kind=kind,tau=tau,relations=len(rows),minimum_unstable=mU,minimum_stable=mS,branch_coordinate_lower=float(dis),short_loop=short,excursion_loop=exc,two_shift_iterate=nshift,uniform_displacement_tolerance_lower=radius,details=rows)
    print('PASS', {k:v for k,v in summary.items() if k!='details'},flush=True);return summary
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('data');ap.add_argument('--maxdepth',type=int,default=13);ap.add_argument('--K',type=int,default=32);ap.add_argument('--out');a=ap.parse_args();data=json.loads(Path(a.data).read_text());s=check(data,a.maxdepth,a.K)
    if a.out:Path(a.out).write_text(json.dumps(s,indent=2)+'\n')
