"""Construct and verify parameter boxes for the kicked twist.
Numerical design (SciPy) and interval verification (NumPy) are separate stages.
Usage: python verify_uniform.py --boxes 200 --jobs 4 --data-dir uniform
The data directory contains each exact-binary chart, exact decimal interval and log.
"""
from pathlib import Path
from decimal import Decimal
import argparse,json,contextlib,io
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from maps import KickedTwist
from cover import verify,disjoint
here=Path(__file__).resolve().parent

def dstr(x):return format(x,'f')

def design_box(j,n):
    from rebuild import design
    lo=Decimal('0.01')*Decimal(j)/Decimal(n);hi=Decimal('0.01')*Decimal(j+1)/Decimal(n);mid=(lo+hi)/2
    # Use the closer independently verified endpoint as an initial multiple-shooting guess.
    g=json.loads((here/('twist_0.json' if mid<Decimal('.005') else 'twist_0.01.json')).read_text())['orbit']
    with contextlib.redirect_stdout(io.StringIO()):
        base=design('twist',float(mid),np.array(g));h=1e-6
        left=design('twist',float(mid)-h,np.array(base['orbit']));right=design('twist',float(mid)+h,np.array(base['orbit']))
    for name,s in base['sets'].items():s['cp']=((np.array(right['sets'][name]['c'])-np.array(left['sets'][name]['c']))/(2*h)).tolist()
    base['interval']=[dstr(lo),dstr(hi)];base['tau']=dstr(mid);base['index']=j
    return base

def check_box(data,K=32,depth=13):
    tc=data['tau'];lo,hi=data['interval'];mp=KickedTwist(tc);mpI=KickedTwist(lo,hi);drift=(mpI,tc,lo,hi)
    sets={name:{key:np.array(v[key]) for key in ['c','B','cp']} for name,v in data['sets'].items()}
    n,h=data['branch'];sep=disjoint(sets[n],sets[h],drift=drift);assert sep>1
    details=[]
    for r in data['relations']:
        n,h,m,o=r['source'],r['target'],r['steps'],r['orient'];ok,u,s=verify(sets[n],sets[h],m,mp,orient=o,drift=drift,K=K,maxdepth=depth)
        details.append(dict(source=n,target=h,steps=m,ok=ok,unstable_margin=float(u),stable_margin=float(s)))
        if not ok:break
    return dict(index=data['index'],interval=data['interval'],ok=len(details)==len(data['relations']) and all(r['ok'] for r in details),branch_lower=float(sep),minimum_unstable=min(r['unstable_margin'] for r in details),minimum_stable=min(r['stable_margin'] for r in details),relations=details)

def run_box(task):
    j,n,dirname,depth=task;d=Path(dirname);d.mkdir(exist_ok=True,parents=True);basefile=d/f'box_{j:03d}.json';logfile=d/f'box_{j:03d}_log.json'
    try:
        data=design_box(j,n);basefile.write_text(json.dumps(data,indent=2)+'\n');s=check_box(data,depth=depth);logfile.write_text(json.dumps(s,indent=2)+'\n');return (j,s['ok'],s['minimum_unstable'],s['minimum_stable'],s['relations'][-1]['source']+'->'+s['relations'][-1]['target'])
    except Exception as ex:return (j,False,0.,0.,repr(ex))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--boxes',type=int,default=200);ap.add_argument('--jobs',type=int,default=4);ap.add_argument('--data-dir',default='uniform');ap.add_argument('--depth',type=int,default=13);ap.add_argument('--only',type=int,nargs='*');a=ap.parse_args();tasks=[(j,a.boxes,a.data_dir,a.depth) for j in (a.only if a.only is not None else range(a.boxes))]
    result=[]
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        for f in as_completed([pool.submit(run_box,t) for t in tasks]):
            r=f.result();result.append(r);print(r,flush=True)
    result.sort();Path(a.data_dir,'summary.json').write_text(json.dumps(result,indent=2)+'\n');print('PASS BOXES',sum(r[1] for r in result),'/',len(result),flush=True)
