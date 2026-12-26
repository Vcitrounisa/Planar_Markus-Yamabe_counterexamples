"""Audit exact parameter coverage and covering graph; optionally rerun all intervals.
Use --rerun to recompute the interval inequalities from the supplied charts,
not just audit the stored logs. No numerical orbit search is required.
"""
import argparse,json
from pathlib import Path
from fractions import Fraction
from concurrent.futures import ProcessPoolExecutor
from verify_uniform import check_box
HERE=Path(__file__).resolve().parent

def audit_item(item):
    j,d,rerun=item
    data=json.loads((d/f'box_{j:03d}.json').read_text())
    lo,hi=map(Fraction,data['interval']);assert data['index']==j
    assert lo==Fraction(j,20000) and hi==Fraction(j+1,20000)
    assert Fraction(data['tau'])==(lo+hi)/2
    r=data['relations'];N,H=data['branch'];assert len(r)==33
    assert r[0]['source']==r[0]['target']==N and r[0]['steps']==5
    assert r[1]['source']==N and r[1]['target']==H and r[1]['steps']==5
    assert r[-1]['target']==N and sum(x['steps'] for x in r[1:])==40
    assert all(a['target']==b['source'] for a,b in zip(r[1:],r[2:]))
    s=check_box(data) if rerun else json.loads((d/f'box_{j:03d}_log.json').read_text())
    assert s['index']==j and s['interval']==data['interval'] and s['ok'] and len(s['relations'])==33
    for a,b in zip(r,s['relations']):
        assert all(a[k]==b[k] for k in ['source','target','steps']) and b['ok']
        assert b['unstable_margin']>0 and b['stable_margin']>0
    assert s['branch_lower']>1
    return dict(index=j,minimum_unstable=min(x['unstable_margin'] for x in s['relations']),minimum_stable=min(x['stable_margin'] for x in s['relations']),branch_lower=s['branch_lower'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--rerun',action='store_true');p.add_argument('--jobs',type=int,default=4);p.add_argument('--directory',type=Path,default=HERE/'uniform');a=p.parse_args()
    items=[(j,a.directory,a.rerun) for j in range(200)]
    if a.rerun:
        with ProcessPoolExecutor(max_workers=a.jobs) as pool:
            out=list(pool.map(audit_item,items))
    else:out=list(map(audit_item,items))
    summary=dict(intervals=200,relations=6600,minimum_unstable=min(x['minimum_unstable'] for x in out),minimum_stable=min(x['minimum_stable'] for x in out),branch_lower=min(x['branch_lower'] for x in out),rerun=a.rerun)
    print(json.dumps(summary,indent=2));(a.directory/'audit_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
