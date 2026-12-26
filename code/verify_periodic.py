"""Independent Krawczyk/contraction checks for fixed and periodic orbits.
Numerical guesses may be recomputed with SciPy; the verification path uses NumPy only.
"""
from pathlib import Path
import json,argparse
import numpy as np
from ia import I,sym,dn,up
from maps import KickedTwist,Gauss
from cover import mm,mv
here=Path(__file__).resolve().parent

def eye():return [[I(float(i==j)) for j in range(2)] for i in range(2)]
def iterate(mp,X,p):
    J=eye();states=[X]
    for _ in range(p):J=mm(mp.Df(*X),J);X=list(mp.f(*X));states.append(X)
    return X,J,states

def absup(a):return max(abs(float(a.lo)),abs(float(a.hi)))
def verify(data):
    name=data['name'];p=data['period'];c=np.asarray(data['center']);rad=float(data.get('radius',1e-8));mp=KickedTwist(data['tau']) if data['kind']=='twist' else Gauss()
    C=[I(v) for v in c];X=[v+sym(rad) for v in C];cx,Jc,_=iterate(mp,C,p);bx,J,states=iterate(mp,X,p)
    Jm=np.array([[float(Jc[i][j].mid())-float(i==j) for j in range(2)] for i in range(2)]);Y=np.linalg.inv(Jm);Yi=[[I(Y[i,j]) for j in range(2)] for i in range(2)]
    # Invertibility of the chosen approximate inverse is checked by its exact interval determinant.
    yd=Yi[0][0]*Yi[1][1]-Yi[0][1]*Yi[1][0];assert yd.lo>0 or yd.hi<0
    J0=[[J[i][j]-float(i==j) for j in range(2)] for i in range(2)];P=mm(Yi,J0);E=[[I(float(i==j))-P[i][j] for j in range(2)] for i in range(2)]
    q=max(float((I(absup(row[0]))+I(absup(row[1]))).hi) for row in E);assert q<1
    res=[cx[i]-C[i] for i in range(2)];cor=mv(Yi,res);err=mv(E,[sym(rad),sym(rad)]);K=[-cor[i]+err[i] for i in range(2)]
    rr=max(float((I(absup(v))/I(rad)).hi) for v in K);assert rr<1,('Krawczyk',name,rr)
    for j in range(1,p):
        if p%j==0:assert any(states[j][i].lo>X[i].hi or states[j][i].hi<X[i].lo for i in range(2)),('primitive',name,j)
    tr=J[0][0]+J[1][1];det=I.const('0.994009') if data['kind']=='gauss' else (I(1)/(I(1)+I.const(data['tau']))).sqr();D=I(1)
    for _ in range(p):D=D*det
    discr=tr.sqr()-4*D;unit=I(1)-tr+D
    if discr.hi<0 and D.hi<1:classification='sink'
    elif unit.hi<0 and D.lo>0:classification='saddle'
    elif (I(1)+tr+D).hi<0 and D.lo>0:classification='saddle_negative'
    else:classification='unclassified'
    assert classification==data['classification'],(name,classification)
    ev=np.linalg.eigvals(np.array([[float(Jc[i][j].mid()) for j in range(2)] for i in range(2)]))
    result=dict(name=name,period=p,center=c.tolist(),radius=rad,classification=classification,krawczyk_ratio_upper=rr,contraction_upper=q,trace_interval=[float(tr.lo),float(tr.hi)],det_interval=[float(D.lo),float(D.hi)],approx_multipliers=[[float(v.real),float(v.imag)] for v in ev])
    print(name,'PASS ratio',rr,'q',q,classification,'multipliers',ev,flush=True);return result

def design_data():
    from rebuild import fp,iterate as it
    from scipy.optimize import root
    choices=[('Gaussian fixed','gauss','0',1,[.6539760044]*2,'sink'),('Gaussian period-three sink','gauss','0',3,[.01306128593,.02587684217],'sink'),('Gaussian period-three saddle','gauss','0',3,[-.18514241259,.96255485986],'saddle'),('Gaussian period-seven saddle','gauss','0',7,[1.086399,1.316353],'saddle'),('Twist period-five saddle at 0.01','twist','0.01',5,[-3.0354,2.7019],'saddle'),('Twist period-five saddle at 0','twist','0',5,json.loads((here/'twist_0.json').read_text())['p0'],'saddle')]
    d=[]
    for name,kind,tau,p,c,cl in choices:
        f,df,*_=fp(kind,float(tau));z=root(lambda x:it(f,df,x,p)[0]-x,c,jac=lambda x:it(f,df,x,p)[1]-np.eye(2),tol=1e-12).x
        d.append(dict(name=name,kind=kind,tau=tau,period=p,center=z.tolist(),radius=1e-8,classification=cl))
    return d
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--design',action='store_true');a=ap.parse_args();inp=here/'periodic_data.json';out=here/'periodic_verified.json'
    if a.design:inp.write_text(json.dumps(design_data(),indent=2)+'\n')
    res=[verify(d) for d in json.loads(inp.read_text())];out.write_text(json.dumps(res,indent=2)+'\n')
