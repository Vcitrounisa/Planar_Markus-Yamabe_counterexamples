"""Numerical design only; exact binary64 h-set data are checked separately.
Approximate centers recovered from the plotting coordinates in Fig. 10, v5.
They are starting guesses, not evidence for any interval inequality.
"""
import numpy as np, math, json
from pathlib import Path
from scipy.optimize import root
from maps import KickedTwist,Gauss
from cover import verify,disjoint
here=Path(__file__).resolve().parent

def fp(kind,tau):
    if kind=='twist':
        def f(z):
            x,y=z;g=1.3*(np.cos(x)-1-np.sin(2*x)/3-(np.cos(3*x)-1)/9);w=np.array([x,y+g]);s=w@w;phi=1.2-.2/(1+s);c=np.cos(phi);si=np.sin(phi);return np.array([[c,-si],[si,c]])@w/(1+tau)
        def df(z):
            x,y=z;g=1.3*(np.cos(x)-1-np.sin(2*x)/3-(np.cos(3*x)-1)/9);gp=1.3*(-np.sin(x)-2*np.cos(2*x)/3+np.sin(3*x)/3);w=np.array([x,y+g]);s=w@w;phi=1.2-.2/(1+s);c=np.cos(phi);si=np.sin(phi);R=np.array([[c,-si],[si,c]]);return R@(np.eye(2)+.4/(1+s)**2*np.outer(np.array([-w[1],w[0]]),w))@np.array([[1.,0],[gp,1.]])/(1+tau)
        return f,df,5,np.array([-3.0354,2.7019])
    b=.994009
    def f(z):
        u,v=z;return np.array([v,2*np.exp(-v*v)-b*u])
    def df(z):
        u,v=z;return np.array([[0.,1.],[-b,-4*v*np.exp(-v*v)]])
    return f,df,3,np.array([-.18514241259,.96255485986])

def iterate(f,df,z,m):
    D=np.eye(2)
    for _ in range(m):D=df(z)@D;z=f(z)
    return z,D

def eigframe(f,df,z,p):
    ev,Q=np.linalg.eig(iterate(f,df,z,p)[1]);idx=np.argsort(-abs(ev));return ev[idx],Q[:,idx].real

def design(kind,tau,guess=None):
    f,df,p,p0=fp(kind,tau)
    p0=root(lambda z:iterate(f,df,z,p)[0]-z,p0,jac=lambda z:iterate(f,df,z,p)[1]-np.eye(2),tol=1e-12).x
    ev,Q=eigframe(f,df,p0,p); Qi=np.linalg.inv(Q)
    cyc=np.array([iterate(f,df,p0,j)[0] for j in range(p)])
    if guess is None:
        # File contains centers extracted from plotted point symbols, in PDF page coordinates.
        xy=np.array(json.loads((here/'plot_centers.json').read_text())[kind]); slopes=[]
        for i in range(2):
            a,b=np.polyfit(cyc[:,i],xy[:p,i],1);slopes.append((a,b))
        guess=np.array([(xy[:,i]-b)/a for i,(a,b) in enumerate(slopes)]).T
    end=cyc[np.argmin(np.linalg.norm(cyc-guess[-1],axis=1))]; evend,Qend=eigframe(f,df,end,p); Qei=np.linalg.inv(Qend);n=len(guess)
    def resid(x):
        Z=x.reshape(n,2);out=np.empty((n,2));
        for j in range(n-1):out[j]=f(Z[j])-Z[j+1]
        out[-1]=[Qi[1]@(Z[0]-p0),Qei[0]@(Z[-1]-end)];return out.ravel()
    def jac(x):
        Z=x.reshape(n,2);J=np.zeros((2*n,2*n));
        for j in range(n-1):J[2*j:2*j+2,2*j:2*j+2]=df(Z[j]);J[2*j:2*j+2,2*j+2:2*j+4]=-np.eye(2)
        J[-2,:2]=Qi[1];J[-1,-2:]=Qei[0];return J
    sol=root(resid,guess.ravel(),jac=jac,tol=1e-11);Z=sol.x.reshape(n,2)
    err=max(abs(resid(sol.x)));print(kind,tau,'orbit resid',err,'move',np.max(np.linalg.norm(Z-guess,axis=1)),'end',np.linalg.norm(Z[-1]-end), 'ev',ev,flush=True)
    if err>1e-10:raise ValueError('shooting failed')
    U=[Q[:,0]]; V=[None]*n;V[-1]=Qend[:,1]
    for j in range(n-1):
        w=df(Z[j])@U[-1];U.append(w/np.linalg.norm(w))
    for j in range(n-2,-1,-1):
        w=np.linalg.solve(df(Z[j]),V[j+1]);V[j]=w/np.linalg.norm(w)
    # Align all frames along the propagated directions. N has eigenvectors of p-period monodromy.
    Ixs=list(range(15,46)) if kind=='twist' else list(range(24,31))+list(range(43,56))
    print('branch coords',Qi@(Z[Ixs[0]]-p0),'return coords',Qi@(iterate(f,df,Z[Ixs[-1]],5 if kind=='twist' else 3)[0]-p0),flush=True)
    names=['N']+['H'+str(j-15 if kind=='twist' else j) for j in Ixs]; frames=[Q]+[np.column_stack([U[j],V[j]]) for j in Ixs];centers=[p0]+[Z[j] for j in Ixs]
    L0=5 if kind=='twist' else 6; Llast=5 if kind=='twist' else 3
    rel=[(0,0,L0),(0,1,L0)]+[(i,i+1,Ixs[i]-Ixs[i-1]) for i in range(1,len(Ixs))]+[(len(Ixs),0,Llast)]
    # Linearized requirements, optimized jointly over all widths. Offsets in the exact centers are included.
    from scipy.optimize import linprog
    nsets=len(names);A=[];bb=[];safety=.72
    # With aligned directions the off-diagonal terms are negligible, but include them for the linear problem.
    for i,j,m in rel:
        zz,J=iterate(f,df,centers[i],m); Mi=np.linalg.inv(frames[j]);C=Mi@J@frames[i];dd=Mi@(zz-centers[j]);
        # Unstable image: |C00|*u_i-|C01|*s_i >= (u_j+|d0|)/safety
        row=np.zeros(2*nsets);row[2*i]-=safety*abs(C[0,0]);row[2*i+1]+=safety*abs(C[0,1]);row[2*j]+=1;A.append(row);bb.append(-abs(dd[0]))
        # Stable image: |C10|*u_i+|C11|*s_i+|d1| <= safety*s_j
        row=np.zeros(2*nsets);row[2*i]+=abs(C[1,0]);row[2*i+1]+=abs(C[1,1]);row[2*j+1]-=safety;A.append(row);bb.append(-abs(dd[1]))
    # Start with the published N half-widths; maximize all sizes except stable widths (prefer small).
    wn=.001;sn=.001 if kind=='twist' else .0003
    bounds=[(wn,wn),(sn,sn)]+[(.00002,.003),(.0001,.003)]*len(Ixs)
    # Favor large unstable widths and small stable widths; varying signs of frames irrelevant.
    if kind=='gauss':
        bounds[2*names.index('H24')+1]=(.00025,.003)
        bounds[2*names.index('H30')]=(.00002,.00025)
        bounds[2*names.index('H43')+1]=(.00015,.003)
    obj=np.tile([-1.,.2],nsets)
    rr=linprog(obj,A_ub=A,b_ub=bb,bounds=bounds,method='highs');print('LP',rr.success,rr.message,flush=True)
    if not rr.success:raise ValueError('width design failed')
    widths=rr.x.reshape(nsets,2)
    sets=[{'c':c,'B':B@np.diag(w)} for c,B,w in zip(centers,frames,widths)]
    # Disjoint branch may sit on either side of N. Orientation of frames chosen to make it positive.
    if (np.linalg.inv(sets[0]['B'])@(sets[1]['c']-sets[0]['c']))[0]<0:sets[0]['B'][:,0]*=-1
    results=[]
    for i,j,m in rel:
        cc=iterate(f,df,sets[i]['c'],m)[1]; c=np.linalg.solve(sets[j]['B'],cc@sets[i]['B']);orient=1 if c[0,0]>0 else -1
        results.append({'source':names[i],'target':names[j],'steps':m,'orient':orient})
    return dict(kind=kind,tau=str(tau),sets={n:{k:v.tolist() for k,v in s.items()} for n,s in zip(names,sets)},relations=results,branch=['N',names[1]],p0=p0.tolist(),orbit=Z.tolist(),widths=widths.tolist())

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('kind',choices=['twist','gauss']);ap.add_argument('--tau',default='0.01');ap.add_argument('--guess');ap.add_argument('--output');a=ap.parse_args();
    result=design(a.kind,float(a.tau),np.array(json.loads(Path(a.guess).read_text())['orbit']) if a.guess else None)
    out=Path(a.output) if a.output else here/(a.kind+'_'+a.tau+'.json');out.write_text(json.dumps(result,indent=2)+'\n');print('saved',out,flush=True)
