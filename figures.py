"""Run with Python 3, numpy, scipy, matplotlib. No external data."""
import os
from pathlib import Path
dest = Path(__file__).resolve().parent
os.chdir(dest)
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
os.environ.update(MPLCONFIGDIR=str(dest/'.mpl'),TMPDIR=str(dest),XDG_CACHE_HOME=str(dest/'.cache'))
from itertools import combinations
from collections import deque
import numpy as np
from scipy.linalg import eigh_tridiagonal, eigh, svdvals
from scipy.optimize import brentq
import matplotlib
matplotlib.use('pdf')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'mathtext.fontset':'dejavuserif',
                     'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
blue,red='midnightblue','firebrick'
def save(fig,name,rows,header):
    np.savetxt(name+'.csv',rows,delimiter=',',header=header,comments='',fmt='%.15g')
    fig.tight_layout(pad=.35)
    fig.savefig(name+'.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)

# Open truncation of the relative half-line. No center quantization.
roots=(3+np.array([-1,1])*np.sqrt(5))/4
fig,ax=plt.subplots(figsize=(6.3,2.65))
data=[]
for a in np.linspace(0,1.5,201):
    diag=np.zeros(40); diag[:2]=.5
    ev,vec=eigh_tridiagonal(diag,np.full(39,a))
    assert np.max(abs(ev.sum()-1))<1.e-10
    data.extend((a,r+1,x,w) for r,(x,w) in enumerate(zip(ev,np.sum(vec[:2]**2,axis=0))))
v=np.array(data)
sc=ax.scatter(v[:,0],v[:,2],c=v[:,3],s=3,cmap='copper_r',vmin=0,vmax=1,linewidths=0)
fig.colorbar(sc,ax=ax,label='weight on sites 1 and 2',pad=.03)
ax.plot([0,1.5],[0,3],color=blue,lw=1.1,label=r'free edge $2a$')
ax.scatter(roots,2*roots,s=45,facecolor='white',edgecolor=red,lw=1.5,label='infinite thresholds',zorder=4)
ax.set(ylim=(0,3.12),xlim=(0,1.5),xlabel=r'fiber hopping $a$',ylabel='energy')
ax.legend(frameon=False,loc='upper left')
save(fig,'relative',data,'a,index,energy,weight_first_two')

# Find the decaying root closest to 1 on each threshold branch.
fig,ax=plt.subplots(figsize=(6.25,2.55))
data=[]
for i,root in enumerate(roots):
    rows=[]
    for delta in np.geomspace(1e-7,1e-2,101):
        a=root-delta
        def det(q):
            E=a*(q+1/q)
            return (E-.5)*(a/q-.5)-a*a
        q=brentq(det,.7,1,xtol=1e-15)
        gap=a*(1-q)**2/q
        E=2*a+gap
        core=a/(E-.5)
        norm2=core**2+1/(1-q*q)
        prob=(core**2+sum(q**(2*r) for r in range(31)))/norm2
        assert abs(prob-(1-q**62/((1-q*q)*norm2)))<1.e-12
        assert abs((E-.5)-a*(core+q))<1.e-11 and gap>0
        rows.append((root,delta,a,E,q,prob,gap))
    data+=rows
    ax.loglog(*np.array(rows).T[[1,5]],color=(blue,red)[i],ls=('-','--')[i],
              label=('smaller root','larger root')[i],lw=2)
ax.set(xlabel=r'distance $a_\ast-a$',ylabel=r'probability of $r\leq 32$')
ax.legend(frameon=False)
save(fig,'thresholds',data,'root,offset,a,energy,q,weight_first_32,gap')

# Three particles on twelve sites, hard walls. Ordered moves have sign +1.
N=12
basis=list(combinations(range(N),3))
idx={x:i for i,x in enumerate(basis)}
count=np.array([1+sum(b-a>1 for a,b in zip(x,x[1:])) for x in basis])
T=np.zeros((len(idx),len(idx)))
neighbors=[[] for _ in basis]
for i,x in enumerate(basis):
    for a in x:
        if a+1<N and a+1 not in x:
            y=tuple(sorted((set(x)-{a})|{a+1}))
            j=idx[y]
            neighbors[i].append(j)
            neighbors[j].append(i)
            T[i,j]=T[j,i]=.8+.2*np.cos(2*np.pi*np.sqrt(2)*a)
assert np.all(np.count_nonzero(T,axis=0)<=2*count)
fig,ax=plt.subplots(figsize=(6.35,2.75))
data=[]
for J in np.linspace(0,16,81):
    ev,vec=eigh(T+np.diag(J*count))
    expectation=np.sum(count[:,None]*vec**2,axis=0)
    assert np.isfinite(expectation).all() and abs(sum(expectation)-sum(count))<1e-9
    assert min(expectation)>1-1e-10 and max(expectation)<3+1e-10
    # Check the numerical grouping against the free-fermion multiplicities.
    groups=np.split(np.arange(len(ev)),np.flatnonzero(np.diff(ev)>1.e-9)+1)
    if J==0:
        multi=[g for g in groups if len(g)>1]
        single=eigh_tridiagonal(np.zeros(N),.8+.2*np.cos(2*np.pi*np.sqrt(2)*np.arange(N-1)),eigvals_only=True)
        assert len(multi)==N and all(len(g)==5 for g in multi)
        assert np.max(abs(single-[ev[g].mean() for g in multi]))<1.e-10
    else:
        assert len(groups)==len(ev)
    for g in groups:
        assert np.ptp(ev[g])<=1.e-9
        data.append((J,g[0]+1,ev[g].mean(),expectation[g].mean(),len(g)))
v=np.array(data)
sc=ax.scatter(v[:,0],v[:,2],c=v[:,3],s=2.5,lw=0,cmap='viridis',vmin=1,vmax=3)
for m in range(1,4):
    xs=np.array([2*(2*m+1 if m<3 else 2*m-1),16])
    for sign in [-1,1]:
        ax.plot(xs,m*(xs+sign*2),color='black',lw=.7,ls='--')
ax.set(xlim=(0,16),xlabel=r'coupling $J$',ylabel='energy')
fig.colorbar(sc,ax=ax,ticks=[1,2,3],label='mean run count',pad=.03)
save(fig,'islands',data,'J,index,energy,mean_runs,multiplicity')

fig,ax=plt.subplots(figsize=(6.25,2.7))
data=[]
J=16.
ev,vec=eigh(T+np.diag(J*count))
for m,color,marker in [(1,blue,'o'),(2,red,'s'),(3,'darkgreen','^')]:
    dist=np.full(len(idx),-1)
    dist[count==m]=0
    queue=deque(np.where(count==m)[0])
    while queue:
        i=queue.popleft()
        for j in neighbors[i]:
            if dist[j]<0:
                dist[j]=dist[i]+1
                queue.append(j)
    assert min(dist)==0
    U=vec[:,abs(ev-m*J)<=2*m]
    assert U.shape[1]==sum(count==m)
    rows=[]
    for ell in range(1,max(dist)+1):
        tail=svdvals(U[dist>=ell,:])[0]
        bound=np.sqrt(m*(J+2)/(J-2))*(2*(m+1 if m<3 else m-1)/(J-2*m))**ell
        assert tail<=bound+1.e-12
        rows.append((m,ell,tail,bound,U.shape[1]))
    data+=rows
    x,y,b=np.array(rows).T[1:4]
    ax.semilogy(x,y,marker=marker,color=color,label=f'$m={m}$',ms=4)
    ax.semilogy(x,b,color=color,ls=('--',':','-.')[m-1],lw=1.3)
ax.legend(frameon=False,ncol=3)
ax.set(xlabel=r'minimum number of moves $l$',ylabel='projection tail norm')
save(fig,'tails',data,'m,moves,norm,bound,rank')
print('thresholds',roots,2*roots,'rank by island',np.bincount(count)[1:])
for name in ['relative','thresholds','islands','tails']:
    print(name,len(Path(name+'.csv').read_text().splitlines())-1)
