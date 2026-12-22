"""Eyelashes grown from the lash guides of the body model; they follow every blink."""
from people import *
import scipy.sparse as sp
from collections import Counter
def lash_grid(F,ids,v,C):
    """vertices of a lash strip as rows, from the edge of the lid outward"""
    f=F[np.isin(F,ids).all(1)]; cnt=Counter(f.ravel().tolist()); ec=Counter(); bd={}
    for q in f.tolist():
        for a,b in zip(q,q[1:]+q[:1]): ec[(min(a,b),max(a,b))]+=1
    for (a,b),c in ec.items():
        if c==1: bd.setdefault(a,[]).append(b); bd.setdefault(b,[]).append(a)
    cor=[k for k,c in cnt.items() if c==1]; sides=[]
    for st in bd[cor[0]]:
        p=[cor[0],st]
        while p[-1] not in cor: p.append([q for q in bd[p[-1]] if q!=p[-2]][0])
        sides.append(p)
    rows=[max(sides,key=len)]; used=set(); Q=[(frozenset(q),q) for q in f.tolist()]
    while True:
        r=rows[-1]; nx=[None]*len(r); ok=False
        for i in range(len(r)-1):
            for k,q in Q:
                if k in used or r[i] not in k or r[i+1] not in k: continue
                used.add(k); j=q.index(r[i]); a=[x for x in (q[(j+1)%4],q[(j-1)%4]) if x!=r[i+1]][0]; nx[i]=a; nx[i+1]=[x for x in q if x not in (r[i],r[i+1],a)][0]; ok=True; break
        if not ok: break
        rows.append(nx)
    G=np.array(rows); d=np.linalg.norm(v[G]-C,axis=2).mean(1); return G if d[0]<d[-1] else G[::-1]
class Lashes:
    def __init__(s,b,mat,rng,name='lash',n=(125,70),seg=9,rad=.000055):
        V,F,T,UV=H.base(); s.b=b; I,J,W=[],[],[]; k=0; s.rim=[]; R=[]
        for g in 'lr':
            q=b.v[b.grp[f'helper-{g}-eye']]; C=(q.max(0)+q.min(0))/2
            for w,cnt in ((2,n[0]),(1,n[1])):
                G=lash_grid(F,b.grp[f'helper-{g}-eyelashes-{w}'],b.v,C); nr,nc=G.shape; s.rim.append(b.v[G[0]]); u=np.sort(rng.beta(1.15,1.15,cnt))*(nc-1); clump=np.round(u*1.6+rng.normal(0,.25,cnt))/1.6; L=(nr-1)*rng.uniform(.62,1.,cnt)*(1. if w==2 else .72)*np.interp(u/(nc-1),[0,.15,.85,1],[.7,1,1,.7]); t=np.linspace(0,1,seg)
                r=np.clip(L[:,None]*t,0,nr-1.001); c=np.clip(u[:,None]+((clump-u)*.75+rng.normal(0,.16,cnt))[:,None]*t**1.4,0,nc-1.001); r0,c0=r.astype(int),c.astype(int); fr,fc=r-r0,c-c0; m=cnt*seg; ix=(k+np.arange(m)).reshape(cnt,seg)
                for a in (0,1):
                    for e in (0,1): I.append(ix.ravel()); J.append(G[r0+a,c0+e].ravel()); W.append(((fr if a else 1-fr)*(fc if e else 1-fc)).ravel())
                k+=m; R.append(rad*rng.uniform(.75,1.15,(cnt,1))*(1-.82*t**1.6)[None]*(1. if w==2 else .8))
        s.S=sp.csr_matrix((np.concatenate(W),(np.concatenate(I),np.concatenate(J))),shape=(k,len(b.v))); s.q=(s.S@b.v).astype('f4'); s.o=curves(name,s.q.reshape(-1,seg,3),np.concatenate(R),mat)
    def set(s,full): s.q=(s.S@full).astype('f4'); s.o.data.points.foreach_set('position',s.q.ravel()); s.o.data.update_tag()
def rim_points(b):
    V,F,T,UV=H.base(); P=[]
    for g in 'lr':
        q=b.v[b.grp[f'helper-{g}-eye']]; C=(q.max(0)+q.min(0))/2
        for w in (1,2): r=b.v[lash_grid(F,b.grp[f'helper-{g}-eyelashes-{w}'],b.v,C)[0]]; t=np.linspace(0,len(r)-1,120); P.append(np.stack([np.interp(t,np.arange(len(r)),r[:,k]) for k in range(3)],-1))
    return np.concatenate(P)
