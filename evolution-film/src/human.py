"""Early human: MakeHuman CC0 body, own shaping, exact subdivision, posing, skin, eyes and hair."""
import numpy as np, json, gzip, os, math, functools
import scipy.sparse as sp
D=os.path.dirname(os.path.abspath(__file__))+'/'; M=D+'dl/anny/x/anny/data/mpfb2/'
sm=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((np.asarray(x,float)-a)/(b-a),0,1))
@functools.lru_cache(None)
def base():
    f=D+'hum/base.npz'
    if os.path.exists(f): z=np.load(f); return z['V'],z['F'],z['T'],z['UV']
    V,UV,F,T=[],[],[],[]
    for l in open(M+'3dobjs/base.obj'):
        q=l.split()
        if not q: continue
        if q[0]=='v': V.append([float(x) for x in q[1:4]])
        elif q[0]=='vt': UV.append([float(x) for x in q[1:3]])
        elif q[0]=='f': 
            a=[x.split('/') for x in q[1:]]; a=a+[a[-1]]*(4-len(a)); F.append([int(x[0])-1 for x in a]); T.append([int(x[1])-1 for x in a])
    V,F,T,UV=np.array(V),np.array(F),np.array(T),np.array(UV); np.savez(f,V=V,F=F,T=T,UV=UV); return V,F,T,UV
@functools.lru_cache(None)
def target(name):
    o=np.zeros((19158,3)); p=M+'targets/'+name+'.target.gz'
    for l in gzip.open(p,'rt'):
        q=l.split()
        if len(q)==4 and q[0][0]!='#': o[int(q[0])]=[float(x) for x in q[1:]]
    return o
toz=lambda v:np.stack([v[...,0],-v[...,2],v[...,1]],-1)*.1                  # decimetres y-up -> metres z-up, facing -y
class Body:
    def __init__(s,targets):
        V=base()[0].copy()
        for n,w in targets.items(): V=V+target(n)*w
        s.v=toz(V); s.v[:,2]-=s.v[:13380,2].min(); g=json.load(open(M+'mesh_metadata/basemesh_vertex_groups.json')); s.grp={k:np.concatenate([np.arange(a,b+1) for a,b in v]) for k,v in g.items() if isinstance(v,list) and v and isinstance(v[0],list)}
        rig=json.load(open(M+'rigs/standard/rig.default.json')); rig=rig.get('bones',rig); s.names=[]; todo=list(rig)
        def pos(e):
            st=e['strategy']
            if st=='CUBE': return s.v[s.grp[e['cube_name']]].mean(0)
            if st=='VERTEX': return s.v[e['vertex_index']]
            if st=='MEAN': return s.v[e['vertex_indices']].mean(0)
            raise KeyError(st)
        s.head={n:pos(b['head']) for n,b in rig.items()}; s.tail={n:pos(b['tail']) for n,b in rig.items()}; s.par={n:(b['parent'] or None) for n,b in rig.items()}
        while todo:
            for n in list(todo):
                if s.par[n] is None or s.par[n] in s.names: s.names.append(n); todo.remove(n)
        W=json.load(open(M+'rigs/standard/weights.default.json'))['weights']; r,c,d=[],[],[]
        for i,n in enumerate(s.names):
            for v,w in W.get(n,[]): r.append(v); c.append(i); d.append(w)
        A=sp.coo_matrix((d,(r,c)),shape=(19158,len(s.names))).tocsr(); t=np.asarray(A.sum(1)).ravel(); s.W=sp.diags(1/np.maximum(t,1e-9))@A; s.free=t<1e-6; s.R={}; s.move=np.zeros(3); s.shape=np.zeros_like(s.v)
    def rot(s,n,axis,deg,pre=True):
        """rotate a bone about a world axis, on top of what it already does"""
        R=axisR(axis,deg); s.R[n]=R@s.R.get(n,np.eye(3)) if pre else s.R.get(n,np.eye(3))@R
    def fk(s):
        G={}
        for n in s.names:
            p=s.par[n]; Rp,tp=G[p] if p else (np.eye(3),s.move); h=s.head[n]; R=Rp@s.R.get(n,np.eye(3)); G[n]=(R,Rp@h+tp-R@h)
        s.G=G; return G
    def at(s,n,tail=False): R,t=s.G[n]; return R@(s.tail[n] if tail else s.head[n])+t
    def ik(s,a,b,c,target,hint):
        """two-bone reach: a (shoulder/hip) -> b (elbow/knee) -> joint c (wrist/ankle) at target, bending towards hint"""
        s.fk(); A,B,C=s.at(a),s.at(b),s.at(c); l1,l2=np.linalg.norm(B-A),np.linalg.norm(C-B); T=np.array(target,float); d=T-A; L=min(np.linalg.norm(d),(l1+l2)*.9995); d/=np.linalg.norm(d); x=(l1*l1-l2*l2+L*L)/(2*L); h=np.array(hint,float)-A; h-=d*(h@d); h/=np.linalg.norm(h); E=A+d*x+h*math.sqrt(max(l1*l1-x*x,0)); T=A+d*L
        Rp=s.G[s.par[a]][0]; Ra=between_vec(s.G[a][0]@(s.head[b]-s.head[a]),E-A)@s.G[a][0]; s.R[a]=Rp.T@Ra; s.fk(); Rb=between_vec(s.G[b][0]@(s.head[c]-s.head[b]),T-s.at(b))@s.G[b][0]; s.R[b]=s.G[s.par[b]][0].T@Rb; s.fk()
    def orient(s,n,R): s.fk(); s.R[n]=s.G[s.par[n]][0].T@np.array(R)
    def posed(s):
        G=s.fk(); R=np.stack([G[n][0] for n in s.names]).reshape(-1,9); t=np.stack([G[n][1] for n in s.names]); B=s.W@np.concatenate([R,t],1); v=s.v+s.shape; o=np.einsum('nij,nj->ni',B[:,:9].reshape(-1,3,3),v)+B[:,9:]; o[s.free]=v[s.free]+s.move; return o
def axisR(a,deg):
    a=np.array(a,float); a/=np.linalg.norm(a); t=math.radians(deg); K=np.array([[0,-a[2],a[1]],[a[2],0,-a[0]],[-a[1],a[0],0]]); return np.eye(3)+math.sin(t)*K+(1-math.cos(t))*K@K
def between_vec(a,b):
    a=a/np.linalg.norm(a); b=b/np.linalg.norm(b); c=np.cross(a,b); n=np.linalg.norm(c)
    if n<1e-9: return np.eye(3) if a@b>0 else axisR([1,0,0] if abs(a[0])<.9 else [0,1,0],180)
    return axisR(c,math.degrees(math.atan2(n,a@b)))
class Subd:
    """Catmull-Clark as a sparse matrix, so any pose of the coarse mesh gives the smooth mesh in one product"""
    def __init__(s,F,T,UV,nv,levels):
        s.used,inv=np.unique(F,return_inverse=True); F=inv.reshape(F.shape); n=len(s.used); S=sp.identity(n,format='csr'); uv=UV[T]                       # uv per corner
        for _ in range(levels):
            m=len(F); e=np.stack([F,np.roll(F,-1,1)],-1).reshape(-1,2); es=np.sort(e,1); ue,ei,ec=np.unique(es,axis=0,return_inverse=True,return_counts=True); ei=ei.reshape(m,4); ne=len(ue); FP=sp.csr_matrix((np.full(4*m,.25),(np.repeat(np.arange(m),4),F.ravel())),shape=(m,n)); bd=ec==1
            EF=sp.csr_matrix((np.ones(4*m),(ei.ravel(),np.repeat(np.arange(m),4))),shape=(ne,m)); EV=sp.csr_matrix((np.ones(2*ne),(np.repeat(np.arange(ne),2),ue.ravel())),shape=(ne,n)); wE=np.where(bd,0,.25); EP=sp.diags(np.where(bd,.5,.25))@EV+sp.diags(wE)@EF@FP
            VF=sp.csr_matrix((np.ones(4*m),(F.ravel(),np.repeat(np.arange(m),4))),shape=(n,m)); val=np.asarray((VF>0).sum(1)).ravel().astype(float); VE=EV.T.tocsr(); ev=np.asarray(VE.sum(1)).ravel(); bv=np.asarray(VE@bd.astype(float)).ravel()>0; Q=sp.diags(1/np.maximum(val,1))@VF@FP; R_=sp.diags(1/np.maximum(ev,1))@VE@(sp.diags(np.full(ne,.5))@EV); N=np.maximum(ev,1); I=sp.identity(n,format='csr'); inn=sp.diags(np.where(bv,0,1/N))@Q+sp.diags(np.where(bv,0,2/N))@R_+sp.diags(np.where(bv,0,(N-3)/N))@I
            BE=VE@sp.diags(bd.astype(float))@EV; bb=sp.diags(np.where(bv,.125,0))@BE; dg=np.asarray(BE.diagonal()); VP=inn+bb+sp.diags(np.where(bv,.75-.125*dg,0))
            P=sp.vstack([VP,EP,FP]).tocsr(); S=P@S; a=F; mid=n+ei; ce=n+ne+np.arange(m); nf=np.empty((m,4,4),int); nu=np.empty((m,4,4,2)); um=(uv+np.roll(uv,-1,1))/2; uc=uv.mean(1)
            for q in range(4): nf[:,q]=np.stack([a[:,q],mid[:,q],ce,mid[:,q-1]],-1); nu[:,q]=np.stack([uv[:,q],um[:,q],uc,um[:,q-1]],1)
            F=nf.reshape(-1,4); uv=nu.reshape(-1,4,2); n=P.shape[0]
        s.S=S; s.F=F; s.uv=uv
    def __call__(s,v): return s.S@v[s.used]
def normals(v,F):
    n=np.cross(v[F[:,2]]-v[F[:,0]],v[F[:,3]]-v[F[:,1]]); o=np.zeros_like(v)
    for q in range(4): np.add.at(o,F[:,q],n)
    return o/np.maximum(np.linalg.norm(o,axis=1),1e-12)[:,None]
MD='macrodetails/'
def early_human(age=.35,female=0.,muscle=.8,seed=0,brow=1.,**kw):
    """targets for a robust early human"""
    g=lambda s_,a:f'{MD}african-{s_}-{a}'; u=lambda s_,a,m,w:f'{MD}universal-{s_}-{a}-{m}muscle-{w}weight'; t={}; r=np.random.default_rng(seed)
    for s_,ws in (('male',1-female),('female',female)):
        for a,wa in (('young',1-age),('old',age)):
            w=ws*wa
            if w<=0: continue
            t[g(s_,a)]=w; t[u(s_,a,'max','average')]=w*muscle*.6; t[u(s_,a,'average','min')]=w*.35; t[u(s_,a,'average','average')]=w*(1-muscle*.6-.35)
    d={'forehead/forehead-trans-backward':.75*brow,'forehead/forehead-nubian-decr':.5*brow,'eyebrows/eyebrows-trans-forward':1.0*brow,'eyebrows/eyebrows-trans-down':.45*brow,'forehead/forehead-scale-vert-decr':.45*brow,'nose/nose-scale-horiz-incr':.65,'nose/nose-width1-incr':.5,'nose/nose-width2-incr':.6,'nose/nose-width3-incr':.45,'nose/nose-volume-incr':.30,'nose/nose-greek-decr':.35,'nose/nose-trans-backward':.15,'chin/chin-prognathism-incr':.45*brow,'mouth/mouth-trans-forward':.60*brow,'mouth/mouth-scale-horiz-incr':.5,'chin/chin-prominent-decr':.7*brow,'chin/chin-width-incr':.5,'chin/chin-bones-incr':.4,'head/head-back-scale-depth-incr':.6*brow,'cheek/l-cheek-bones-incr':.7,'cheek/r-cheek-bones-incr':.7,'cheek/l-cheek-inner-decr':.5,'cheek/r-cheek-inner-decr':.5,'head/head-fat-decr':.45,'neck/neck-scale-horiz-incr':.4,'head/head-age-incr':.30+.6*age,'mouth/mouth-laugh-lines-in':.35,'eyes/l-eye-bag-incr':.35,'eyes/r-eye-bag-incr':.35}
    for k in ('asym/asym-brown-1-l','asym/asym-cheek-2-r','asym/asym-jaw-1-l','asym/asym-mouth-1-r','asym/asym-nose-2-l','asym/asym-eye-3-r','asym/asym-temple-1-l'): d[k]=float(r.uniform(.2,.6))
    d.update(kw); t.update(d); return t
