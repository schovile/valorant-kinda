"""Palaeozoic sea animals built from measured proportions: trilobite, ammonoid, crinoid, straight-shelled nautiloid."""
from cyc import *
import math, batch
from forest import nodemat
from people import N_, attr
from scipy.ndimage import gaussian_filter as _gf, map_coordinates as _mc
from scipy.spatial import cKDTree
sm=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((np.asarray(x,float)-a)/(b-a),0,1)); ga=lambda x,s:np.exp(-(x/s)**2)
def mesh(name,v,f,mat,uv=None,smooth=True):
    me=bpy.data.meshes.new(name); f=np.asarray(f) if isinstance(f,np.ndarray) else f; me.from_pydata(np.asarray(v).tolist(),[],f.tolist() if isinstance(f,np.ndarray) else f); me.materials.append(mat)
    if smooth: me.polygons.foreach_set('use_smooth',np.ones(len(me.polygons),bool))
    if uv is not None: 
        a=me.attributes.new('puv','FLOAT2','POINT'); a.data.foreach_set('vector',np.asarray(uv,'f4').ravel())
    me.update(); return link(bpy.data.objects.new(name,me))
def grid(n,m,wrap=False):
    i=np.arange(n*m).reshape(n,m); r=np.roll(i,-1,1) if wrap else i[:,1:]; i2=i if wrap else i[:,:-1]; return np.stack([i2[:-1],r[:-1],r[1:],i2[1:]],-1).reshape(-1,4)
def tubes(P,R,n=8,flat=1.):
    """many tubes at once: P [k,m,3] centre lines, R [k,m] radii"""
    P=np.asarray(P,float); R=np.asarray(R,float); k,m=P.shape[:2]; T=np.gradient(P,axis=1); T/=np.linalg.norm(T,axis=2,keepdims=True)+1e-12; ref=np.where(np.abs(T[:,:1,2:3])>.9,np.array([1.,0,0]),np.array([0,0,1.])); S=np.cross(T,np.broadcast_to(ref,T.shape)); S/=np.linalg.norm(S,axis=2,keepdims=True)+1e-12; B=np.cross(T,S); a=np.linspace(0,2*np.pi,n,endpoint=False); v=P[:,:,None]+(S[:,:,None]*np.cos(a)[None,None,:,None]+B[:,:,None]*np.sin(a)[None,None,:,None]*flat)*R[:,:,None,None]; f=grid(m,n,True); return v.reshape(-1,3),(f[None]+np.arange(k)[:,None,None]*m*n).reshape(-1,4)
# ------------------------------------------------------------- trilobite (length 1, head towards +x, sits on z=0)
NTH=12
def trilobite_geo(nu=640,nv=381,seed=0):
    r=np.random.default_rng(seed); s=np.linspace(0,1,nu); q=np.linspace(-1,1,nv); q=np.sign(q)*np.abs(q)**.92; S,Q=np.meshgrid(s,q,indexing='ij'); A=np.abs(Q); H,E=.275,.80
    w=np.where(s<H,.385*np.sqrt(np.clip(1-((H-s)/H)**2.15,0,1)),np.where(s<E,np.interp(s,[H,.45,.62,E],[.385,.372,.340,.268]),.268*np.sqrt(np.clip(1-((s-E)/(1-E))**2.3,0,1))))
    ph=(s-H)/(E-H)*NTH; th=(s>H)&(s<E); p0=ph-np.floor(ph); w=w*(1+th*.055*(p0-.35)*(p0>.0)); w=np.maximum(w,.004); W=w[:,None]
    back=.055*A**2.2; Sb=S-0*back; P=(Sb-H)/(E-H)*NTH; P=P-.55*A**1.6*sm(.32,1,A)*2.0; fr=P-np.floor(P); TH=sm(H-.004,H+.012,S)*sm(E+.02,E-.005,S)
    dome=.150*np.clip(1-A**2.5,0,1)**.62*np.interp(s,[0,.05,.16,.3,.6,.85,1],[.10,.45,.86,1.0,.96,.70,.12])[:,None]
    ax=np.interp(s,[0,.05,.15,.27,.6,.9,1],[.30,.36,.40,.33,.30,.24,.10])[:,None]; lobe=np.clip(1-(A/ax)**2,0,None)**.5; z=dome*(.70+.0*S)+.052*lobe*np.interp(s,[0,.03,.09,.2,.5,.88,1],[0,.35,1.15,1.05,1.0,.75,0])[:,None]-.016*ga(A-ax,.045)*sm(.03,.1,S)*sm(.99,.9,S)
    seg=(.020*sm(0,.28,fr)*sm(1.0,.86,fr)-.012*ga(fr-.0,.07)-.012*ga(fr-1.,.07)-.007*ga(fr-.52-.2*A,.07)*sm(.34,.5,A)); z+=TH*seg*(.75+.35*lobe)*sm(1.02,.86,A)
    PY=sm(E+.0,E+.03,S); fp_=((S-E)/(1-E)*6-.9*A**1.4); f2=fp_-np.floor(fp_); z+=PY*(.010*sm(0,.4,f2)*sm(1,.7,f2)-.006*ga(f2,.12))*sm(.97,.75,A)*sm(1.0,.9,S)
    CE=sm(H+.0,H-.015,S); z+=CE*(.012*ga(A-.90,.06)-.012*ga(A-.80,.05))*sm(.0,.1,S)
    for sc,d in ((.115,.55),(.165,.6),(.212,.7)): z-=CE*.011*ga(S-sc-.03*A,.0085)*sm(.05,.16,A)*sm(ax+.02,ax-.05,A)
    z-=.013*ga(S-.250,.010)*sm(.95,.6,A)*(S<.285); ec=((S-.168)/.050)**2+((A-.575)/.115)**2; ez_=np.clip(1-ec,0,None); z+=.046*np.minimum(ez_*2.2,1)**.7; z+=.012*np.clip(1-((S-.17)/.075)**2-((A-.56)/.17)**2,0,None)
    x=.5-S-back*TH-.03*A**3*PY; y=Q*W; z=z+.022*sm(1.0,.93,A)*0; ed=sm(.94,1.0,A); z=z*(1-ed*.85)+.018*(1-ed)+.010*ed; eye=np.minimum(ez_*2.2,1)*(ez_>.02)
    zs=_gf(z,(nu*.017,nv*.020)); cav=np.clip((zs-z)/.0070,0,1)*sm(1.,.9,A); r2=np.random.default_rng(11); at=lambda M_,S_,Q_:_mc(M_,[np.asarray(S_)*(nu-1),np.interp(Q_,q,np.arange(nv))],order=1,mode='nearest'); axf=lambda S_:np.interp(S_,s,ax[:,0]); C_=np.zeros((9000,3)); m=0
    def put(X_,Y_,R_,gap):
        nonlocal m
        for a_,b_,c_ in zip(X_,Y_,R_):
            if m==0 or np.all((C_[:m,0]-a_)**2+(C_[:m,1]-b_)**2>(gap*(C_[:m,2]+c_))**2): C_[m]=a_,b_,c_; m+=1
    def darts(n,s0,s1,keep,r0,r1,gap): S_=r2.uniform(s0,s1,n); Q_=r2.uniform(-.98,.98,n); k=keep(S_,Q_); S_,Q_=S_[k],Q_[k]; put(at(x,S_,Q_),at(y,S_,Q_),np.sort(r2.uniform(r0,r1,len(S_))**1.)[::-1],gap)
    ey=lambda S_,Q_:((S_-.168)/.066)**2+((np.abs(Q_)-.575)/.155)**2>1
    darts(5200,.012,.246,lambda S_,Q_:np.abs(Q_)<axf(S_)*.97,.0050,.0105,.93); darts(5200,.03,.262,lambda S_,Q_:(np.abs(Q_)>axf(S_)*1.04)&(np.abs(Q_)<.84)&ey(S_,Q_),.0028,.0062,1.15); darts(5200,.02,.262,lambda S_,Q_:np.abs(Q_)>.86,.0020,.0036,1.05)
    for i in range(NTH+7):                              # one row of bumps along the rear edge of every segment, smaller ones in front
        for fr_,rs,na in ((.63,1.,7),(.30,.58,9)):
            if i<NTH: g_=lambda A_:H+(E-H)/NTH*(i+fr_+1.10*A_**1.6*sm(.32,1,A_))
            else: g_=lambda A_:E+(1-E)/6*(i-NTH+fr_+.9*A_**1.4)
            Qx=np.linspace(-1,1,na)*(axf(H+(E-H)*min(i,NTH)/NTH)*.80)*(1-.08*max(i-NTH,0)); Qp=np.concatenate([sg*np.linspace(axf(.5)+.09,.90,10) for sg in (1,-1)]); Q_=np.concatenate([Qx,Qp])+r2.normal(0,.010,na+20); S_=g_(np.abs(Q_))+r2.normal(0,.0010,len(Q_)); R_=np.concatenate([np.full(na,.0066),np.interp(np.abs(Qp),[.4,.9],[.0056,.0034])])*rs*r2.uniform(.78,1.18,na+20)*(1-.07*max(i-NTH,0)); k=(S_<.975)&(np.abs(Q_)<.95); put(at(x,S_[k],Q_[k]),at(y,S_[k],Q_[k]),R_[k],.9)
    C_=C_[:m]; P0=np.stack([x,y,z],-1); dd,i_=cKDTree(C_[:,:2]).query(P0[...,:2].reshape(-1,2)); rr=C_[i_,2]; tb=(np.clip(1-(dd/rr)**2,0,None)**1.5).reshape(nu,nv)*(1-eye)*sm(.0,.02,S); hh=(rr*.62).reshape(nu,nv)*tb; nn=np.cross(np.gradient(P0,axis=1),np.gradient(P0,axis=0)); nn/=np.linalg.norm(nn,axis=2,keepdims=True)+1e-12; P0=P0+nn*hh[...,None]+nn*(r.normal(0,1,(nu,nv))*.0003)[...,None]
    V_=[P0.reshape(-1,3)]; F_=[grid(nu,nv)]; U_=[np.stack([eye,A],-1).reshape(-1,2)]; K_=[np.stack([cav,tb],-1).reshape(-1,2)]; n=nu*nv
    for sg in (1,-1):                                   # genal spines
        t=np.linspace(0,1,40); P_=np.stack([.5-H+.060-.42*t,sg*(.352+.082*np.sin(t*2.35+.12)-.03*t),.020+.013*np.sin(3*t)],-1)[None]; v,f=tubes(P_,(.0185*(1-t)**.75*sm(-.05,.16,t)+.0010)[None],14,.55); V_.append(v); F_.append(f+n); U_.append(np.tile([0,.8],(len(v),1))); K_.append(np.zeros((len(v),2))); n+=len(v)
    return np.concatenate(V_),np.concatenate(F_),np.concatenate(U_),np.concatenate(K_)
def tri_limbs(t,sp=5.2,seed=0):
    """legs and antennae for walking phase t"""
    P=[];R=[]
    for i in range(15):
        s=.17+.046*i; l=.17*(1-.025*i)
        for sg in (1,-1):
            ph=sp*t-i*.62+(0 if sg>0 else np.pi); sw=.035*math.sin(ph); li=max(0,math.cos(ph))*.016; u=np.linspace(0,1,8); y0=np.interp(s,[.17,.5,.9],[.27,.28,.14]); P.append(np.stack([.5-s+sw*u-.03*u,sg*(y0+l*u*.98),.030+.022*np.sin(u*np.pi)-.026*u**2+li*u],-1)); R.append(.0062*(1-u)**.6+.0012)
    v1,f1=tubes(np.array(P),np.array(R),6); P=[];R=[]
    for sg in (1,-1): u=np.linspace(0,1,40); P.append(np.stack([.48+.46*u-.05*u**2,sg*(.07+.23*u**1.4+.035*np.sin(1.7*t*sg+3*u)*u),.03+.10*u*(1-.55*u)+.03*np.sin(2.1*t+2.4*u+sg)*u],-1)); R.append(.0045*(1-u)**.8+.0008)
    v2,f2=tubes(np.array(P),np.array(R),6); return np.concatenate([v1,v2]),np.concatenate([f1,f2+len(v1)])
def wetbody(b,rough=None):
    """under water a shell of index 1.55 meets water, not air: it reflects about eight times less"""
    b.inputs['IOR'].default_value=1.17; b.inputs['Coat Weight'].default_value=0.
    if rough is not None: b.inputs['Roughness'].default_value=rough
def chitin(N,L,b):
    n=N_(N,L); T=lambda k,o='Fac':n('Attribute',attribute_name=k).outputs[o]; R=T('rest','Vector'); pu=n('SeparateXYZ',i={0:T('puv','Vector')}); eye,A=pu.outputs[0],pu.outputs[1]; cav,tub=T('cav'),T('tub'); big=n.noise(R,6.,6,.62); mid=n.noise(R,24,6,.66); fine=n.noise(R,125,5,.66)
    c=n.ramp(n.math('ADD',n.math('MULTIPLY',big,.55),n.math('MULTIPLY',mid,.45)),[(.36,(.020,.014,.007)),(.47,(.060,.040,.018)),(.55,(.112,.074,.032)),(.66,(.190,.135,.066))]); c=n.mix(n.math('MULTIPLY',n.rng(A,.72,.97),.55),c,(.185,.125,.060)); c=n.mix(n.math('MULTIPLY',tub,.50),c,(.250,.180,.100)); c=n.mix(n.math('MULTIPLY',cav,.70),c,(.012,.010,.006))
    c=n.mix(n.math('MULTIPLY',n.rng(n.noise(R,9.,8,.72),.50,.62),.62),c,n.mix(fine,(.018,.030,.008),(.070,.082,.026))); up=n('SeparateXYZ',i={0:n('NewGeometry').outputs['Normal']}).outputs[2]; si=n.math('MULTIPLY',n.rng(n.math('ADD',n.math('MULTIPLY',cav,.42),n.noise(R,34,8,.74)),.58,.78),n.rng(up,.10,.70)); c=n.mix(n.math('MULTIPLY',si,.80),c,n.mix(n.noise(R,420,3,.6),(.15,.12,.08),(.42,.35,.25))); sp=n.rng(n('TexVoronoi',feature='F1',i={'Vector':R,'Scale':17.}).outputs['Distance'],.115,.095); c=n.mix(n.math('MULTIPLY',n.math('MULTIPLY',sp,n.rng(n.noise(R,3.1,2,.5),.52,.60)),.8),c,(.50,.42,.38))
    lv=n('TexVoronoi',feature='F1',i={'Vector':R,'Scale':210.}).outputs['Distance']; c=n.mix(eye,c,n.mix(n.rng(lv,.20,.55),(.012,.013,.014),(.10,.075,.045))); L.new(c,b.inputs['Base Color'])
    pit=n('TexVoronoi',feature='SMOOTH_F1',i={'Vector':R,'Scale':300.}).outputs['Distance']; h=n.math('ADD',n.math('MULTIPLY',fine,.9),n.math('MULTIPLY',pit,.35)); h=n.math('ADD',h,n.math('MULTIPLY',n.math('MULTIPLY',eye,n.rng(lv,.55,.0)),2.2)); L.new(n('Bump',i={'Strength':.75,'Distance':.0016,'Height':h}).outputs[0],b.inputs['Normal']); L.new(n.math('ADD',n.math('MULTIPLY',n.rng(mid,.35,.65,.50,.78),n.math('SUBTRACT',1.,eye)),n.math('MULTIPLY',eye,.16)),b.inputs['Roughness']); wetbody(b); b.inputs['Subsurface Weight'].default_value=.06; b.inputs['Subsurface Radius'].default_value=(.006,.003,.0015)
class Trilo:
    mat=None; G=None
    def __init__(s,x,y,yaw,L_,seed,ground,speed=.05):
        if Trilo.mat is None: Trilo.mat=nodemat('chitin',chitin); Trilo.lm=nodemat('limb',lambda N,L,b:(setattr(b.inputs['Base Color'],'default_value',(.085,.046,.022,1)),wetbody(b,.5),setattr(b.inputs['Subsurface Weight'],'default_value',.2))); [batch.aov_material(m) for m in (Trilo.mat,Trilo.lm)]; Trilo.G=trilobite_geo()
        v,f,u,k_=Trilo.G; s.v=v; s.L=L_; s.o=mesh('tri',v,f,Trilo.mat,u); attr(s.o.data,'rest',v+seed*1.7,'FLOAT_VECTOR'); attr(s.o.data,'cav',k_[:,0]); attr(s.o.data,'tub',k_[:,1]); l,lf=tri_limbs(0); s.l=mesh('trl',l,lf,Trilo.lm); s.p=np.array([x,y],float); s.yaw=yaw; s.sp=speed; s.seed=seed; s.g=ground; s.turn=np.random.default_rng(seed).normal(0,.05)
    def set(s,t):
        yaw=math.radians(s.yaw)+s.turn*t+.03*math.sin(1.1*t+s.seed); d=np.array([math.cos(yaw),math.sin(yaw)]); p=s.p+d*s.sp*t; e=.32*s.L; gz=lambda q:float(s.g(q[0],q[1])); n=np.array([-d[1],d[0]]); hx=(gz(p+d*e)-gz(p-d*e))/(2*e); hy=(gz(p+n*e*.7)-gz(p-n*e*.7))/(1.4*e); X=np.array([d[0],d[1],hx]); X/=np.linalg.norm(X); Y=np.array([n[0],n[1],hy]); Y-=X*(X@Y); Y/=np.linalg.norm(Y); R=np.stack([X,Y,np.cross(X,Y)]); o=np.array([p[0],p[1],gz(p)+.012*s.L+.004*s.L*math.sin(7*t+s.seed)])
        put=lambda ob,v:(ob.data.vertices.foreach_set('co',v.astype('f4').ravel()),ob.data.update()); s.q=(s.v*s.L)@R+o; put(s.o,s.q); l,_=tri_limbs(t+s.seed,sp=max(s.sp/s.L*28,1.2)); s.ql=(l*s.L)@R+o; put(s.l,s.ql)
    def movers(s): return [(s.o,lambda:s.q),(s.l,lambda:s.ql)]
# ------------------------------------------------------------- ammonoid (shell diameter ~1, opening towards +x)
def ammonite_geo(turns=3.6,nt=900,nf=46,ribs=34,b=.165):
    th=np.linspace(0,2*np.pi*turns,nt); R=np.exp(b*(th-th[-1])); rc=.36*R; rho=.150*R*(1+.02*np.sin(5*th)); f=np.linspace(0,2*np.pi,nf,endpoint=False); Th,Fh=np.meshgrid(th,f,indexing='ij'); rib=np.cos(Th*ribs-1.1*np.cos(Fh)**2*3); out=.5+.5*np.cos(Fh); rr=rho[:,None]*(1+.055*rib*(.35+.65*out)*sm(0,8,Th)); X=(rc[:,None]+rr*np.cos(Fh)*1.12); Y=rr*np.sin(Fh)*.80
    a=th[-1]-Th; V_=np.stack([-X*np.sin(a)*-1*-1,Y,-X*np.cos(a)],-1); V_[...,0]=-X*np.sin(a); uv=np.stack([Th*ribs/(2*np.pi),Fh/(2*np.pi)],-1); return V_.reshape(-1,3),grid(nt,nf,True)[:,::-1],uv.reshape(-1,2)
def shellmat(N,L,b):
    n=N_(N,L); T=lambda k,o='Fac':n('Attribute',attribute_name=k).outputs[o]; R=T('rest','Vector'); u=n('SeparateXYZ',i={0:T('puv','Vector')}).outputs[0]; w=n.math('ADD',u,n.math('ADD',n.math('MULTIPLY',n.noise(R,5.,6,.6),3.6),n.math('MULTIPLY',n.noise(R,26.,5,.65),.55))); st=n.rng(n.math('SINE',n.math('MULTIPLY',w,2.1)),-1,1)
    c=n.ramp(st,[(.28,(.085,.030,.012)),(.44,(.20,.085,.035)),(.58,(.42,.31,.20)),(.80,(.56,.46,.33))]); gl=n.rng(n.math('SINE',n.math('MULTIPLY',n.math('ADD',u,n.math('MULTIPLY',n.noise(R,9,4,.6),.35)),31.)),-1,1); c=n.mix(.30,c,n.mix(gl,(.55,.50,.45),(1.15,1.12,1.08)),'MULTIPLY'); c=n.mix(n.math('MULTIPLY',n.rng(n.noise(R,7.,8,.72),.50,.64),.60),c,n.mix(n.noise(R,90,4,.6),(.030,.040,.014),(.13,.13,.06))); L.new(c,b.inputs['Base Color'])
    L.new(n('Bump',i={'Strength':.55,'Distance':.0045,'Height':n.math('ADD',n.math('MULTIPLY',gl,.5),n.noise(R,70,6,.68))}).outputs[0],b.inputs['Normal']); wetbody(b,.42)
def arms_geo(t,n=10,seed=0,L_=.42):
    r=np.random.default_rng(seed); P=[];R=[]; u=np.linspace(0,1,34)
    for i in range(n):
        a=2*np.pi*i/n+r.uniform(-.2,.2); l=L_*r.uniform(.7,1.15); sp=.055+.20*u**1.3*(1+.3*math.sin(.9*t+i)); w=.05*u**1.5*np.sin(5*u-2.0*t+i*1.7); P.append(np.stack([l*u,np.cos(a)*sp*.8+w*np.sin(a),np.sin(a)*sp+w*np.cos(a)-.10*u**2],-1)); R.append(.017*(1-u)**.7+.0016)
    return tubes(np.array(P),np.array(R),8)
def fleshmat(N,L,b):
    n=N_(N,L); R=n('Attribute',attribute_name='rest').outputs['Vector']; c=n.ramp(n.math('ADD',n.math('MULTIPLY',n.noise(R,14,5,.6),.55),n.math('MULTIPLY',n.noise(R,75,5,.65),.45)),[(.38,(.17,.045,.025)),(.50,(.36,.15,.085)),(.62,(.60,.40,.29))]); L.new(c,b.inputs['Base Color']); b.inputs['Subsurface Weight'].default_value=.4; b.inputs['Subsurface Radius'].default_value=(.03,.012,.007); wetbody(b,.36); L.new(n('Bump',i={'Strength':.4,'Distance':.003,'Height':n.noise(R,120,5,.65)}).outputs[0],b.inputs['Normal'])
class Ammo:
    mats=None
    def __init__(s,p,yaw,D_,seed,vel=(-.08,0,.01)):
        if Ammo.mats is None: Ammo.mats=(nodemat('shell',shellmat),nodemat('flesh',fleshmat),nodemat('eyeb',lambda N,L,b:(setattr(b.inputs['Base Color'],'default_value',(.01,.01,.008,1)),setattr(b.inputs['Roughness'],'default_value',.08)))); [batch.aov_material(m) for m in Ammo.mats]; Ammo.G=ammonite_geo()
        v,f,u=Ammo.G; s.v=v; s.o=mesh('amm',v,f,Ammo.mats[0],u); s.D=D_; s.seed=seed; s.p=np.array(p,float); s.vel=np.array(vel); s.yaw=math.radians(yaw); a,fa=arms_geo(0,seed=seed); h,fh,ey,fe=s.head(); s.nh=len(h); s.hd=h; s.fl=mesh('amf',np.concatenate([h,a+s.mouth]),np.concatenate([fh,fa+len(h)]),Ammo.mats[1]); attr(s.o.data,'rest',v+seed*2.3,'FLOAT_VECTOR'); attr(s.fl.data,'rest',np.concatenate([h,a+s.mouth])+seed*2.3,'FLOAT_VECTOR'); s.ev=ey; s.ey=mesh('ame',ey,fe,Ammo.mats[2])
    mouth=np.array([.10,0,-.37])
    def head(s):
        u=np.linspace(0,1,16); R=np.interp(u,[0,.35,.7,1],[.150,.150,.115,.05]); P=np.stack([-.12+.26*u,0*u,-.37+0*u],-1)[None]; v,f=tubes(P,R[None],22); th=np.linspace(0,np.pi,12); ph=np.linspace(0,2*np.pi,18,endpoint=False); T,P2=np.meshgrid(th,ph,indexing='ij'); e=np.stack([np.sin(T)*np.cos(P2),np.sin(T)*np.sin(P2),np.cos(T)],-1).reshape(-1,3)*.035; g=grid(12,18,True); E_=np.concatenate([e+[.045,.125,-.33],e+[.045,-.125,-.33]]); return v,f,E_,np.concatenate([g,g+len(e)])
    def set(s,t):
        yaw=s.yaw+.05*math.sin(.5*t+s.seed); pt=.10*math.sin(1.15*t+s.seed*2); c,k=math.cos(yaw),math.sin(yaw); R=np.array([[c,k,0],[-k,c,0],[0,0,1]]); c,k=math.cos(pt),math.sin(pt); R=np.array([[c,0,-k],[0,1,0],[k,0,c]])@R; pl=.5+.5*math.sin(1.15*t+s.seed*2); o=s.p+s.vel*(t+.35*math.sin(1.15*t+s.seed*2)); put=lambda ob,v:(ob.data.vertices.foreach_set('co',v.astype('f4').ravel()),ob.data.update())
        s.q=(s.v*s.D)@R+o; put(s.o,s.q); a,_=arms_geo(t+s.seed,seed=s.seed); s.qf=(np.concatenate([s.hd,a+s.mouth])*s.D)@R+o; put(s.fl,s.qf); s.qe=(s.ev*s.D)@R+o; put(s.ey,s.qe)
    def movers(s): return [(s.o,lambda:s.q),(s.fl,lambda:s.qf),(s.ey,lambda:s.qe)]
# ------------------------------------------------------------- crinoid (sea lily), base at origin
def crinoid(seed,h=1.1,narm=16,mat=None):
    r=np.random.default_rng(seed); u=np.linspace(0,1,120); bend=r.normal(0,.22,2); wv=r.uniform(0,6,2); C=np.stack([(bend[0]*u**2+.03*np.sin(5*u+wv[0])*u)*h,(bend[1]*u**2+.03*np.sin(4*u+wv[1])*u)*h,u*h],-1); ring=.0105*(1+.24*np.cos(u*h*2*np.pi/.020))*(1-.30*u); V_,F_=[],[]; n=0
    def add(v,f):
        nonlocal n; V_.append(v); F_.append(f+n); n+=len(v)
    add(*tubes(C[None],ring[None],10)); top=C[-1]; q=np.linspace(0,1,12); add(*tubes((top+np.stack([0*q,0*q,.060*q],-1))[None],np.interp(q,[0,.5,1],[.012,.028,.032])[None],14)); PA=[];RA=[];PP=[];RP=[]; w=np.linspace(0,1,60); cur=r.uniform(.8,1.25); tl=np.array([bend[0]*1.6,bend[1]*1.6,1]); tl/=np.linalg.norm(tl)
    for i in range(narm):
        a=2*np.pi*i/narm+r.uniform(-.16,.16); l=.44*r.uniform(.72,1.15); op=cur*r.uniform(.85,1.2); ou=.026+l*(.34*w+.62*op*w**2.1); z=.055+l*(1.02*w-.66*op*w**2.6); cl=.10*sm(.72,1,w)*np.sin((w-.72)*9); d=np.array([math.cos(a),math.sin(a),0]); t_=np.array([-math.sin(a),math.cos(a),0]); arm=top+d*(ou+cl*l)[:,None]+tl*z[:,None]+t_*((.07*np.sin(w*3.3+i*1.7)+r.normal(0,.06))*w**1.5)[:,None]*l*1.6; PA.append(arm); RA.append(.0072*(1-w)**.6+.0014); T=np.gradient(arm,axis=0); T/=np.linalg.norm(T,axis=1)[:,None]
        for j in range(4,59,2):
            for sg in (1,-1): g=np.linspace(0,1,5); ln=(.056*math.sin(math.pi*(j/60)**.8)+.012)*r.uniform(.8,1.2); PP.append(arm[j]+(sg*t_*.80+T[j]*.70+d*r.uniform(-.25,.35))[None]*(ln*g)[:,None]); RP.append(.0027*(1-g)**.5+.0007)
    add(*tubes(np.array(PA),np.array(RA),7)); k=n; add(*tubes(np.array(PP),np.array(RP),4)); return np.concatenate(V_),np.concatenate(F_),(np.arange(n)>=k).astype('f4')
if __name__=='__main__':
    import sys
    s=reset(1000,440,12,3,4); g=nodemat('sand0',lambda N,L,b:(setattr(b.inputs['Base Color'],'default_value',(.45,.36,.25,1)),setattr(b.inputs['Roughness'],'default_value',.9))); bpy.ops.mesh.primitive_plane_add(size=30); bpy.context.object.data.materials.append(g)
    T=Trilo(-.75,0,205,1.0,1,lambda x,y:0.,.0); T.set(.4); A=Ammo((.62,.1,.62),205,.95,3); A.set(.3); v,f,_=crinoid(2); cm=nodemat('cri',lambda N,L,b:(setattr(b.inputs['Base Color'],'default_value',(.55,.30,.14,1)),setattr(b.inputs['Subsurface Weight'],'default_value',.3),setattr(b.inputs['Roughness'],'default_value',.5))); c=mesh('cri',v,f,cm); c.location=(1.55,.35,0); print('polys',len(T.o.data.polygons),len(A.o.data.polygons),len(f))
    sun((-.4,-.45,.8),3.2,(1,.95,.85),.03); world((.5,.6,.75),.6); cam((.05,-2.6,1.25),(-.02,0,.36),40,fstop=16,focus=2.6); s.render.filepath=D+'reef/crit.exr'; passes(); L=rlayers(D+'reef/crit.exr'); save(tone(L['Combined'][...,:3],.8),D+'reef/crit.png')
