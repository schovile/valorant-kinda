"""Palaeozoic sea animals built from measured proportions: trilobite, ammonoid, crinoid, straight-shelled nautiloid."""
from cyc import *
import math, batch
from forest import nodemat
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
def trilobite_geo(nu=300,nv=171,seed=0):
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
    z+=r.normal(0,1,(nu,nv))*.0009*sm(1,.9,A)
    V_=[np.stack([x,y,z],-1).reshape(-1,3)]; F_=[grid(nu,nv)]; U_=[np.stack([eye,A],-1).reshape(-1,2)]; n=nu*nv
    for sg in (1,-1):                                   # genal spines
        t=np.linspace(0,1,22); P_=np.stack([.5-H+.02-.40*t,sg*(.375+.060*np.sin(t*2.6)-.03*t),.030+.012*np.sin(3*t)],-1)[None]; v,f=tubes(P_,(.026*(1-t)**.85+.0012)[None],12,.62); V_.append(v); F_.append(f+n); U_.append(np.tile([0,.8],(len(v),1))); n+=len(v)
    return np.concatenate(V_),np.concatenate(F_),np.concatenate(U_)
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
def chitin(N,L,b,dark=(.030,.017,.009),mid=(.135,.072,.030),edge=(.20,.115,.050)):
    tc=N.new('ShaderNodeTexCoord'); at=N.new('ShaderNodeAttribute'); at.attribute_name='puv'; sp=N.new('ShaderNodeSeparateXYZ'); L.new(at.outputs['Vector'],sp.inputs[0]); n=N.new('ShaderNodeTexNoise'); n.inputs['Scale'].default_value=9; n.inputs['Detail'].default_value=8; n.inputs['Roughness'].default_value=.65; L.new(tc.outputs['Object'],n.inputs['Vector']); r=N.new('ShaderNodeValToRGB'); e=r.color_ramp.elements; e[0].position=.33; e[0].color=(*dark,1); e[1].position=.68; e[1].color=(*mid,1); L.new(n.outputs[0],r.inputs[0])
    m=N.new('ShaderNodeMix'); m.data_type='RGBA'; mr=N.new('ShaderNodeMapRange'); mr.inputs[1].default_value=.70; mr.inputs[2].default_value=1.0; mr.inputs[4].default_value=.8; L.new(sp.outputs[1],mr.inputs[0]); L.new(mr.outputs[0],m.inputs[0]); L.new(r.outputs[0],m.inputs[6]); m.inputs[7].default_value=(*edge,1); m2=N.new('ShaderNodeMix'); m2.data_type='RGBA'; L.new(sp.outputs[0],m2.inputs[0]); L.new(m.outputs[2],m2.inputs[6]); m2.inputs[7].default_value=(.012,.010,.010,1); L.new(m2.outputs[2],b.inputs['Base Color'])
    v=N.new('ShaderNodeTexVoronoi'); v.inputs['Scale'].default_value=85; v.feature='SMOOTH_F1'; L.new(tc.outputs['Object'],v.inputs['Vector']); n2=N.new('ShaderNodeTexNoise'); n2.inputs['Scale'].default_value=34; n2.inputs['Detail'].default_value=6; L.new(tc.outputs['Object'],n2.inputs['Vector']); b1=N.new('ShaderNodeBump'); b1.inputs['Strength'].default_value=.45; b1.inputs['Distance'].default_value=.0035; b1.invert=True; L.new(v.outputs[0],b1.inputs['Height']); b2=N.new('ShaderNodeBump'); b2.inputs['Strength'].default_value=.5; b2.inputs['Distance'].default_value=.006; L.new(n2.outputs[0],b2.inputs['Height']); L.new(b1.outputs[0],b2.inputs['Normal']); L.new(b2.outputs[0],b.inputs['Normal'])
    rr=N.new('ShaderNodeMapRange'); rr.inputs[3].default_value=.42; rr.inputs[4].default_value=.70; L.new(n2.outputs[0],rr.inputs[0]); L.new(rr.outputs[0],b.inputs['Roughness']); b.inputs['Coat Weight'].default_value=.07; b.inputs['Coat Roughness'].default_value=.22; b.inputs['Specular IOR Level'].default_value=.35; b.inputs['Subsurface Weight'].default_value=.10; b.inputs['Subsurface Radius'].default_value=(.02,.01,.005)
class Trilo:
    mat=None; G=None
    def __init__(s,x,y,yaw,L_,seed,ground,speed=.05):
        if Trilo.mat is None: Trilo.mat=nodemat('chitin',chitin); Trilo.lm=nodemat('limb',lambda N,L,b:(setattr(b.inputs['Base Color'],'default_value',(.16,.085,.04,1)),setattr(b.inputs['Roughness'],'default_value',.35),setattr(b.inputs['Subsurface Weight'],'default_value',.25))); [batch.aov_material(m) for m in (Trilo.mat,Trilo.lm)]; Trilo.G=trilobite_geo()
        v,f,u=Trilo.G; s.v=v; s.L=L_; s.o=mesh('tri',v,f,Trilo.mat,u); l,lf=tri_limbs(0); s.l=mesh('trl',l,lf,Trilo.lm); s.p=np.array([x,y],float); s.yaw=yaw; s.sp=speed; s.seed=seed; s.g=ground; s.turn=np.random.default_rng(seed).normal(0,.05)
    def set(s,t):
        yaw=math.radians(s.yaw)+s.turn*t+.03*math.sin(1.1*t+s.seed); d=np.array([math.cos(yaw),math.sin(yaw)]); p=s.p+d*s.sp*t; e=.32*s.L; gz=lambda q:float(s.g(q[0],q[1])); n=np.array([-d[1],d[0]]); hx=(gz(p+d*e)-gz(p-d*e))/(2*e); hy=(gz(p+n*e*.7)-gz(p-n*e*.7))/(1.4*e); X=np.array([d[0],d[1],hx]); X/=np.linalg.norm(X); Y=np.array([n[0],n[1],hy]); Y-=X*(X@Y); Y/=np.linalg.norm(Y); R=np.stack([X,Y,np.cross(X,Y)]); o=np.array([p[0],p[1],gz(p)+.012*s.L+.004*s.L*math.sin(7*t+s.seed)])
        put=lambda ob,v:(ob.data.vertices.foreach_set('co',v.astype('f4').ravel()),ob.data.update()); s.q=(s.v*s.L)@R+o; put(s.o,s.q); l,_=tri_limbs(t+s.seed,sp=max(s.sp/s.L*28,1.2)); s.ql=(l*s.L)@R+o; put(s.l,s.ql)
    def movers(s): return [(s.o,lambda:s.q),(s.l,lambda:s.ql)]
# ------------------------------------------------------------- ammonoid (shell diameter ~1, opening towards +x)
def ammonite_geo(turns=3.6,nt=900,nf=46,ribs=34,b=.165):
    th=np.linspace(0,2*np.pi*turns,nt); R=np.exp(b*(th-th[-1])); rc=.36*R; rho=.150*R*(1+.02*np.sin(5*th)); f=np.linspace(0,2*np.pi,nf,endpoint=False); Th,Fh=np.meshgrid(th,f,indexing='ij'); rib=np.cos(Th*ribs-1.1*np.cos(Fh)**2*3); out=.5+.5*np.cos(Fh); rr=rho[:,None]*(1+.055*rib*(.35+.65*out)*sm(0,8,Th)); X=(rc[:,None]+rr*np.cos(Fh)*1.12); Y=rr*np.sin(Fh)*.80
    a=th[-1]-Th; V_=np.stack([-X*np.sin(a)*-1*-1,Y,-X*np.cos(a)],-1); V_[...,0]=-X*np.sin(a); uv=np.stack([Th*ribs/(2*np.pi),Fh/(2*np.pi)],-1); return V_.reshape(-1,3),grid(nt,nf,True)[:,::-1],uv.reshape(-1,2)
def shellmat(N,L,b):
    at=N.new('ShaderNodeAttribute'); at.attribute_name='puv'; tc=N.new('ShaderNodeTexCoord'); sp=N.new('ShaderNodeSeparateXYZ'); L.new(at.outputs['Vector'],sp.inputs[0]); n=N.new('ShaderNodeTexNoise'); n.inputs['Scale'].default_value=5; n.inputs['Detail'].default_value=6; L.new(tc.outputs['Object'],n.inputs['Vector']); w=N.new('ShaderNodeMath'); w.operation='MULTIPLY_ADD'; L.new(n.outputs[0],w.inputs[0]); w.inputs[1].default_value=3.4; L.new(sp.outputs[0],w.inputs[2]); s=N.new('ShaderNodeMath'); s.operation='SINE'; k=N.new('ShaderNodeMath'); k.operation='MULTIPLY'; k.inputs[1].default_value=2.1; L.new(w.outputs[0],k.inputs[0]); L.new(k.outputs[0],s.inputs[0]); r=N.new('ShaderNodeValToRGB'); e=r.color_ramp.elements; e[0].position=.30; e[0].color=(.115,.042,.016,1); e[1].position=.62; e[1].color=(.52,.40,.27,1); mr=N.new('ShaderNodeMapRange'); mr.inputs[1].default_value=-1; L.new(s.outputs[0],mr.inputs[0]); L.new(mr.outputs[0],r.inputs[0]); L.new(r.outputs[0],b.inputs['Base Color'])
    n2=N.new('ShaderNodeTexNoise'); n2.inputs['Scale'].default_value=60; n2.inputs['Detail'].default_value=4; L.new(tc.outputs['Object'],n2.inputs['Vector']); bp=N.new('ShaderNodeBump'); bp.inputs['Strength'].default_value=.25; bp.inputs['Distance'].default_value=.004; L.new(n2.outputs[0],bp.inputs['Height']); L.new(bp.outputs[0],b.inputs['Normal']); b.inputs['Roughness'].default_value=.30; b.inputs['Coat Weight'].default_value=.55; b.inputs['Coat Roughness'].default_value=.10
    if 'Thin Film Thickness' in b.inputs: b.inputs['Thin Film Thickness'].default_value=420
def arms_geo(t,n=10,seed=0,L_=.42):
    r=np.random.default_rng(seed); P=[];R=[]; u=np.linspace(0,1,34)
    for i in range(n):
        a=2*np.pi*i/n+r.uniform(-.2,.2); l=L_*r.uniform(.7,1.15); sp=.055+.20*u**1.3*(1+.3*math.sin(.9*t+i)); w=.05*u**1.5*np.sin(5*u-2.0*t+i*1.7); P.append(np.stack([l*u,np.cos(a)*sp*.8+w*np.sin(a),np.sin(a)*sp+w*np.cos(a)-.10*u**2],-1)); R.append(.017*(1-u)**.7+.0016)
    return tubes(np.array(P),np.array(R),8)
def fleshmat(N,L,b):
    tc=N.new('ShaderNodeTexCoord'); n=N.new('ShaderNodeTexNoise'); n.inputs['Scale'].default_value=26; n.inputs['Detail'].default_value=5; L.new(tc.outputs['Object'],n.inputs['Vector']); r=N.new('ShaderNodeValToRGB'); e=r.color_ramp.elements; e[0].position=.38; e[0].color=(.30,.10,.055,1); e[1].position=.62; e[1].color=(.62,.40,.30,1); L.new(n.outputs[0],r.inputs[0]); L.new(r.outputs[0],b.inputs['Base Color']); b.inputs['Subsurface Weight'].default_value=.5; b.inputs['Subsurface Radius'].default_value=(.05,.02,.012); b.inputs['Roughness'].default_value=.28
class Ammo:
    mats=None
    def __init__(s,p,yaw,D_,seed,vel=(-.08,0,.01)):
        if Ammo.mats is None: Ammo.mats=(nodemat('shell',shellmat),nodemat('flesh',fleshmat),nodemat('eyeb',lambda N,L,b:(setattr(b.inputs['Base Color'],'default_value',(.01,.01,.008,1)),setattr(b.inputs['Roughness'],'default_value',.08)))); [batch.aov_material(m) for m in Ammo.mats]; Ammo.G=ammonite_geo()
        v,f,u=Ammo.G; s.v=v; s.o=mesh('amm',v,f,Ammo.mats[0],u); s.D=D_; s.seed=seed; s.p=np.array(p,float); s.vel=np.array(vel); s.yaw=math.radians(yaw); a,fa=arms_geo(0,seed=seed); h,fh,ey,fe=s.head(); s.nh=len(h); s.hd=h; s.fl=mesh('amf',np.concatenate([h,a+s.mouth]),np.concatenate([fh,fa+len(h)]),Ammo.mats[1]); s.ev=ey; s.ey=mesh('ame',ey,fe,Ammo.mats[2])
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
        a=2*np.pi*i/narm+r.uniform(-.16,.16); l=.44*r.uniform(.72,1.15); op=cur*r.uniform(.85,1.2); ou=.026+l*(.34*w+.62*op*w**2.1); z=.055+l*(1.02*w-.66*op*w**2.6); cl=.10*sm(.72,1,w)*np.sin((w-.72)*9); d=np.array([math.cos(a),math.sin(a),0]); t_=np.array([-math.sin(a),math.cos(a),0]); arm=top+d*(ou+cl*l)[:,None]+tl*z[:,None]+t_*((.07*np.sin(w*3.3+i*1.7)+r.normal(0,.06))*w**1.5)[:,None]*l*1.6; PA.append(arm); RA.append(.0060*(1-w)**.6+.0010); T=np.gradient(arm,axis=0); T/=np.linalg.norm(T,axis=1)[:,None]
        for j in range(5,58,1):
            for sg in (1,-1): g=np.linspace(0,1,5); ln=(.046*math.sin(math.pi*(j/60)**.8)+.008)*r.uniform(.8,1.2); PP.append(arm[j]+(sg*t_*.80+T[j]*.70+d*r.uniform(-.25,.35))[None]*(ln*g)[:,None]); RP.append(.0015*(1-g)**.5+.0004)
    add(*tubes(np.array(PA),np.array(RA),7)); add(*tubes(np.array(PP),np.array(RP),4)); return np.concatenate(V_),np.concatenate(F_)
if __name__=='__main__':
    import sys
    s=reset(1000,440,12,3,4); g=nodemat('sand0',lambda N,L,b:(setattr(b.inputs['Base Color'],'default_value',(.45,.36,.25,1)),setattr(b.inputs['Roughness'],'default_value',.9))); bpy.ops.mesh.primitive_plane_add(size=30); bpy.context.object.data.materials.append(g)
    T=Trilo(-.75,0,205,1.0,1,lambda x,y:0.,.0); T.set(.4); A=Ammo((.62,.1,.62),205,.95,3); A.set(.3); v,f=crinoid(2); cm=nodemat('cri',lambda N,L,b:(setattr(b.inputs['Base Color'],'default_value',(.55,.30,.14,1)),setattr(b.inputs['Subsurface Weight'],'default_value',.3),setattr(b.inputs['Roughness'],'default_value',.5))); c=mesh('cri',v,f,cm); c.location=(1.55,.35,0); print('polys',len(T.o.data.polygons),len(A.o.data.polygons),len(f))
    sun((-.4,-.45,.8),3.2,(1,.95,.85),.03); world((.5,.6,.75),.6); cam((.25,-2.9,1.35),(.30,0,.42),38,fstop=16,focus=2.9); s.render.filepath=D+'reef/crit.exr'; passes(); L=rlayers(D+'reef/crit.exr'); save(tone(L['Combined'][...,:3],.8),D+'reef/crit.png')
