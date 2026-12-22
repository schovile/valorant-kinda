"""Shot 6 - a Devonian sea floor: trilobites, sea lilies, ammonoids, a fish school and a giant shark overhead."""
from critters import *
from trex import load_dino, skin, setrest
from scipy.ndimage import gaussian_filter, map_coordinates
import time, sys
R_=np.random.default_rng(4); _n=[(lambda a:(a-a.mean())/a.std())(gaussian_filter(R_.normal(0,1,(512,512)),q,mode='wrap')) for q in (3,6,12)]
def vn(i,x,y,f):
    x,y=np.broadcast_arrays(np.asarray(x,float),np.asarray(y,float)); return map_coordinates(_n[i],[np.atleast_1d(y)*f%512,np.atleast_1d(x)*f%512],order=1,mode='grid-wrap').reshape(x.shape)
def sand(x,y,rip=True):
    x=np.asarray(x,float); y=np.asarray(y,float); h=.055*vn(2,x,y,9)+.10*np.sin(.42*x+.8)*np.cos(.31*y+.3)+.016*vn(1,x,y,26)
    if rip: ph=2*np.pi*(y/.155+.16*x+.42*vn(2,x+7,y,14)+.10*vn(1,x,y+3,30)); am=.0150*np.clip(.75+.5*vn(2,x+3,y+9,7),.10,1.4); h=h+am*((1-np.abs(np.sin(ph/2)))**1.25*2-.8)
    return h
def sandm(N,L,b):
    n=N_(N,L); P=n('TexCoord').outputs['Object']; cav=n('Attribute',attribute_name='cav').outputs['Fac']; c=n.ramp(n.noise(P,3.,8,.6),[(.33,(.215,.172,.120)),(.52,(.300,.245,.175)),(.70,(.385,.325,.240))]); c=n.mix(n.math('MULTIPLY',n.rng(n.math('ADD',cav,n.math('MULTIPLY',n.noise(P,16,6,.7),.5)),.35,1.15),.62),c,(.100,.088,.052))
    g=n('TexVoronoi',feature='F1',i={'Vector':P,'Scale':430.}); sx=n('SeparateColor',i={0:g.outputs['Color']}); k=sx.outputs[0]; c=n.mix(1.,c,n.ramp(k,[(.0,(.30,.27,.25)),(.10,(.66,.62,.58)),(.55,(1.02,1.,.97)),(.88,(1.30,1.27,1.20)),(1.,(1.95,1.90,1.80))]),'MULTIPLY'); g2=n('SeparateColor',i={0:n('TexVoronoi',feature='F1',i={'Vector':P,'Scale':1150.}).outputs['Color']}).outputs[1]; c=n.mix(1.,c,n.rng(g2,0,1,.72,1.28),'MULTIPLY'); L.new(c,b.inputs['Base Color'])
    h=n.math('ADD',n.math('MULTIPLY',n.rng(g.outputs['Distance'],.75,.0),1.),n.math('MULTIPLY',n.noise(P,60,5,.65),1.3)); L.new(n('Bump',i={'Strength':.75,'Distance':.0014,'Height':h}).outputs[0],b.inputs['Normal']); wetbody(b,.8)
def reefrock(N,L,b):
    """boulders overgrown with crusts: pink calcareous algae, ochre and orange sponge, dark turf"""
    n=N_(N,L); P=n('TexCoord').outputs['Object']; c=n.ramp(n.noise(P,3.2,9,.66),[(.32,(.030,.028,.022)),(.50,(.105,.092,.070)),(.68,(.235,.205,.155))]); w=n.math('MULTIPLY',n.noise(P,2.1,7,.68),1.)
    for sc,(a_,b_),col in ((4.3,(.545,.585),(.36,.115,.135)),(6.1,(.565,.600),(.46,.185,.045)),(5.2,(.575,.605),(.42,.33,.13)),(2.9,(.52,.60),(.030,.050,.020)),(8.3,(.60,.63),(.62,.56,.47))): c=n.mix(n.math('MULTIPLY',n.rng(n.noise(n('Mapping',i={'Vector':P,'Location':(sc*3.1,sc*1.7,sc)}).outputs[0],sc,8,.68),a_,b_),.88),c,n.mix(n.noise(P,38,5,.65),tuple(q*.55 for q in col),tuple(min(q*1.35,.9) for q in col)))
    L.new(c,b.inputs['Base Color']); h=n.math('ADD',n.noise(P,7,9,.72),n.math('MULTIPLY',n('TexVoronoi',feature='SMOOTH_F1',i={'Vector':P,'Scale':26.}).outputs['Distance'],-.35)); L.new(n('Bump',i={'Strength':.9,'Distance':.045,'Height':h}).outputs[0],b.inputs['Normal']); wetbody(b,.75)
def roughen(o,levels=2,amp=1.):
    """give a light rock real relief once: subdivide, then push the surface in and out with knobbly noise"""
    from tetra import n3
    q=o.copy(); q.data=o.data.copy(); link(q); m=q.modifiers.new('s','SUBSURF'); m.subdivision_type='SIMPLE'; m.levels=levels; dg=bpy.context.evaluated_depsgraph_get(); dg.update(); me=bpy.data.meshes.new_from_object(q.evaluated_get(dg)); bpy.data.objects.remove(q); k=len(me.vertices); v=np.empty(3*k,'f4'); me.vertices.foreach_get('co',v); v=v.reshape(-1,3).astype(float); nn=np.empty(3*k,'f4'); me.vertices.foreach_get('normal',nn); nn=nn.reshape(-1,3); R_=np.ptp(v,axis=0).max(); d=0
    for j,(sz,a) in enumerate(((.30,.050),(.12,.030),(.045,.012))): d=d+a*(1-2*np.abs(n3(v/R_*2.2,sz*2.2,60+j))*1.1)
    v=v+nn*(d*R_*.45*amp)[:,None]; me.vertices.foreach_set('co',v.astype('f4').ravel()); me.update(); o.data=me; return o
def debris():
    """what really lies on a Devonian sea floor: discs of broken sea-lily stems, brachiopod shells, shell splinters"""
    out=[]; a=np.linspace(0,2*np.pi,18,endpoint=False)
    for q in range(3):                                   # stem discs, singly or in short stacks
        nst=(1,3,6)[q]; P=[];r=[]
        for i in range(nst): z=i*.42; P+= [z,z+.02,z+.36,z+.38]; r+= [.80,1.,1.,.80]
        P=np.r_[P[0],P,P[-1]]; r=np.r_[.18,r,.18]; v=np.stack([r[:,None]*np.cos(a),r[:,None]*np.sin(a),np.repeat(P[:,None],18,1)],-1).reshape(-1,3); out.append((v,grid(len(P),18,True)))
    for q in range(3):                                   # ribbed shells and splinters
        t=np.linspace(0,1,16); f=np.linspace(-1,1,28 if q<2 else 9); T,F=np.meshgrid(t,f,indexing='ij'); an=F*(1.15 if q==0 else .80 if q==1 else .35); rd_=T*(1+.05*np.cos(6*F)); rib=.035*np.cos(F*(30 if q==0 else 17))*T; x=rd_*np.cos(an)-.45; y=rd_*np.sin(an); z=.46*np.sin(np.pi*np.clip(T*.55+.08,0,1))*(1-.42*F**2)+rib-.20; v=np.stack([x,y,z],-1).reshape(-1,3); F0=grid(16,len(f)); v2=v-np.array([0,0,.055]); out.append((np.concatenate([v,v2]),np.concatenate([F0,F0[:,::-1]+len(v)])))
    return out
def debrism(N,L,b): n=N_(N,L); P=n('TexCoord').outputs['Object']; r=n('ObjectInfo').outputs['Random']; c=n.ramp(r,[(.0,(.16,.13,.10)),(.30,(.34,.27,.20)),(.55,(.52,.44,.35)),(.80,(.66,.60,.52)),(1.,(.40,.24,.17))]); c=n.mix(1.,c,n.rng(n.noise(P,4,6,.7),.3,.7,.45,1.2),'MULTIPLY'); L.new(c,b.inputs['Base Color']); wetbody(b,.55)
def floor(mat):
    def patch(x0,x1,y0,y1,d,rip):
        X,Y=np.meshgrid(np.arange(x0,x1+1e-6,d),np.arange(y0,y1+1e-6,d)); Z=sand(X,Y,rip); v=np.stack([X,Y,Z],-1); o=mesh('sand',v.reshape(-1,3),grid(*X.shape),mat); attr(o.data,'cav',np.clip((gaussian_filter(Z,7)-Z)/.011,0,1).ravel()); return o,X,Y,Z
    near=patch(-2.6,2.6,-2.4,3.0,.0075,True); X,Y=np.meshgrid(np.linspace(-34,34,520),np.linspace(-3,44,420)); Z=sand(X,Y,True); hole=sm(2.75,2.45,np.abs(X))*sm(3.15,2.85,Y); mesh('sandf',np.stack([X,Y,Z-.16*hole-.004],-1).reshape(-1,3),grid(420,520),mat); return near
FL=-12.0; LR=np.array([0,-.6817,-.7316]); SUNB=-LR
def objat(name,x,y,rot,sc,sink=.03,mat=None): return inst(LIB[name],(x,y,float(sand(x,y,False))-sink),(0,0,rot),sc)
class Trail:
    """furrow with small paired scratches that grows behind a walking trilobite"""
    def __init__(s,near,tr): s.o,s.X,s.Y,s.Z=near; s.t=tr; yaw=math.radians(tr.yaw); s.d=np.array([math.cos(yaw),math.sin(yaw)]); dx,dy=s.X-tr.p[0],s.Y-tr.p[1]; s.u=dx*s.d[0]+dy*s.d[1]; s.v=-dx*s.d[1]+dy*s.d[0]; s.w=s.u*0; s.m=(np.abs(s.v)<.30)&(s.u<1.2)&(s.u>-2.4); s.flat=gaussian_filter(s.Z,13); s.P=np.stack([s.X,s.Y,s.Z],-1).reshape(-1,3).astype('f4')
    def set(s,t):
        L_=s.t.L; a=np.abs(s.v[s.m])/L_; u=s.u[s.m]-s.t.sp*t+.02*np.sin(5*s.u[s.m]); k=sm(-.12*L_,-.42*L_,u)*np.exp(-np.maximum(-u-.6,0)*.55); f=sm(.40,.30,a); Z=s.Z[s.m]; fl=s.flat[s.m]; ch=np.sin(2*np.pi*(s.u[s.m]/.034-a*2.2)); q=Z*(1-.72*f*k)+fl*.72*f*k+k*(-.0075*f*(1-.6*np.exp(-(a/.07)**2))+.0062*np.exp(-((a-.405)/.050)**2)+.0034*ch*np.exp(-((a-.235)/.085)**2)); z=s.Z.copy(); z[s.m]=q; s.P[:,2]=z.ravel(); s.o.data.vertices.foreach_set('co',s.P.ravel()); s.o.data.update()
class Fish:
    """a school of small early ray-finned fish as one mesh"""
    def __init__(s,n,c,vel,seed=5):
        r=np.random.default_rng(seed); s.n=n; s.c=np.array(c,float); s.v=np.array(vel,float); s.o0=r.normal(0,1,(n,3))*np.array([1.5,.8,.42]); s.k=r.uniform(.75,1.25,n)*.30; s.ph=r.uniform(0,6.28,n); s.r=r.uniform(-1,1,(n,3)); u=np.linspace(0,1,22); a=np.linspace(0,2*np.pi,12,endpoint=False); H=np.interp(u,[0,.06,.25,.45,.7,.86,.93,1],[.01,.07,.135,.14,.085,.038,.06,.15]); W=np.interp(u,[0,.06,.25,.5,.8,.9,1],[.01,.045,.068,.055,.018,.006,.003]); U,A=np.meshgrid(u,a,indexing='ij'); fork=np.where(U>.9,(U-.9)*.6*np.abs(np.sin(A)),0); s.b=np.stack([.5-U-fork,W[:,None]*np.cos(A),H[:,None]*np.sin(A)],-1).reshape(-1,3); f=grid(22,12,True)
        def m(N,L,b):
            g=N.new('ShaderNodeNewGeometry'); at=N.new('ShaderNodeAttribute'); at.attribute_name='puv'; sp=N.new('ShaderNodeSeparateXYZ'); L.new(at.outputs['Vector'],sp.inputs[0]); r=N.new('ShaderNodeValToRGB'); e=r.color_ramp.elements; e[0].position=.40; e[0].color=(.70,.74,.76,1); e[1].position=.68; e[1].color=(.035,.050,.055,1); L.new(sp.outputs[0],r.inputs[0]); L.new(r.outputs[0],b.inputs['Base Color']); b.inputs['Metallic'].default_value=.75; b.inputs['Roughness'].default_value=.26
        mt=nodemat('fish',m); batch.aov_material(mt); s.o=mesh('fish',np.tile(s.b,(n,1)),np.concatenate([f+i*len(s.b) for i in range(n)]),mt,np.tile(np.stack([s.b[:,2]/.28+.5,s.b[:,0]],-1),(n,1)))
    def set(s,t):
        d=s.v/np.linalg.norm(s.v); y=math.atan2(d[1],d[0]); c=s.c+s.v*t; P=[]
        for i in range(s.n):
            b=s.b*s.k[i]; b[:,1]+=.05*s.k[i]*np.clip(.55-b[:,0]/s.k[i],0,1.2)**1.6*math.sin(0) if False else .055*s.k[i]*np.clip(.5-s.b[:,0],0,1)**1.5*np.sin(9*(t*1.1+s.ph[i])-4*(.5-s.b[:,0])); a=y+.16*math.sin(.8*t+s.ph[i])+.10*s.r[i,0]; ca,sa=math.cos(a),math.sin(a); P.append(b@np.array([[ca,sa,0],[-sa,ca,0],[0,0,1]])+c+s.o0[i]+.14*np.sin(.9*t*s.r[i]+s.ph[i]))
        s.q=np.concatenate(P); s.o.data.vertices.foreach_set('co',s.q.astype('f4').ravel()); s.o.data.update()
def straighten(v,f,nb=34):
    """unbend a scanned animal: centre line from geodesic distance to the nose, then nearest-point coordinates along it"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    e=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]); w=np.linalg.norm(v[e[:,0]]-v[e[:,1]],axis=1); G=coo_matrix((w,(e[:,0],e[:,1])),shape=(len(v),)*2); nose=int(np.argmin(v[:,1]-.2*np.abs(v[:,2]-.01))); g=dijkstra(G,directed=False,indices=nose); g[~np.isfinite(g)]=0; q=np.linspace(0,np.percentile(g,99.7),nb); C=[]
    for i in range(nb-1):
        m=(g>=q[i])&(g<=q[i+1]); zc=np.median(v[m,2]); m2=m&(np.abs(v[:,2]-zc)<.02); c=(v[m2,:2].min(0)+v[m2,:2].max(0))/2 if .28<i/nb<.5 else v[m2,:2].mean(0); C.append(c)
    C=np.array(C); k=np.array([1,2,3,2,1])/9; P=np.pad(C,((2,2),(0,0)),'reflect',reflect_type='odd'); C=np.stack([np.convolve(P[:,i],k,'valid') for i in (0,1)],-1); d=C[1]-C[0]; C=np.concatenate([[C[0]-d*1.5],C,[C[-1]+(C[-1]-C[-2])*3]]); t=np.linspace(0,1,len(C)); from scipy.interpolate import CubicSpline; u=np.linspace(0,1,1600); K=CubicSpline(t,C)(u); T=np.gradient(K,axis=0); L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(K,axis=0),axis=1))]; T/=np.linalg.norm(T,axis=1)[:,None]; from scipy.spatial import cKDTree; _,i=cKDTree(K).query(v[:,:2]); o=v[:,:2]-K[i]; return np.stack([L[i]+(o*T[i]).sum(1),-(o[:,0]*T[i,1]-o[:,1]*T[i,0]),v[:,2]],-1)
class Shark:
    """swims with the head towards -x of its own frame"""
    def __init__(s,L_=7.5,sub=1):
        o,co=load_dino('Weisshai_Great_White_Shark',.167,axis=1); f=np.array([list(p.vertices)[:3] for p in o.data.polygons]); v=straighten(co,f); v-=(v.max(0)+v.min(0))/2; v*=L_/np.ptp(v[:,0]); o.data.vertices.foreach_set('co',v.astype('f4').ravel()); setrest(o.data,v); o.data.update(); o.data.materials.clear(); m=skin('shark',D+'dl/gso/Weisshai_Great_White_Shark/texture.png',rough=.46,sat=.55,val=.80,micro=9.,scale_bump=.004); batch.aov_material(m); o.data.materials.append(m); x=o.modifiers.new('s','SUBSURF'); x.levels=x.render_levels=sub; dg=bpy.context.evaluated_depsgraph_get(); dg.update(); me=bpy.data.meshes.new_from_object(o.evaluated_get(dg)); bpy.data.objects.remove(o); q=np.empty(len(me.vertices)*3,'f4'); me.vertices.foreach_get('co',q); s.v=q.reshape(-1,3).astype(float); s.L=L_; s.o=link(bpy.data.objects.new('shark',me)); s.x0=s.v[:,0].min()
    def set(s,t,path):
        v=s.v.copy(); u=(v[:,0]-s.x0)/s.L; w=2*math.pi/1.9; k=2*math.pi/1.0; A=s.L*(.010+.010*u+.085*u**2.6); dA=(.010+.221*u**1.6); ph=k*u-w*t; dy=A*np.sin(ph); sl=dA*np.sin(ph)+A/s.L*k*np.cos(ph); an=np.arctan(sl); y0=s.v[:,1]; v[:,0]=s.v[:,0]-np.sin(an)*y0; v[:,1]=y0*np.cos(an)+dy
        p,p2=path(t),path(t+.05); d=(p2-p)/np.linalg.norm(p2-p); X=-d; Y=np.cross([0,0,1.],X); Y/=np.linalg.norm(Y); Z=np.cross(X,Y); bk=.13*math.sin(.6*t+1); Y,Z=Y*math.cos(bk)+Z*math.sin(bk),Z*math.cos(bk)-Y*math.sin(bk); s.q=v@np.stack([X,Y,Z])+p; s.o.data.vertices.foreach_set('co',s.q.astype('f4').ravel()); s.o.data.update()
def shark_path(t): k=(t-2.0)/5.4; return np.array([4.3-5.0*k+.9*math.sin(2.4*k),17.0-19.2*k,3.2+.35*k+.25*math.sin(3*k)])
def build(w,h,spp,threads=4):
    global LIB
    s=reset(w,h,spp,threads,4); s.render.film_transparent=True; batch.aov_setup(); vl=s.view_layers[0]; [vl.lightgroups.add(name=n) for n in ('sun','sky','lamp')]; vl.cycles.denoising_store_passes=True; s.cycles.use_denoising=False
    LIB={n:lib_asset(n) for n in ('fan1l','weed1l','bush1l','tube1l','rock1l','rock2l')}; rng=np.random.default_rng(8); mt=nodemat('sand',sandm); near=floor(mt)
    from herd import rockm
    rk=nodemat('rrock',reefrock); [(roughen(LIB[n]),LIB[n].data.materials.clear(),LIB[n].data.materials.append(rk)) for n in ('rock1l','rock2l')]
    def lily(c):
        def f(N,L,b): n=N_(N,L); L.new(n.mix(n('Attribute',attribute_name='pin').outputs['Fac'],n.mix(n.noise(n('TexCoord').outputs['Object'],60,5,.6),tuple(q*.45 for q in c),c),tuple(min(q*1.25,.9) for q in c)),b.inputs['Base Color']); b.inputs['Subsurface Weight'].default_value=.15; b.inputs['Subsurface Radius'].default_value=(.008,.004,.002); wetbody(b,.6)
        return f
    cm=[nodemat(f'cri{i}',lily(c)) for i,c in enumerate(((.62,.36,.15),(.55,.20,.10),(.60,.50,.30)))]; CR=[(lambda g:(lambda o:(attr(o.data,'pin',g[2]),o)[1])(mesh(f'cr{i}',g[0],g[1],cm[i%3])))(crinoid(i+1,h_,18+i)) for i,h_ in enumerate((1.15,.85,1.4,.65))]; [setattr(c,'hide_render',True) or setattr(c,'location',(0,-60,0)) for c in CR]
    SW=[]
    def cr(i,x,y,sc,rz): q=inst(CR[i],(x,y,float(sand(x,y,False))-.02),(rng.normal(0,.05),rng.normal(0,.05),rz),sc); q.hide_render=False; SW.append((q,tuple(q.rotation_euler),.022,rng.uniform(0,6)))
    for x,y,n_,a,sc in ((-2.6,3.4,'rock1l',.4,1.0),(-3.7,2.5,'rock2l',1.9,.9),(3.3,4.2,'rock1l',2.4,1.25),(4.6,3.0,'rock2l',.2,1.1),(.7,8.2,'rock1l',4.,1.5),(-6.8,7.0,'rock1l',5.2,1.8),(7.5,8.5,'rock1l',1.2,2.0),(-1.6,13.,'rock2l',.8,2.4)): objat(n_,x,y,a,sc,.12)
    for x,y,n_,a,sc in ((-2.15,2.75,'fan1l',.5,.62),(-3.1,3.9,'tube1l',1.,.62),(-3.5,2.2,'bush1l',2,.42),(2.75,3.6,'tube1l',3,.55),(3.75,3.3,'fan1l',2.7,.80),(2.35,4.6,'bush1l',.7,.55),(4.3,5.0,'weed1l',4,.42),(-4.6,5.2,'weed1l',2,.5),(.1,7.4,'fan1l',.2,1.0),(1.6,8.3,'tube1l',5,1.0),(-6.0,6.4,'bush1l',3,1.0),(6.4,7.4,'tube1l',1,1.1),(-1.35,1.25,'bush1l',4.2,.20),(1.65,1.15,'weed1l',1.1,.13),(8.6,9.5,'fan1l',.4,1.5),(-8.2,9.6,'fan1l',.1,1.5)): q=objat(n_,x,y,a,sc,.05); SW.append((q,tuple(q.rotation_euler),{'fan1l':.016,'weed1l':.030,'bush1l':.004}.get(n_,0.),rng.uniform(0,6)))
    for i,(x,y) in enumerate(((-1.75,2.2),(-1.45,2.75),(-2.05,3.1),(-1.1,3.6),(1.95,2.5),(2.3,2.05),(2.6,2.9),(1.5,3.9),(3.1,2.4),(-3.0,5.6),(-2.2,6.3),(4.6,6.2),(5.5,5.4),(-5.2,4.4),(.9,6.2),(-.3,9.6),(3.2,9.),(-4.4,9.))): cr(i%4,x,y,rng.uniform(.8,1.25),rng.uniform(0,6))
    pe=[LIB['rock2l'],LIB['rock1l']]                                                     # pebbles and shell bits
    pm=nodemat('peb',lambda N,L,b:(setattr(b.inputs['Base Color'],'default_value',(.34,.29,.23,1)),setattr(b.inputs['Roughness'],'default_value',.6))); pe=[(lambda q:(setattr(q,'data',q.data.copy()),q.data.materials.clear(),q.data.materials.append(pm),q)[-1])(q.copy()) for q in pe]
    for i in range(260): x,y=rng.uniform(-3,3),rng.uniform(-2.2,5); inst(pe[i%2],(x,y,float(sand(x,y))+.002),(rng.uniform(0,6),rng.uniform(0,6),rng.uniform(0,6)),float(rng.lognormal(-4.45,.55)))
    DB=[mesh(f'deb{i}',v,f,None) for i,(v,f) in enumerate(debris())]; dm=nodemat('debris',debrism); [(d.data.materials.clear(),d.data.materials.append(dm),setattr(d,'hide_render',True),setattr(d,'location',(0,-70,0))) for d in DB]
    r3=np.random.default_rng(21); X_,Y_=r3.uniform(-2.5,2.5,16000),-2.3+5.2*r3.random(16000)**1.35; dz=sand(X_,Y_)-sand(X_,Y_,False); keep=r3.random(16000)<np.clip(.55-dz/.012,.02,1)*np.clip(.35+.9*vn(2,X_*1.7,Y_*1.7,20),.05,1)
    for x,y in list(zip(X_[keep],Y_[keep]))[:2600]:
        i=int(r3.choice(6,p=(.24,.13,.05,.10,.13,.35))); sc=float(np.clip(r3.lognormal(-5.45,.42),.0022,.017))*(1.7 if i in (3,4) else 1.2 if i==5 else 1.); q=inst(DB[i],(float(x),float(y),float(sand(x,y))+sc*.18),(r3.normal(0,.35)+(np.pi if i>2 and r3.random()<.5 else 0)+(np.pi/2 if i in (1,2) else 0),r3.normal(0,.35),r3.uniform(0,6.28)),sc); q.hide_render=False
    TR=[Trilo(-.66,-1.00,22,.42,1,sand,.080),Trilo(.62,-.50,168,.27,2,sand,.05),Trilo(-1.25,.25,-20,.30,3,sand,.05),Trilo(1.35,.62,205,.33,5,sand,.045),Trilo(.12,.95,100,.24,7,sand,.05)]
    AM=[Ammo((-1.05,1.75,1.02),-18,.46,3,(.13,-.05,.015)),Ammo((1.75,2.7,1.45),200,.52,5,(-.14,-.04,.02)),Ammo((-2.9,4.8,2.1),-10,.60,8,(.12,0,.0)),Ammo((.4,6.0,2.5),185,.6,9,(-.12,0,.01)),Ammo((4.2,6.8,1.9),170,.7,11,(-.12,0,.0))]
    TL=Trail(near,TR[0]); FI=Fish(90,(5.2,7.2,3.0),(-1.05,-.12,-.03)); SH=Shark(); LG=lambda o,g:setattr(o,'lightgroup',g)
    l=sun(SUNB,4.7,(.50,.92,1.0),.03); LG(l,'sun'); wd=world((.1,.4,.6),1.0); N,L=wd.node_tree.nodes,wd.node_tree.links; tc=N.new('ShaderNodeTexCoord'); sp=N.new('ShaderNodeSeparateXYZ'); L.new(tc.outputs['Generated'],sp.inputs[0]); r=N.new('ShaderNodeValToRGB'); mr=N.new('ShaderNodeMapRange'); mr.inputs[1].default_value=-1; L.new(sp.outputs[2],mr.inputs[0]); L.new(mr.outputs[0],r.inputs[0]); e=r.color_ramp.elements; e[0].position=.0; e[0].color=(.02,.09,.13,1); e[1].position=1; e[1].color=(.55,1.45,1.75,1); e.new(.5).color=(.06,.30,.46,1); L.new(r.outputs[0],N['Background'].inputs[0]); wd.lightgroup='sky'
    ld=bpy.data.lights.new('lamp','AREA'); ld.energy=16; ld.size=.5; ld.color=(1,.86,.66); lo=link(bpy.data.objects.new('lamp',ld)); LG(lo,'lamp'); c=cam((0,-2.2,.3),(0,0,.3),24,fstop=5.6,focus=1.3); passes(); mov=[m for q in TR+AM for m in q.movers()]+[(FI.o,lambda:FI.q),(SH.o,lambda:SH.q)]
    def pose(t):
        for q in TR+AM: q.set(t)
        TL.set(t)
        for q,e,a_,p_ in SW:
            if a_: q.rotation_euler=(e[0]+a_*math.sin(.95*t+p_),e[1]+a_*(.6*math.sin(1.23*t+p_*2)+.5),e[2])
        FI.set(t); SH.set(t,shark_path); k=float(sm(-1.2,7.6,t)); u=float(sm(1.4,6.2,t)); p=V((-.40+.55*k,-1.92+.95*k,.29+.70*u+.02*math.sin(.8*t))); a=V((-.28+.45*k,-.6+2.4*k,.10+1.95*u)); c.location=p; c.rotation_euler=(a-p).to_track_quat('-Z','Y').to_euler(); f=float(sm(1.2,3.8,t)); c.data.dof.focus_distance=1.18*(1-f)+3.6*f; c.data.lens=25-2*k; q=p+V((-.45,-.25,.45)); lo.location=q; lo.rotation_euler=(V((-.2,0,.0))-q).to_track_quat('-Z','Y').to_euler(); ld.energy=16-9*u
    return s,c,pose,mov
# ---------------------------------------------------------------- compositing
from numba import njit, prange
@njit(parallel=True,fastmath=True)
def _net(gx,gy,M,N,f,out):
    n=gx.shape[0]; K=8; b=np.zeros((K,N,N),np.float32)
    for q in prange(K):
        o=b[q]
        for j in range(q,M,K):
            for i in range(M):
                a=i*n/M; c=j*n/M; ia,ic=int(a),int(c); u,v=a-ia,c-ic; i1,c1=(ia+1)%n,(ic+1)%n
                sx=(gx[ic,ia]*(1-u)+gx[ic,i1]*u)*(1-v)+(gx[c1,ia]*(1-u)+gx[c1,i1]*u)*v; sy=(gy[ic,ia]*(1-u)+gy[ic,i1]*u)*(1-v)+(gy[c1,ia]*(1-u)+gy[c1,i1]*u)*v
                x=((i/M-f*sx)%1.)*N; y=((j/M-f*sy)%1.)*N; X,Y=int(x),int(y); fx,fy=x-X,y-Y; X%=N; Y%=N; X1,Y1=(X+1)%N,(Y+1)%N; o[Y,X]+=(1-fx)*(1-fy); o[Y,X1]+=fx*(1-fy); o[Y1,X]+=(1-fx)*fy; o[Y1,X1]+=fx*fy
    out[:]=0
    for q in range(K): out+=b[q]
    out*=N*N/(M*M)
class Net:
    """fine light net: small ripples refract the sun on to the sea bed (tile 4 m)"""
    T=4.0
    def __init__(s,n=512,seed=3):
        r=np.random.default_rng(seed); k=np.fft.fftfreq(n,1/n)*2*np.pi/s.T; s.KX,s.KY=np.meshgrid(k,k); K=np.hypot(s.KX,s.KY); K[0,0]=1; A=K**-2.35*np.exp(-(K/60)**2)*np.exp(-(6.5/K)**4)*(.35+.65*np.abs(s.KY/K)); s.H=A*np.exp(2j*np.pi*r.uniform(0,1,K.shape))*r.rayleigh(1,K.shape); s.W=np.sqrt(9.81*K); g=np.fft.ifft2(1j*s.KX*s.H).real; s.H*=.038/g.std()
    def at(s,t,N=1536,M=2300,D=2.3):
        h=s.H*np.exp(-1j*s.W*t); gx,gy=(np.fft.ifft2(1j*k*h).real.astype('f4') for k in (s.KX,s.KY)); o=np.empty((N,N),'f4'); _net(gx,gy,M,N,.25*D/s.T,o); return gaussian_filter(o,1.25,mode='wrap')
    def maps(s,t): o=s.at(t); return o,gaussian_filter(o,5,mode='wrap'),gaussian_filter(o,16,mode='wrap')
    def light(s,t,X,z):
        o,b,e=t if isinstance(t,tuple) else s.maps(t); q=o.shape[0]; u=(X[...,0]-X[...,2]*LR[0]/LR[2])/s.T*q; v=(X[...,1]-X[...,2]*LR[1]/LR[2])/s.T*q; f=lambda m:map_coordinates(m,[v%q,u%q],order=1,mode='grid-wrap'); k=sm(1.1,3.0,z); m_=sm(2.6,6.,z); c=(f(o)*(1-k)+f(b)*k)*(1-m_)+f(e)*m_; return 1+(c-1)*np.exp(-np.maximum(z-2,0)/7)
PQ,PS=2,5
SIG=np.array([.300,.092,.070])
class Water:
    def __init__(s): import sea; s.sea=sea; s.r=sea.R(); s.net=Net()
    def fields(s,t): FF=s.sea.sea.fields(60+t); return FF,s.sea.caustics(FF)
    def plate(s,t,j,FF,CA,W,H,q=2,k=0,spp=5):
        M=np.array(j['mw']); look=-M[:3,2]; p=M[:3,3]; fv=2*math.degrees(math.atan(j['sensor']/2/j['lens'])); o,d=s.r.frame(60+t,(p[0]+2.,FL+p[2],p[1]+30.),(look[0],look[2],look[1]),0,fv,W//q,H//q,spp=spp,steps=72,k=k,FF=FF,CA=CA); return o*.20
    def caustic(s,CA,X):
        """light focused by the waves above, traced down the refracted sun direction to each visible point"""
        dep=-(FL+X[...,2])*.42; qf=np.sqrt(np.maximum(dep,0)/s.sea.CDZ); q0=np.clip(qf.astype(int),0,s.sea.CD-2); f=np.clip(qf-q0,0,1); lx=(X[...,0]+2.)/s.sea.LS[1]; lz=(X[...,1]+30.)/s.sea.LS[1]; n=CA.shape[1]; o=0
        sx,sz=s.sea.LR[0]/-s.sea.LR[1],s.sea.LR[2]/-s.sea.LR[1]
        for a,w in ((q0,1-f),(q0+1,f)): o=o+w*map_coordinates(CA,[a,((lz-sz*dep*0/s.sea.LS[1])*n)%n,(lx*n)%n],order=1,mode='grid-wrap') 
        return o
def dn(L):
    from oidn import denoise
    al,no=L['Denoising Albedo'][...,:3],L['Denoising Normal'][...,:3]; return {g:denoise(L['Combined_'+g][...,:3].copy(),al.copy(),no.copy()) for g in ('sun','sky','lamp')}
def pattern(W_,CA,t,o,d,z):
    """the light nets on what each pixel sees: averaged over the ground a pixel covers, and mixed by coverage where an edge stands in front of something farther away"""
    from scipy.ndimage import minimum_filter,maximum_filter
    N_=W_.net.maps(t); z=np.minimum(z,60)
    def at(q,m=None):
        dd=d if m is None else d[m]; X=o+dd*q[...,None]; return (.55+.45*np.clip(W_.caustic(CA,X),0,3))*(.10+.90*np.clip(W_.net.light(N_,X,q),0,8))
    bend=lambda a:np.abs(np.roll(z,1,a)-2*z+np.roll(z,-1,a)); q_=np.maximum(bend(0),bend(1))>.012*z; e=np.where(z<2.2,maximum_filter(q_,5),maximum_filter(q_,3)); e[[0,-1]]=False; e[:,[0,-1]]=False
    h=np.minimum(.5*np.maximum(np.abs(np.roll(z,1,0)-np.roll(z,-1,0)),np.abs(np.roll(z,1,1)-np.roll(z,-1,1))),.12*z); h[[0,-1]]=0; h[:,[0,-1]]=0; r=sum(at(z+c*h) for c in (-.375,-.125,.125,.375))/4
    a,b=minimum_filter(z,7)[e],maximum_filter(z,7)[e]                      # the soft edge is up to three pixels wide: look past it on both sides
    c=np.clip((b-z[e])/np.maximum(b-a,1e-6),0,1); k=sm(1.6,2.6,z[e]); a3,b3=minimum_filter(z,3)[e],maximum_filter(z,3)[e]
    r[e]=(c*at(a,e)+(1-c)*at(b,e))*(1-k)+k*sum(at(a3+(b3-a3)*q,e) for q in (.1,.3,.5,.7,.9))/5; return r     # far off, where the ridges stand close together: the average over the pixel
def comp(G,al,z,j,W_,t,k=0,W=None,H=None):
    from interp import dirs
    from PIL import Image
    w,h=j['w'],j['h']; FF,CA=W_.fields(t); pl=W_.plate(t,j,FF,CA,w,h,PQ,k,PS); pl=np.minimum(pl,5.); pl=np.stack([np.asarray(Image.fromarray(pl[...,c].astype('f4')).resize((w,h),Image.BILINEAR)) for c in range(3)],-1); pl=np.maximum(pl,0); pb=np.stack([gaussian_filter(pl[...,c],w/22) for c in range(3)],-1); d,o=dirs(j); ca=pattern(W_,CA,t,o,d,z); T=np.exp(-SIG*z[...,None]); ob=(G['sun']*ca[...,None]+G['sky']+G['lamp']*np.exp(-np.array([.12,.03,.02])*z[...,None])); return ob*T+al[...,None]*(1-T)*pb+(1-al[...,None])*pl
def unmist(L):
    a=np.clip(L['Combined'][...,3],0,1); m=np.where(a>.25,(L['Mist'][...,0]-(1-a))/np.maximum(a,.25),1); return a,np.clip(m,0,1)**2*MISTD
if __name__=='__main__':
    w,h=(int(q) for q in sys.argv[2].split('x')); spp=int(sys.argv[3]); t0=time.time(); s,c,pose,mov=build(w,h,spp); print('build',round(time.time()-t0,1),flush=True)
    if sys.argv[1]=='comp':
        from finish import read as rd
        import json; t=float(sys.argv[4]); pose(t); j=dict(t=t,mw=batch.cmat(),lens=c.data.lens,sensor=c.data.sensor_width,w=w,h=h); json.dump(j,open(D+'reef/r.json','w')); L,_=rd(D+'reef/r.exr'); W_=Water(); a,z=unmist(L); G=dn(L); t1=time.time(); o=comp(G,a,z,j,W_,t); print('comp',round(time.time()-t1,1)); save(tone(o,1.0),D+'reef/comp.png'); sys.exit()
    if sys.argv[1]=='go': s.render.threads=int(sys.argv[6]); batch.go('s06',pose,int(sys.argv[4]),int(sys.argv[5]),mov)
    else:
        ims=[]; W_=Water()
        for t in [float(q) for q in sys.argv[4].split(',')]:
            t0=time.time(); pose(t); L=rlayers(D+'reef/r.exr'); j=dict(t=t,mw=batch.cmat(),lens=c.data.lens,sensor=c.data.sensor_width,w=w,h=h); import json; json.dump(j,open(D+'reef/r.json','w')); t1=time.time(); a,z=unmist(L); G=dn(L); o=comp(G,a,z,j,W_,t); print(t,'render',round(t1-t0,1),'comp',round(time.time()-t1,1),'sun',G['sun'].mean((0,1)).round(3),'sky',G['sky'].mean((0,1)).round(3),flush=True); ims.append(tone(o,.92))
        save(np.concatenate(ims,1),D+'reef/'+(sys.argv[5] if len(sys.argv)>5 else 'shot.png'))
