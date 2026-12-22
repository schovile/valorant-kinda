"""Shot 9 - ice age. Woolly mammoths sculpted as a blended distance field, skinned to a walking skeleton, covered with long clumped hair."""
from forest import *
from people import qmesh, N_, curves, grow, hairmat
from herd import tube
from trex import setrest
import batch, json, time, os
from scipy.spatial import cKDTree
sm=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((np.asarray(x,float)-a)/(b-a),0,1)); ga=lambda x,w:np.exp(-(np.asarray(x)/w)**2); rd=np.radians
def rot(ax,a):
    c,s_=np.cos(a),np.sin(a); return {'x':np.array([[1,0,0],[0,c,-s_],[0,s_,c]]),'y':np.array([[c,0,s_],[0,1,0],[-s_,0,c]]),'z':np.array([[c,-s_,0],[s_,c,0],[0,0,1]])}[ax]
def smin(a,b,k): h=np.maximum(k-np.abs(a-b),0)/k; return np.minimum(a,b)-h*h*k*.25
def ell(p,c,r,yaw=0,pitch=0): q=(p-np.array(c)); q=q@(rot('z',rd(yaw))@rot('y',rd(pitch))) if yaw or pitch else q; r=np.array(r); k0=np.linalg.norm(q/r,axis=-1); k1=np.linalg.norm(q/r**2,axis=-1)+1e-9; return k0*(k0-1)/k1
def cap(p,a,b,ra,rb): a,b=np.array(a,float),np.array(b,float); d=b-a; h=np.clip(((p-a)@d)/(d@d),0,1); return np.linalg.norm(p-a-h[...,None]*d,axis=-1)-(ra+(rb-ra)*h)
TR=np.array([[2.36,0,2.42],[2.56,0,2.05],[2.68,0,1.62],[2.74,0,1.20],[2.76,0,.82],[2.80,0,.50],[2.90,0,.30]]); TRR=[.27,.225,.185,.155,.132,.108,.070]
HIP={'fl':((.80,.40,1.80),(.86,.41,.98)),'fr':((.80,-.40,1.80),(.86,-.41,.98)),'rl':((-1.22,.40,1.62),(-1.10,.41,.96)),'rr':((-1.22,-.40,1.62),(-1.10,-.41,.96))}
HEAD=np.array([1.30,0,2.52]); LEGS=('fl','fr','rl','rr')
def body_mesh(res=.036):
    from skimage.measure import marching_cubes
    lo,hi=np.array([-2.7,-1.15,-.12]),np.array([3.25,1.15,4.0]); n=((hi-lo)/res).astype(int); g=np.stack(np.meshgrid(*[lo[i]+np.arange(n[i])*res for i in range(3)],indexing='ij'),-1)
    d=ell(g,(-.25,0,1.92),(1.42,.80,.84)); 
    for c,r,k,y,pt in (((.55,0,2.36),(.82,.62,.80),.40,0,0),((-1.25,0,1.84),(.74,.68,.74),.40,0,0),((.98,0,1.72),(.58,.58,.74),.35,0,0),((-.2,0,1.50),(1.25,.70,.60),.35,0,0)): d=smin(d,ell(g,c,r,y,pt),k)
    d=smin(d,cap(g,(.95,0,2.40),(1.65,0,2.62),.60,.44),.35)
    h=ell(g,(1.86,0,3.02),(.43,.40,.56),0,-10); h=smin(h,ell(g,(2.10,0,2.52),(.40,.36,.50),0,14),.25); h=smin(h,ell(g,(1.80,0,2.45),(.45,.42,.42)),.2)
    for sg in (1,-1): h=smin(h,ell(g,(2.16,sg*.25,2.86),(.18,.12,.13)),.10); h=smin(h,cap(g,(2.18,sg*.20,2.42),(2.42,sg*.26,2.08),.15,.12),.12); h=smin(h,ell(g,(1.60,sg*.47,2.74),(.17,.055,.24),sg*22,12),.06)
    h=smin(h,cap(g,(2.02,0,2.20),(2.20,0,1.98),.17,.10),.15); d=smin(d,h,.22)
    t=cap(g,TR[0],TR[1],TRR[0],TRR[1])
    for i in range(1,len(TR)-1): t=smin(t,cap(g,TR[i],TR[i+1],TRR[i],TRR[i+1]),.06)
    d=smin(d,t,.14)
    for q in LEGS:
        a,b=HIP[q]; f=q[0]=='f'; sg=1 if q[1]=='l' else -1
        if f: L=smin(cap(g,a,b,.33,.235),cap(g,b,(.90,sg*.40,.10),.225,.235),.12); L=smin(L,ell(g,(.93,sg*.40,.10),(.27,.25,.17)),.08)
        else: L=smin(cap(g,a,b,.40,.245),cap(g,b,(-1.30,sg*.40,.42),.225,.195),.12); L=smin(L,cap(g,(-1.30,sg*.40,.42),(-1.24,sg*.40,.08),.195,.215),.10); L=smin(L,ell(g,(-1.19,sg*.40,.09),(.26,.23,.15)),.08)
        d=smin(d,L,.20)
    d=smin(d,cap(g,(-1.90,0,2.02),(-2.10,0,1.30),.10,.05),.12); d=np.maximum(d,-(g[...,2]+.02))
    v,F,n_,_=marching_cubes(d.astype('f4'),0.,spacing=(res,)*3); v=v+lo; F=F[:,::-1]; e=np.linalg.norm(np.cross(v[F[:,1]]-v[F[:,0]],v[F[:,2]]-v[F[:,0]]),axis=1); F=F[e>1e-9]; nn=np.zeros_like(v); fn=np.cross(v[F[:,1]]-v[F[:,0]],v[F[:,2]]-v[F[:,0]])
    for i in range(3): np.add.at(nn,F[:,i],fn)
    nn/=np.linalg.norm(nn,axis=1)[:,None]+1e-12
    if ((nn*(v-v.mean(0))).sum(1)).mean()<0: F=F[:,::-1]; nn=-nn
    return v,F,nn
def weights(p):
    """bone weights: torso, head, 6 trunk joints, 4 x (upper, lower) leg"""
    x,y,z=p.T; W=np.zeros((len(p),16)); trunk=np.minimum.reduce([np.linalg.norm(p-(a+np.clip(((p-a)@(b-a))/((b-a)@(b-a)),0,1)[:,None]*(b-a)),axis=1) for a,b in zip(TR[:-1],TR[1:])]); tr=sm(.42,.24,trunk)*(x>2.1)*sm(2.45,2.15,z); hd=sm(1.05,1.62,x+.35*(z-2.5))*(z>1.2); rest=np.ones(len(p))
    for k in range(6): lo_=TR[k+1][2]; hi_=TR[k][2]
    u=np.interp(-z,-TR[:,2],np.arange(7.))
    for k in range(6): W[:,2+k]=tr*np.clip(1-np.abs(np.clip(u,0,5)-k),0,1)
    W[:,1]=hd*(1-tr); rest=1-W.sum(1)
    for i,q in enumerate(LEGS):
        a,b=HIP[q]; sg=np.sign(a[1]); f=q[0]=='f'; near=sm(.62,.34,np.abs(x-np.interp(z,[0,a[2]],[b[0],a[0]])))*sm(-.02,.16,y*sg); up=near*sm(1.75,1.12,z)*rest; low=sm(b[2]+.16,b[2]-.16,z); W[:,8+2*i]=up*(1-low); W[:,9+2*i]=up*low
    W[:,0]=np.maximum(1-W[:,1:].sum(1),0); return W/W.sum(1,keepdims=True)
PER=2.05; SPEED=.86; PH={'rl':0.,'fl':.25,'rr':.5,'fr':.75}; DUTY=.68
class Mammoth:
    M=None
    def __init__(s,loc,yaw,phase,mats,guides=6800,kids=13,rad=.00012,seed=0,scale=1.):
        cl=Mammoth
        if cl.M is None: cl.M=body_mesh()
        v,F,n=cl.M; s.v=v; s.W=weights(v); s.loc=np.array(loc,float); s.R=rot('z',rd(yaw)); s.ph=phase; s.k=scale; rng=np.random.default_rng(seed); F4=np.concatenate([F,F[:,2:]],1)
        me=bpy.data.meshes.new('mam'); me.from_pydata(v.tolist(),[],F.tolist()); me.polygons.foreach_set('use_smooth',np.ones(len(F),bool)); me.materials.append(mats['skin']); s.o=link(bpy.data.objects.new('mam',me)); s.g=[]; s.q={}; s.seed=seed
        # hair grown at one tenth scale, because the grooming code is tuned for centimetres
        x,y,z=v.T; foot=z<.09; tip=(x>2.6)&(z<.265); ed=np.sqrt((x-2.235)**2+(np.abs(y)-.345)**2+(z-2.80)**2); mask=~(foot|tip|(ed<.085)); K=.1
        def L(r):
            X,Y,Z=(r/K).T; body=sm(1.55,1.1,X); l=.30+.42*body*ga(Z-1.42,.36)*sm(-1.9,-1.3,X)+.16*ga(X-.95,.5)*ga(Z-1.35,.45)+.10*body*sm(2.4,2.9,Z); leg=sm(1.12,.90,Z)*(X<1.6); l=l*(1-leg)+leg*(.24*sm(.10,.55,Z)+.09); hd=sm(1.5,1.75,X); top=sm(3.1,3.35,Z); face=sm(2.0,2.25,X)*(1-top); l=l*(1-hd)+hd*(.22+.20*top-.08*face); t=sm(2.35,2.0,Z)*(X>2.25); l=l*(1-t)+t*.115; ch=ga(X-1.95,.28)*ga(Z-2.15,.22); de=np.sqrt((X-2.235)**2+(np.abs(Y)-.345)**2+(Z-2.80)**2); return (l+.18*ch)*(.22+.78*sm(.09,.30,de))
        def comb(r,nn):
            X,Y,Z=(r/K).T; c=np.stack([-.38*np.ones(len(r))+.30*(X>1.9),.10*np.sign(Y),-1.*np.ones(len(r))],-1); top=sm(.55,.9,nn[:,2]); c=c*(1-top[:,None])+top[:,None]*np.stack([-1.*np.ones(len(r)),.75*np.sign(Y)*sm(0,.2,np.abs(Y)),-.15*np.ones(len(r))],-1); c=c-nn*(c*nn).sum(1)[:,None]; return c/(np.linalg.norm(c,axis=1)[:,None]+1e-9)
        tree=cKDTree(v*K); P,R=grow(v*K,n,F4,mask,guides,kids,(.72,1.18),rng,comb,grav=.42,lift=.30,curl=(.0016,.030),wild=.40,seg=11,spread=.0062,taper=.88,fly=.06,frizz=.0005,clear=.004,rad=rad,lenfn=lambda r:L(r)*K,tree=tree,cl=(v*K,n)); m2=mask&(x>1.45); P2,R2=grow(v*K,n,F4,m2,int(guides*.42),kids,(.70,1.2),rng,comb,grav=.40,lift=.42,curl=(.0013,.028),wild=.42,seg=11,spread=.0048,taper=.86,fly=.08,frizz=.0005,clear=.003,rad=rad*.9,lenfn=lambda r:L(r)*1.18*K,tree=tree,cl=(v*K,n)); P=np.concatenate([P,P2])/K; R=np.concatenate([R,R2])/K; up_=(P[:,:,2].max(1)-P[:,0,2]).reshape(-1,kids).max(1)>.17; ok=np.repeat(~up_,kids); P,R=P[ok],R[ok]; grow.k=kids
        s.P=P; root=P[:,0]; d,i=cKDTree(v).query(root); s.HW=s.W[i]; s.hn=n[i]; snow=np.clip(sm(.30,.85,n[i][:,2])*(.55+.6*fbn(root,1.7,seed))*1.15+.10*sm(.3,.9,fbn(root,.9,seed+5))*sm(1.2,1.9,root[:,2]),0,1)
        s.h=curves('mamfur',P,R,mats['fur']); a=s.h.data.attributes.new('snow','FLOAT','CURVE'); a.data.foreach_set('value',snow.astype('f4')); s.len=np.linalg.norm(np.diff(P,axis=1),axis=2).sum(1); s.wp=rng.uniform(0,6.28,(len(P)//kids,3)).repeat(kids,0); s.ws=rng.uniform(.75,1.25,len(P)//kids).repeat(kids)
        # tusks: long open spirals; eyes
        s.t=[]; u=np.linspace(0,1,90)
        for sg in (1,-1):
            a=rd(-62)+u*rd(178 if scale>.7 else 80); q=np.zeros((90,3)); ds=(2.75 if scale>.7 else .62)/89; p=np.array([2.34,sg*.25,2.12]); yw=rd(27)*(1-1.75*u**1.15)
            for i in range(90): q[i]=p; p=p+ds*np.array([math.cos(a[i])*math.cos(yw[i]),sg*math.sin(yw[i])*1.0,math.sin(a[i])])
            r=(.092 if scale>.7 else .058)*np.sqrt(np.clip(1-u**2.6,0,1))*(1-.25*u)+.004; tv,tf=tube(q,r,28); o=qmesh('tusk',np.asarray(tv,float),np.array([f for f in tf if len(f)==4]),None,mats['ivory']); setrest(o.data,tv); s.t.append((o,np.asarray(tv,float)))
        T,A=np.meshgrid(np.linspace(0,np.pi,16),np.linspace(0,2*np.pi,24,endpoint=False),indexing='ij'); b=np.stack([np.sin(T)*np.cos(A),np.sin(T)*np.sin(A),np.cos(T)],-1).reshape(-1,3); j=np.arange(16*24).reshape(16,24); BF=np.stack([j[:-1],np.roll(j,-1,1)[:-1],np.roll(j,-1,1)[1:],j[1:]],-1).reshape(-1,4)
        for sg in (1,-1): e=b*.043+np.array([2.235,sg*.345,2.80]); s.t.append((qmesh('meye',e,BF,None,mats['eye']),e))
    def bones(s,t):
        ph=2*np.pi*(t/PER+s.ph); bob=.022*np.sin(2*ph+.6); T0=np.array([0,.028*np.sin(ph),bob]); R0=rot('x',rd(1.5)*np.sin(ph+.4))@rot('y',rd(.9)*np.sin(2*ph)); B=[(R0,np.zeros(3),T0)]; w=lambda p:R0@p+T0
        Rh=R0@rot('z',rd(4.)*np.sin(.55*t+s.seed*2)+rd(2)*np.sin(ph))@rot('y',rd(5.)+rd(3.2)*np.sin(2*ph-.7)+rd(2.)*np.sin(.7*t+s.seed)); hp=w(HEAD); B.append((Rh,HEAD,hp)); s.hd=(Rh,HEAD,hp); o=Rh@(TR[0]-HEAD)+hp; R=Rh.copy()
        for k in range(6): a=rd(6.5)*np.sin(ph*1.-.55*k+.3)+rd(3)*np.sin(.9*t-.4*k+s.seed); b=rd(5.)*np.sin(ph+1.2-.5*k); R=R@rot('x',b)@rot('y',a-(rd(3.5) if k>2 else 0)); B.append((R,TR[k],o)); o=o+R@(TR[k+1]-TR[k])
        for q in LEGS:
            a,b=(np.array(z,float) for z in HIP[q]); f=(t/PER+s.ph+PH[q])%1.; st=SPEED*PER*DUTY; sw=float(sm(DUTY,1,f)); fx=(st/2-st*f/DUTY) if f<DUTY else -st/2+st*sw; lf=.17*math.sin(math.pi*(f-DUTY)/(1-DUTY))**1.2 if f>DUTY else 0.; H=a[2]; L1=np.linalg.norm(b-a); L2=b[2]; hip=w(a); tx,tz=(b[0]-a[0])*0+fx+(.05 if q[0]=='f' else -.02),-(hip[2]-lf); D_=min(math.hypot(tx,tz),(L1+L2)*.9995); base=math.atan2(tx,-tz); ca=np.clip((L1*L1+D_*D_-L2*L2)/(2*L1*D_),-1,1); al=math.acos(ca)*(1 if q[0]=='f' else -1)*(1. if q[0]=='f' else 1.); th1=base+(al if q[0]=='f' else -al*-1); cb=np.clip((L1*L1+L2*L2-D_*D_)/(2*L1*L2),-1,1); kn=math.pi-math.acos(cb); th2=th1-kn if q[0]=='f' else th1+kn
            r1=math.atan2(b[0]-a[0],a[2]-b[2]); R1=rot('y',-(th1-r1)); B.append((R1,a,hip)); kp=hip+R1@(b-a); B.append((rot('y',-(th2-0.)),b,kp))
        return B
    def lbs(s,p,W,B):
        o=np.zeros_like(p)
        for i,(R,c,d) in enumerate(B):
            w=W[:,i]
            if p.ndim==3: m=w>1e-4; o[m]+=w[m][:,None,None]*((p[m]-c)@R.T+d)
            else: m=w>1e-4; o[m]+=w[m][:,None]*((p[m]-c)@R.T+d)
        return o
    def world(s,p,t): return (p*s.k+np.array([SPEED*s.k*t,0,0]))@s.R.T+s.loc
    def set(s,t):
        B=s.bones(t); s.q['b']=s.world(s.lbs(s.v,s.W,B),t); H=s.lbs(s.P,s.HW,B); wv=s.R.T@WIND; u=np.linspace(0,1,s.P.shape[1]); rt=s.P[:,0]; gu=.55+.45*np.sin(1.9*t+rt[:,0]*1.3+.7*np.sin(1.1*t+rt[:,2]))+.25*np.sin(5.3*t+rt[:,0]*3.1+rt[:,2]*2.3); lee=np.clip(.65-.55*(s.hn@wv),.15,1.2); A=(s.len*s.ws*gu*lee)[:,None]*(u**1.6)[None]*.62; fl=(s.len[:,None]*(u**2.)[None]*.085)[...,None]*np.stack([np.sin(8.*t+s.wp[:,i]) for i in range(3)],-1)[:,None]; H=H+A[...,None]*wv+fl; L0=s.len[:,None]*u[None]; dv=H-H[:,:1]; r=np.linalg.norm(dv,axis=2)+1e-9; H=H[:,:1]+dv*np.minimum(1,L0*1.02/r)[...,None]; s.q['h']=s.world(H,t)
        s.o.data.vertices.foreach_set('co',s.q['b'].astype('f4').ravel()); s.o.data.update(); s.h.data.points.foreach_set('position',s.q['h'].astype('f4').ravel()); s.h.data.update_tag(); Rh,c,d=s.hd
        for i,(o,v) in enumerate(s.t): s.q[i]=s.world((v-c)@Rh.T+d,t); o.data.vertices.foreach_set('co',s.q[i].astype('f4').ravel()); o.data.update()
    def movers(s): return [(s.o,lambda:s.q['b']),(s.h,lambda:s.q['h'].reshape(-1,3))]+[(o,lambda i=i:s.q[i]) for i,(o,_) in enumerate(s.t)]
from tetra import n3
fbn=lambda p,size,seed=0:n3(p,size,seed)*.6+n3(p,size*.45,seed+3)*.4
WIND=np.array([-.55,-.80,.10]); WIND/=np.linalg.norm(WIND)
def mats():
    def fur(N,L,b):
        n=N_(N,L); h=N.new('ShaderNodeBsdfHairPrincipled'); h.parametrization='COLOR'; inf=n('HairInfo'); A=lambda k:n('Attribute',attribute_name=k).outputs['Fac']; lk=A('lock'); c=n.ramp(n.math('ADD',n.math('MULTIPLY',lk,.75),n.math('MULTIPLY',inf.outputs['Random'],.25)),[(.0,(.020,.0095,.0045)),(.45,(.060,.028,.012)),(.8,(.135,.066,.026)),(1.,(.235,.130,.055))]); c=n.mix(n.math('MULTIPLY',inf.outputs['Intercept'],.55),c,n.mix(1.,c,(1.9,1.75,1.5),'MULTIPLY')); sn=n.math('MULTIPLY',A('snow'),n.rng(inf.outputs['Intercept'],.05,.75,.45,1.)); c=n.mix(sn,c,(.86,.90,.95)); L.new(c,h.inputs['Color']); h.inputs['Roughness'].default_value=.40; h.inputs['Radial Roughness'].default_value=.50; h.inputs['Random Roughness'].default_value=.3; L.new(h.outputs[0],[q for q in N if q.type=='OUTPUT_MATERIAL'][0].inputs[0])
    def ivory(N,L,b): n=N_(N,L); P=n('Attribute',attribute_name='rest').outputs['Vector']; c=n.ramp(n.noise(P,7,6,.65),[(.3,(.33,.205,.125)),(.55,(.60,.455,.325)),(.75,(.73,.61,.495))]); L.new(c,b.inputs['Base Color']); b.inputs['Roughness'].default_value=.34; b.inputs['Subsurface Weight'].default_value=.15; b.inputs['Subsurface Radius'].default_value=(.02,.012,.006); L.new(n('Bump',i={'Strength':.3,'Distance':.004,'Height':n.noise(P,30,6,.7)}).outputs[0],b.inputs['Normal'])
    def flat(c,r,coat=0): return lambda N,L,b:(setattr(b.inputs['Base Color'],'default_value',(*c,1)),setattr(b.inputs['Roughness'],'default_value',r),setattr(b.inputs['Coat Weight'],'default_value',coat))
    m=dict(fur=nodemat('mfur',fur),ivory=nodemat('ivory',ivory),skin=nodemat('mskin',flat((.022,.014,.009),.85)),eye=nodemat('meye',flat((.010,.006,.004),.08,1.))); [batch.aov_material(q) for q in m.values()]; return m
SUN=np.array([math.cos(rd(163))*.985,math.sin(rd(163))*.985,.185]); SUN/=np.linalg.norm(SUN); BASE9=np.array([.285,.360,.480]); GLOW9=np.array([1.10,.66,.34])
def hs_(x,y): x,y=np.asarray(x,float),np.asarray(y,float); w=WIND[:2]/np.linalg.norm(WIND[:2]); a=x*w[0]+y*w[1]; b=-x*w[1]+y*w[0]; p=np.stack([a*.33,b,0*a],-1); q=np.stack([a*.5,b,0*a+3],-1); return .215+.16*n3(np.stack([a*.6,b,0*a],-1),11.,50)*.6+.045*n3(p,1.5,51)+.022*n3(q,.55,52)+.006*n3(q,.16,53)
def snowm(N,L,b): n=N_(N,L); P=n('TexCoord').outputs['Object']; L.new(n.ramp(n.noise(P,1.3,6,.6),[(.3,(.66,.74,.86)),(.7,(.84,.88,.94))]),b.inputs['Base Color']); b.inputs['Roughness'].default_value=.52; b.inputs['Subsurface Weight'].default_value=.35; b.inputs['Subsurface Radius'].default_value=(.05,.07,.10); b.inputs['Specular IOR Level'].default_value=.35; L.new(n('Bump',i={'Strength':.5,'Distance':.010,'Height':n.noise(P,38,7,.7)}).outputs[0],b.inputs['Normal'])
CAM=np.array([9.2,-5.3])
def herd9(M,hi=1.):
    G=lambda g:max(int(g*hi),200); return [Mammoth((-1.6,-.1,0),-3,.10,M,guides=G(6400),kids=13,rad=.000125,seed=1),Mammoth((-6.3,-1.0,0),2,.62,M,guides=G(1500),kids=11,rad=.00022,seed=2,scale=.52),Mammoth((-15.4,.4,0),-1,.40,M,guides=G(1700),kids=11,rad=.00026,seed=3,scale=.97),Mammoth((-7.6,14.2,0),4,.83,M,guides=G(1000),kids=10,rad=.00036,seed=4,scale=1.04),Mammoth((-18.2,17.4,0),0,.22,M,guides=G(800),kids=10,rad=.00042,seed=5,scale=.93)]
def build9(w,h,spp,threads=4,hi=1.):
    s=reset(w,h,spp,threads,4); batch.aov_setup(); n=680; g=np.linspace(-1,1,n); g=np.sign(g)*np.abs(g)**2.9; X,Y=np.meshgrid(4+170*g,-1+170*g); Z=hs_(X,Y); i=np.arange(n*n).reshape(n,n); qmesh('snow',np.stack([X,Y,Z],-1).reshape(-1,3),np.stack([i[:-1,:-1],i[:-1,1:],i[1:,1:],i[1:,:-1]],-1).reshape(-1,4),None,nodemat('snow',snowm)); M=mats(); H=herd9(M,hi); world((.50,.60,.76),1.05); sun(SUN,7.5,(1,.66,.40),.035); c=cam((*CAM,1.3),(0,0,2),50,fstop=2.8,focus=9.); passes()
    def pose(t):
        for m in H: m.set(t)
        k=float(sm(-2.,7.,t)); p=V((CAM[0]-.5*k,CAM[1]-.35*k,1.12+.22*k)); x=-1.6+SPEED*t; a=V((x+1.35,-.05,2.06)); f=V((x+2.1,-.3,2.5)); sh=.004*math.sin(7.3*t)+.003*math.sin(11.1*t+1); c.location=p; a=a+V((sh*2,0,sh*1.4)); c.rotation_euler=(a-p).to_track_quat('-Z','Y').to_euler(); c.data.lens=37+3*k; c.data.dof.focus_distance=float((f-p).length)
    return s,c,pose,H
if __name__=='__main__' and sys.argv[1] in ('test','go'):
    w,h=(int(q) for q in sys.argv[2].split('x')); spp=int(sys.argv[3]); t0=time.time(); s,c,pose,H=build9(w,h,spp,hi=float(os.environ.get('HI','1'))); print('build',round(time.time()-t0,1),'strands',[len(m.P) for m in H],flush=True)
    if sys.argv[1]=='go': s.render.threads=int(sys.argv[6]); batch.go(os.environ.get('NAME','s09'),pose,int(sys.argv[4]),int(sys.argv[5]),[q for m in H for q in m.movers()])
    else:
        for t in [float(q) for q in sys.argv[4].split(',')]:
            t0=time.time(); pose(t); t1=time.time(); s.render.filepath=D+f'dino/m_{t}.exr'; bpy.ops.render.render(write_still=True); json.dump(dict(t=t,mw=batch.cmat(),lens=c.data.lens,sensor=c.data.sensor_width,w=w,h=h),open(D+f'dino/m_{t}.json','w')); print(t,'pose',round(t1-t0,1),'render',round(time.time()-t1,1),flush=True)
if __name__=='__main__' and sys.argv[1]=='look':
    w,h=(int(q) for q in sys.argv[2].split('x')); s=reset(w,h,int(sys.argv[3]),int(sys.argv[4]) if len(sys.argv)>4 else 3,4); batch.aov_setup(); t0=time.time(); M=mats(); m=Mammoth((0,0,0),0,0.,M,guides=int(os.environ.get('G','5200'))); print('built',round(time.time()-t0,1),'verts',len(m.v),'strands',len(m.P),flush=True)
    world((.55,.65,.8),.8); sun((.45,-.6,.5),4,(1,.9,.75)); gm=nodemat('g',lambda N,L,b:setattr(b.inputs['Base Color'],'default_value',(.75,.78,.82,1))); qmesh('g',np.array([[-40,-40,0],[40,-40,0],[40,40,0],[-40,40,0]],float),np.array([[0,1,2,3]]),None,gm); c=cam((0,0,0),(1,0,0),50); ims=[]
    for t,(a,b_,l) in zip((.3,.9,1.6),(((.6,-13,1.9),(.6,0,1.9),45),((9.5,-7.5,1.5),(1.2,0,1.95),50),((5.8,-3.0,2.0),(2.0,0,2.35),45))):
        t0=time.time(); m.set(t); o=np.array([SPEED*t,0,0]); c.location=tuple(np.array(a)+o); c.rotation_euler=(V(tuple(np.array(b_)+o))-V(tuple(np.array(a)+o))).to_track_quat('-Z','Y').to_euler(); c.data.lens=l; ims.append(tone(render(D+'dino/v.exr'),.9)); print(round(time.time()-t0,1),'s',flush=True)
    save(np.concatenate(ims,1),D+'chk/mam.png')
