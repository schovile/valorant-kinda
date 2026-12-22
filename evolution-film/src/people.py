"""Blender side of the early humans: skin, eyes, hair, garments."""
from cyc import *
import human as H, math, sys, time
from scipy.spatial import cKDTree
from forest import nodemat
sm=H.sm
def attr(me,n,a,t='FLOAT'):
    x=me.attributes.get(n) or me.attributes.new(n,t,'POINT'); x.data.foreach_set('vector' if t=='FLOAT_VECTOR' else 'value',np.asarray(a,'f4').ravel())
def qmesh(name,v,F,uv=None,mat=None,at={}):
    me=bpy.data.meshes.new(name); n=len(F); me.vertices.add(len(v)); me.vertices.foreach_set('co',v.astype('f4').ravel()); me.loops.add(4*n); me.loops.foreach_set('vertex_index',F.astype('i4').ravel()); me.polygons.add(n); me.polygons.foreach_set('loop_start',np.arange(0,4*n,4,dtype='i4')); me.polygons.foreach_set('use_smooth',np.ones(n,bool)); me.update(calc_edges=True)
    if uv is not None: u=me.uv_layers.new(name='UV'); u.data.foreach_set('uv',uv.astype('f4').ravel())
    for k,a in at.items(): attr(me,k,a,'FLOAT_VECTOR' if a.ndim==2 else 'FLOAT')
    if mat: me.materials.append(mat)
    return link(bpy.data.objects.new(name,me))
class N_:
    """tiny node helper"""
    def __init__(s,N,L): s.N,s.L=N,L
    def __call__(s,t,**k):
        n=s.N.new('ShaderNode'+t)
        for a,v in k.items():
            if a=='i':
                for q,w in v.items():
                    if isinstance(w,bpy.types.NodeSocket): s.L.new(w,n.inputs[q])
                    else: n.inputs[q].default_value=w
            else: setattr(n,a,v)
        return n
    def math(s,op,a,b=0.,c=0.,clamp=False): n=s('Math',operation=op,use_clamp=clamp,i={0:a,1:b,2:c}); return n.outputs[0]
    def ramp(s,x,pts):
        n=s('ValToRGB',i={0:x}); e=n.color_ramp.elements; e[0].position,e[0].color=pts[0][0],(*pts[0][1],1); e[1].position,e[1].color=pts[-1][0],(*pts[-1][1],1)
        for p,c in pts[1:-1]: e.new(p).color=(*c,1)
        return n.outputs[0]
    def mix(s,f,a,b,mode='MIX'):
        n=s('Mix',data_type='RGBA',blend_type=mode); q=lambda x:(*x,1) if isinstance(x,tuple) and len(x)==3 else x
        for k,v in ((0,f),(6,q(a)),(7,q(b))):
            if isinstance(v,bpy.types.NodeSocket): s.L.new(v,n.inputs[k])
            else: n.inputs[k].default_value=v
        return n.outputs[2]
    def rng(s,x,a,b,c=0.,d=1.): return s('MapRange',i={0:x,1:a,2:b,3:c,4:d}).outputs[0]
    def noise(s,v,sc,det=4,r=.55,out=0): return s('TexNoise',i={'Vector':v,'Scale':sc,'Detail':det,'Roughness':r}).outputs[out]
def skinmat(tone_=(.155,.078,.044),dirt=.5,sweat=.25,name='skin'):
    def f(N,L,b):
        n=N_(N,L); P=n('Attribute',attribute_name='rest').outputs['Vector']; A=lambda k:n('Attribute',attribute_name=k).outputs['Fac']; t=np.array(tone_); lo=tuple(t*.62*np.array([1,.94,.90])); hi=tuple(t*1.35)
        c=n.ramp(n.noise(P,34,6,.6),[(.30,lo),(.52,tuple(t)),(.74,hi)]); c=n.mix(n.rng(n.noise(P,210,3),.56,.70,0,.42),c,tuple(t*.45)); c=n.mix(n.math('MULTIPLY',A('red'),.55),c,(t[0]*1.55,t[1]*.98,t[2]*.92)); fa=A('face'); po=A('pore'); mul=lambda a,b_:n.math('MULTIPLY',a,b_); sp1=n('TexVoronoi',feature='F1',i={'Vector':n('VectorMath',operation='ADD',i={0:P,1:n('VectorMath',operation='SCALE',i={0:n.noise(P,520,2,.5,1),'Scale':.0011}).outputs[0]}).outputs[0],'Scale':165.}); hue=n('SeparateColor',i={0:sp1.outputs['Color']}).outputs; spot=mul(n.rng(n.math('ADD',sp1.outputs[0],n.math('MULTIPLY',hue[1],.22)),.52,.24),n.rng(hue[0],.60,.80)); c=n.mix(mul(mul(spot,fa),.55),c,tuple(t*.40)); c=n.mix(mul(n.rng(n.noise(P,88,6,.72),.50,.68),mul(fa,.42)),c,(t[0]*.60,t[1]*.52,t[2]*.50)); c=n.mix(mul(n.rng(n.noise(P,61,6,.7),.53,.70),mul(fa,.34)),c,(t[0]*1.75,t[1]*1.45,t[2]*1.35)); pv=n('TexVoronoi',feature='F1',i={'Vector':n('VectorMath',operation='ADD',i={0:P,1:n('VectorMath',operation='SCALE',i={0:n.noise(P,900,2,.5,1),'Scale':.0007}).outputs[0]}).outputs[0],'Scale':1020.}); pr=n('SeparateColor',i={0:pv.outputs['Color']}).outputs[0]; pit=n.math('MULTIPLY',n.rng(n.math('ADD',pv.outputs[0],n.math('MULTIPLY',pr,.20)),.36,.12),n.math('ADD',mul(po,.85),mul(fa,.15))); c=n.mix(mul(pit,.36),c,tuple(t*.34)); lipn=n.noise(P,300,4,.6); c=n.mix(mul(A('lip'),.88),c,n.ramp(lipn,[(.34,(.060,.022,.018)),(.56,(.098,.038,.031)),(.72,(.165,.085,.068))])); c=n.mix(mul(A('rim'),.75),c,(.25,.085,.062)); c=n.mix(n.math('MULTIPLY',A('dark'),.60),c,tuple(t*.42)); c=n.mix(n.math('MULTIPLY',A('pal'),.78),c,n.ramp(n.noise(P,90,5,.6),[(.35,(t[0]*1.75,t[1]*1.75,t[2]*1.85)),(.65,(min(t[0]*2.5,.6),t[1]*2.6,t[2]*2.8))])); c=n.mix(n.math('MULTIPLY',A('vein'),.38),c,(t[0]*.55,t[1]*.72,t[2]*1.05)); js=A('js'); y_=n.math('ADD',js,n.math('MULTIPLY',n.math('SUBTRACT',n.noise(P,330,3,.6),.5),.0021)); fo=n.math('POWER',n.math('ABSOLUTE',n.math('SINE',n.math('MULTIPLY',y_,math.pi/.00185))),.55); fo=n.math('MULTIPLY',n.math('SUBTRACT',fo,1.),A('jd')); pc=n.math('MULTIPLY',n.math('SUBTRACT',n.rng(n.math('ABSOLUTE',n.math('SUBTRACT',n.math('ABSOLUTE',y_),.0012)),.0001,.0010),1.),A('jp')); fold=n.math('ADD',fo,pc); c=n.mix(n.math('MULTIPLY',fold,-.80,clamp=True),c,tuple(t*.22))
        d=n.rng(n.math('ADD',n.noise(P,19,8,.72),n.math('MULTIPLY',A('cav'),.35)),.50,.72,0,dirt); c=n.mix(d,c,(.030,.021,.015)); a=n.rng(n.noise(P,47,7,.75),.60,.74,0,.30*dirt); c=n.mix(a,c,(.20,.165,.13)); soot=mul(n.rng(n.math('ADD',n.noise(P,27,9,.74),mul(A('cav'),.22)),.535,.665),mul(fa,.62)); c=n.mix(soot,c,(.018,.013,.010)); nl=A('nail'); c=n.mix(nl,c,n.mix(n.rng(nl,.55,.95),(.035,.022,.015),n.ramp(n.noise(P,300,4),[(.3,(.20,.115,.080)),(.7,(.33,.22,.165))]))); L.new(c,b.inputs['Base Color'])
        v=n('TexVoronoi',feature='SMOOTH_F1',i={'Vector':P,'Scale':760.,'Smoothness':.55}).outputs[0]; v2=n('TexVoronoi',feature='DISTANCE_TO_EDGE',i={'Vector':P,'Scale':430.}).outputs[0]; b1=n('Bump',i={'Strength':n.rng(fa,0,1,.75,.30),'Distance':.00030,'Height':v}); b2=n('Bump',i={'Strength':n.rng(fa,0,1,.50,.13),'Distance':.00026,'Height':n.math('POWER',v2,.4),'Normal':b1.outputs[0]}); hdm=A('hd'); b3=n('Bump',i={'Strength':n.rng(hdm,0,1,.55,.26),'Distance':.0011,'Height':n.noise(P,150,5,.64),'Normal':b2.outputs[0]}); b4=n('Bump',i={'Strength':n.rng(hdm,0,1,.30,.16),'Distance':.00050,'Height':n.noise(P,420,4,.60),'Normal':b3.outputs[0]}); b5=n('Bump',i={'Strength':1.,'Distance':.00062,'Height':fold,'Normal':b4.outputs[0]}); b6=n('Bump',i={'Strength':1.,'Distance':.00034,'Height':mul(pit,-1.),'Normal':b5.outputs[0]}); X_=n('SeparateXYZ',i={0:P}).outputs[0]; crs=n.math('POWER',n.math('ABSOLUTE',n.math('SINE',n.math('ADD',mul(X_,math.pi/.00150),mul(n.noise(P,230,4,.65),13.)))),.5); b7=n('Bump',i={'Strength':1.,'Distance':.00034,'Height':mul(mul(crs,n.rng(n.noise(P,130,3,.6),.38,.62,.15,1.)),A('lip')),'Normal':b6.outputs[0]}); fl=n('TexVoronoi',feature='DISTANCE_TO_EDGE',i={'Vector':n('VectorMath',operation='MULTIPLY',i={0:P,1:(1.,1.,.62)}).outputs[0],'Scale':900.}).outputs[0]; b8=n('Bump',i={'Strength':1.,'Distance':.00011,'Height':mul(n.math('POWER',fl,.5),fa),'Normal':b7.outputs[0]}); L.new(b8.outputs[0],b.inputs['Normal'])
        ro=n.rng(n.noise(P,60,5),.3,.7,.40,.62); ro=n.math('SUBTRACT',ro,n.math('MULTIPLY',A('oil'),.10)); ro=n.math('ADD',ro,n.math('MULTIPLY',d,.22)); ro=n.math('SUBTRACT',ro,n.math('MULTIPLY',nl,.16)); ro=n.math('ADD',ro,mul(pit,.20)); ro=n.math('ADD',ro,mul(soot,.18)); ro=n.math('SUBTRACT',ro,mul(A('rim'),.24)); ro=n.math('ADD',ro,mul(mul(fa,.16),n.math('SUBTRACT',n.noise(P,240,4,.65),.5))); L.new(ro,b.inputs['Roughness']); b.inputs['Specular IOR Level'].default_value=.42; b.inputs['Subsurface Weight'].default_value=.30; b.inputs['Subsurface Radius'].default_value=(1.,.34,.16); L.new(n.rng(fa,0,1,.0030,.0019),b.inputs['Subsurface Scale']); b.inputs['Coat Weight'].default_value=sweat*.35; b.inputs['Coat Roughness'].default_value=.22; b.inputs['Coat IOR'].default_value=1.36
    return nodemat(name,f)
def hairmat(col=(.012,.008,.006),name='hair',rough=.38,tip=None):
    def f(N,L,b):
        n=N_(N,L); h=N.new('ShaderNodeBsdfHairPrincipled'); h.parametrization='COLOR'; inf=n('HairInfo'); c=n.mix(n.math('POWER',inf.outputs['Random'],2.),(*col,),tuple(np.array(col)*2.6+np.array([.006,.003,.001]))); c=n.mix(n.math('MULTIPLY',inf.outputs['Intercept'],.6),c,tip or tuple(np.array(col)*2.2)); lk=n('Attribute',attribute_name='lock').outputs['Fac']; c=n('VectorMath',operation='SCALE',i={0:c,'Scale':n.math('ADD',n.math('MULTIPLY',n.math('POWER',lk,2.2),2.6),.42)}).outputs[0]; L.new(c,h.inputs['Color']); h.inputs['Roughness'].default_value=rough; h.inputs['Radial Roughness'].default_value=.45; h.inputs['Random Roughness'].default_value=.25; L.new(h.outputs[0],[q for q in N if q.type=='OUTPUT_MATERIAL'][0].inputs[0])
    return nodemat(name,f)
def curves(name,P,R,mat):
    """P [k,m,3], R [k,m]"""
    k,m=P.shape[:2]; h=bpy.data.hair_curves.new(name); h.add_curves([m]*k); kd=getattr(grow,'k',0)
    if kd and k%kd==0: la=h.attributes.new('lock','FLOAT','CURVE'); la.data.foreach_set('value',np.repeat(np.random.default_rng(k).random(k//kd),kd).astype('f4'))
    grow.k=0;  h.points.foreach_set('position',P.astype('f4').ravel()); a=h.attributes.get('radius') or h.attributes.new('radius','FLOAT','POINT'); a.data.foreach_set('value',R.astype('f4').ravel()); h.materials.append(mat); return link(bpy.data.objects.new(name,h))
def segd(p,a,b):
    a,b=np.array(a,float),np.array(b,float); u=np.clip(((p-a)@(b-a))/((b-a)@(b-a)),0,1); return np.linalg.norm(p-a-u[:,None]*(b-a),axis=1),u
class Head:
    """fine head mesh with wrinkles, following the coarse body"""
    def __init__(s,b,levels=3,zmin=1.50,wr=1.,seed=1):
        s.b=b; V,F,T,UV=H.base(); v=b.v; keep=(F<13380).all(1)&(v[F].mean(1)[:,2]>zmin)&(np.abs(v[F].mean(1)[:,0])<.115); s.sd=H.Subd(F[keep],T[keep],UV,len(V),levels); s.rest=s.sd(v); s.mask(wr,seed)
    def diff(s,n): d=H.toz(H.target(n)); return np.linalg.norm(s.sd(d),axis=1)
    def mask(s,wr,seed):
        p=s.rest; n=H.normals(p,s.sd.F); x,y,z=p.T; ax=np.abs(x); g=lambda d,w:np.exp(-(d/w)**2); r=np.random.default_rng(seed); lm=np.maximum(s.diff('mouth/mouth-upperlip-volume-incr'),s.diff('mouth/mouth-lowerlip-volume-incr')); s.lip=sm(.0012,.0034,lm); ear=np.maximum(s.diff('ears/l-ear-scale-incr'),s.diff('ears/r-ear-scale-incr')); s.ear=sm(.0004,.002,ear); e=np.array([s.b.head['eye.L'],s.b.head['eye.R']]); s.eye=e; ez=e[0,2]; ex=e[0,0]; mz=p[s.lip>.6][:,2].mean(); my=p[s.lip>.6][:,1].min(); s.mz=mz; s.my=my; nz_=(ez*.42+mz*.58)
        d=np.zeros(len(p)); wav=lambda f,a:a*np.sin(x*f+r.uniform(0,6))+a*.6*np.sin(x*f*2.3+r.uniform(0,6)); fm=sm(.060,.030,ax)*sm(ez+.026,ez+.036,z)*sm(-.05,-.085,y)
        for i,(h,dp) in enumerate(((.0330,.75),(.0385,.28),(.0440,1.),(.0500,.30),(.0565,.9),(.0615,.25),(.0690,.62),(.0760,.35))): dd=z-(ez+h+wav(37,.0017)+wav(83,.0007)-.03*np.maximum(ax-.018,0)-.0016*np.sin(x*21+r.uniform(0,6))); br_=np.sin(x*r.uniform(55,85)+r.uniform(0,6))+.7*np.sin(x*r.uniform(110,170)+r.uniform(0,6)); k_=dp*(.22+.78*sm(-.75,.55,br_)); d-=fm*g(dd,.00085+.0003*dp)*.00088*k_; d+=fm*g(np.abs(dd)-.0027,.0017)*.00020*k_
        for sg in (1,-1):
            dd,u=segd(p,(sg*.0060,my*0-.128,ez+.012),(sg*.0085,-.128,ez+.034)); d2=np.hypot(x-sg*(.0060+.0025*sm(ez+.012,ez+.034,z)),np.maximum(np.abs(z-ez-.022)-.010,0)); d-=g(d2,.0014)*.00062*(y<-.09)*(.6+.4*np.sin(z*330+sg))
            cx,cz=sg*(ex+.0205),ez-.001; rr=np.hypot((x-cx),(z-cz)); an=np.degrees(np.arctan2(z-cz,(x-cx)*sg)); cf=np.zeros(len(p))
            for a0 in (-42,-24,-8,9,26,43): cf+=np.exp(-(((an-a0-5*np.sin(rr*260+a0))*np.pi/180*rr)/.00085)**2)*r.uniform(.6,1.)
            d-=cf*sm(.003,.007,rr)*sm(.032,.014,rr)*(y<-.03)*.00060
            for k,(rad,dep) in enumerate(((.0165,.00050),(.0205,.00040),(.0252,.00022))): q=np.hypot((x-sg*ex)*.86,z-ez); d-=g(q-rad-.0006*np.sin(x*300)-.0009*np.sin(x*113+k*2+sg),.0009)*dep*(.55+.45*np.sin(x*190+k*1.7+sg))*sm(ez-.002,ez-.012,z)*sm(.026,.018,np.abs(x-sg*ex))*(y<-.07)
        lc=np.zeros(len(p))
        for i in range(17): xx=(i-8)*.0030+r.uniform(-.0008,.0008); lc+=g(x-xx-.0012*np.sin((z-mz)*400+i),.00055)
        d-=s.lip*np.minimum(lc,1)*.00020; d*=wr
        d+=np.interp(z,[ez-.09,ez,ez+.08],[1,1,1])*0; s.disp=n*d[:,None]; s.n=n; cav=np.clip(-d/.0009,0,1); hot=g(np.hypot(x,z-(ez-.034)),.017)*(y<my+.012)+.75*(g(np.hypot(ax-.040,z-(ez-.034)),.019))*(y<-.06)+.5*s.ear; dk=g(np.hypot(ax-ex,(z-ez)*1.15),.021)*(y<-.06)*(1-0); oil=g(np.hypot(x*.7,z-ez-.045),.03)+g(np.hypot(x,z-ez+.03),.018); from lashes import rim_points; rd,_=cKDTree(rim_points(s.b)).query(p); ckp=g(np.hypot((ax-.034)*.9,z-(ez-.030)),.020)*(y<-.06); por=np.clip(1.15*g(np.hypot(x,z-(ez-.036)),.020)*(y<my+.02)+.85*ckp+.55*sm(ez+.022,ez+.034,z)*sm(.06,.03,ax)*(y<-.07)+.22,0,1)*(1-s.lip); s.at=dict(red=np.clip(hot,0,1),lip=s.lip,dark=np.clip(dk,0,1),cav=cav,oil=np.clip(oil,0,1),face=np.ones(len(p)),pore=por,rim=np.exp(-(rd/.00125)**2))
        # hair regions on the rest head
        hl=np.interp(y,[-.170,-.120,-.095,-.070,-.045,-.015,.03,.08],[ez+.094,ez+.086,ez+.070,ez+.040,ez+.012,ez-.010,ez-.060,ez-.085]); s.scalp=(z>hl+.004*np.sin(x*150)+.003*np.sin(x*331+1))&(s.ear<.05)&(y>-.2)
        nb=ez-.047; up=np.interp(ax,[0,.018,.030,.050,.075],[nb,nb-.001,nb-.012,ez-.030,ez+.002]); s.beard=(z<up)&(z>ez-.150)&(s.lip<.15)&(y<-.028)&(s.ear<.05)&~((ax<.010)&(z>mz+.004)&(z<nb)&(y>my+.006)); s.nb=nb; s.stub=(z>up-.002)&(z<up+.013*np.clip(r.random(len(p))+.15,0,1))&(z>ez-.150)&(s.lip<.1)&(y<-.028)&(s.ear<.05)&(ax>.014)
        kx=[.009,.018,.029,.040,.050,.060]; by=ez+np.interp(ax,kx,[.0140,.0160,.0172,.0165,.0132,.0080]); s.brow=(np.abs(z-by)<np.interp(ax,kx,[.0042,.0056,.0054,.0045,.0033,.0012]))&(ax>.0092)&(ax<.0585)&(y<-.05)
    def verts(s,full=None):
        """posed fine vertices from posed coarse ones"""
        c=s.b.posed() if full is None else full; v=s.sd(c); 
        if not hasattr(s,'R0'): s.R0=None
        n=H.normals(v,s.sd.F); return v+n*(s.disp*s.n).sum(1)[:,None],n
def sample(v,F,mask,n,rng):
    f=np.where(mask[F].all(1))[0]; a=np.linalg.norm(np.cross(v[F[f,2]]-v[F[f,0]],v[F[f,3]]-v[F[f,1]]),axis=1); f=f[rng.choice(len(f),n,p=a/a.sum())]; u,w=rng.random((2,n)); q=np.stack([(1-u)*(1-w),u*(1-w),u*w,(1-u)*w],1); return f,q
def grow(v,n,F,mask,ng,kids,length,rng,comb,grav=.55,lift=.35,curl=(.0025,.010),wild=.35,seg=22,spread=.0045,taper=.7,rad=.000045,clear=.0015,frizz=.0006,lenfn=None,tree=None,cl=None,fly=0.,vol=.010,jit=.22):
    """clumped strands: guides fall under gravity and stay outside the skin, children wind round them"""
    f,q=sample(v,F,mask,ng,rng); r0=(v[F[f]]*q[...,None]).sum(1); nn=(n[F[f]]*q[...,None]).sum(1); nn/=np.linalg.norm(nn,axis=1)[:,None]; L=length[0]+(length[1]-length[0])*rng.beta(2,2,ng); L*=lenfn(r0) if lenfn else 1; tree=tree or cKDTree(v[::3]); tv,tn=cl if cl is not None else (v[::3],n[::3]); ds=L/(seg-1); p=r0.copy(); c=comb(r0,nn); d=nn*lift+c*(1-lift)+rng.normal(0,jit,(ng,3)); d/=np.linalg.norm(d,axis=1)[:,None]; G=[p.copy()]; w=rng.normal(0,1,(ng,3)); w2=rng.normal(0,1,(ng,3)); fr=rng.uniform(5,16,ng); ph=rng.uniform(0,6.28,ng)
    for i in range(1,seg):
        s=i/seg; d=d+np.array([0,0,-1.])*grav*(.35+s)*(ds/.01)[:,None]*.30+c*.05+wild*(w*np.sin(fr*s*3+ph)[:,None]+w2*np.cos(fr*s*2+ph)[:,None])*.22; d/=np.linalg.norm(d,axis=1)[:,None]; p=p+d*ds[:,None]; dist,k=tree.query(p); h=((p-tv[k])*tn[k]).sum(1); push=np.clip(clear+vol*min(s*3,1)*rng.uniform(.3,1,ng)-h,0,.02)*(dist<.03); p=p+tn[k]*push[:,None]; d=d+tn[k]*(push/np.maximum(ds,1e-6))[:,None]*.5; d/=np.linalg.norm(d,axis=1)[:,None]; G.append(p.copy())
    G=np.stack(G,1); T=np.gradient(G,axis=1); T/=np.linalg.norm(T,axis=2,keepdims=True); ref=nn[:,None]+.001; A=np.cross(T,np.broadcast_to(ref,T.shape)); A/=np.linalg.norm(A,axis=2,keepdims=True)+1e-9; B=np.cross(T,A); s=np.linspace(0,1,seg); o=rng.normal(0,spread,(ng,kids,2)); fl=(rng.random((ng,kids))<fly)[...,None]; o=np.where(fl,o*2.4,o); grow.k=kids; cr=rng.uniform(.5,1.3,(ng,kids))*curl[0]; pit=rng.uniform(.8,1.25,(ng,kids))*curl[1]; fz=rng.uniform(0,6.28,(ng,kids)); l=rng.uniform(.72,1.05,(ng,kids)); S_=s[None,None]*l[...,None]
    i0=np.clip((S_*(seg-1)).astype(int),0,seg-2); w=S_*(seg-1)-i0; gi=np.arange(ng)[:,None,None]; lerp=lambda X:X[gi,i0]*(1-w[...,None])+X[gi,i0+1]*w[...,None]; P=lerp(G); a_=lerp(A); b_=lerp(B); an=fz[...,None]+6.283*S_*(L[:,None]/pit)[...,None]*np.where(rng.random((ng,kids))<.5,1,-1)[...,None]; am=cr[...,None]*np.minimum(S_*6,1)*(1-.35*S_); k=1-taper*np.where(fl,.25,1.)*S_**.8; P=P+a_*(o[...,:1]*k+am*np.cos(an))[...,None]+b_*(o[...,1:]*k+am*np.sin(an))[...,None]; P+=np.cumsum(rng.normal(0,1,P.shape),2)*frizz*np.minimum(S_*4,1)[...,None]; P=P.reshape(-1,seg,3); R=rad*(1-.75*s**2.5)[None]*rng.uniform(.75,1.25,(len(P),1)); return P,np.broadcast_to(R,P.shape[:2]).copy()
def eye_mats():
    def ball(N,L,b):
        n=N_(N,L); P=n('Attribute',attribute_name='eyel').outputs['Vector']; sp=n('SeparateXYZ',i={0:P}); x,y,z=sp.outputs; r=n.math('SQRT',n.math('ADD',n.math('MULTIPLY',x,x),n.math('MULTIPLY',z,z))); an=n.math('ARCTAN2',z,x); cv=n('CombineXYZ',i={0:n.math('MULTIPLY',n.math('COSINE',an),3.),1:n.math('MULTIPLY',n.math('SINE',an),3.),2:n.math('MULTIPLY',r,1.6)}).outputs[0]; fib=n.noise(cv,6.5,5,.7); iris=n.ramp(n.math('ADD',fib,n.math('MULTIPLY',n.rng(r,.16,.46),-.18)),[(.25,(.012,.005,.002)),(.48,(.085,.034,.010)),(.68,(.24,.115,.035))]); iris=n.mix(n.rng(r,.40,.475),iris,(.006,.004,.003)); iris=n.mix(n.rng(r,.165,.150),iris,(.0004,.0004,.0004)); ve=n('TexVoronoi',feature='DISTANCE_TO_EDGE',i={'Vector':n('VectorMath',operation='ADD',i={0:P,1:n.noise(P,4.5,4,.6,1)}).outputs[0],'Scale':2.6}).outputs[0]
        sc=n.ramp(n.noise(P,2.2,4),[(.3,(.165,.125,.092)),(.7,(.225,.185,.142))]); sc=n.mix(n.math('MULTIPLY',n.rng(ve,.050,.0,0,.85),n.rng(r,.50,.90)),sc,(.42,.10,.06)); sc=n.mix(n.rng(r,.72,1.02,0,.80),sc,(.26,.115,.080)); c=n.mix(n.rng(r,.452,.522),iris,sc); L.new(c,b.inputs['Base Color']); b.inputs['Roughness'].default_value=.32; b.inputs['Subsurface Weight'].default_value=.12; b.inputs['Subsurface Scale'].default_value=.002; b.inputs['Specular IOR Level'].default_value=.3
    def wet(N,L,b):
        n=N_(N,L); gl=n('BsdfAnisotropic',i={'Roughness':.035}); tr=n('BsdfTransparent'); lp=n('LightPath'); fr=n('Fresnel',i={'IOR':1.376}).outputs[0]; f=n.math('MULTIPLY',n.math('MINIMUM',fr,.22),n.math('SUBTRACT',1.,n.math('MAXIMUM',lp.outputs['Is Shadow Ray'],lp.outputs['Is Diffuse Ray']))); m=n('MixShader',i={0:n.math('MULTIPLY',f,.9),1:tr.outputs[0],2:gl.outputs[0]}); L.new(m.outputs[0],[q for q in N if q.type=='OUTPUT_MATERIAL'][0].inputs[0])
    return nodemat('eyeball',ball),nodemat('cornea',wet)
def eye_geo(nr=64,na=96):
    """local units: eyeball radius 1, looking towards -y"""
    t=np.linspace(0,np.pi,nr); a=np.linspace(0,2*np.pi,na,endpoint=False); T,A=np.meshgrid(t,a,indexing='ij'); q=np.arange(nr*na).reshape(nr,na); F=np.stack([q[:-1],np.roll(q,-1,1)[:-1],np.roll(q,-1,1)[1:],q[1:]],-1).reshape(-1,4); s=np.sin(T); lim=.49; y=-np.cos(T); y=np.where((s<lim)&(T<1.5),-math.sqrt(1-lim**2)+.10*(1-(s/lim)**2)*1.0-.0,y); ball=np.stack([s*np.cos(A),y,s*np.sin(A)],-1).reshape(-1,3); R=1.012+.0*T; yb=-np.cos(T)*R; bulge=.135*np.clip(1-(s/.60)**2,0,1)**1.35*(T<1.5); wet=np.stack([s*np.cos(A)*R,yb-bulge,s*np.sin(A)*R],-1).reshape(-1,3); return ball,wet,F
class Eyes:
    def __init__(s,b,mats,scale=1.0):
        s.b=b; s.g=eye_geo(); s.o=[]; s.sc=scale
        for n,g in (('L','helper-l-eye'),('R','helper-r-eye')):
            q=b.v[b.grp[g]]; c=(q.max(0)+q.min(0))/2; r=(q.max(0)-q.min(0))[[0,2]].mean()/2; s.o.append((n,c,r,qmesh('eye'+n,s.g[0]*r,s.g[2],None,mats[0],dict(eyel=s.g[0])),qmesh('wet'+n,s.g[1]*r,s.g[2],None,mats[1])))
        print('eye radius',round(s.o[0][2],4),'centre',s.o[0][1].round(4))
    def set(s,look=None,yaw=0,pitch=0):
        """follow the head, looking at a world point or along yaw/pitch of the head"""
        Rh,th=s.b.G['head']
        for n,c,r,o,w in s.o:
            C=Rh@c+th
            if look is not None: d=np.array(look,float)-C; d/=np.linalg.norm(d); u=Rh@np.array([0,0,1.]); X=np.cross(-d,u)*-1; X/=np.linalg.norm(X); Z=np.cross(X,-d); R=np.stack([X,-d,Z],1)
            else: R=Rh@H.axisR([0,0,1],yaw)@H.axisR([1,0,0],pitch)
            for q,g in ((o,s.g[0]),(w,s.g[1])): q.data.vertices.foreach_set('co',((g*r*s.sc)@R.T+C).astype('f4').ravel()); q.data.update()
