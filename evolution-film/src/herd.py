"""Shot 8a - Triceratops herd at a misty lake, sauropods in the distance."""
from trex import *
from forest import *
import time, batch
SUN=np.array([.40,.86,.235]); SUN/=np.linalg.norm(SUN); BASE=np.array([.215,.285,.36]); GLOW=np.array([1.05,.70,.38]); FPS_=12
def shore(x): return .9*np.sin(x*.23+.4)+.5*np.sin(x*.61+2)
def land(x,y):
    s=y-shore(x); return -.55+.62*sm(-1.6,1.1,s)+.42*sm(1,9,s)+(.16*np.sin(x*.31+y*.22)+.22*np.sin(x*.11+1.2)*np.cos(y*.09))*sm(.6,6,s)+.02*np.sin(x*3.1+y*2.3)
def fogify(dens,sun_d):
    """reflected rays see the same haze the camera does"""
    for m in bpy.data.materials:
        if not m.node_tree or m.get('fog'): continue
        N,L=m.node_tree.nodes,m.node_tree.links; out=[n for n in N if n.type=='OUTPUT_MATERIAL']
        if not out or not out[0].inputs[0].links: continue
        out=out[0]; src=out.inputs[0].links[0].from_socket; lp=N.new('ShaderNodeLightPath'); g=N.new('ShaderNodeNewGeometry'); mu=N.new('ShaderNodeMath'); mu.operation='MULTIPLY'; mu.inputs[1].default_value=-dens; L.new(lp.outputs['Ray Length'],mu.inputs[0]); ex=N.new('ShaderNodeMath'); ex.operation='EXPONENT'; L.new(mu.outputs[0],ex.inputs[0]); su=N.new('ShaderNodeMath'); su.operation='SUBTRACT'; su.inputs[0].default_value=1; L.new(ex.outputs[0],su.inputs[1]); fa=N.new('ShaderNodeMath'); fa.operation='MULTIPLY'; L.new(su.outputs[0],fa.inputs[0]); L.new(lp.outputs['Is Glossy Ray'],fa.inputs[1])
        e=N.new('ShaderNodeEmission'); L.new(glowcol(N,L,g.outputs['Incoming'],sun_d,-1),e.inputs[0]); mx=N.new('ShaderNodeMixShader'); L.new(fa.outputs[0],mx.inputs[0]); L.new(src,mx.inputs[1]); L.new(e.outputs[0],mx.inputs[2]); L.new(mx.outputs[0],out.inputs[0]); m['fog']=1; m.cycles.emission_sampling='NONE'
def glowcol(N,L,vec,sun_d,sign):
    d=N.new('ShaderNodeVectorMath'); d.operation='DOT_PRODUCT'; L.new(vec,d.inputs[0]); d.inputs[1].default_value=tuple(np.array(sun_d)*sign); r=N.new('ShaderNodeValToRGB'); L.new(d.outputs['Value'],r.inputs[0]); cr=r.color_ramp; f=lambda m:BASE+GLOW*(.10+.42*m**3+.9*m**14); ps=[0,.5,.75,.88,.95,1.]; cr.elements[0].position=0; cr.elements[0].color=(*f(0),1); cr.elements[1].position=1; cr.elements[1].color=(*f(1),1)
    for p in ps[1:-1]: cr.elements.new(p).color=(*f(p),1)
    return r.outputs[0]
def lake():
    me=bpy.data.meshes.new('lake'); me.from_pydata([(-90,-30,0),(90,-30,0),(90,12,0),(-90,12,0)],[],[(0,1,2,3)]); o=link(bpy.data.objects.new('lake',me)); m=bpy.data.materials.new('water'); m.use_nodes=True; N,L=m.node_tree.nodes,m.node_tree.links; b=N['Principled BSDF']; b.inputs['Base Color'].default_value=(.012,.017,.014,1); b.inputs['Roughness'].default_value=.018; b.inputs['IOR'].default_value=1.333; b.inputs['Specular IOR Level'].default_value=.5
    tc=N.new('ShaderNodeTexCoord'); mp=N.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value=(.55,1.5,1); L.new(tc.outputs['Object'],mp.inputs[0]); n=N.new('ShaderNodeTexNoise'); n.noise_dimensions='4D'; n.inputs['Scale'].default_value=1.5; n.inputs['Detail'].default_value=3; L.new(mp.outputs[0],n.inputs['Vector']); bp=N.new('ShaderNodeBump'); bp.inputs['Strength'].default_value=.22; bp.inputs['Distance'].default_value=.035; L.new(n.outputs[0],bp.inputs['Height']); L.new(bp.outputs[0],b.inputs['Normal']); me.materials.append(m); o['w']=1; return o,n
class Trike:
    ST=[-6,-4.2,-3.0,-1.6,-.6,.4,1.2,1.9,2.6,5]
    base={}
    def __init__(s,loc,yaw,scale,seed,sub):
        if sub not in Trike.base:                      # smooth mesh baked once: the live modifier makes Cycles run out of memory with several animals
            o,co=load_dino('Dino_5',8.8); o.data.materials.clear(); m=bpy.data.materials.get('trike') or skin('trike',D+'dl/gso/Dino_5/texture.png',rough=.56,tint=(1.0,.86,.70),sat=.75,val=.95,micro=7.,wet=.0)
            if not Trike.base: batch.aov_material(m)
            o.data.materials.append(m)
            if sub: x=o.modifiers.new('s','SUBSURF'); x.levels=x.render_levels=sub; dg=bpy.context.evaluated_depsgraph_get(); dg.update(); me=bpy.data.meshes.new_from_object(o.evaluated_get(dg)); o.modifiers.clear()
            else: me=o.data
            v=np.empty(len(me.vertices)*3,'f4'); me.vertices.foreach_get('co',v); Trike.base[sub]=(me,v.reshape(-1,3).astype(float)); bpy.data.objects.remove(o); print('trike mesh',sub,len(me.polygons))
        me=Trike.base[sub][0].copy(); s.co=Trike.base[sub][1]; s.o=link(bpy.data.objects.new('tr',me)); s.sp=Spine(s.co,s.ST,([-6,-3,-1,1,2,6],[1.2,1.6,2.0,2.0,1.9,1.9]),-.6,(1.5,2.1),(-2.6,1.9)); s.loc=np.array([loc[0],loc[1],float(land(loc[0],loc[1]))+.02-.10*scale]); s.k=scale; a=math.radians(yaw); s.R=np.array([[math.cos(a),-math.sin(a),0],[math.sin(a),math.cos(a),0],[0,0,1]]); s.r=np.random.default_rng(seed); s.p=s.r.uniform(0,6.28,8); s.g=s.r.uniform(-1,1)
    def set(s,t):
        z=np.zeros(10); y,p,r=z.copy(),z.copy(),z.copy(); h=8*math.sin(.55*t+s.p[0])+3*math.sin(1.3*t+s.p[1]); n=5+7*s.g+5*math.sin(.42*t+s.p[2])+2.*math.sin(1.5*t+s.p[3]); y[6:]=np.array([.12,.5,1,1])*h; p[6:]=np.array([.12,.5,1,1])*n; r[6:]=np.array([.1,.4,1,1])*3*math.sin(.5*t+s.p[4]); tw=16*math.sin(1.05*t+s.p[5]); y[:4]=np.array([1,.75,.35,.08])*tw; p[:4]=np.array([1,.6,.2,0])*4*math.sin(.8*t+s.p[6])
        q=s.sp.pose(y,p,r); x=s.co[:,0]; b=np.exp(-((x-.1)/1.4)**2)*sm(1.0,1.9,s.co[:,2]); q[:,1]+=np.sign(s.co[:,1])*np.minimum(np.abs(s.co[:,1])*2,1)*b*.05*math.sin(2*math.pi*t/3.3+s.p[7]); q=(q*s.k)@s.R.T+s.loc; s.q=q; me=s.o.data; me.vertices.foreach_set('co',q.astype('f4').ravel()); me.update()
def tube(P,R,n=20):
    P=np.array(P,float); T=np.gradient(P,axis=0); T/=np.linalg.norm(T,axis=1)[:,None]; S=np.cross(T,[0,1.,0]); S/=np.linalg.norm(S,axis=1)[:,None]; B=np.cross(T,S); a=np.linspace(0,2*np.pi,n,endpoint=False); v=(P[:,None]+(S[:,None]*np.cos(a)[None,:,None]+B[:,None]*np.sin(a)[None,:,None]*.88)*np.array(R)[:,None,None]).reshape(-1,3); m=len(P); i=np.arange(m*n).reshape(m,n); f=np.stack([i[:-1],np.roll(i,-1,1)[:-1],np.roll(i,-1,1)[1:],i[1:]],-1).reshape(-1,4); return v,f.tolist()+[i[0][::-1].tolist(),i[-1].tolist()]
class Sauro:
    """long-necked giant, only ever seen as a shape in the mist"""
    def __init__(s,loc,yaw,scale,seed,mat):
        s.r=np.random.default_rng(seed); s.ph=s.r.uniform(0,6.28); s.loc=np.array([*loc,-.5]); s.k=scale; a=math.radians(yaw); s.Rm=np.array([[math.cos(a),-math.sin(a),0],[math.sin(a),math.cos(a),0],[0,0,1]]); v,f=s.geo(0); me=bpy.data.meshes.new('sa'); me.from_pydata(v.tolist(),[],f); me.materials.append(mat); s.o=link(bpy.data.objects.new('sa',me))
        for p in me.polygons: p.use_smooth=True
    def geo(s,t):
        from scipy.interpolate import PchipInterpolator as PI_
        w=math.sin(.33*t+s.ph); K=np.array([[-15,0,3.0+.3*w,.05],[-11,.6*w,3.5,.28],[-7,.35*w,4.3,.75],[-4,.1*w,5.1,1.45],[-1.4,0,5.5,2.05],[1.2,0,5.7,1.95],[3.2,0,6.4,1.25],[5.2,.15*w,8.2,.78],[7.2,.45*w,10.6+.1*w,.60],[9.0,.9*w,12.5+.25*w,.50],[10.4,1.3*w,13.3+.3*w,.45],[11.5,1.6*w,13.1+.3*w,.42],[12.4,1.8*w,12.7+.3*w,.24],[12.8,1.9*w,12.5+.3*w,.05]]); u=np.linspace(0,1,len(K)); g=np.linspace(0,1,64); C=np.stack([PI_(u,K[:,i])(g) for i in range(4)],-1); v,f=tube(C[:,:3],C[:,3]); V_=[v]; F_=list(f); n=len(v)
        for i,(x,y) in enumerate(((-3.0,1.0),(-3.0,-1.0),(2.0,.95),(2.0,-.95))):
            q=.16*math.sin(.8*t+s.ph+i*2.2+(i%2)*1.2); zz=np.linspace(5.0,-.2,12); L=5.1; v,f=tube(np.stack([x+np.sin(q)*(5.0-zz)*.9,np.full(12,y),zz],-1),np.interp(zz,[-.2,.4,2.5,5],[.62,.46,.58,.95]),14); V_.append(v); F_+=[[j+n for j in p] for p in f]; n+=len(v)
        return np.concatenate(V_),F_
    def set(s,t): v,_=s.geo(t); q=(v+np.array([.35*t,0,.06*math.sin(1.6*t)]))*s.k@s.Rm.T+s.loc; s.q=q; s.o.data.vertices.foreach_set('co',q.astype('f4').ravel()); s.o.data.update()
class Ptero:
    NS=22; NC=5
    def __init__(s,p0,v,span,ph,mat):
        s.p0=np.array(p0,float); s.v=np.array(v,float); s.sp=span; s.ph=ph; n,m=s.NS,s.NC; i=np.arange(n*m).reshape(n,m); q=np.stack([i[:-1,:-1],i[1:,:-1],i[1:,1:],i[:-1,1:]],-1).reshape(-1,4); F=[]; [F.extend((q+k*n*m).tolist()) for k in (0,1)]
        g,fb=s.geo(0,True); F+=[[j+2*n*m for j in f] for f in fb]; me=bpy.data.meshes.new('pt'); me.from_pydata(g.tolist(),[],F); me.materials.append(mat); s.o=link(bpy.data.objects.new('pt',me)); [setattr(p,'use_smooth',True) for p in me.polygons]
    def geo(s,t,faces=False):
        gl=.5+.5*math.sin(.7*t+s.ph); f=.10+.40*math.sin(2.7*t+s.ph)*gl; w=s.sp/2; u=np.linspace(0,1,s.NS); c=np.linspace(0,1,s.NC); V_=[]
        for sg in (1,-1):
            y=u*w; lead=np.interp(u,[0,.16,.34,.42,.7,1],[.42,.30,.62,.66,.36,-.30])*w*.34; trail=np.interp(u,[0,.10,.25,.45,.7,.9,1],[-.95,-.80,-.42,-.18,-.14,-.27,-.31])*w*.34; k=np.convolve(np.pad(trail,3,'edge'),np.ones(7)/7,'valid'); trail=np.minimum(k,lead-.004)
            z=w*(np.sin(f)*np.minimum(u,.42)+np.sin(f*1.7-.18)*np.maximum(u-.42,0)); X_=lead[:,None]*(1-c)+trail[:,None]*c; Z_=z[:,None]+.030*w*np.sin(np.pi*c)[None]*(1-u[:,None]); V_.append(np.stack([X_,np.broadcast_to(sg*y[:,None]*(.985+.015*np.cos(f)),X_.shape),Z_],-1).reshape(-1,3))
        L=w*.34; P=np.array([[-.95,0,.0],[-.5,0,.0],[0,0,.02],[.45,0,.06],[.72,0,.16],[.95,0,.22],[1.12,0,.20],[1.55,0,.10],[1.95,0,.02]])*L; R=np.array([.02,.10,.17,.15,.07,.085,.075,.04,.006])*L; v,fb=tube(P,R,12); cr=np.array([[.98,0,.27],[.55,0,.52],[.92,0,.33],[1.12,0,.25]])*L; n=len(v); fb=fb+[[n,n+1,n+2,n+3]]
        g=np.concatenate(V_+[v,cr]); return (g,fb) if faces else g
    def set(s,t):
        f=s.v/np.linalg.norm(s.v); r=np.cross([0,0,1.],f); r/=np.linalg.norm(r); u=np.cross(f,r); q=s.geo(t)@np.stack([f,r,u])+s.p0+s.v*t; s.q=q; s.o.data.vertices.foreach_set('co',q.astype('f4').ravel()); s.o.data.update()
def rockm(N,L,b):
    tc=N.new('ShaderNodeTexCoord'); g=N.new('ShaderNodeNewGeometry'); n=N.new('ShaderNodeTexNoise'); n.inputs['Scale'].default_value=2.2; n.inputs['Detail'].default_value=9; L.new(tc.outputs['Object'],n.inputs['Vector']); r=N.new('ShaderNodeValToRGB'); L.new(n.outputs[0],r.inputs[0]); e=r.color_ramp.elements; e[0].position=.32; e[0].color=(.060,.056,.050,1); e[1].position=.70; e[1].color=(.215,.20,.175,1)
    n2=N.new('ShaderNodeTexNoise'); n2.inputs['Scale'].default_value=5; n2.inputs['Detail'].default_value=6; L.new(tc.outputs['Object'],n2.inputs['Vector']); sx=N.new('ShaderNodeSeparateXYZ'); L.new(g.outputs['Normal'],sx.inputs[0]); ad=N.new('ShaderNodeMath'); ad.operation='MULTIPLY_ADD'; L.new(sx.outputs[2],ad.inputs[0]); ad.inputs[1].default_value=.55; L.new(n2.outputs[0],ad.inputs[2]); mr=N.new('ShaderNodeMapRange'); mr.inputs[1].default_value=.82; mr.inputs[2].default_value=1.02; L.new(ad.outputs[0],mr.inputs[0])
    mx=N.new('ShaderNodeMix'); mx.data_type='RGBA'; L.new(mr.outputs[0],mx.inputs[0]); L.new(r.outputs[0],mx.inputs[6]); mx.inputs[7].default_value=(.042,.060,.018,1); sp=N.new('ShaderNodeSeparateXYZ'); L.new(g.outputs['Position'],sp.inputs[0]); wt=N.new('ShaderNodeMapRange'); wt.inputs[1].default_value=.06; wt.inputs[2].default_value=.20; wt.inputs[3].default_value=.38; wt.inputs[4].default_value=1; L.new(sp.outputs[2],wt.inputs[0]); m2=N.new('ShaderNodeMix'); m2.data_type='RGBA'; m2.blend_type='MULTIPLY'; m2.inputs[0].default_value=1; L.new(mx.outputs[2],m2.inputs[6]); L.new(wt.outputs[0],m2.inputs[7]); L.new(m2.outputs[2],b.inputs['Base Color'])
    ro=N.new('ShaderNodeMapRange'); ro.inputs[1].default_value=.38; ro.inputs[2].default_value=1; ro.inputs[3].default_value=.22; ro.inputs[4].default_value=.82; L.new(wt.outputs[0],ro.inputs[0]); L.new(ro.outputs[0],b.inputs['Roughness']); bp=N.new('ShaderNodeBump'); bp.inputs['Distance'].default_value=.02; bp.inputs['Strength'].default_value=.6; L.new(n.outputs[0],bp.inputs['Height']); L.new(bp.outputs[0],b.inputs['Normal'])
def build(w,h,spp,threads=4,sub=2,seed=3):
    s=reset(w,h,spp,threads,4); s.cycles.glossy_bounces=3; batch.aov_setup(); rng=np.random.default_rng(seed); g=ground(150,260,land,(0,40)); F=[lib_asset(n) for n in ('fern1','fern2','fern3')]; [darken(f,.62,.70) for f in F]; pt=lib_asset('palm1').data; bm_=nodemat('bark',bark); pt.materials.clear(); pt.materials.append(bm_); rk=[lib_asset('rock1l'),lib_asset('rock2l')]; rm_=nodemat('rock',rockm); [(q.data.materials.clear(),q.data.materials.append(rm_)) for q in rk]
    herd=[Trike(l,y,k,i,sub if i<3 else 0) for i,(l,y,k) in enumerate((((2.3,1.9),188,1.0),((6.6,1.5),172,.46),((-7.4,6.2),12,.93),((10.8,9.5),205,.97),((-1.5,14.5),165,.92),((18.,18.),150,1.),((-17.,17.),-12,1.),((4.5,25.),20,.95)))]
    def avoid(x,y):
        if y-shore(x)<.55: return True
        return any(np.hypot(x-t.loc[0],y-t.loc[1])<2.3*t.k+.3 for t in herd)
    plant(rng,F,520,(-46,48,0,46),avoid,.38,1.15,land,lambda x,y:.35+.65*sm(1,9,y-shore(x))); 
    for i in range(30):
        for _ in range(60):
            x,y=rng.uniform(-50,52),rng.uniform(8,60)
            if not any(np.hypot(x-t.loc[0],y-t.loc[1])<5.5 for t in herd) and not (abs(x)<9 and y<22): break
        treefern(rng,pt,F,(x,y,float(land(x,y))-.2),rng.uniform(3.4,8.0),1.1)
    tm=[trunk(rng,r,hh,bm_) for r,hh in ((.42,62),(.55,64),(.70,68),(.34,58),(.85,70))]; sa=SUN[:2]/np.linalg.norm(SUN[:2])
    for i in range(44):
        for _ in range(60):
            x,y=rng.uniform(-62,66),rng.uniform(20,96); aa=x*sa[0]+(y+13)*sa[1]; pp=abs(x*sa[1]-(y+13)*sa[0])
            if not any(np.hypot(x-t.loc[0],y-t.loc[1])<6 for t in herd) and not (pp<7+.12*aa) and not (abs(x+1+(y+12)*.27)<11.5+.05*y and y<78): break
        t=link(bpy.data.objects.new('t',tm[rng.integers(5)])); t.location=(x,y,float(land(x,y))); t.rotation_euler=(rng.normal(0,.025),rng.normal(0,.025),rng.uniform(0,6.28)); t.scale=(rng.uniform(.8,1.3),)*2+(1,); canopy(rng,F,x,y,9,32,int(rng.integers(9,16)))
    for x,y,k,q in ((-3.6,.55,.9,0),(-4.7,.2,.55,1),(9.3,.35,.8,1),(-10.5,.6,1.1,0),(13.4,1.0,1.2,0)): inst(rk[q],(x,y,float(land(x,y))-.05),(0,0,rng.uniform(0,6)),k)
    dk=nodemat('giant',lambda N,L,b:(setattr(b.inputs['Base Color'],'default_value',(.06,.055,.05,1)),setattr(b.inputs['Roughness'],'default_value',.8))); batch.aov_material(dk); gi=[Sauro((-21.5,40),6,1.0,1,dk),Sauro((-47,66),14,1.1,2,dk),Sauro((25,66),168,1.12,5,dk)]; pt_=[Ptero((-6,30,11.6),(3.9,-.5,.22),5.6,0,dk),Ptero((-11.5,36,14.6),(3.8,-.4,.16),5.2,1.7,dk),Ptero((-3,43,17.2),(3.8,-.6,.2),5.8,3.1,dk)]
    wa,wn=lake(); wd=world((.60,.74,.95),1.05); N,L=wd.node_tree.nodes,wd.node_tree.links; lp=N.new('ShaderNodeLightPath'); tc=N.new('ShaderNodeTexCoord'); b2=N.new('ShaderNodeBackground'); L.new(glowcol(N,L,tc.outputs['Generated'],SUN,1),b2.inputs[0]); mx=N.new('ShaderNodeMixShader'); L.new(lp.outputs['Is Glossy Ray'],mx.inputs[0]); L.new(N['Background'].outputs[0],mx.inputs[1]); L.new(b2.outputs[0],mx.inputs[2]); L.new(mx.outputs[0],N['World Output'].inputs[0]); sun(SUN,9.5,(1,.78,.52),.012); fogify(.022,SUN); c=cam((0,-12,1.2),(0,3,1.6),32,fstop=4,focus=14.5); passes(); mov=herd+gi+pt_
    def pose(t):
        for q in mov: q.set(t)
        wn.inputs['W'].default_value=.42*t; k=float(sm(-2,8,t)); p=V((-2.6+3.1*k,-12.4+.9*k,1.02+.55*k)); a=V((-.3+1.3*k,4.,1.95)); c.location=p; c.rotation_euler=(a-p).to_track_quat('-Z','Y').to_euler(); c.data.dof.focus_distance=14.2
    return s,c,pose,mov
def grade(L,camo,w,h):
    rgb,z=L['Combined'][...,:3],L['Depth'][...,0]; d,n=rays(camo,w,h); o,T,c=haze(rgb,z,d,SUN,1.3,dens=.027,hs=11.,clear=14.,glow=GLOW,base=BASE); sp=camo.matrix_world.inverted()@V(tuple(np.array(camo.location)+SUN*1000)); f=w/2/(camo.data.sensor_width/2/camo.data.lens); sx,sy=w/2+sp.x/-sp.z*f,h/2-sp.y/-sp.z*f; g=godrays(o,np.clip((z-60)/60,0,1)*np.clip((d@SUN),0,1)**2,sx,sy,gain=1.0); return o+g[...,None]*np.array([1.4,.98,.55])*.45*(1-.7*T[...,None])
if __name__=='__main__':
    w,h=(int(q) for q in sys.argv[2].split('x')); spp=int(sys.argv[3]); t0=time.time(); s,c,pose,mov=build(w,h,spp,sub=int(os.environ.get('SUB','2'))); print('build',round(time.time()-t0,1),flush=True)
    if sys.argv[1]=='go': s.render.threads=int(sys.argv[6]); batch.go('s08a',pose,int(sys.argv[4]),int(sys.argv[5]),[(m.o,(lambda m=m:m.q)) for m in mov])
    else:
        ims=[]
        for t in [float(q) for q in sys.argv[4].split(',')]: t0=time.time(); pose(t); L=rlayers(D+'dino/h.exr'); print(t,'render',round(time.time()-t0,1),flush=True); ims.append(tone(grade(L,c,w,h),.8))
        save(np.concatenate(ims,1),D+'dino/herd.png')
