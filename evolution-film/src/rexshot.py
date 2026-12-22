"""Shot 8b - T. rex in the mist."""
from trex import *
from forest import *
import time
SUN=np.array([.62,.72,.30]); SUN/=np.linalg.norm(SUN)
def build(w,h,spp,threads=4,seed=5,sub=2):
    s=reset(w,h,spp,threads,4); rng=np.random.default_rng(seed); ground(); F=[lib_asset(n) for n in ('fern1','fern2')]; [darken(f,.62,.72) for f in F]; pt=lib_asset('palm1').data; bm_=nodemat('bark',bark); pt.materials.clear(); pt.materials.append(bm_)
    camp=np.array([-11.,-11.5]); aim=np.array([-3.,-.5]); u=(aim-camp)/np.linalg.norm(aim-camp); nrm=np.array([-u[1],u[0]])
    def avoid(x,y):
        p=np.array([x,y]); a=(p-camp)@u; b=abs((p-camp)@nrm); return (a>-2 and a<3.4 and b<.75+.16*max(a,0)) or (abs(x)<4.6 and abs(y)<.9)
    plant(rng,F,430,(-34,40,-14,48),avoid,.5,1.35,dens=lambda x,y:.45+.55*math.sin(x*.35+1)*math.cos(y*.3)); plant(rng,F,46,(-10,4,-9.0,-1.6),avoid,.5,.95)
    for i in range(34):
        for _ in range(40):
            x,y=rng.uniform(-38,46),rng.uniform(3,62); p=np.array([x,y]); 
            if np.hypot(x,y)>6.5 and not avoid(x,y): break
        treefern(rng,pt,F,(x,y,float(hgt(x,y))-.2),rng.uniform(3.4,8.5),1.15)
    tm=[trunk(rng,r,h,bm_) for r,h in ((.42,62),(.55,64),(.70,68),(.34,58),(.85,70))]
    for i in range(46):
        for _ in range(40):
            x,y=rng.uniform(-50,62),rng.uniform(7,88); 
            sa=SUN[:2]/np.linalg.norm(SUN[:2]); aa=x*sa[0]+y*sa[1]; pp=abs(x*sa[1]-y*sa[0]+.8)
            if np.hypot(x-.5,y)>8 and not (aa>0 and pp<4.6+.05*aa): break
        t=link(bpy.data.objects.new('t',tm[rng.integers(5)])); t.location=(x,y,float(hgt(x,y))); t.rotation_euler=(rng.normal(0,.025),rng.normal(0,.025),rng.uniform(0,6.28)); t.scale=(rng.uniform(.8,1.3),)*2+(1,); canopy(rng,F,x,y,8.5,30,int(rng.integers(9,17)))
    for x,y,k in ((-12.6,-7.0,.62),(-3.6,-9.8,.5)): t=link(bpy.data.objects.new('t',tm[1])); t.location=(x,y,-.2); t.scale=(k,k,1)
    wd=world((.60,.74,.95),1.05); sun(SUN,9.5,(1,.78,.52),.012); r=Rex(sub); c=cam((*camp,1.55),(-3.2,-.4,3.15),34,fstop=2.2,focus=12.5); passes(); return s,r,c,rng
def grade(L,camo,w,h,ev=1.):
    rgb,z=L['Combined'][...,:3],L['Depth'][...,0]; d,n=rays(camo,w,h); o,T,c=haze(rgb,z,d,SUN,1.6,dens=.030,hs=12.,clear=17.); sp=camo.matrix_world.inverted()@V(tuple(np.array(camo.location)+SUN*1000)); f=w/2/(camo.data.sensor_width/2/camo.data.lens); sx,sy=w/2+sp.x/-sp.z*f,h/2-sp.y/-sp.z*f; g=godrays(o,np.clip((z-45)/60,0,1)*np.clip((d@SUN),0,1)**2,sx,sy,gain=1.0); return o+g[...,None]*np.array([1.4,.98,.55])*.50*(1-.75*T[...,None])
ez=lambda a,b,t:float(sm(a,b,t))
def pose_b(r,c,t):
    """shot B, 7.5 s: truck out from behind a trunk; weight settles; head swings round to look at us"""
    st=ez(0,2.4,t); root=(1.05*(1-st),0,-.10*math.exp(-((t-1.75)/.33)**2)+.03*math.sin(2.2*t)); hy=-14+20*ez(1.2,3.0,t)*0+(-14*0)+46*ez(2.9,4.7,t)+2.2*math.sin(1.3*t)+3*ez(5.6,5.9,t); hp=2.5*math.sin(.9*t+.6)-5*ez(2.7,3.6,t)+3.5*ez(4.3,5.4,t)+1.6*math.exp(-((t-1.95)/.3)**2); hr=5*ez(4.6,5.3,t)-2; b=math.sin(2*math.pi*t/2.7-1.2)
    r.set(hy,hp,hr,-10+13*math.sin(.75*t+.4),3*math.sin(.6*t),b,root); k=ez(-1.5,7.5,t); p=V((-12.9+3.0*k,-10.4-1.0*k,1.38+.30*k)); sh=math.exp(-max(t-1.82,0)/.22)*(t>1.82)*.018; p+=V((0,0,sh*math.sin(60*(t-1.82)))); a=V((-2.2-1.5*k,-.4,2.75+.45*k)); c.location=p; c.rotation_euler=(a-p).to_track_quat('-Z','Y').to_euler(); c.data.lens=33+4*k; tip=np.array(r.o.data.vertices[r.tip].co); c.data.dof.focus_distance=float((V(tuple(tip))-p).length)+.5; return tip
def setup_tip(r): co=r.co; m=(co[:,0]<co[:,0].min()+.30)&(co[:,2]>4.0); r.tip=int(np.where(m)[0][np.argmin(co[m][:,0])]) if m.any() else int(np.argmin(co[:,0]))
if __name__=='__main__':
    w,h=(int(q) for q in sys.argv[2].split('x')); spp=int(sys.argv[3]); s,r,c,rng=build(w,h,spp); setup_tip(r)
    if sys.argv[1]=='go':                                   # go WxH spp first last threads
        import batch
        s.render.threads=int(sys.argv[6]); batch.aov_setup(); batch.aov_material(r.o.data.materials[0]); batch.go(os.environ.get('NAME','s08b'),lambda t:pose_b(r,c,t),int(sys.argv[4]),int(sys.argv[5]),[(r.o,lambda:r.q)],info=lambda t:dict(tip=[float(v) for v in r.q[r.tip]]))
    if sys.argv[1]=='test':
        ims=[]
        for t in [float(q) for q in sys.argv[4].split(',')]: t0=time.time(); pose_b(r,c,t); L=rlayers(D+'dino/r.exr'); print(t,'render',round(time.time()-t0,1),flush=True); ims.append(tone(grade(L,c,w,h),.8))
        save(np.concatenate(ims,1),D+'dino/shotb.png')
