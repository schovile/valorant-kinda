"""Shot 8c - close-up of the T. rex as the light of the impact arrives."""
from rexshot import *
import batch, json
def dirn(v): v=np.array(v,float); return v/np.linalg.norm(v)
def flare(t):
    """direction towards the falling asteroid (shared with the compositing)"""
    k=float(sm(.6,3.8,t)); return dirn([-.80+.10*k,-.30-.28*k,.95-.45*k])
def build_c(w,h,spp,threads=4):
    s,r,c,rng=build(w,h,spp,threads); vl=s.view_layers[0]; batch.aov_setup(); batch.aov_material(r.o.data.materials[0]); vl.cycles.denoising_store_passes=True; s.cycles.use_denoising=False; [vl.lightgroups.add(name=n) for n in ('sun','sky','flare')]
    for o in bpy.data.objects:
        if o.type=='LIGHT': o.lightgroup='sun'
    s.world.lightgroup='sky'; fl=sun(flare(0),9.,(1,.86,.66),.05); fl.lightgroup='flare'; return s,r,c,fl
def pose_c(r,c,fl,t):
    b=math.sin(2*math.pi*t/2.3-1.); up=ez(1.15,2.5,t); hy=15+2.0*math.sin(.9*t)+13*up; hp=-3+1.2*math.sin(1.1*t+.5)+15*up; hr=2.5*math.sin(.6*t)-5*up
    r.set(hy,hp,hr,8*math.sin(.5*t),0,b,(0,0,.02*math.sin(1.7*t))); k=ez(-1.5,5.5,t); tip=np.array(r.q[r.tip]); p=V((-10.6+.75*k+.012*math.sin(2.1*t),-5.6+.75*k,3.30-.05*k+.010*math.sin(2.9*t))); a=V((-4.75-.10*k,-.95+.05*k,3.98+.42*up)); c.location=p; c.rotation_euler=(a-p).to_track_quat('-Z','Y').to_euler(); c.data.lens=52+7*k; c.data.dof.aperture_fstop=3.2; c.data.dof.focus_distance=float((V(tuple(tip))-p).length)+.75; fl.rotation_euler=(-V(tuple(flare(t)))).to_track_quat('-Z','Y').to_euler(); return tip
if __name__=='__main__':
    w,h=(int(q) for q in sys.argv[2].split('x')); spp=int(sys.argv[3]); t0=time.time(); s,r,c,fl=build_c(w,h,spp); setup_tip(r); print('build',round(time.time()-t0,1),flush=True)
    if sys.argv[1]=='go': s.render.threads=int(sys.argv[6]); batch.go('s08c',lambda t:pose_c(r,c,fl,t),int(sys.argv[4]),int(sys.argv[5]),[(r.o,lambda:r.q)],info=lambda t:dict(tip=[float(v) for v in r.q[r.tip]]))
    if sys.argv[1]=='test':
        for t in [float(q) for q in sys.argv[4].split(',')]: t0=time.time(); pose_c(r,c,fl,t); json.dump(dict(t=t,mw=batch.cmat(),lens=c.data.lens,sensor=c.data.sensor_width,w=w,h=h,tip=[float(v) for v in r.q[r.tip]]),open(D+f'dino/c_{t}.json','w')); rlayers(D+f'dino/c_{t}.exr'); print(t,'render',round(time.time()-t0,1),flush=True)
