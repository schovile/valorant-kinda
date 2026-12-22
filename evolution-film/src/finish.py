"""12 fps layered renders -> clean 24 fps 1080p shot: fog and light shafts, temporal clean-up, in-betweens, motion blur, breath, dust."""
import numpy as np, math, os, sys, time, json, glob, concurrent.futures as cf
from numba import njit, prange
from interp import *
import warp
from forest_np import haze, godrays
from dive import splats
D=os.path.dirname(os.path.abspath(__file__))+'/'; MISTD=160.
def read(path):
    import OpenEXR
    f=OpenEXR.File(path,separate_channels=True); o={}
    for q in f.parts:
        for k,c in q.channels.items():
            p=k.split('.')
            if p[-2]!='Noisy Image': o.setdefault(p[-2],{})[p[-1]]=np.asarray(c.pixels,'f4')
    r={k:np.stack([d[x] for x in ('R','G','B','A','X','Y','Z','W','V') if x in d],-1) for k,d in o.items()}
    if 'Mist' in r: r['Depth']=np.clip(r['Mist'],0,1)**2*MISTD
    return r,json.load(open(path[:-4]+'.json'))
def lerpcam(a,b,s):
    M=np.array(a['mw'])*(1-s)+np.array(b['mw'])*s; u,_,v=np.linalg.svd(M[:3,:3]); M[:3,:3]=u@v; j=dict(a); j['mw']=M; j['lens']=a['lens']*(1-s)+b['lens']*s; j['t']=a['t']*(1-s)+b['t']*s
    if 'tip' in a: j['tip']=(np.array(a['tip'])*(1-s)+np.array(b['tip'])*s).tolist()
    return j
def sunpx(j,sun):
    w,h=j['w'],j['h']; M=np.array(j['mw']); q=M[:3,:3].T@np.array(sun); f=w/2/(j['sensor']/2/j['lens']); return (w/2+q[0]/-q[2]*f,h/2-q[1]/-q[2]*f) if q[2]<-1e-3 else None
@njit(parallel=True,fastmath=True)
def mblur(A,fl,s,n=9):
    """shutter blur along the exact motion"""
    h,w,c=A.shape; out=np.empty_like(A)
    for y in prange(h):
        t=np.empty(c,np.float32)
        for x in range(w):
            u,v=fl[y,x,0]*s,fl[y,x,1]*s
            if u*u+v*v<.09: out[y,x]=A[y,x]; continue
            out[y,x]=0
            for i in range(n): q=(i+.5)/n-.5; bil(A,x+u*q,y+v*q,t); out[y,x]+=t
            out[y,x]/=n
    return out
def up(o,W=1920,H=1080,sharp=.35):
    """enlarge in a compressed range, so that very bright points do not ring"""
    from PIL import Image; from scipy.ndimage import gaussian_filter
    o=np.maximum(o,0); o=o/(1+o)
    if o.shape[1]!=W: o=np.stack([np.asarray(Image.fromarray(o[...,c].astype('f4')).resize((W,H),Image.LANCZOS)) for c in range(o.shape[2])],-1)
    if sharp: b=np.stack([gaussian_filter(o[...,c],1.3) for c in range(o.shape[2])],-1); d=(o-b)*sharp; lim=.10*np.maximum(b,0)+.003; o=o+np.clip(d,-lim,lim)
    o=np.clip(o,0,.992); return o/(1-o)
class Motes:
    """dust and tiny insects drifting in the light, hidden behind whatever is nearer"""
    def __init__(s,n,box,seed=0,size=.0022,speed=.05): r=np.random.default_rng(seed); s.p=r.uniform(0,1,(n,3)); s.v=r.normal(0,speed,(n,3)); s.f=r.uniform(.3,1.4,(n,3)); s.a=r.uniform(0,6.28,(n,3)); s.b=r.uniform(.2,1,n)**2.2; s.box=np.array(box,float); s.sz=size
    def draw(s,o,z,j,sun,col,fo,ap=.02,gain=1.,t=None):
        t=j['t'] if t is None else t; M=np.array(j['mw']); c=M[:3,3]; lo=c-s.box/2; p=s.p*s.box+s.v*t+.05*np.sin(s.f*t*2+s.a); p=(p-lo)%s.box+lo; q=(p-c)@M[:3,:3]; d=-q[:,2]; w,h=j['w'],j['h']; f=w/2/(j['sensor']/2/j['lens']); g=d>.35; q,d,b=q[g],d[g],s.b[g]; x,y=w/2+q[:,0]/d*f,h/2-q[:,1]/d*f; g=(x>1)&(y>1)&(x<w-2)&(y<h-2); x,y,d,b,q=x[g],y[g],d[g],b[g],q[g]; r_=np.linalg.norm(q,axis=1); vis=z[y.astype(int),x.astype(int)]>r_; mu=np.clip(((p-c)[np.where(vis)[0]*0]@np.array(sun)) if False else ((q@M[:3,:3].T)@np.array(sun))/r_,0,1); r0=s.sz/d*f; coc=np.abs(1/d-1/fo)*ap*f; r=np.sqrt(r0**2+coc**2+.36)
        e=gain*b*(.05+.35*mu**4+1.6*mu**18)*np.minimum((r0**2+.12)/(r*r),1)*np.exp(-d*.05)*vis; k=e>1e-4; splats(o,x[k],y[k],r[k]+.3,e[k]*col[0],e[k]*col[1],e[k]*col[2],.6)
class Breath:
    """warm breath condensing in cold morning air"""
    def __init__(s,times,seed=1,n=150,dur=.85): r=np.random.default_rng(seed); s.t0=np.concatenate([q+dur*r.beta(1.5,2,n) for q in times]); m=len(s.t0); s.v=np.stack([r.normal(1.25,.28,m),r.normal(0,.13,m),r.normal(0,.13,m)],-1); s.r=r.uniform(.6,1.4,m); s.o=r.normal(0,.05,(m,3)); s.ph=r.uniform(0,6.28,(m,3)); s.life=r.uniform(1.0,2.4,m)
    def draw(s,o,z,tipf,j,dirw,col,gain=1.):
        t=j['t']; a=t-s.t0; g=(a>0)&(a<s.life); 
        if not g.any(): return
        a=a[g]; P=np.array([tipf(q) for q in s.t0[g]]); d=np.array(dirw)/np.linalg.norm(dirw); sd=np.cross(d,[0,0,1.]); sd/=np.linalg.norm(sd); up_=np.cross(sd,d); k=(1-np.exp(-a*1.7))/1.7; p=P+s.o[g]+(s.v[g][:,:1]*d+s.v[g][:,1:2]*sd+s.v[g][:,2:]*up_)*k[:,None]+np.array([0,0,.10])*a[:,None]**1.4+.05*np.sin(s.ph[g]+a[:,None]*2.2)*a[:,None]; M=np.array(j['mw']); q=(p-M[:3,3])@M[:3,:3]; dd=-q[:,2]; w,h=j['w'],j['h']; f=w/2/(j['sensor']/2/j['lens']); x,y=w/2+q[:,0]/dd*f,h/2-q[:,1]/dd*f; r=(.045+.17*a**.75)*s.r[g]/dd*f; e=gain*.030*np.clip(a/.10,0,1)*(1-a/s.life[g])**1.6*(.12/(.045+.17*a**.75))**1.0
        l=np.zeros_like(o); splats(l,x,y,r,e*col[0],e*col[1],e*col[2],1.0); o+=l
def inside(f,D):
    """0 where the previous frame ends, 1 from D px further in: what has just come into the picture has no past to average, and without this ramp each new strip keeps its own value (vertical lines)"""
    h,w=f.shape[:2]; y,x=np.mgrid[0:h,0:w].astype('f4'); u,v=x+f[...,0],y+f[...,1]; q=np.clip(np.minimum(np.minimum(u,w-1-u),np.minimum(v,h-1-v))/D,0,1); return q*q*(3-2*q)
CALM=None      # CALM(L,j) -> (still, live): still = 1 where nothing moves by itself and the picture is out of focus, live = 1 near moving bodies
def play(name,first,last,grade,over=None,k=.55,slack=1.25,shutter=.25,ev=.8,outfile=None,frames=None,size=(1920,1080),post=None):
    """grade(L,j)->linear rgb at 12 fps; over(o,z,j) draws particles at 24 fps; frames: only return these 24 fps frames"""
    from sea import tone
    from earth import writer
    P=lambda n:f'{D}out/{name}/{n:04d}.exr'; pool=cf.ThreadPoolExecutor(3); load=lambda n:(lambda q:(lambda f,g:(q[0],q[1],f,g))(warp.fields(*q),grade(*q)))(read(n if isinstance(n,str) else P(n))); ff=writer(outfile) if outfile else None; out={}; t0=time.time(); fut={n:pool.submit(load,n) for n in range(first,min(first+3,last))}
    L,j,fl,g=fut.pop(first).result(); r=g.astype('f4')
    def emit(i,o,z,j,m,g):
        if frames is not None and i not in frames: return
        o=warp.shutter(o,g,m,shutter) if shutter else o.copy()
        if over: over(o,z,j)
        o=up(o,*size); o=np.clip(tone(o,ev),0,1)
        if ff: ff.stdin.write((o*65535+.5).astype('<u2').tobytes())
        else: out[i]=o
    for n in range(first,last-1):
        if n+3<last: fut[n+3]=pool.submit(load,n+3)
        L2,j2,fl2,g2=fut.pop(n+1).result(); z,z2=L['Depth'][...,:1].astype('f4'),L2['Depth'][...,:1].astype('f4'); r2=taa(g2.astype('f4'),r,fl2[1],k,slack); i=(n-first)*2
        if CALM: s_=(CALM(L2,j2)[0]*inside(fl2[1],40))[...,None]; r2=np.ascontiguousarray(r2*(1-s_)+taa(g2.astype('f4'),r,fl2[1],.86,1e4)*s_,'f4')      # blurred still ground: average over many frames
        emit(i,r,z[...,0],j,fl[2],fl[0])
        if frames is None or i+1 in frames:
            hp=warp.halfpath(D,name,n)
            if hp:
                H,jh,fh,gh=load(hp); x=taa(gh.astype('f4'),r,fh[1],k,slack)
                if CALM: w_=CALM(H,jh)[1][...,None]; q,_,_=warp.middle(warp.Frame(np.concatenate([r,z],-1),j,fl),warp.Frame(np.concatenate([r2,z2],-1),j2,fl2),.5); x=np.ascontiguousarray(x*w_+q[...,:3]*(1-w_),'f4')      # the true in-between only where something moves, the rest is calmer computed
                emit(i+1,x,H['Depth'][...,0].astype('f4'),jh,fh[2]*2,fh[0])
            else: q,g_,m=warp.middle(warp.Frame(np.concatenate([r,z],-1),j,fl),warp.Frame(np.concatenate([r2,z2],-1),j2,fl2),.5); emit(i+1,np.ascontiguousarray(q[...,:3]),q[...,3],lerpcam(j,j2,.5),m,g_)
        L,j,fl,g,r=L2,j2,fl2,g2,r2
        if n%10==0: print(name,n,'/',last,round((time.time()-t0)/(n-first+1),2),'s per step',flush=True)
    emit((last-1-first)*2,r,L['Depth'][...,0],j,fl[1]*-1,fl[0])
    if ff: ff.stdin.close(); ff.wait(); print('DONE',flush=True)
    return out
# ---------------------------------------------------------------- shots
def rex_grade(L,j):
    from shots_np import REX_SUN as SUN
    rgb,z=L['Combined'][...,:3],L['Depth'][...,0]; d,o=dirs(j); q,T,c=haze(rgb,z,d,SUN,1.6,dens=.030,hs=12.,clear=17.); s=sunpx(j,SUN); g=godrays(q,np.clip((z-45)/60,0,1)*np.clip(d@SUN,0,1)**2,*s,gain=1.0); return q+g[...,None]*np.array([1.4,.98,.55])*.50*(1-.75*T[...,None])
def herd_grade(L,j):
    from shots_np import HERD_SUN as SUN,HERD_BASE as B,HERD_GLOW as G
    rgb,z=L['Combined'][...,:3],L['Depth'][...,0]; d,o=dirs(j); q,T,c=haze(rgb,z,d,SUN,1.3,dens=.027,hs=11.,clear=14.,glow=G,base=B); s=sunpx(j,SUN); g=godrays(q,np.clip((z-60)/60,0,1)*np.clip(d@SUN,0,1)**2,*s,gain=1.0); return q+g[...,None]*np.array([1.4,.98,.55])*.45*(1-.7*T[...,None])
