"""Shot 6 finishing: denoise light groups, temporal clean-up, 24 fps in-betweens, moving light nets, sea water, drifting particles."""
import numpy as np, sys, time, os, math, concurrent.futures as cf
from finish import *
import types, warp
for n in ('bpy','bmesh','mathutils'):                                              # the scene module is only needed for its compositing half
    try: __import__(n)
    except Exception: sys.modules[n]=types.ModuleType(n)
import reefshot as R
from dive import marine_snow
def main(name,first,last,out,frames=None):
    from sea import tone
    from earth import writer
    P=lambda n:f'{D}out/{name}/{n:04d}.exr'; W_=R.Water(); ff=writer(out) if out else None; res={}
    def load(n): L,j=read(n if isinstance(n,str) else P(n)); a,z=R.unmist(L); G=R.dn(L); L['Depth']=z[...,None]; return warp.Frame(np.concatenate([G['sun'],G['sky'],G['lamp'],a[...,None],z[...,None]],-1),j,warp.fields(L,j))
    def emit(i,A,g,j,m):
        if frames is not None and i not in frames: return
        z=A[...,10]; A=warp.shutter(A[...,:10],g,m,.25); t=j['t']; o=R.comp(dict(sun=A[...,:3],sky=A[...,3:6],lamp=A[...,6:9]),A[...,9],z,j,W_,t,i); M=np.array(j['mw']); lk=-M[:3,2]; p=M[:3,3]; o=o.astype('f4').copy(); marine_snow(o,t+11,np.array([p[0],p[2],p[1]]),np.array([lk[0],lk[2],lk[1]]),0,2*math.degrees(math.atan(j['sensor']/2/j['lens'])),np.array([.10,.20,.22]),box=5.,focus=2.2,ap=.02); o=np.clip(tone(up(o),.92),0,1)
        if ff: ff.stdin.write((o*65535+.5).astype('<u2').tobytes())
        else: res[i]=o
    pool=cf.ThreadPoolExecutor(1); t0=time.time(); a=load(first); fut=pool.submit(load,first+1)
    for n in range(first,last-1):
        b=fut.result(); fut=pool.submit(load,n+2) if n+2<last else None; b.A[...,:10]=taan(np.ascontiguousarray(b.A[...,:10]),np.ascontiguousarray(a.A[...,:10]),b.fp,.55,1.25); i=(n-first)*2; emit(i,a.A,a.g,a.j,a.fn)
        if frames is None or i+1 in frames:
            hp=warp.halfpath(D,name,n)
            if hp: h=load(hp); h.A[...,:10]=taan(np.ascontiguousarray(h.A[...,:10]),np.ascontiguousarray(a.A[...,:10]),h.fp,.55,1.25); emit(i+1,h.A,h.g,h.j,h.fn*2)
            else: Q,g,m=warp.middle(a,b,.5); emit(i+1,Q,g,lerpcam(a.j,b.j,.5),m)
        a=b
        if n%10==0: print(name,n,'/',last,round((time.time()-t0)/(n-first+1),2),'s per step',flush=True)
    emit((last-1-first)*2,a.A,a.g,a.j,-a.fp)
    if ff: ff.stdin.close(); ff.wait(); print('DONE',flush=True)
    return res
if __name__=='__main__': main('s06',int(sys.argv[2]),int(sys.argv[3]),sys.argv[1])
