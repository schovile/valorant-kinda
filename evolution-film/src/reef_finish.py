"""Shot 6 finishing: denoise light groups, temporal clean-up, 24 fps in-betweens, moving light nets, sea water, drifting particles."""
import numpy as np, sys, time, os, math, concurrent.futures as cf
from finish import *
import types
for n in ('bpy','bmesh','mathutils'):                                              # the scene module is only needed for its compositing half
    try: __import__(n)
    except Exception: sys.modules[n]=types.ModuleType(n)
import reefshot as R
from dive import marine_snow
def main(name,first,last,out,frames=None):
    from sea import tone
    from earth import writer
    P=lambda n:f'{D}out/{name}/{n:04d}.exr'; W_=R.Water(); ff=writer(out) if out else None; res={}
    def load(n): L,j=read(P(n)); a,z=R.unmist(L); G=R.dn(L); L['Depth']=z[...,None]; return np.concatenate([G['sun'],G['sky'],G['lamp'],a[...,None]],-1).astype('f4'),z.astype('f4'),j,flows(L,j)
    def emit(i,A,z,j,m):
        if frames is not None and i not in frames: return
        A=mblur(A.astype('f4'),m.astype('f4'),.25); t=j['t']; o=R.comp(dict(sun=A[...,:3],sky=A[...,3:6],lamp=A[...,6:9]),A[...,9],z,j,W_,t,i); M=np.array(j['mw']); lk=-M[:3,2]; p=M[:3,3]; o=o.astype('f4').copy(); marine_snow(o,t+11,np.array([p[0],p[2],p[1]]),np.array([lk[0],lk[2],lk[1]]),0,2*math.degrees(math.atan(j['sensor']/2/j['lens'])),np.array([.10,.20,.22]),box=5.,focus=2.2,ap=.02); o=np.clip(tone(up(o),.92),0,1)
        if ff: ff.stdin.write((o*65535+.5).astype('<u2').tobytes())
        else: res[i]=o
    pool=cf.ThreadPoolExecutor(1); t0=time.time(); A,z,j,fl=load(first); fut=pool.submit(load,first+1)
    for n in range(first,last-1):
        B,z2,j2,fl2=fut.result(); fut=pool.submit(load,n+2) if n+2<last else None; r=taan(B,A,fl2[0],.55,1.25); i=(n-first)*2; emit(i,A,z,j,fl[1])
        if frames is None or i+1 in frames: Q=betweenn(np.concatenate([A,z[...,None]],-1),np.concatenate([r,z2[...,None]],-1),fl[1],fl2[0],z[...,None],z2[...,None],.5); emit(i+1,Q[...,:10],Q[...,10],lerpcam(j,j2,.5),fl[1])
        A,z,j,fl=r,z2,j2,fl2
        if n%10==0: print(name,n,'/',last,round((time.time()-t0)/(n-first+1),2),'s per step',flush=True)
    emit((last-1-first)*2,A,z,j,-fl[0])
    if ff: ff.stdin.close(); ff.wait(); print('DONE',flush=True)
    return res
if __name__=='__main__': main('s06',int(sys.argv[2]),int(sys.argv[3]),sys.argv[1])
