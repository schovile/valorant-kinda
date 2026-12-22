"""In-betweens and shutter blur by moving the picture itself as a surface: every pixel travels along its exact 3D motion,
nearer surfaces cover farther ones, and what gets uncovered comes from the other frame.
A surface owns the soft edge around it: about two pixels when sharp, its whole blur disc when out of focus."""
import numpy as np, math, concurrent.futures as cf
from numba import njit, prange
from interp import dirs, project, betweenn, bil
BIG=1e9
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
@njit(nogil=True,fastmath=True,cache=True)
def _reach(z,R):
    """how far each pixel may lend its depth: 0 for edge pixels (their depth is a mix of two surfaces), 2 for thin things, the blur radius for solid surfaces"""
    h,w=z.shape; o=np.zeros((h,w),np.float32)
    for y in range(h):
        for x in range(w):
            lo=z[y,x]; hi=lo
            for a in range(max(y-1,0),min(y+2,h)):
                for c in range(max(x-1,0),min(x+2,w)): lo=min(lo,z[a,c]); hi=max(hi,z[a,c])
            if hi<=1.10*lo: o[y,x]=R[y,x]
            elif z[y,x]<=1.06*lo: o[y,x]=2.
    return o
@njit(nogil=True,fastmath=True,cache=True)
def _spread(z,R,rs):
    """depth and source pixel of the nearest surface whose soft edge reaches each pixel"""
    h,w=z.shape; bz=z.copy(); bi=np.empty((h,w),np.int32); tz=np.empty((h,w),np.float32); ti=np.empty((h,w),np.int32)
    for y in range(h):
        for x in range(w): bi[y,x]=y*w+x
    for r in rs:
        for y in range(h):                                                            # nearest candidate along the row ...
            for x in range(w):
                m=np.float32(BIG); k=-1
                for c in range(max(x-r,0),min(x+r+1,w)):
                    if R[y,c]>=r and z[y,c]<m: m=z[y,c]; k=y*w+c
                tz[y,x]=m; ti[y,x]=k
        for y in range(h):                                                            # ... then along the column
            for a in range(max(y-r,0),min(y+r+1,h)):
                for x in range(w):
                    if tz[a,x]<z[y,x]*.93 and tz[a,x]<bz[y,x]: bz[y,x]=tz[a,x]; bi[y,x]=ti[a,x]
    return bz,bi
def _levels(m): return np.array([r for r in (2,4,7,12,20,30) if r<=m+1.] or [2],np.int64)
def fields(L,j):
    """depth and pixel motion to the previous and next frame, for the surface that owns each pixel (j: fo = focus distance, ap = aperture diameter in m)"""
    fo,ap=j.get('fo'),j.get('ap',0.); z=np.ascontiguousarray(L['Depth'][...,0],'f4'); z=np.minimum(z,2000.); h,w=z.shape; f=w/2/(j['sensor']/2/j['lens']); R=np.full((h,w),2.,'f4')
    if fo: R=np.clip(np.abs(1/np.maximum(z,.02)-1/fo)*ap*f*.5+2.,2.,32.).astype('f4')
    R=_reach(z,R); zz,ix=_spread(z,R,_levels(float(R.max()))); d,o=dirs(j); p=o+d*zz[...,None]; Y,X=np.mgrid[0:h,0:w].astype('f8'); r=[]
    for a,m,l in (('mvp','mwp','lensp'),('mvn','mwn','lensn')):
        q=p+(L[a][...,:3].reshape(-1,3)[ix.ravel()].reshape(h,w,3) if a in L else 0); x,y=project(q,j[m],j[l],j); r.append(np.ascontiguousarray(np.stack([x-X,y-Y],-1),'f4'))
    return zz,r[0],r[1]
@njit(nogil=True,fastmath=True,cache=True)
def carry(A,z,f,s,lim):
    """picture A moved by s times its motion f, with the depth it then has; BIG = nothing there"""
    h,w,C=A.shape; o=np.zeros((h,w,C),np.float32); zb=np.full((h,w),np.float32(BIG)); L2=lim*lim; X=np.empty(3); Y=np.empty(3); I=np.empty(3,np.int64); K=np.empty(3,np.int64)
    for y in range(h-1):
        for x in range(w-1):
            for t in range(2):
                if t==0: I[0]=x; K[0]=y; I[1]=x+1; K[1]=y; I[2]=x; K[2]=y+1
                else: I[0]=x+1; K[0]=y+1; I[1]=x; K[1]=y+1; I[2]=x+1; K[2]=y
                for q in range(3): X[q]=I[q]+s*f[K[q],I[q],0]; Y[q]=K[q]+s*f[K[q],I[q],1]
                ax=X[1]-X[0]; ay=Y[1]-Y[0]; bx=X[2]-X[0]; by=Y[2]-Y[0]; ar=ax*by-bx*ay
                if ar<.04: continue
                cx=X[2]-X[1]; cy=Y[2]-Y[1]
                z0,z1,z2=z[K[0],I[0]],z[K[1],I[1]],z[K[2],I[2]]; q2=64. if max(z0,z1,z2)<1.03*min(z0,z1,z2) else L2      # one surface may stretch, two surfaces part
                if ax*ax+ay*ay>q2 or bx*bx+by*by>q2 or cx*cx+cy*cy>2*q2: continue
                xa=max(int(math.ceil(min(X[0],X[1],X[2])-1e-6)),0); xb=min(int(math.floor(max(X[0],X[1],X[2])+1e-6)),w-1); ya=max(int(math.ceil(min(Y[0],Y[1],Y[2])-1e-6)),0); yb=min(int(math.floor(max(Y[0],Y[1],Y[2])+1e-6)),h-1)
                for py in range(ya,yb+1):
                    for px in range(xa,xb+1):
                        dx=px-X[0]; dy=py-Y[0]; u=(dx*by-bx*dy)/ar; v=(ax*dy-dx*ay)/ar
                        if u<-1e-5 or v<-1e-5 or u+v>1+1e-5: continue
                        r=1-u-v; d=r*z[K[0],I[0]]+u*z[K[1],I[1]]+v*z[K[2],I[2]]
                        if d<zb[py,px]:
                            zb[py,px]=d
                            for c in range(C): o[py,px,c]=r*A[K[0],I[0],c]+u*A[K[1],I[1],c]+v*A[K[2],I[2],c]
    return o,zb
@njit(nogil=True,fastmath=True,cache=True)
def fill(o,z,rmax):
    """what the picture has nothing for continues the farther side of the gap"""
    h,w,C=o.shape; ys=[]; xs=[]
    for y in range(h):
        for x in range(w):
            if z[y,x]>BIG*.5: ys.append(y); xs.append(x)
    n=len(ys); v=np.zeros((n,C),np.float32); q=np.zeros(n,np.float32); DX=(1,-1,0,0,1,1,-1,-1); DY=(0,0,1,-1,1,-1,1,-1)
    for i in range(n):
        y,x=ys[i],xs[i]; dm=0.; di=np.zeros(8); zi=np.zeros(8)
        for k in range(8):
            for r in range(1,rmax):
                a,b=y+DY[k]*r,x+DX[k]*r
                if a<0 or b<0 or a>=h or b>=w: break
                if z[a,b]<BIG*.5: di[k]=r; zi[k]=z[a,b]; dm=max(dm,z[a,b]); break
        t=0.
        for k in range(8):
            if di[k]>0 and zi[k]>.93*dm:
                g=1./(di[k]*di[k]); a,b=y+DY[k]*int(di[k]),x+DX[k]*int(di[k]); t+=g; q[i]+=g*zi[k]
                for c in range(C): v[i,c]+=g*o[a,b,c]
        if t>0:
            q[i]/=t
            for c in range(C): v[i,c]/=t
    for i in range(n):
        if q[i]>0:
            z[ys[i],xs[i]]=q[i]
            for c in range(C): o[ys[i],xs[i],c]=v[i,c]
    for k in range(3):                                                                # no streaks: even out the filled part, mostly with itself and the farther side
        for i in range(n):
            if q[i]<=0: continue
            y,x=ys[i],xs[i]; t=0.
            for c in range(C): v[i,c]=0
            for a in range(max(y-3,0),min(y+4,h)):
                for b in range(max(x-3,0),min(x+4,w)):
                    if z[a,b]<BIG*.5 and z[a,b]>.93*q[i]:
                        t+=1.
                        for c in range(C): v[i,c]+=o[a,b,c]
            for c in range(C): v[i,c]/=max(t,1.)
        for i in range(n):
            if q[i]>0:
                for c in range(C): o[ys[i],xs[i],c]=v[i,c]
@njit(nogil=True,fastmath=True,cache=True)
def merge(a,da,b,db,s):
    """both moved pictures: average where they show the same surface, otherwise the nearer one"""
    h,w,C=a.shape; o=np.zeros((h,w,C),np.float32); z=np.full((h,w),np.float32(BIG))
    for y in range(h):
        for x in range(w):
            p,q=da[y,x]<BIG*.5,db[y,x]<BIG*.5
            if not p and not q: continue
            if p and q: r=da[y,x]/max(db[y,x],1e-4); k=1. if r>1.05 else (0. if r<.952 else s)
            else: k=0. if p else 1.
            z[y,x]=min(da[y,x],db[y,x])
            for c in range(C): o[y,x,c]=a[y,x,c]*(1-k)+b[y,x,c]*k
    return o,z
_P=cf.ThreadPoolExecutor(3)
def _c(x): return np.ascontiguousarray(x,'f4')
def inbetween(A,B,fa,fb,za,zb,s,lim=2.4):
    """frame at fraction s between A and B (fa: motion A->B, fb: motion B->A, za/zb: depth from fields); returns picture and depth"""
    A,B,fa,fb,za,zb=(_c(q) for q in (A,B,fa,fb,za,zb)); p=_P.submit(carry,A,za,fa,float(s),lim); q=_P.submit(carry,B,zb,fb,float(1-s),lim); o,z=merge(*p.result(),*q.result(),float(s)); fill(o,z,60); return o,z
def hh_(a,n): return 2*(a<n)
def speed(m,lo,hi,r=24):
    """0 where everything nearby moves less than lo pixels (fine fur is best averaged there), 1 above hi"""
    from scipy.ndimage import maximum_filter, gaussian_filter
    h,w=m.shape; q=m[:h//4*4,:w//4*4].reshape(h//4,4,w//4,4).max((1,3)); q=maximum_filter(q,2*(r//4)+1); t=np.clip((q-lo)/(hi-lo),0,1); t=gaussian_filter(t*t*(3-2*t),2.); t[t<.004]=0; t[t>.996]=1
    if t.max()==0: return np.zeros((h,w),'f4')
    import cv2; return cv2.resize(t.astype('f4'),(w,h),interpolation=cv2.INTER_LINEAR)
def shutter(A,z,f,s,n=9,lim=2.4):
    """average over the time the shutter is open (s = fraction of f travelled); f = motion to the next picture"""
    A,z,f=_c(A),_c(z),_c(f); m=np.hypot(f[...,0],f[...,1])*abs(s); wt=speed(m,4,8); soft=mblur(A,f,s)
    if wt.max()==0: return soft
    g=m>1.
    n=int(np.clip(np.percentile(m[g],99.5)/1.6,4,44)); r=int(min(m.max()/2,240))+3; ys,xs=np.where(g.any(1))[0],np.where(g.any(0))[0]; h,w=z.shape; y0,y1,x0,x1=max(ys[0]-r,0),min(ys[-1]+r+1,h),max(xs[0]-r,0),min(xs[-1]+r+1,w); a,d,e=A[y0:y1,x0:x1],z[y0:y1,x0:x1],f[y0:y1,x0:x1]
    # what stands at the frame edge goes on outside it: repeat the outermost pixels, so that nothing opens up when it moves in
    rim=lambda q:min(int(q.max()/2)+4,150) if q.max()>1 else 0; pt,pb,pl,pr=(rim(m[0]) if y0==0 else 0),(rim(m[-1]) if y1==h else 0),(rim(m[:,0]) if x0==0 else 0),(rim(m[:,-1]) if x1==w else 0); H_,W_=d.shape; pad=lambda q:_c(np.pad(q,((pt,pb),(pl,pr))+((0,0),)*(q.ndim-2),mode='edge')); a,d,e=pad(a),pad(d),pad(e); o=np.zeros_like(a)
    def one(i): c,zc=carry(a,d,e,((i+.5)/n-.5)*s,lim); zc[0]=np.minimum(zc[0],1e8); fill(c,zc,60); k=zc>BIG*.5; c[k]=a[k]; return c
    for c in _P.map(one,range(n)): o+=c
    u,b,l,r_=2*(y0>0),hh_(y1,h),2*(x0>0),hh_(x1,w); o=o[pt:pt+H_,pl:pl+W_]/n; out=A.copy(); out[y0+u:y1-b,x0+l:x1-r_]=o[u:len(o)-b,l:o.shape[1]-r_]; return soft*(1-wt[...,None])+out*wt[...,None]
class Frame:
    """one rendered moment: picture layers A, geometry depth g, motion to the neighbours fp / fn, camera record j"""
    def __init__(s,A,j,f,step=1.): s.A=_c(A); s.j=j; s.g,s.fp,s.fn=f; s.step=step
def middle(a,b,s):
    """computed in-between of two moments -> layers, depth, motion per step"""
    X,Y=np.concatenate([a.A,a.fn],-1),np.concatenate([b.A,-b.fp],-1); w=speed(np.maximum(np.hypot(a.fn[...,0],a.fn[...,1]),np.hypot(b.fp[...,0],b.fp[...,1])),12,24); q=betweenn(X,Y,a.fn,b.fp,a.g[...,None],b.g[...,None],s); g=.5*(a.g+b.g)
    if w.max()>0: o,g2=inbetween(X,Y,a.fn,b.fp,a.g,b.g,s); w=w[...,None]; q=q*(1-w)+o*w; g=np.where(w[...,0]>.01,g2,g).astype('f4')
    return q[...,:-2],g,q[...,-2:]
def halfpath(D,name,n):
    import os; p=f'{D}out/{name}h/{n:04d}.exr'; return p if os.path.exists(p) and os.path.exists(p[:-4]+'.json') else None
