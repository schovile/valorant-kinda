"""Motion-exact temporal clean-up and 12 -> 24 fps in-betweens from depth + displacement layers."""
import numpy as np, math
from numba import njit, prange
def dirs(j):
    w,h=j['w'],j['h']; tx=j['sensor']/2/j['lens']; ty=tx*h/w; X,Y=np.meshgrid(((np.arange(w)+.5)/w*2-1)*tx,(1-(np.arange(h)+.5)/h*2)*ty); d=np.stack([X,Y,-np.ones_like(X)],-1); n=np.linalg.norm(d,axis=-1,keepdims=True); M=np.array(j['mw']); return (d/n)@M[:3,:3].T,M[:3,3]
def project(p,mw,lens,j):
    w,h=j['w'],j['h']; I=np.linalg.inv(np.array(mw)); q=p@I[:3,:3].T+I[:3,3]; f=w/2/(j['sensor']/2/lens); z=np.maximum(-q[...,2],1e-3); return w/2+q[...,0]/z*f-.5,h/2-q[...,1]/z*f-.5
@njit(nogil=True)
def nearest(z,f):
    """edge pixels follow the nearest surface around them, so that outlines do not leave ghosts"""
    h,w=z.shape; o=f.copy()
    for y in range(h):
        for x in range(w):
            q=z[y,x]; m=q; i=y; k=x
            for a in range(max(y-1,0),min(y+2,h)):
                for c in range(max(x-1,0),min(x+2,w)):
                    if z[a,c]<m: m=z[a,c]; i=a; k=c
            if m<.93*q: o[y,x,0]=f[i,k,0]; o[y,x,1]=f[i,k,1]
    return o
def flows(L,j):
    """pixel motion to previous and next frame"""
    d,o=dirs(j); p=o+d*np.minimum(L['Depth'],2000.)[...,:1]; h,w=p.shape[:2]; Y,X=np.mgrid[0:h,0:w].astype('f8'); r=[]
    for a,m,l in (('mvp','mwp','lensp'),('mvn','mwn','lensn')):
        q=p+(L[a][...,:3] if a in L else 0); x,y=project(q,j[m],j[l],j); r.append(np.stack([x-X,y-Y],-1).astype('f4'))
    zz=np.ascontiguousarray(L['Depth'][...,0],'f4'); return [nearest(zz,np.ascontiguousarray(q)) for q in r]
@njit(fastmath=True)
def bil(im,x,y,o):
    h,w=im.shape[:2]; x=min(max(x,0.),w-1.001); y=min(max(y,0.),h-1.001); i,k=int(x),int(y); u,v=x-i,y-k
    for c in range(im.shape[2]): o[c]=(im[k,i,c]*(1-u)+im[k,i+1,c]*u)*(1-v)+(im[k+1,i,c]*(1-u)+im[k+1,i+1,c]*u)*v
@njit(parallel=True,fastmath=True)
def taa(cur,prev,fp,k,slack):
    """blend with the motion-compensated previous result, limited to what the current neighbourhood allows"""
    h,w,_=cur.shape; out=np.empty_like(cur)
    for y in prange(h):
        t=np.empty(3,np.float32)
        for x in range(w):
            u,v=x+fp[y,x,0],y+fp[y,x,1]
            if u<0 or v<0 or u>w-1 or v>h-1: out[y,x]=cur[y,x]; continue
            bil(prev,u,v,t)
            for c in range(3):
                lo=1e9; hi=-1e9; m=0.; m2=0.; n=0
                for a in range(max(y-1,0),min(y+2,h)):
                    for b in range(max(x-1,0),min(x+2,w)): q=cur[a,b,c]; m+=q; m2+=q*q; n+=1
                m/=n; sd=math.sqrt(max(m2/n-m*m,0.)); lo,hi=m-slack*sd-.01*m,m+slack*sd+.01*m; z=min(max(t[c],lo),hi); out[y,x,c]=cur[y,x,c]*(1-k)+z*k
    return out
@njit(parallel=True,fastmath=True)
def between(A,B,fa,fb,za,zb,s):
    """frame at fraction s between A and B; fa: A->B motion, fb: B->A motion"""
    h,w,_=A.shape; out=np.empty_like(A)
    for y in prange(h):
        f=np.empty(2,np.float32); a=np.empty(3,np.float32); b=np.empty(3,np.float32); z=np.empty(1,np.float32)
        for x in range(w):
            u,v=float(x),float(y)
            for _ in range(4): bil(fa,u,v,f); u,v=x-s*f[0],y-s*f[1]
            bil(fa,u,v,f); ea=abs(u+s*f[0]-x)+abs(v+s*f[1]-y); ina=0<=u<=w-1 and 0<=v<=h-1; bil(A,u,v,a); bil(za,u,v,z); da=z[0]
            u,v=float(x),float(y)
            for _ in range(4): bil(fb,u,v,f); u,v=x-(1-s)*f[0],y-(1-s)*f[1]
            bil(fb,u,v,f); eb=abs(u+(1-s)*f[0]-x)+abs(v+(1-s)*f[1]-y); inb=0<=u<=w-1 and 0<=v<=h-1; bil(B,u,v,b); bil(zb,u,v,z); db=z[0]
            wa,wb=(1-s)/(.05+ea*ea),s/(.05+eb*eb)
            if not ina: wa*=1e-4
            if not inb: wb*=1e-4
            r=da/max(db,1e-3)                                     # disocclusion: trust the nearer surface
            if r>1.12: wa*=.15
            elif r<.89: wb*=.15
            t=wa+wb+1e-9
            for c in range(3): out[y,x,c]=(a[c]*wa+b[c]*wb)/t
    return out

@njit(parallel=True,fastmath=True)
def taan(cur,prev,fp,k,slack):
    """same as taa for any number of layers"""
    h,w,C=cur.shape; out=np.empty_like(cur)
    for y in prange(h):
        t=np.empty(C,np.float32)
        for x in range(w):
            u,v=x+fp[y,x,0],y+fp[y,x,1]
            if u<0 or v<0 or u>w-1 or v>h-1: out[y,x]=cur[y,x]; continue
            bil(prev,u,v,t)
            for c in range(C):
                m=0.; m2=0.; n=0
                for a in range(max(y-1,0),min(y+2,h)):
                    for b in range(max(x-1,0),min(x+2,w)): q=cur[a,b,c]; m+=q; m2+=q*q; n+=1
                m/=n; sd=math.sqrt(max(m2/n-m*m,0.)); lo,hi=m-slack*sd-.01*m,m+slack*sd+.01*m; z=min(max(t[c],lo),hi); out[y,x,c]=cur[y,x,c]*(1-k)+z*k
    return out
@njit(parallel=True,fastmath=True)
def betweenn(A,B,fa,fb,za,zb,s):
    h,w,C=A.shape; out=np.empty_like(A)
    for y in prange(h):
        f=np.empty(2,np.float32); a=np.empty(C,np.float32); b=np.empty(C,np.float32); z=np.empty(1,np.float32)
        for x in range(w):
            u,v=float(x),float(y)
            for _ in range(4): bil(fa,u,v,f); u,v=x-s*f[0],y-s*f[1]
            bil(fa,u,v,f); ea=abs(u+s*f[0]-x)+abs(v+s*f[1]-y); ina=0<=u<=w-1 and 0<=v<=h-1; bil(A,u,v,a); bil(za,u,v,z); da=z[0]
            u,v=float(x),float(y)
            for _ in range(4): bil(fb,u,v,f); u,v=x-(1-s)*f[0],y-(1-s)*f[1]
            bil(fb,u,v,f); eb=abs(u+(1-s)*f[0]-x)+abs(v+(1-s)*f[1]-y); inb=0<=u<=w-1 and 0<=v<=h-1; bil(B,u,v,b); bil(zb,u,v,z); db=z[0]
            wa,wb=(1-s)/(.05+ea*ea),s/(.05+eb*eb)
            if not ina: wa*=1e-4
            if not inb: wb*=1e-4
            r=da/max(db,1e-3)
            if r>1.12: wa*=.15
            elif r<.89: wb*=.15
            t=wa+wb+1e-9
            for c in range(C): out[y,x,c]=(a[c]*wa+b[c]*wb)/t
    return out
