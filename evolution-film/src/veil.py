"""Flight through a cloud: 3D noise marched at low resolution, used between the satellite view and the sea."""
import numpy as np, math, os
from numba import njit, prange
D=os.path.dirname(os.path.abspath(__file__))+'/'
@njit(fastmath=True)
def tri(v,x,y,z):
    n=v.shape[0]; x=x%n; y=y%n; z=z%n; i,j,k=int(x),int(y),int(z); a,b,c=x-i,y-j,z-k; i%=n; j%=n; k%=n; I,J,K=(i+1)%n,(j+1)%n,(k+1)%n
    return ((v[i,j,k]*(1-c)+v[i,j,K]*c)*(1-b)+(v[i,J,k]*(1-c)+v[i,J,K]*c)*b)*(1-a)+((v[I,j,k]*(1-c)+v[I,j,K]*c)*(1-b)+(v[I,J,k]*(1-c)+v[I,J,K]*c)*b)*a
@njit(fastmath=True)
def fbm(v,x,y,z):
    s=0.; a=.55; 
    for o in range(4): s+=a*tri(v,x,y,z); x=x*2.03+17.1; y=y*2.03+5.7; z=z*2.03+9.2; a*=.5
    return s
@njit
def h01(i,j,s):
    h=np.uint32(i*374761393+j*668265263+s*1274126177); h=np.uint32((h^(h>>np.uint32(13)))*np.uint32(1274126177)); return float(h^(h>>np.uint32(16)))/4294967296.
@njit(parallel=True,fastmath=True)
def march(v,W,H,cz,cov,o,seed,dens):
    """camera flies along +z through noise space; cov(z) given as table over 256 units from the camera path"""
    N=40; far=62.
    for j in prange(H):
        for i in range(W):
            dx=(i+.5-W/2)/W*1.15; dy=(H/2-j-.5)/W*1.15; n=1/math.sqrt(1+dx*dx+dy*dy); tr=1.; c=0.; b=0.; t=far/N*h01(i,j,seed)*.55+.3
            for q in range(N):
                z=cz+t*n; u=min(max(z,0.),cov.size-1.001); k=int(u); cv=cov[k]*(1-u+k)+cov[k+1]*(u-k)
                if cv>.001:
                    X=dx*t*n+40.; Y=dy*t*n+70.; f=fbm(v,X*.52,Y*.52,z*.52); d=min(max((f-(.62-.50*cv))/.16,0.),1.)*cv
                    if d>.003: g=tri(v,X*.30-1.4,Y*.30+2.2,z*.30+1.); a=1-math.exp(-d*dens*far/N*(.5+t*.02)); l=.60+.46*min(max((f-g)*-1.1+.62,0.),1.)+.10*dy*2; c+=tr*a*l; b+=tr*a; tr*=1-a
                    if tr<.01: break
                t+=far/N*(.55+.9*q/N)
            o[j,i,0]=c; o[j,i,1]=1-tr
    return o
class Veil:
    """alpha and brightness for time u (s) relative to the moment of full white"""
    def __init__(s):
        v=np.load(D+'sea/noise.npy').astype('f4'); v=v if v.ndim==3 else v[...,0]; v=(v-v.min())/(v.max()-v.min()); s.v=np.ascontiguousarray(v); z=np.arange(420.); s.c=np.clip(np.minimum((z-112)/72.,(276-z)/66.),0,1); s.c=s.c**1.2
    def at(s,u,W=480,H=270):
        """returns (rgb premultiplied, alpha) low resolution"""
        cz=168.+u*92.; o=np.zeros((H,W,2)); n=3
        for q in range(n): o+=march(s.v,W,H,cz+q*1.1,s.c,np.zeros((H,W,2)),q+int(u*24)*3,.30)
        o/=n; full=float(np.clip(1-abs(u)/.16,0,1)); a=o[...,1:]*(1-full)+full; l=np.where(o[...,1:]>.02,o[...,:1]/np.maximum(o[...,1:],.02),.8); from scipy.ndimage import gaussian_filter as gf; return gf(l[...,0],1.6)[...,None],gf(a[...,0],1.3)[...,None]
if __name__=='__main__':
    import time; from PIL import Image
    V=Veil(); t0=time.time(); R=[]
    for u in (-1.05,-.8,-.6,-.4,-.2,0,.2,.4,.6,.8): l,a=V.at(u); print(u,a.mean().round(3),l.mean().round(3)); R.append((np.array([.03,.07,.17])*(1-a)+np.array([.90,.94,1.0])*l*a))
    print(round((time.time()-t0)/10,2),'s'); Image.fromarray((np.clip(np.concatenate([np.concatenate(R[:5],1),np.concatenate(R[5:],1)]),0,1)*255).astype('u1')).resize((2000,450)).save(D+'chk/veil.png')
