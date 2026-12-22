"""Shots 2-3 - out of the cloud, down to the swell, through the surface and into the deep."""
import numpy as np, math, ctypes as C, os, sys, time, concurrent.futures as cf
from numba import njit, prange
from scipy.ndimage import gaussian_filter
from waves import Sea
D=os.path.dirname(os.path.abspath(__file__))+'/'
lib=C.CDLL(D+'libsea.so'); lib.sea_height.restype=C.c_float
fp=lambda a:a.ctypes.data_as(C.POINTER(C.c_float)); f3=lambda *v:fp(np.array(v,'f4')); I=C.c_int; F=C.c_float
NT=int(os.environ.get('NT','4')); pool=cf.ThreadPoolExecutor(NT)
def rows(fn,H,step=24):
    list(pool.map(lambda y:fn(y,min(y+step,H)),range(0,H,step)))
EL=24.0; SUNAZ=0.0                                     # sun ahead of the camera (+z)
L=np.array([math.sin(SUNAZ)*math.cos(math.radians(EL)),math.sin(math.radians(EL)),math.cos(SUNAZ)*math.cos(math.radians(EL))])
ESUN=np.array([74.,64.,45.]); LW=np.array([.030,.27,.66]); AMB=np.array([6.3,10.7,19.0])
_s=math.sqrt(1-(1-L[1]**2)/1.34**2); LR=np.array([-L[0]/1.34,-_s,-L[2]/1.34])
VOL=np.load(D+'sea/noise.npy').astype('f4'); SKY=np.load(D+'sea/sky24.npy').astype('f4').copy()
az=SKY[250].sum(-1); AZ0=float((np.argmax(np.convolve(np.r_[az,az],np.ones(41),'same')[20:1044])+20)%1024+.5)/1024
LS=(420.,56.7,8.1); sea=Sea(U=6.8,wind=2.5,Ls=LS,seed=11,choppy=1.2,swell=.55)
def cloud_panorama(W=16384,H=3200,cam=250.,base=680.,top=2300.,cover=.47,tag='a'):
    f=D+f'sea/pano_{tag}.npy'
    if os.path.exists(f): return np.load(f)
    o=np.zeros((H,W,3),'f4')
    rows(lambda a,b:lib.cloud_pano(fp(o),I(W),I(H),I(a),I(b),fp(VOL),fp(SKY),F(AZ0),f3(*L),f3(*ESUN),f3(*AMB),F(cam),F(base),F(top),F(cover)),H,8); o=o.reshape(H//2,2,W//2,2,3).mean((1,3)).copy(); np.save(f,o); return o
def blurpano(P):
    H,W,_=P.shape; b=P[:H//8*8,:W//8*8].reshape(H//8,8,W//8,8,3).mean((1,3)); return np.stack([gaussian_filter(b[...,c],(5,10),mode=('nearest','wrap')) for c in range(3)],-1).astype('f4').copy()
@njit(parallel=True,fastmath=True)
def splat(F1,F2,L1,L2,N,M,D,dz,sx,sy,sz,mx,mz,out):
    """photons refracted through the real surface, collected on D depth slices (dz*k^2 metres)"""
    k=int(round(L1/L2)); eta=1/1.34
    for q in prange(D):
        dep=dz*q*q; o=out[q]; o[:]=0
        for j in range(M):
            for i in range(M):
                a=i*N/M; b=j*N/M; ia,ib=int(a),int(b); fa,fb=a-ia,b-ib; ia1,ib1=(ia+1)%N,(ib+1)%N
                w0,w1,w2,w3=(1-fa)*(1-fb),fa*(1-fb),(1-fa)*fb,fa*fb
                gx=F1[ib,ia,3]*w0+F1[ib,ia1,3]*w1+F1[ib1,ia,3]*w2+F1[ib1,ia1,3]*w3; gz=F1[ib,ia,4]*w0+F1[ib,ia1,4]*w1+F1[ib1,ia,4]*w2+F1[ib1,ia1,4]*w3
                hx=F1[ib,ia,1]; hz=F1[ib,ia,2]
                a=(i*N*k/M)%N; b=(j*N*k/M)%N; ia,ib=int(a),int(b); fa,fb=a-ia,b-ib; ia1,ib1=(ia+1)%N,(ib+1)%N
                w0,w1,w2,w3=(1-fa)*(1-fb),fa*(1-fb),(1-fa)*fb,fa*fb
                gx+=F2[ib,ia,3]*w0+F2[ib,ia1,3]*w1+F2[ib1,ia,3]*w2+F2[ib1,ia1,3]*w3; gz+=F2[ib,ia,4]*w0+F2[ib,ia1,4]*w1+F2[ib1,ia,4]*w2+F2[ib1,ia1,4]*w3
                n=1/math.sqrt(1+gx*gx+gz*gz); nx,ny,nz=-gx*n,n,-gz*n; ci=nx*sx+ny*sy+nz*sz
                t=eta*ci-math.sqrt(max(1-eta*eta*(1-ci*ci),0.)); rx,ry,rz=t*nx-eta*sx,t*ny-eta*sy,t*nz-eta*sz
                x=(i*L1/M+hx+(rx/-ry-mx)*dep)/L1; z=(j*L1/M+hz+(rz/-ry-mz)*dep)/L1
                x=(x-math.floor(x))*N*2; z=(z-math.floor(z))*N*2; ix,iz=int(x),int(z); fx,fz=x-ix,z-iz; X=N*2; ix%=X; iz%=X; ix1,iz1=(ix+1)%X,(iz+1)%X
                o[iz,ix]+=(1-fx)*(1-fz); o[iz,ix1]+=fx*(1-fz); o[iz1,ix]+=(1-fx)*fz; o[iz1,ix1]+=fx*fz
        o*=(N*2)**2/(M*M)
CD,CDZ=16,.21
def caustics(F_,M=1536):
    N=F_[1].shape[0]; o=np.zeros((CD,N*2,N*2),'f4'); splat(F_[1],F_[2],LS[1],LS[2],N,M,CD,CDZ,L[0],L[1],L[2],LR[0]/-LR[1],LR[2]/-LR[1],o)
    px=LS[1]/(N*2)
    list(pool.map(lambda q:gaussian_filter(o[q],.65+(CDZ*q*q)*.0042/px,output=o[q],mode='wrap'),range(CD))); return o
SA=np.array([.235,.066,.0215]); SS=np.array([.0050,.0098,.0165])
class R:
    def __init__(s): s.P=cloud_panorama(); s.PB=blurpano(s.P)
    def frame(s,t,pos,look,roll=0,fov=62,W=960,H=540,spp=4,steps=64,k=0,amb=1.0,glow=1.0,near=.11,FF=None,CA=None):
        FF=FF or sea.fields(t); under=pos[1]<3.0; CA=CA if CA is not None else (caustics(FF) if under else np.ones((CD,1024,1024),'f4'))
        Z=np.array(look,float); Z/=np.linalg.norm(Z); X=np.cross([0,1.,0],Z); X/=np.linalg.norm(X); Y=np.cross(Z,X); a=math.radians(roll); X,Y=X*math.cos(a)+Y*math.sin(a),Y*math.cos(a)-X*math.sin(a)
        HN=2048; da,db=.028,.34; HA=np.empty((HN,HN),'f4'); HB=np.empty((HN,HN),'f4'); hi=pos[1]>25
        for A,dx in ((HA,da),(HB,db)):
            if hi and dx==da: A[:]=0; continue
            rows(lambda a,b:lib.bake_rows(fp(A),I(HN),I(a),I(b),F(pos[0]),F(pos[2]),F(dx),fp(FF[0]),fp(FF[1]),fp(FF[2]),f3(*LS),C.c_bool(dx==da)),HN,64)
        Yw=max(float(HB.max()),-float(HB.min()),float(HA.max()))+.02
        cam=np.array([*pos,*X,*Y,*Z],'f4'); o=np.zeros((H,W,3),'f4'); d=np.zeros((H,W),'f4'); tf=math.tan(math.radians(fov)/2)*H/W
        rows(lambda a,b:lib.sea_rows(fp(o),I(W),I(H),I(a),I(b),I(spp),I(k),fp(cam),F(tf),fp(FF[0]),fp(FF[1]),fp(FF[2]),f3(*LS),I(512),fp(s.P),I(s.P.shape[1]),I(s.P.shape[0]),fp(s.PB),I(s.PB.shape[1]),I(s.PB.shape[0]),f3(*L),f3(*ESUN),f3(*LW),fp(VOL),
             fp(CA),I(1024),I(CD),F(LS[1]),F(CDZ),f3(*LR),f3(*SA),f3(*SS),F(amb),F(glow),I(steps),F(near),fp(d),fp(HA),fp(HB),I(HN),f3(pos[0],pos[2],da if not hi else 1e-6,db,Yw)),H,16)
        return o,d
def seah(FF,x,z): return lib.sea_height(fp(FF[0]),fp(FF[1]),fp(FF[2]),F(LS[0]),F(LS[1]),F(LS[2]),I(512),F(x),F(z))
def tone(x,ev=1.):
    """filmic curve with a path to white: very bright colours lose saturation the way film and sensors do"""
    x=np.maximum(x*ev,0).astype('f4'); l=(x@np.array([.25,.60,.15],'f4'))[...,None]; w=1-np.exp(-np.maximum(l-.35,0)*.55); x=np.maximum(l+(x-l)*(1.04-.62*w),0)
    a=np.clip(x*(2.51*x+.03)/(x*(2.43*x+.59)+.14),0,1); return np.where(a<=.0031308,a*12.92,1.055*np.maximum(a,1e-9)**(1/2.4)-.055)
if __name__=='__main__':
    from PIL import Image
    t0=time.time(); r=R(); print('pano',r.P.shape,round(time.time()-t0,1),'s sun az',AZ0); P=r.P
    Image.fromarray((tone(P[::-1][:, 1536:4608][::2,::2],.055)*255).astype('u1')).save('sea/pano.png')
    ims=[]
    FF=sea.fields(4.); h=seah(FF,0,0); print('h',h)
    y=-.62; d=(math.sin(y),math.cos(y))
    for (pos,look,ev,kw) in [((0,450,0),(d[0],-.62,d[1]),.075,{}),((0,8,0),(d[0],-.12,d[1]),.075,{}),((0,h+.45,0),(d[0],-.03,d[1]),.075,{}),((0,h+.0,0),(d[0]+.1,.03,d[1]),.09,{}),((0,h-1.6,0),(-.35,.42,1),.17,{}),((0,h-9,0),(-.25,.62,1),.30,{})]:
        t0=time.time(); o,dd=r.frame(4.,pos,look,FF=FF,spp=4,W=640,H=360,**kw); print(pos,round(time.time()-t0,2),'s',o.mean((0,1)).round(2)); ims.append((tone(o,ev)*255).astype('u1'))
    Image.fromarray(np.concatenate([np.concatenate(ims[:3],1),np.concatenate(ims[3:],1)])).save('sea/t1.png')
