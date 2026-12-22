# organelle volume in cell-local space: mitochondria, vesicles, reticulum, granules (128^3 x 4)
import numpy as np, time
from numba import njit, prange
rng=np.random.default_rng(4); t0=time.time(); N=128
def pt(rmin,rmax):
    while True:
        p=rng.uniform(-1,1,3); r=np.linalg.norm(p)
        if rmin<r<rmax and np.linalg.norm(p-np.array([.10,.05,-.06]))>.50: return p
NUC=np.array([.10,.05,-.06])
mito=[]
for i in range(78):                                      # curved sausages: 3-segment polylines
    p=pt(.30,.84); n=p/np.linalg.norm(p); d=np.cross(n,rng.normal(size=3)); d/=np.linalg.norm(d); L=rng.uniform(.07,.17); b=np.cross(n,d)*rng.uniform(-.06,.06); q=[p-d*L+b*.8,p-d*L*.3-b*.4,p+d*L*.35-b*.3,p+d*L+b]; r=rng.uniform(.026,.040)
    for a in range(3): mito.append([*q[a],*q[a+1],r])
mito=np.array(mito,'f4'); ves=np.array([[*pt(.25,.90),(rng.uniform(.018,.036) if rng.uniform()<.85 else rng.uniform(.05,.085))] for _ in range(170)],'f4')
@njit(parallel=True,fastmath=True)
def build(N,mito,ves,V,nuc):
    o=np.empty((N,N,N,4),np.float32); M=V.shape[0]
    def tri(c,x,y,z):
        x,y,z=(x%1.)*M,(y%1.)*M,(z%1.)*M; i,j,k=int(x),int(y),int(z); u,v,w=x-i,y-j,z-k; i%=M; j%=M; k%=M; i1,j1,k1=(i+1)%M,(j+1)%M,(k+1)%M
        return ((V[k,j,i,c]*(1-u)+V[k,j,i1,c]*u)*(1-v)+(V[k,j1,i,c]*(1-u)+V[k,j1,i1,c]*u)*v)*(1-w)+((V[k1,j,i,c]*(1-u)+V[k1,j,i1,c]*u)*(1-v)+(V[k1,j1,i,c]*(1-u)+V[k1,j1,i1,c]*u)*v)*w
    for k in prange(N):
        z=(k/(N-1)*2-1)*1.06
        for j in range(N):
            y=(j/(N-1)*2-1)*1.06
            for i in range(N):
                x=(i/(N-1)*2-1)*1.06; m=.12
                for q in range(len(mito)):
                    s=mito[q]; bx,by,bz=s[3]-s[0],s[4]-s[1],s[5]-s[2]; px,py,pz=x-s[0],y-s[1],z-s[2]
                    if px*px+py*py+pz*pz>.09: continue
                    h=min(max((px*bx+py*by+pz*bz)/(bx*bx+by*by+bz*bz),0.),1.); d=np.sqrt((px-h*bx)**2+(py-h*by)**2+(pz-h*bz)**2)-s[6]; m=min(m,d)
                v=.12
                for q in range(len(ves)):
                    s=ves[q]; d=(x-s[0])**2+(y-s[1])**2+(z-s[2])**2
                    if d<.05: v=min(v,np.sqrt(d)-s[3])
                rn=np.sqrt((x-nuc[0])**2+(y-nuc[1])**2+(z-nuc[2])**2); n=tri(0,x*.55+.2,y*.55,z*.55)+.35*tri(0,x*1.7,y*1.7+.3,z*1.7); ph=(rn*1.0+n*.55)*34; sh=np.exp(-((np.sin(ph))**2)*7.)*np.exp(-((rn-.52)/.17)**2)
                g=.6*tri(2,x*1.15,y*1.15,z*1.15)+.4*tri(3,x*.95+.4,y*.95,z*.95); o[k,j,i,0]=m; o[k,j,i,1]=v; o[k,j,i,2]=sh; o[k,j,i,3]=g
    return o
V=np.load('sea/noise.npy'); o=build(N,mito,ves,V,NUC.astype('f4')); g=o[...,3]; o[...,3]=np.clip((g-g.mean())/g.std()*.16+.5,0,1); np.save('cellw/organ.npy',o); print(o.shape,o[...,0].min(),o[...,1].min(),o[...,2].max(),round(time.time()-t0,1),'s')
