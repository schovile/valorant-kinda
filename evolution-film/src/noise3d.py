# 128^3 x 4 tiling noise: R smooth perlin fbm, G perlin-worley, B worley fbm, A fine worley
import numpy as np,time
from numba import njit,prange
@njit(parallel=True,fastmath=True)
def worley(N,cells,seed):
    r=np.random.RandomState if False else None
    g=np.empty((cells,cells,cells,3),np.float32)
    s=np.uint32(seed)
    for i in range(cells):
        for j in range(cells):
            for k in range(cells):
                for c in range(3):
                    x=np.uint32((i*73856093)^(j*19349663)^(k*83492791)^(c*2654435761)^(seed*1299721)); x^=x>>np.uint32(16); x=np.uint32(x*np.uint32(0x7feb352d)); x^=x>>np.uint32(15); x=np.uint32(x*np.uint32(0x846ca68b)); x^=x>>np.uint32(16); g[i,j,k,c]=x/4294967296.
    o=np.empty((N,N,N),np.float32); f=cells/N
    for z in prange(N):
        for y in range(N):
            for x in range(N):
                a,b,c=z*f,y*f,x*f; i,j,k=int(a),int(b),int(c); m=9.
                for di in range(-1,2):
                    for dj in range(-1,2):
                        for dk in range(-1,2):
                            q=g[(i+di)%cells,(j+dj)%cells,(k+dk)%cells]; d=(i+di+q[0]-a)**2+(j+dj+q[1]-b)**2+(k+dk+q[2]-c)**2
                            if d<m: m=d
                o[z,y,x]=1-min(np.sqrt(m),1.)
    return o
@njit(parallel=True,fastmath=True)
def perlin(N,cells,seed):
    rs=np.empty((cells,cells,cells,3),np.float32)
    np.random.seed(seed)
    for i in range(cells):
        for j in range(cells):
            for k in range(cells):
                v=np.array([np.random.normal(),np.random.normal(),np.random.normal()]); v/=np.sqrt((v*v).sum()); rs[i,j,k]=v
    o=np.empty((N,N,N),np.float32); f=cells/N
    for z in prange(N):
        for y in range(N):
            for x in range(N):
                a,b,c=(z+.5)*f,(y+.5)*f,(x+.5)*f; i,j,k=int(a),int(b),int(c); u,v,w=a-i,b-j,c-k; s=0.
                fu,fv,fw=u*u*u*(u*(6*u-15)+10),v*v*v*(v*(6*v-15)+10),w*w*w*(w*(6*w-15)+10)
                for di in range(2):
                    for dj in range(2):
                        for dk in range(2):
                            q=rs[(i+di)%cells,(j+dj)%cells,(k+dk)%cells]; s+=(q[0]*(u-di)+q[1]*(v-dj)+q[2]*(w-dk))*(fu if di else 1-fu)*(fv if dj else 1-fv)*(fw if dk else 1-fw)
                o[z,y,x]=s
    return o
t=time.time(); N=128
P=sum(perlin(N,4*2**i,10+i)*.5**i for i in range(5)); P=(P-P.min())/(P.max()-P.min()); W=[worley(N,c,c) for c in (4,8,14,28,42)]
wf=W[0]*.6+W[1]*.3+W[2]*.1
R=np.clip((P-P.mean())/P.std()*.18+.5,0,1); pw=np.clip((P-(wf-1)*.9 -.2),0,2); 
G=np.clip((P*.55+wf*.75-.25),0,1); G=(G-G.min())/(G.max()-G.min()); B=W[1]*.55+W[2]*.3+W[3]*.15; A=W[3]*.6+W[4]*.4
V=np.stack([R,G,B,A],-1).astype('f4'); np.save('sea/noise.npy',V); print(V.shape,[ (round(float(V[...,i].mean()),2),round(float(V[...,i].std()),2)) for i in range(4)],round(time.time()-t,1),'s')
