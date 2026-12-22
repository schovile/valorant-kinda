"""3D fire: buoyant reacting gas on a grid (MacCormack advection, exact DCT pressure solve, vorticity confinement), rendered as glowing soot."""
import numpy as np, math, os, sys, time
from numba import njit, prange
from scipy.fft import dctn, idctn
D=os.path.dirname(os.path.abspath(__file__))+'/'
from veil import h01
@njit(fastmath=True)
def _s(a,x,y,z):
    n,m,k=a.shape; x=min(max(x,0.),n-1.001); y=min(max(y,0.),m-1.001); z=min(max(z,0.),k-1.001); i,j,l=int(x),int(y),int(z); u,v,w=x-i,y-j,z-l
    return ((a[i,j,l]*(1-w)+a[i,j,l+1]*w)*(1-v)+(a[i,j+1,l]*(1-w)+a[i,j+1,l+1]*w)*v)*(1-u)+((a[i+1,j,l]*(1-w)+a[i+1,j,l+1]*w)*(1-v)+(a[i+1,j+1,l]*(1-w)+a[i+1,j+1,l+1]*w)*v)*u
@njit(parallel=True,fastmath=True)
def advect(F,U,V,W,c,out):
    """MacCormack with clamping; F [q,x,y,z]; c = dt/dx"""
    Q,n,m,k=F.shape
    for i in prange(n):
        for j in range(m):
            for l in range(k):
                x,y,z=i-c*U[i,j,l],j-c*V[i,j,l],l-c*W[i,j,l]
                for q in range(Q): out[q,i,j,l]=_s(F[q],x,y,z)
    return out
@njit(parallel=True,fastmath=True)
def correct(F,A,U,V,W,c,out):
    Q,n,m,k=F.shape
    for i in prange(n):
        for j in range(m):
            for l in range(k):
                x,y,z=i+c*U[i,j,l],j+c*V[i,j,l],l+c*W[i,j,l]; x0,y0,z0=min(max(i-c*U[i,j,l],0.),n-1.001),min(max(j-c*V[i,j,l],0.),m-1.001),min(max(l-c*W[i,j,l],0.),k-1.001); a,b,d=int(x0),int(y0),int(z0)
                for q in range(Q):
                    v=A[q,i,j,l]+.5*(F[q,i,j,l]-_s(A[q],x,y,z)); f=F[q]; lo=min(f[a,b,d],f[a+1,b,d],f[a,b+1,d],f[a+1,b+1,d],f[a,b,d+1],f[a+1,b,d+1],f[a,b+1,d+1],f[a+1,b+1,d+1]); hi=max(f[a,b,d],f[a+1,b,d],f[a,b+1,d],f[a+1,b+1,d],f[a,b,d+1],f[a+1,b,d+1],f[a,b+1,d+1],f[a+1,b+1,d+1]); out[q,i,j,l]=min(max(v,lo),hi)
    return out
@njit(parallel=True,fastmath=True)
def forces(U,V,W,T,dx,dt,buoy,eps,CX,CY,CZ,M):
    n,m,k=U.shape
    for i in prange(1,n-1):
        for j in range(1,m-1):
            for l in range(1,k-1):
                a=(W[i,j+1,l]-W[i,j-1,l]-V[i,j,l+1]+V[i,j,l-1])*.5; b=(U[i,j,l+1]-U[i,j,l-1]-W[i+1,j,l]+W[i-1,j,l])*.5; c=(V[i+1,j,l]-V[i-1,j,l]-U[i,j+1,l]+U[i,j-1,l])*.5; CX[i,j,l]=a; CY[i,j,l]=b; CZ[i,j,l]=c; M[i,j,l]=math.sqrt(a*a+b*b+c*c)
    for i in prange(2,n-2):
        for j in range(2,m-2):
            for l in range(2,k-2):
                gx,gy,gz=M[i+1,j,l]-M[i-1,j,l],M[i,j+1,l]-M[i,j-1,l],M[i,j,l+1]-M[i,j,l-1]; g=1/(math.sqrt(gx*gx+gy*gy+gz*gz)+1e-5); gx*=g; gy*=g; gz*=g; e=eps*dt/dx*min(T[i,j,l]*4+.15,1.)
                U[i,j,l]+=e*(gy*CZ[i,j,l]-gz*CY[i,j,l]); V[i,j,l]+=e*(gz*CX[i,j,l]-gx*CZ[i,j,l]); W[i,j,l]+=e*(gx*CY[i,j,l]-gy*CX[i,j,l])+dt*buoy*T[i,j,l]
@njit(parallel=True,fastmath=True)
def smooth(F,k,out):
    """gentle diffusion, kills the grid-scale mode the pressure solve cannot see"""
    Q,n,m,l_=F.shape
    for i in prange(n):
        a,b=max(i-1,0),min(i+1,n-1)
        for j in range(m):
            c,d=max(j-1,0),min(j+1,m-1)
            for l in range(l_):
                e,f=max(l-1,0),min(l+1,l_-1)
                for q in range(Q): v=F[q,i,j,l]; out[q,i,j,l]=v+k*(F[q,a,j,l]+F[q,b,j,l]+F[q,i,c,l]+F[q,i,d,l]+F[q,i,j,e]+F[q,i,j,f]-6*v)
    return out
class Fire:
    """x,y horizontal, z up; dx metres; src(t,X,Y)->(strength map) at the base"""
    def __init__(s,n=(96,96,160),dx=.0105,seed=0,buoy=15.,cool=2.3,eps=.10,visc=.05,kap=None,base=4,wind=(0,0),smoke=False,force=None,off=(0,0)):
        s.n=n; s.dx=dx; s.sm=smoke; s.force=force; s.b=buoy; s.visc=visc; s.kap=visc*.12 if kap is None else kap; s.cool=cool; s.eps=eps; s.base=base; s.wind=wind; z=lambda:np.zeros(n,'f4'); s.U,s.V,s.W,s.T,s.Y=z(),z(),z(),z(),z(); s.tmp=[z() for _ in range(4)]; k=[np.cos(np.pi*np.arange(q)/q)*2-2 for q in n]; L=k[0][:,None,None]+k[1][None,:,None]+k[2][None,None,:]; L[0,0,0]=1; s.L=L.astype('f4'); x=(np.arange(n[0])-(n[0]-1)/2)*dx; y=(np.arange(n[1])-(n[1]-1)/2)*dx; s.X,s.Yy=np.meshgrid(x-off[0],y-off[1],indexing='ij'); s.r=np.random.default_rng(seed); s.t=0
        e=np.ones(n,'f4'); w=8
        for a in range(3):
            q=np.minimum(np.arange(n[a]),n[a]-1-np.arange(n[a])) if a<2 else n[a]-1-np.arange(n[a]); g=np.clip(q/w,0,1)**.5; e*=g.reshape([-1 if b==a else 1 for b in range(3)]).astype('f4')
        s.edge=e
    def project(s,div=None):
        U,V,W=s.U,s.V,s.W; d=np.zeros(s.n,'f4'); d[:-1]+=.5*(U[1:]+U[:-1]); d[1:]-=.5*(U[1:]+U[:-1]); d[:,:-1]+=.5*(V[:,1:]+V[:,:-1]); d[:,1:]-=.5*(V[:,1:]+V[:,:-1]); d[:,:,:-1]+=.5*(W[:,:,1:]+W[:,:,:-1]); d[:,:,1:]-=.5*(W[:,:,1:]+W[:,:,:-1])
        if div is not None: d-=div*s.dx
        p=dctn(d,type=2,workers=4,norm='ortho'); p/=s.L; p[0,0,0]=0; p=idctn(p,type=2,workers=4,norm='ortho'); g=np.diff(p,axis=0); U[:-1]-=.5*g; U[1:]-=.5*g; g=np.diff(p,axis=1); V[:,:-1]-=.5*g; V[:,1:]-=.5*g; g=np.diff(p,axis=2); W[:,:,:-1]-=.5*g; W[:,:,1:]-=.5*g
    def step(s,dt,src):
        b=s.base; m=src(s.t,s.X,s.Yy).astype('f4'); 
        for l in range(1,b+1): q=np.clip(m*(1-.10*l),0,1); s.T[:,:,l]=np.maximum(s.T[:,:,l],q); s.Y[:,:,l]=np.maximum(s.Y[:,:,l],q); s.W[:,:,l]+=(q*.35-s.W[:,:,l]*q)*.5
        forces(s.U,s.V,s.W,s.T,s.dx,dt,s.b,s.eps,*s.tmp); s.U+=dt*s.wind[0]*(s.T>.01); s.V+=dt*s.wind[1]*(s.T>.01); burn=None if s.sm else s.T*(s.Y>.02)*1.1; (s.force(s.t,dt,s) if s.force else None); s.project(burn); s.U*=s.edge; s.V*=s.edge; s.W*=np.maximum(s.edge,.2)
        F=np.stack([s.U,s.V,s.W,s.T,s.Y]); c=dt/s.dx; A=np.empty_like(F); advect(F,s.U,s.V,s.W,c,A); O=np.empty_like(F); correct(F,A,s.U,s.V,s.W,c,O); A[:]=O; smooth(A[:3],s.visc,O[:3]); smooth(A[3:],s.kap,O[3:]); s.U,s.V,s.W,s.T,s.Y=[O[i].copy() for i in range(5)]; s.T*=s.edge; s.Y*=s.edge
        if s.sm: s.T=np.maximum(s.T*(1-dt*s.cool),0).astype('f4'); s.Y=np.maximum(s.Y*(1-dt*.22),0).astype('f4'); s.t+=dt; return
        s.T=(s.T**-3+3*s.cool*dt*1.6)**(-1/3) if False else np.maximum(s.T-dt*s.cool*(.16+s.T**2.2*1.15)*(s.T>0),0).astype('f4'); s.Y=np.maximum(s.Y-dt*1.6*(.25+s.Y),0).astype('f4'); s.t+=dt
@njit(parallel=True,fastmath=True)
def march(T,Y,o,dirs,org,dx,n,step,zoff,em,tau,zl=np.zeros((1,1),np.float32)):
    """emission through soot; org = world position of grid centre at the base; em: 3 colour bands"""
    H,W,_=dirs.shape; nx,ny,nz=T.shape; hx,hy,hz=(nx-1)/2*dx,(ny-1)/2*dx,(nz-1)*dx
    for j in prange(H):
        for i in range(W):
            d0,d1,d2=dirs[j,i,0],dirs[j,i,1],dirs[j,i,2]; t0=0.; t1=1e9
            for a in range(3):
                O=o[a]-org[a]; d=dirs[j,i,a]; lo,hi=(-hx,hx) if a==0 else ((-hy,hy) if a==1 else (0.,hz)); d=d if abs(d)>1e-9 else 1e-9; q0,q1=(lo-O)/d,(hi-O)/d
                if q0>q1: q0,q1=q1,q0
                t0=max(t0,q0); t1=min(t1,q1)
            if zl.shape[0]>1: t1=min(t1,zl[j,i])
            r=g=b=0.; tr=1.
            if t1>t0:
                t=t0+step*h01(i,j,0)
                while t<t1:
                    x=(o[0]+d0*t-org[0]+hx)/dx; y=(o[1]+d1*t-org[1]+hy)/dx; z=(o[2]+d2*t-org[2])/dx; h=_s(T,x,y,z)
                    if h>.03:
                        q=min(max((h-.10)/.24,0.),1.); q=q*q*(3-2*q); c=min(max((h-.62)/.38,0.),1.); e=q*(1-.72*c*c*(3-2*c)); k=step*tau; r+=tr*e*k*em[0]*(.55+.45*min(h/.42,1.)); g+=tr*e*k*em[1]*min(h/.50,1.)**1.5; b+=tr*e*k*em[2]*min(h/.60,1.)**3.2+tr*k*.012*max(h-.7,0.); tr*=math.exp(-e*k*.055)
                    t+=step
            n[j,i,0]=r; n[j,i,1]=g; n[j,i,2]=b; n[j,i,3]=1-tr
    return n
@njit(parallel=True,fastmath=True)
def smoke(S,o,dirs,org,dx,n,step,zl,LP,LC,LR,amb,dens):
    """thin smoke: single scattering from point lights LP [k,3] with colour LC and radius LR plus ambient light; premultiplied colour + opacity"""
    H,W,_=dirs.shape; nx,ny,nz=S.shape; hx,hy,hz=(nx-1)/2*dx,(ny-1)/2*dx,(nz-1)*dx
    for j in prange(H):
        for i in range(W):
            d0,d1,d2=dirs[j,i,0],dirs[j,i,1],dirs[j,i,2]; t0=0.; t1=1e9
            for a in range(3):
                O=o[a]-org[a]; d=dirs[j,i,a]; lo,hi=(-hx,hx) if a==0 else ((-hy,hy) if a==1 else (0.,hz)); d=d if abs(d)>1e-9 else 1e-9; q0,q1=(lo-O)/d,(hi-O)/d
                if q0>q1: q0,q1=q1,q0
                t0=max(t0,q0); t1=min(t1,q1)
            t1=min(t1,zl[j,i]); r=g=b=0.; tr=1.
            if t1>t0:
                t=t0+step*h01(i,j,0)
                while t<t1:
                    X,Y,Z=o[0]+d0*t,o[1]+d1*t,o[2]+d2*t; h=_s(S,(X-org[0]+hx)/dx,(Y-org[1]+hy)/dx,(Z-org[2])/dx)
                    if h>.002:
                        k=1-math.exp(-h*dens*step); c0,c1,c2=amb[0],amb[1],amb[2]
                        for q in range(LP.shape[0]): D2=(X-LP[q,0])**2+(Y-LP[q,1])**2+(Z-LP[q,2])**2+LR[q]**2; c0+=LC[q,0]/D2; c1+=LC[q,1]/D2; c2+=LC[q,2]/D2
                        r+=tr*k*c0; g+=tr*k*c1; b+=tr*k*c2; tr*=1-k
                    t+=step
            n[j,i,0]=r; n[j,i,1]=g; n[j,i,2]=b; n[j,i,3]=1-tr
    return n
def spots(seed,K,R,r0,fmin=.6,fmax=2.2):
    """wandering hot spots"""
    r=np.random.default_rng(seed); a=r.uniform(0,6.28,K); rad=R*np.sqrt(r.uniform(.02,1,K)); P=np.stack([rad*np.cos(a),rad*np.sin(a)],-1); f=r.uniform(fmin,fmax,(K,3)); p=r.uniform(0,6.28,(K,3)); s=r.uniform(.7,1.3,K)*r0
    def src(t,X,Y):
        o=0
        for i in range(K): I=.62+.38*math.sin(f[i,0]*2.1*t+p[i,0])+.25*math.sin(f[i,1]*5.3*t+p[i,1]); x=P[i,0]+.18*r0*math.sin(f[i,2]*2*t+p[i,2]); y=P[i,1]+.18*r0*math.cos(f[i,1]*2*t+p[i,0]); o=np.maximum(o,np.clip(I,0,1.1)*np.clip(1.35-np.sqrt((X-x)**2+(Y-y)**2)/s[i],0,1))
        return o
    return src
def run(name,frames,warm,fire,src,sub=2,fps=24,env=None):
    """store temperature fields as uint8 plus the light curves"""
    out=np.lib.format.open_memmap(D+f'fire/{name}.npy','w+','u1',(frames,)+fire.n); lum=np.zeros((frames,2)); t0=time.time(); h=fire.n[2]
    for k in range(-warm,frames):
        for q in range(sub): fire.step(1/fps/sub,(lambda t,X,Y:src(t,X,Y)*(env((k+q/sub)/fps) if env else 1)))
        if k>=0: T=fire.T; out[k]=np.clip((fire.Y if fire.sm else T)*255,0,255).astype('u1'); e=np.clip((T-.10)/.24,0,1)**2*T; z=e.sum((0,1)); lum[k]=[z[:h//4].sum(),z[h//4:].sum()]
        if k%24==0: print(name,k,round((time.time()-t0)/(k+warm+1),2),'s/frame  Tmax',fire.T.max().round(2),'vmax',np.abs(fire.W).max().round(2),flush=True)
    out.flush(); np.save(D+f'fire/{name}_lum.npy',lum*fire.dx**3); print(name,'DONE',flush=True)
def view(T,W,H,cam=(0,-2.2,.6),tgt=(0,0,.5),fov=40,dx=.0105,step=.006,em=(1.,.40,.085),tau=26.):
    o=np.array(cam,float); z=np.array(tgt)-o; z/=np.linalg.norm(z); x=np.cross(z,[0,0,1.]); x/=np.linalg.norm(x); y=np.cross(x,z); t=math.tan(math.radians(fov)/2); X,Y=np.meshgrid(((np.arange(W)+.5)/W*2-1)*t,(1-(np.arange(H)+.5)/H*2)*t*H/W); d=z+X[...,None]*x+Y[...,None]*y; d/=np.linalg.norm(d,axis=-1,keepdims=True); n=np.zeros((H,W,4)); return march((T.astype('f4')/255 if T.dtype==np.uint8 else T),T.astype('f4')*0,o,d,np.zeros(3),dx,n,step,0.,np.array(em),tau)
if __name__=='__main__':
    if sys.argv[1]=='test':
        from PIL import Image
        from sea import tone
        f=Fire((64,64,112),.0155,1); s=spots(3,9,.17,.085); t0=time.time(); ims=[]
        for k in range(int(sys.argv[2])):
            f.step(1/48,s); f.step(1/48,s)
            if k in (30,38,46,54): ims.append(tone(view(f.T,260,400,dx=.0155,tgt=(0,0,.62),fov=42)[...,:3],1.))
        print(round((time.time()-t0)/k,3),'s/frame',f.T.max(),f.W.max()); Image.fromarray((np.concatenate(ims,1)*255).astype('u1')).save(D+'fire/test.png')
