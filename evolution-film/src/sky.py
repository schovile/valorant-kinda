"""night sky from Gaia DR3 star counts: smooth glow of the Milky Way plus individual stars that follow the same density"""
import numpy as np, math, os
from numba import njit, prange
from scipy.ndimage import gaussian_filter
D=os.path.dirname(os.path.abspath(__file__))+'/'
@njit(parallel=True,fastmath=True)
def _samp(m,R,ax,ay,az_,W,H,fo,out):
    """bilinear lookup for every pixel; m [H,W,3] galactic equirect, R world->galactic"""
    h,w,_=m.shape
    for j in prange(H):
        for i in range(W):
            x=(i+.5-W/2)/fo; y=(H/2-j-.5)/fo; d0=ax[0]*x+ay[0]*y+az_[0]; d1=ax[1]*x+ay[1]*y+az_[1]; d2=ax[2]*x+ay[2]*y+az_[2]; n=1/math.sqrt(d0*d0+d1*d1+d2*d2); d0*=n; d1*=n; d2*=n
            g0=R[0,0]*d0+R[0,1]*d1+R[0,2]*d2; g1=R[1,0]*d0+R[1,1]*d1+R[1,2]*d2; g2=R[2,0]*d0+R[2,1]*d1+R[2,2]*d2; u=(math.atan2(g1,g0)/(2*math.pi)+.5)*w-.5; v=(.5-math.asin(max(min(g2,1.),-1.))/math.pi)*h-.5; a=int(math.floor(u)); b=int(math.floor(v)); fu=u-a; fv=v-b; a0=a%w; a1=(a+1)%w; b0=max(min(b,h-1),0); b1=max(min(b+1,h-1),0)
            for c in range(3): out[j,i,c]=(m[b0,a0,c]*(1-fu)+m[b0,a1,c]*fu)*(1-fv)+(m[b1,a0,c]*(1-fu)+m[b1,a1,c]*fu)*fv
            out[j,i,3]=d2
    return out
@njit(fastmath=True)
def _pts(img,px,py,I,C,s):
    H,W,_=img.shape; r=3
    for k in range(px.size):
        x,y=px[k],py[k]; a,b=int(x),int(y); g=0.
        for j in range(b-r,b+r+1):
            for i in range(a-r,a+r+1): g+=math.exp(-((i+.5-x)**2+(j+.5-y)**2)/(2*s*s))
        for j in range(max(b-r,0),min(b+r+1,H)):
            for i in range(max(a-r,0),min(a+r+1,W)):
                w=math.exp(-((i+.5-x)**2+(j+.5-y)**2)/(2*s*s))/g*I[k]
                for c in range(3): img[j,i,c]+=w*C[k,c]
class Sky:
    def __init__(s,gc=(8.,37.),tilt=62.,seed=4,N=260000):
        """gc: azimuth (from +y towards +x) and elevation of the galactic centre; tilt: angle of the band above the horizontal, rising to the left"""
        n=np.load(D+'fire/gaia.npy').astype('f8'); h,w=n.shape; b=np.abs(90-(np.arange(h)+.5)/h*180)[:,None]; l=np.abs((np.arange(w)+.5)/w*360-180)[None]
        # remove compact clusters outside the plane, keep the clouds of Magellan
        q=np.log(n+300); sm_=gaussian_filter(q,5,mode=('nearest','wrap')); q=np.where((q-sm_>.35)&(b>9),sm_,q); n=np.exp(q)-300
        rng=np.random.default_rng(1); fr=0; nz=np.zeros((h,w))
        for o in range(5): k=2**o; z=rng.normal(size=(h//(16//k)+1,w//(16//k))); from scipy.ndimage import zoom; z=zoom(z,(16//k,16//k),order=1,mode='grid-wrap')[:h,:w]; nz+=z*.62**o
        nz/=nz.std(); dust=np.clip(1-gaussian_filter(n,1,mode=('nearest','wrap'))/(gaussian_filter(n,26,mode=('nearest','wrap'))+1),0,1); n=n*np.exp(nz*(.05+.22*dust)*(b<25))
        I=(n/1.6e5)**.86; I/=1+I*.20; core=np.exp(-(l/34.)**2-(b/13.)**2); red=np.clip(dust*1.25,0,1)[...,None]; blue=np.array([.80,.92,1.22]); warm=np.array([1.22,.98,.70]); col=blue*(1-core[...,None])+warm*core[...,None]; col=col*(1-.55*red)+np.array([1.30,.80,.52])*.55*red
        s.m=np.ascontiguousarray((I[...,None]*col).astype('f4'))
        # emission nebulae: a few pink patches in the plane
        for _ in range(26): L0,B0,r=rng.normal(0,55),rng.normal(0,1.6),rng.uniform(.25,.9); x=((np.arange(w)+.5)/w*360-180-L0); y=(90-(np.arange(h)+.5)/h*180-B0); i=np.where(np.abs(x)<4*r)[0]; j=np.where(np.abs(y)<4*r)[0]; (s.m.__setitem__(np.ix_(j,i),s.m[np.ix_(j,i)]+(np.exp(-(x[i][None]**2+y[j][:,None]**2)/(2*r*r))[...,None]*np.array([.55,.13,.22])*rng.uniform(.25,1.)).astype('f4')) if len(i) and len(j) else None)
        az,el=np.radians(gc); c=np.array([math.sin(az)*math.cos(el),math.cos(az)*math.cos(el),math.sin(el)]); r_=np.cross(c,[0,0,1.]); r_/=np.linalg.norm(r_); u=np.cross(r_,c); a=math.radians(tilt); t=-r_*math.cos(a)+u*math.sin(a); s.R=np.stack([c,t,np.cross(c,t)])  # rows: world -> galactic
        # stars: positions from the density, magnitudes with N ~ 10^(.5 m)
        pd=(n**.62*np.cos(np.radians(b))).ravel(); cs=np.cumsum(pd); i=np.searchsorted(cs,rng.random(N)*cs[-1]); i=np.minimum(i,pd.size-1); y,x=np.divmod(i,w); L=np.radians((x+rng.random(N))/w*360-180); B=np.radians(90-(y+rng.random(N))/h*180); s.g=np.stack([np.cos(B)*np.cos(L),np.cos(B)*np.sin(L),np.sin(B)],-1); nb=6000; v=rng.normal(size=(nb,3)); s.g[:nb]=v/np.linalg.norm(v,axis=1)[:,None]
        mag=np.empty(N); mag[:nb]=np.maximum(6.3+np.log10(rng.random(nb)+1e-9)/.50,-.6); mag[nb:]=10.4+np.log10(rng.random(N-nb)*(1-10**(-.5*4.4))+10**(-.5*4.4))/.50; s.I=10**(-.31*(mag-5.)); T=rng.choice([3400,4300,5200,6300,8200,12000,18000],N,p=[.10,.2,.17,.17,.18,.12,.06])*rng.uniform(.9,1.1,N); k=np.clip((T-3000)/9000,0,1)[:,None]; s.C=np.where(k<.35,np.array([1.25,.86,.52])+(np.array([1.05,.99,.93])-np.array([1.25,.86,.52]))*k/.35,np.array([1.05,.99,.93])+(np.array([.74,.90,1.38])-np.array([1.05,.99,.93]))*(k-.35)/.65); s.ph=rng.uniform(0,6.28,(N,2)); s.w=s.g@s.R
    def draw(s,ax,ay,az,W,H,fo,t=0,gain=1.,star=1.,air=(.010,.017,.026)):
        """camera axes in world space (right, up, forward), fo in pixels -> linear image"""
        o=_samp(s.m,s.R,np.array(ax,float),np.array(ay,float),np.array(az,float),W,H,float(fo),np.empty((H,W,4))); z=np.clip(o[...,3:],.02,1); ext=np.exp(-.13/(z+.05)); g_=o[...,:3]*ext; l_=g_.mean(-1,keepdims=True); im=g_*(.012+.030*np.clip(l_/2.4,0,1.6))*gain*1.25; im+=np.array(air)*(.30+.80*np.exp(-z/.20))*(.55+.30*gain)
        M=np.stack([ax,ay,az]); c=s.w@M.T; k=(c[:,2]>.2)&(s.w[:,2]>-.02); c=c[k]; x=c[:,0]/c[:,2]*fo+W/2; y=H/2-c[:,1]/c[:,2]*fo; q=(x>-3)&(x<W+3)&(y>-3)&(y<H+3); I=s.I[k][q]; zz=np.clip(s.w[k][q][:,2],.02,1); tw=1+.22*np.exp(-zz/.5)*np.sin(9*t+s.ph[k][q][:,0])*np.sin(5.3*t+s.ph[k][q][:,1]); _pts(im,x[q],y[q],I*np.exp(-.16/(zz+.05))*tw*star*.62*(W/1920)**2*np.maximum(gain,.35),s.C[k][q],.72*max(W/1920,.6)); return im
if __name__=='__main__':
    import time
    from sea import tone; from PIL import Image
    t0=time.time(); S_=Sky(); print('build',round(time.time()-t0,1)); W,H=1280,720; ims=[]
    for el,f in ((38.,28),):
        e=math.radians(el); az=np.array([0,math.cos(e),math.sin(e)]); ax=np.array([1.,0,0]); ay=np.cross(ax,az); t0=time.time(); im=S_.draw(ax,ay,az,W,H,W*f/36,1.); print('draw',round(time.time()-t0,2),im.mean(),np.percentile(im,[50,99,99.9])); ims.append(tone(im,1.))
    Image.fromarray((np.concatenate(ims,1)*255).astype('u1')).save(D+'fire/sky.png')
