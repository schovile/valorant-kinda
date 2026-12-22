"""Shot 5 - moon jellies pulsing up towards the light."""
import numpy as np, math, ctypes as C, os, sys, time, concurrent.futures as cf
from scipy.ndimage import gaussian_filter
D=os.path.dirname(os.path.abspath(__file__))+'/'; lib=C.CDLL(D+'libjelly.so'); fp=lambda a:a.ctypes.data_as(C.POINTER(C.c_float)); f3=lambda *v:fp(np.array(v,'f4')); I=C.c_int; F=C.c_float
NT=int(os.environ.get('NT','4')); pool=cf.ThreadPoolExecutor(NT); FPS=24; TT=8.0
def rows(fn,H,step=8): list(pool.map(lambda y:fn(y,min(y+step,H)),range(0,H,step)))
VOL=np.load(D+'sea/noise.npy').astype('f4'); sm=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((np.asarray(x,float)-a)/(b-a),0,1)); PER=2.5
def pulse(t):
    p=(t/PER)%1.; return float(sm(0,.30,p)*(1-sm(.30,.98,p)))
_t=np.arange(-3,TT+20,1/240.); _c=np.array([pulse(q) for q in _t]); _v=.085+.62*np.convolve(np.maximum(np.gradient(_c,_t),0),np.exp(-np.arange(0,1.2,1/240.)/.35)/84.,'full')[:len(_t)]; _y=np.cumsum(_v)/240.; _y-=np.interp(0,_t,_y)
def rise(t): return float(np.interp(t,_t,_y))
NP=46
def profile(c):
    """rho, y, half thickness, s for contraction c"""
    a=1.0-.27*c; H=.36+.20*c; s=np.linspace(0,1,NP)**.72; th=s*(1.60+.30*c); r=a*np.sin(np.minimum(th,1.5708))**(.96); y=H*np.cos(th); ov=np.maximum(th-1.5708,0); r=r-ov*(.10+.34*c)*a; y=np.where(th>1.5708,-ov*.42,y); t=.078*(1-s)**.85+.0075; t*=1+.25*c; return np.stack([r,y,t,s],-1).astype('f4'),a
def rot(tx,tz,yw): 
    cx,sx,cz,sz,cy,sy=math.cos(tx),math.sin(tx),math.cos(tz),math.sin(tz),math.cos(yw),math.sin(yw); return np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])@np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]])@np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])
rg=np.random.default_rng(12)
JS=[dict(p=np.array([.15,-1.15,4.3]),s=1.0,ph=.55,tx=-.30,tz=-.16,yw=.5,seed=1.3)]
for p,s in (((-3.7,.35,8.6),.92),((3.9,1.5,10.5),.95),((-1.9,3.5,13.5),1.0),((5.8,-1.4,12.5),.9),((-7.2,2.9,16.),1.05),((2.1,5.2,18.),1.0),((8.8,4.0,20.),1.0),((-4.6,-1.9,14.),.85),((.8,2.2,22.),1.),((-10.5,6.,24.),1.1)): JS.append(dict(p=np.array(p),s=s,ph=rg.uniform(0,PER),tx=rg.normal(-.15,.2),tz=rg.normal(0,.25),yw=rg.uniform(0,6),seed=float(rg.uniform(0,9))))
L=np.array([.20,.90,.38]); L/=np.linalg.norm(L); K=np.array([.80,.97,1.0])*.80; FL=np.array([.03,.10,.17]); BG=np.array([.002,.028,.075])
def camera(t):
    k=float(sm(-1,9,t)); pos=np.array([-.55+1.0*k,-1.75-.10*k,-.10+.35*k]); tgt=np.array([.12+.1*k,-.62+rise(t)*.80,4.3]); return pos,tgt-pos,50.
def basis(look): Z=look/np.linalg.norm(look); X=np.cross([0,1.,0],Z); X/=np.linalg.norm(X); return X,np.cross(Z,X),Z
def state(j,t):
    tt=t+j['ph']; c=pulse(tt); p=j['p']+np.array([.05*math.sin(.4*t+j['seed']),(rise(tt)-rise(j['ph']))*j['s'],0]); R=rot(j['tx']+.07*math.sin(.7*t+j['seed']),j['tz']+.08*math.cos(.6*t+j['seed']*2),j['yw']+.06*t); return c,p,R
def tentacles(j,t,n=250,m=90):
    """marginal threads: each point trails where the rim was a moment earlier"""
    c,p,R=state(j,t); r=np.random.default_rng(int(j['seed']*100)); a=np.linspace(0,2*np.pi,n,endpoint=False)+r.normal(0,.01,n); ln=r.uniform(.25,1.0,n)**1.3*.72; u=np.linspace(0,1,m); P=[]
    for q in u:
        lag=q*.55; cc=pulse(t+j['ph']-lag); pr,A=profile(cc); rr,yy=pr[-1,0],pr[-1,1]; dy=(rise(t+j['ph'])-rise(t+j['ph']-lag)); w=.075*q**1.3; P.append(np.stack([(rr*(1-.10*q)+w*np.sin(6*q-3.1*t+a*5))*np.cos(a),yy-ln*q-dy*.55,(rr*(1-.10*q)+w*np.cos(5*q-2.7*t+a*4))*np.sin(a)],-1))
    P=np.stack(P)*j['s']; return P@R.T+p,u
def frame(t,W,H,spp,k=0,bg=None):
    from dive import splats
    pos,look,fv=camera(t); X,Y,Z=basis(look); cam=np.array([*pos,*X,*Y,*Z],'f4'); tf=math.tan(math.radians(fv)/2)*H/W; od=sorted(JS,key=lambda j:np.linalg.norm(state(j,t)[1]-pos)); A=np.zeros((len(od),24),'f4'); PR=np.zeros((len(od),NP,4),'f4')
    for i,j in enumerate(od): c,p,R=state(j,t); pr,a=profile(c); PR[i]=pr; d=np.linalg.norm(p-pos); A[i,:19]=[*p,j['s'],*R.T.ravel(),j['seed'],-.62,1.42,i,a,1.0 if d<6 else 2.0]
    o=np.zeros((H,W,3),'f4'); T=np.zeros((H,W,3),'f4'); fo=float(np.linalg.norm(state(JS[0],t)[1]-pos))-.35; ap=.022
    rows(lambda a,b:lib.jelly_rows(fp(o),fp(T),I(W),I(H),I(a),I(b),I(spp),I(k),fp(cam),F(tf),F(fo),F(ap),fp(A),I(len(od)),fp(PR),I(NP),fp(VOL),f3(*L),f3(*K),f3(*FL),F(t),F(.115),f3(*BG)),H)
    f_=W/2/math.tan(math.radians(fv)/2); add=np.zeros_like(o)
    for j in od[:5]:
        P,u=tentacles(j,t); q=P.reshape(-1,3)-pos; z=q@Z; g=z>.3; w=np.repeat(u,P.shape[1])[g]; q=q[g]; z=z[g]; sx,sy=W/2+(q@X)/z*f_,H/2-(q@Y)/z*f_; r0=.0042*j['s']/z*f_*(1-.45*w); coc=np.abs(1/z-1/fo)*ap*f_; r=np.sqrt(r0**2+coc**2+.30)+.25; e=.095*(1-.8*w)*np.exp(-.115*z)*np.tile(np.random.default_rng(5).uniform(.15,1.3,P.shape[1])**1.6,P.shape[0])[g]*((r0**2+.10)/(r*r)); splats(add,sx,sy,r,e*.75,e*.98,e*1.05,.6)
    return o,T,add,(pos,look,fv,fo,ap)
class Plate:
    """the water itself, from the ocean renderer, rendered small because it is out of focus"""
    def __init__(s): from dive import Dive; s.r=Dive()
    def at(s,t,look,fv,W,H,k=0,q=3):
        from sea import sea; o,_=s.r.frame(40+t,(3.,-19.+.06*t,5.),look,0,fv,W//q,H//q,spp=6,steps=80,k=k,FF=sea.fields(40+t)); o=np.stack([gaussian_filter(o[...,c],1.6) for c in range(3)],-1); from PIL import Image
        return np.stack([np.asarray(Image.fromarray(o[...,c].astype('f4')).resize((W,H),Image.BICUBIC)) for c in range(3)],-1)
def compose(pl,t,W,H,spp,k=0):
    from dive import marine_snow
    o,T,add,(pos,look,fv,fo,ap)=frame(t,W,H,spp,k); w=pl.at(t,look,fv,W,H,k)*np.array([.075,.050,.052]); im=w*T+o+add*(.35+.65*T); marine_snow(im,t+3,pos*1.0,look,0,fv,np.array([.16,.30,.36]),box=6.,focus=fo,ap=ap); return im
if __name__=='__main__':
    from PIL import Image
    from sea import tone
    from oidn import denoise
    pl=Plate(); 
    if sys.argv[1]=='sheet':
        W,H=(int(q) for q in sys.argv[4].split('x')); ims=[]
        for t in [float(x) for x in sys.argv[2].split(',')]: t0=time.time(); o=denoise(compose(pl,t,W,H,int(sys.argv[5]))); ims.append((tone(o,1.0)*255).astype('u1')); print(t,round(time.time()-t0,2),'s',o.mean((0,1)).round(3),flush=True)
        Image.fromarray(np.concatenate(ims,1)).save(sys.argv[3])
    if sys.argv[1]=='render':
        from earth import writer
        from finish import up
        a,b,spp=int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]); ff=writer(sys.argv[2]); t0=time.time()
        for k in range(a,b):
            o=up(denoise(compose(pl,k/FPS,1440,810,spp,k)),sharp=.25); ff.stdin.write((np.clip(tone(o,1.0),0,1)*65535+.5).astype('<u2').tobytes())
            if k%24==0: print(k,'/',b,round((time.time()-t0)/(k-a+1),2),'s/frame',flush=True)
        ff.stdin.close(); ff.wait(); print('DONE',flush=True)
