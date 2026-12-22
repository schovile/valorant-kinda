"""Finishing of the three fire shots: light groups animated at 24 fps, simulated flames and smoke, sparks, night sky."""
import numpy as np, math, os, sys, time, json, concurrent.futures as cf
from numba import njit, prange
from scipy.ndimage import gaussian_filter
from finish import read, lerpcam, mblur, up, taan, betweenn, flows, D
from dive import splats
import oidn, flame as FL, warp
sm=lambda a,b,x: (lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
W0,H0=1920,1080
EM=np.array([1.,.40,.085])
# ---------------------------------------------------------------- helpers
def groups(L,names):
    a=L.get('Denoising Albedo'); n=L.get('Denoising Normal'); A=np.ascontiguousarray(np.clip(a[...,:3],0,1)) if a is not None else None; N=np.ascontiguousarray(n[...,:3]) if n is not None else None
    return {k:oidn.denoise(np.ascontiguousarray(L['Combined_'+k][...,:3].astype('f4')),A,N) for k in names}
def cover(L):
    """noise-free coverage of hair and fur against the sky"""
    a=L['Combined'][...,3:4].astype('f4')
    if a.min()>.999: return a
    A,N=(np.ascontiguousarray(np.clip(L['Denoising Albedo'][...,:3],0,1)),np.ascontiguousarray(L['Denoising Normal'][...,:3])) if 'Denoising Albedo' in L else (None,None)
    return np.clip(oidn.denoise(np.ascontiguousarray(np.repeat(np.clip(a,0,1),3,-1)),A,N)[...,:1],0,1)
def rays(j,W,H):
    M=np.array(j['mw']); tx=j['sensor']/2/j['lens']; x=((np.arange(W)+.5)/W*2-1)*tx; y=(1-(np.arange(H)+.5)/H*2)*tx*H/W; X,Y=np.meshgrid(x,y); d=np.stack([X,Y,-np.ones_like(X)],-1); d/=np.linalg.norm(d,axis=-1,keepdims=True); return M[:3,3].astype('f8'),np.ascontiguousarray(d@M[:3,:3].T)
def pix(p,j,W,H):
    M=np.array(j['mw']); q=(np.asarray(p,float)-M[:3,3])@M[:3,:3]; f=W/2/(j['sensor']/2/j['lens']); z=np.maximum(-q[...,2],1e-4); return W/2+q[...,0]/z*f,H/2-q[...,1]/z*f,-q[...,2],np.linalg.norm(q,axis=-1),f
def big(A,W,H,order=1):
    import cv2
    if A.shape[1]==W: return A
    return cv2.resize(A,(W,H),interpolation={0:cv2.INTER_NEAREST,1:cv2.INTER_LINEAR}[order])
def bloom(o,k=.06,s=(3,12,44),thr=1.0):
    h=np.maximum(o-thr,0); h=np.minimum(h,14.); r=np.zeros_like(o); q=h[::4,::4]*0; H,W=o.shape[:2]; q=h[:H//4*4,:W//4*4].reshape(H//4,4,W//4,4,3).mean((1,3))
    for i,a in enumerate(s): r+=big(np.stack([gaussian_filter(q[...,c],a*W/1920/4*2.2) for c in range(3)],-1).astype('f4'),W,H)*(1.,.7,.45)[i]
    return o+k*r
def curve(name): l=np.load(D+f'fire/{name}_lum.npy'); return l
def flameimg(vol,j,org,dx,W,H,zl,tau,gain,sub=2,box=None):
    """march only the part of the picture the fire covers, at 1/sub resolution"""
    n=vol.shape; hx,hy,hz=(n[0]-1)/2*dx,(n[1]-1)/2*dx,(n[2]-1)*dx; c=np.array([[a*hx,b*hy,e*hz] for a in(-1,1) for b in(-1,1) for e in(0,1)])+org; x,y,z,_,_=pix(c,j,W,H); o=np.zeros((H,W,4),'f4')
    if (z<.02).any(): x0,x1,y0,y1=0,W,0,H
    else: x0,x1=max(int(x.min())-2,0)//2*2,min(int(x.max())+3,W); y0,y1=max(int(y.min())-2,0)//2*2,min(int(y.max())+3,H)
    if x1-x0<4 or y1-y0<4: return o
    ca,d=rays(j,W,H); d=d[y0:y1:sub,x0:x1:sub]; r=FL.march(vol,vol*0 if False else np.zeros((2,2,2),'f4'),ca,np.ascontiguousarray(d),np.array(org,float),dx,np.zeros(d.shape[:2]+(4,)),dx*.55,0.,EM,tau,np.ascontiguousarray(zl[y0:y1:sub,x0:x1:sub].astype('f4'))); r=big(r.astype('f4'),x1-x0,y1-y0); r[...,:3]*=gain; o[y0:y1,x0:x1]=r; return o
def smokeimg(vol,j,org,dx,W,H,zl,LP,LC,LR,amb,dens,sub=3):
    ca,d=rays(j,W,H); d=np.ascontiguousarray(d[::sub,::sub]); r=FL.smoke(vol,ca,d,np.array(org,float),dx,np.zeros(d.shape[:2]+(4,)),dx*.8,np.ascontiguousarray(zl[::sub,::sub].astype('f4')),np.array(LP,float),np.array(LC,float),np.array(LR,float),np.array(amb,float),dens); r=np.stack([gaussian_filter(r[...,c],2.4*W/1920*3/sub) for c in range(4)],-1); return big(r.astype('f4'),W,H)
def vol(mm,x):
    """time-interpolated temperature field (x in frames)"""
    n=mm.shape[0]; x=min(max(x,0),n-1.001); i=int(x); f=x-i; a=mm[i].astype('f4'); a=(a if f<1e-3 else a*(1-f)+mm[i+1].astype('f4')*f)/255.; return a*np.clip((np.arange(a.shape[2],dtype='f4')-1)/9.,0,1)**1.3
FA=njit(lambda s:s)
def heatcol(T):
    """glow colour of cooling iron: T 1 = white-yellow, 0 = dark red"""
    T=np.asarray(T)[...,None]; return np.clip(np.concatenate([np.ones_like(T),.10+.72*T**1.3,.005+.42*T**3.0],-1),0,2)
def streaks(o,z,j,P0,P1,E,C,rad,ap=0.,fo=1.,n=10,soft=.35):
    """light trails between two moments of the exposure"""
    H,W=o.shape[:2]; xa,ya,_,_,_=pix(P0,j,W,H); xb,yb,_,_,_=pix(P1,j,W,H); n=int(np.clip(np.percentile(np.hypot(xb-xa,yb-ya),96)/.8 if len(xa) else 2,3,160)); u=(np.arange(n)+.5)/n; P=P0[:,None]*(1-u)[None,:,None]+P1[:,None]*u[None,:,None]; x,y,d,r_,f=pix(P,j,W,H); g=(d>.03)&(x>-40)&(y>-40)&(x<W+40)&(y<H+40); xi=np.clip(x.astype(int),0,W-1); yi=np.clip(y.astype(int),0,H-1); g&=z[yi,xi]>r_-.012; coc=np.abs(1/np.maximum(d,.03)-1/fo)*ap*f*.5; r0=rad*f/np.maximum(d,.03); r=np.sqrt(r0**2+coc**2+.55**2); e=np.broadcast_to(E[:,None],x.shape)/n*(.9/(r*r)); c=np.broadcast_to(C[:,None],x.shape+(3,)); splats(o,x[g],y[g],r[g]+.25,e[g]*c[...,0][g],e[g]*c[...,1][g],e[g]*c[...,2][g],soft)
# ---------------------------------------------------------------- shot 10
class Flint:
    S=(.55,1.35,2.15)
    def __init__(s,contact,ground=.0,seed=2):
        r=np.random.default_rng(seed); s.p=[]
        for q,(t0,n) in enumerate(zip(s.S,(110,170,300))):
            c=np.array(contact(t0)); a=r.uniform(0,6.28,n); sp=np.abs(r.normal(0,.55,n))*np.where(r.random(n)<.35,2.4,1.); d=np.array([.10,-.30,-.95]); d=d/np.linalg.norm(d); e1=np.cross(d,[1,0,0]); e1/=np.linalg.norm(e1); e2=np.cross(d,e1); v=(d+sp[:,None]*(np.cos(a)[:,None]*e1+np.sin(a)[:,None]*e2)); v/=np.linalg.norm(v,axis=1)[:,None]; v*=r.lognormal(.25,.5,n)[:,None]; tb=t0+r.uniform(0,.018,n); life=r.lognormal(-1.35,.55,n); E=r.lognormal(.0,.9,n)
            # integrate with drag, gravity and a bounce in the grass
            dt=1/480; N=int(1.1/dt); X=np.empty((N,n,3)); x=np.repeat(c[None],n,0)+r.normal(0,.003,(n,3)); k=r.uniform(2.,7.,n)[:,None]
            for i in range(N): X[i]=x; v=v+dt*(np.array([0,0,-9.8])-k*v*1.); x=x+dt*v; b=x[:,2]<.018; v[b]=v[b]*np.array([.35,.35,-.30])+r.normal(0,.12,(b.sum(),3)); x[b,2]=.018
            s.p.append((tb,life,E,X,dt))
    def draw(s,o,z,j,t,sh=1/50,fo=.5,ap=.0156):
        for tb,life,E,X,dt in s.p:
            for u in range(3):                                                        # sub-exposures keep trails curved
                a,b=t-sh/2+sh*u/3,t-sh/2+sh*(u+1)/3; g=(b>tb+.003)&(a<tb+life)                                       # a spark is seen once it has left the stone
                if not g.any(): continue
                i=np.where(g)[0]; ia=np.clip((np.maximum(a,tb[i])-tb[i])/dt,0,len(X)-1).astype(int); ib=np.clip((np.minimum(b,tb[i]+life[i])-tb[i])/dt,0,len(X)-1).astype(int); q=np.clip((t-tb[i])/life[i],0,1); T=(1-q)**.8; streaks(o,z,j,X[ia,i],X[ib,i],E[i]*(1-q)**1.3*26./3,heatcol(T),.00016,ap,fo,8)
def flash10(t,sh=1/50):
    r=0; u=np.linspace(t-sh/2,t+sh/2,9)
    for q,a in zip(Flint.S,(.75,.95,1.35)): x=u-q; r+=a*np.where(x>0,np.exp(-x/.035)*.85+np.exp(-x/.16)*.22,0).mean()
    return r
def ember10(t): return .72*float(sm(2.22,4.0,t))*(1+.10*math.sin(7.3*t)+.07*math.sin(17.1*t+1)+.05*math.sin(29*t))
def comp10(G,z,j,t,fl,sk,grain=0):
    """G: 1080p linear groups"""
    f=flash10(t); e=ember10(t); o=(G['moon']*np.array([.92,1.0,1.10])*1.35+G['spark']*f+G['ember']*e).astype('f4'); em=np.array([.002,-.028,.030])
    if sk is not None and t>2.3:
        k=(t-2.25)*24; r=smokeimg(vol(sk,k),j,em+[0,0,.004],.0036,W0,H0,z,[em+[0,0,.004]],[np.array([1,.32,.07])*.00060*e],[.018],np.array([.0075,.0115,.020])*1.0,46.); o=o*(1-r[...,3:])+r[...,:3]
    fo=float(np.linalg.norm(np.array(j['contact'])-np.array(j['mw'])[:3,3])) if 'contact' in j else .5; fl.draw(o,z,j,t,fo=fo); return bloom(o,.055)
# ---------------------------------------------------------------- shot 11
def env11(t):
    b1=float(sm(.55,.80,t)*sm(1.95,1.70,t)); b2=float(sm(2.55,2.80,t)*sm(3.75,3.50,t)); return max(b1*.85,b2),float(sm(3.42,4.05,t))
def heat11(t): q=np.linspace(max(t-1.6,0),t,40); w=np.exp(-(t-q)/.28); return .30+1.25*float((np.array([env11(x)[0] for x in q])*w).sum()/w.sum())*(1+.35*float(sm(2.5,3.5,t)))
class Night:
    """out-of-focus night behind him: rocks, sky glow, stars as soft discs"""
    def __init__(s,seed=3):
        import sky; s.K=sky.Sky(gc=(62.,20.),tilt=58.,seed=5,N=60000); r=np.random.default_rng(seed); s.f=[(r.uniform(2,22),r.uniform(0,6.28),r.uniform(.3,1)) for _ in range(9)]
    def draw(s,j,W,H,t):
        M=np.array(j['mw']); f=W/2/(j['sensor']/2/j['lens']); k=4; g=s.K.draw(M[:3,0],M[:3,1],-M[:3,2],W//k,H//k,f/k,t,1.,0.,air=(.0035,.0060,.0115)).astype('f4'); _,d=rays(j,W//k,H//k); az=np.arctan2(d[...,0],d[...,1]); el=np.degrees(np.arcsin(d[...,2])); hor=6.+sum(a*2.3*np.sin(w*az+p)/(1+w*.12) for w,p,a in s.f); m=sm(-1.2,1.2,el-hor)[...,None]; n=.5+.5*np.sin(az*31+el*.7)*np.sin(el*.9+az*17); g=g[...,:3]*.62*m+(1-m)*np.array([.0042,.0056,.0084])*(.35+.9*n[...,None]*np.clip((el-hor+14)/14,0,1)[...,None]); g=np.stack([gaussian_filter(g[...,c],2.6) for c in range(3)],-1); o=big(g.astype('f4'),W,H).copy(); c=s.K.w@np.stack([M[:3,0],M[:3,1],-M[:3,2]]).T; q=(c[:,2]>.2)&(s.K.I>.10); c=c[q]; I=s.K.I[q]; x=c[:,0]/c[:,2]*f+W/2; y=H/2-c[:,1]/c[:,2]*f; aa=np.arctan2(s.K.w[q][:,0],s.K.w[q][:,1]); ee=np.degrees(np.arcsin(s.K.w[q][:,2])); hh=6.+sum(a*2.3*np.sin(w*aa+p)/(1+w*.12) for w,p,a in s.f); v=(x>-20)&(y>-20)&(x<W+20)&(y<H+20)&(ee>hh+.8); rad=9.*W/1920; e=np.minimum(I[v],3.5)**.8*.030; C=s.K.C[q][v]; splats(o,x[v],y[v],np.full(v.sum(),rad),e*C[:,0],e*C[:,1],e*C[:,2],.18); return o
class Embers:
    """burning bits lifted by the flame or his breath"""
    def __init__(s,seed=5):
        r=np.random.default_rng(seed); n=150; a=np.concatenate([r.uniform(.6,1.95,18),r.uniform(2.55,3.6,42),r.uniform(3.45,4.3,50),r.uniform(4.,6.6,40)]); s.t0=a; s.b=a<3.45; s.v=np.where(s.b[:,None],np.stack([r.normal(0,.18,n),-np.abs(r.normal(.75,.3,n)),r.normal(.22,.2,n)],-1),np.stack([r.normal(0,.14,n),r.normal(-.05,.14,n),r.uniform(.5,1.5,n)],-1)); s.o=np.stack([r.normal(0,.022,n),r.normal(0,.022,n),r.uniform(.0,.03,n)],-1); s.l=r.lognormal(-.45,.5,n); s.E=r.lognormal(-.2,.8,n); s.p=r.uniform(0,6.28,(n,3)); s.w=r.uniform(5,13,(n,3))
    def pos(s,i,t,org): a=np.maximum(t-s.t0[i],0)[:,None]; k=(1-np.exp(-a*2.2))/2.2; return org+s.o[i]+s.v[i]*k+np.array([0,0,.34])*a*np.where(s.b[i],.5,1.)[:,None]+.012*np.sin(s.w[i]*a+s.p[i])*np.minimum(a*3,1)
    def draw(s,o,z,j,t,org,sh=1/50):
        i=np.where((t+sh/2>s.t0)&(t<s.t0+s.l))[0]
        if len(i): q=np.clip((t-s.t0[i])/s.l[i],0,1); fk=.75+.25*np.sin(40*t+s.p[i][:,0]); streaks(o,z,j,s.pos(i,t-sh/2,org),s.pos(i,t+sh/2,org),s.E[i]*(1-q)**1.2*9.*fk,heatcol(.75*(1-q)**.7),.00028,.0075,1.0,8)
def comp11(G,al,z,j,t,ng,fire,lum,sk,eb):
    bl,f=env11(t); h=heat11(t)*(1+.05*math.sin(23*t)+.04*math.sin(41*t+1)); nest=np.array(j['nest']); org=nest+np.array([0,0,.004]); k=(t-3.30)*24; q=np.zeros(2)
    if k>0: m_=lum[40:].mean(0); i=min(max(k-.5,0),len(lum)-1.001); a=int(i); q=(lum[a]*(1-i+a)+lum[a+1]*(i-a))/m_; q=np.array([q[0]*.85+.15*float(sm(3.45,3.9,t)),min(q[1],2.2)])
    M=G['moon']*np.array([.92,1.,1.1])*(2.0-.85*f); nx,ny,nz,_,nf=pix(nest[None],j,W0,H0); Y,X=np.mgrid[0:H0,0:W0].astype('f4'); dx,dy=(X-nx)*nz/nf,(Y-ny)*nz/nf
    w=np.maximum(sm(-.035,-.015,dx)*sm(.018,.026,dy),sm(-.065,-.045,dx)*sm(.07,.085,dy))      # a sliver of moonlit palm between the fingers draws the eye: keep it in shade
    M=M*(1-.92*w[...,None]); M=M/(1+np.maximum(M.max(-1,keepdims=True)-.35,0)/.9)
    o=M+G['ember']*h*(1-.55*f)+G['fireA']*q[0]*.78+G['fireB']*q[1]*.70; o=(o+(1-al)*ng.draw(j,W0,H0,t)).astype('f4'); zz=np.where(al[...,0]<.5,90.,z)
    if sk is not None: e=np.array([1,.32,.07])*.00135*h*(1-.6*f); L2=np.array([1,.46,.16])*.0052*q.mean(); r=smokeimg(vol(sk,t*24),j,org+[0,-.14,0],.0046,W0,H0,zz,[org+[0,0,.005],org+[0,0,.09]],[e,L2],[.022,.05],np.array([.0070,.0105,.0180])*1.1,34.); o=o*(1-r[...,3:])+r[...,:3]
    if k>0: r=flameimg(vol(fire,k),j,org+[0,0,-.006],.0031,W0,H0,np.minimum(zz+.018,90),110.,2.1,2); o=o*(1-r[...,3:]*.35)+r[...,:3]
    eb.draw(o,zz,j,t,org); return bloom(o,.060)
# ---------------------------------------------------------------- shot 12
class Rising:
    """sparks carried up from the campfire into the night"""
    def __init__(s,n=900,T=9.5,seed=8):
        r=np.random.default_rng(seed); s.t0=r.uniform(-4.5,T,n); b=r.random(n)<.35; c=np.array([-2.2,.3,1.9,3.2,4.7,6.1,7.3]); s.t0[b]=r.choice(c,b.sum())+r.exponential(.16,b.sum()); a=r.uniform(0,6.28,n); q=.17*np.sqrt(r.random(n)); s.o=np.stack([q*np.cos(a),q*np.sin(a),r.uniform(.12,.45,n)],-1); s.vz=r.uniform(.9,2.5,n); s.vt=r.uniform(.42,.95,n); s.d=r.normal(0,.085,(n,2))+[.05,.04]; s.l=r.lognormal(.80,.45,n); s.E=r.lognormal(0,.75,n); hi=r.random(n)<.34; s.l[hi]=r.uniform(4.5,9.,hi.sum()); s.vt[hi]=r.uniform(.75,1.35,hi.sum()); s.E[hi]=r.lognormal(.35,.6,hi.sum()); s.p=r.uniform(0,6.28,(n,4)); s.w=r.uniform(1.4,5.5,(n,4))
    def pos(s,i,t):
        a=np.maximum(t-s.t0[i],0); k=(1-np.exp(-a*1.3))/1.3; g=np.minimum(a,1.6); p=s.o[i].copy(); p[:,2]+=s.vz[i]*k+s.vt[i]*a; m=.10*g*(1+.25*a); p[:,0]+=s.d[i,0]*a+m*np.sin(s.w[i,0]*a+s.p[i,0])*.6+.035*np.sin(s.w[i,1]*2.7*a+s.p[i,1])*g; p[:,1]+=s.d[i,1]*a+m*np.sin(s.w[i,2]*a+s.p[i,2])*.6+.035*np.sin(s.w[i,3]*2.7*a+s.p[i,3])*g; return p
    def draw(s,o,z,j,t,sh=1/40):
        i=np.where((t+sh/2>s.t0)&(t<s.t0+s.l))[0]; q=np.clip((t-s.t0[i])/s.l[i],0,1); fk=.72+.28*np.sin(s.w[i,0]*9*t+s.p[i,1]); streaks(o,z,j,s.pos(i,t-sh/2),s.pos(i,t+sh/2),s.E[i]*(1-q)**1.1*5.2*fk,heatcol(.80*(1-q)**.65),.0011,.004,4.,12)
def comp12(G,al,z,j,t,K,fire,lum,rs):
    i=min(max(t*24,0),len(lum)-1.001); a=int(i); m_=lum.mean(0); q=(lum[a]*(1-i+a)+lum[a+1]*(i-a))/m_; q=.35+.65*q; tilt=float(sm(3.4,8.4,t)); M=np.array(j['mw']); f=W0/2/(j['sensor']/2/j['lens'])
    o=G['moon']*np.array([.92,1.,1.1])*(1.+.5*tilt)+G['coal']*(1+.06*math.sin(3.1*t)+.04*math.sin(11*t))+G['fireA']*q[0]*1.0+G['fireB']*q[1]*1.0; s_=K.draw(M[:3,0],M[:3,1],-M[:3,2],W0,H0,f,t,.42+.85*tilt,.8+.7*tilt)[...,:3]
    o=(o+(1-al)*s_).astype('f4'); zz=np.where(al[...,0]<.5,300.,z); r=flameimg(vol(fire,t*24),j,np.array([0,0,.055]),.0112,W0,H0,zz,24.,1.75,2); o=o*(1-r[...,3:]*.45)+r[...,:3]
    # warm haze of the smoke above the fire
    x,y,d,_,_=pix(np.array([[0,0,.7],[0,0,1.6]]),j,W0,H0)
    if d.min()>.1: Y,X=np.mgrid[0:H0:4,0:W0:4]; s1=f*.55/d[0]; g=np.exp(-((X-x[0])**2+((Y-y[0])*.62)**2)/(2*s1*s1)); o+=big((g[...,None]*np.array([.050,.019,.0055])*q.mean()).astype('f4'),W0,H0)
    rs.draw(o,zz,j,t); return bloom(o,.050)
# ---------------------------------------------------------------- shot 8c
def dirn(v): v=np.array(v,float); return v/np.linalg.norm(v)
def fdir(t): k=float(sm(.6,3.8,t)); return dirn([-.80+.10*k,-.30-.28*k,.95-.45*k])
def glare(t):
    """brightness of the falling asteroid relative to the morning sun, then the blinding flash"""
    return .08*float(sm(.7,1.5,t))+.55*float(sm(1.2,2.6,t))+(math.exp((t-2.55)*4.6)-1 if t>2.55 else 0)*1.0+.05*math.sin(31*t)*float(sm(1.0,1.6,t))
def pre8c(G,z,j):
    """haze and light shafts, done on the rendered frame: silhouettes stay smooth when the picture is enlarged later"""
    from forest_np import haze,godrays
    from shots_np import REX_SUN as SUN
    from finish import dirs,sunpx
    jj=dict(j); jj['h'],jj['w']=z.shape; d,o=dirs(jj); q,T,_=haze(G['sun']*.45+G['sky']*.92,z,d,SUN,3.4,dens=.030,hs=12.,clear=9.); T=T[...,None]; sp=sunpx(jj,SUN); g=godrays(q,np.clip((z-45)/60,0,1)*np.clip(d@SUN,0,1)**2,*sp,gain=1.0) if sp else 0*z
    return {'base':q+g[...,None]*np.array([1.4,.98,.55])*.45*(1-.75*T),'flare':G['flare']*T,'fog':np.repeat(1-T,3,-1)}
def comp8c(G,al,z,j,t,br):
    from finish import dirs
    jj=dict(j); jj['w'],jj['h']=W0,H0; d,o=dirs(jj); f=glare(t); F=fdir(t); fc=np.array([1.30,.74,.40])*(1-float(sm(2.45,3.1,t)))+float(sm(2.45,3.1,t)); mu=np.clip(d@F,-1,1)[...,None]
    q=G['base']*(1-.35*min(f,1.)+.11*f*fc)+G['flare']*fc*f*1.15+G['fog']*np.array([1.,.80,.56])*fc*f*(.22+.22*mu+.5*np.clip(mu,0,1)**4); q=q.astype('f4').copy(); tp=np.array(j['tip']); br.draw(q,z,lambda s_:tp,dict(jj),(-1,-.35,-.05),np.array([1.,.95,.85])*(.8+.8*min(f,2)),1.); return bloom(q,.05+.02*min(f,6))
PRE={'s08c':(pre8c,('base','flare','fog'))}                                       # shots whose layers are mixed on the rendered frame first
def layers(name,L,j,names):
    G=groups(L,names)
    if name in PRE: f,names=PRE[name]; G=f(G,L['Depth'][...,0],j)
    return G,names
# ---------------------------------------------------------------- drivers
def heal(L,box,grow=3,most=6000):
    """eyes: the depth pass follows what their clear surface mirrors, and they carry no motion of their own. Both are continued from the skin around them.
    box = y0,y1,x0,x1 around the face. An eye = a small patch there with clearly less motion than its surroundings, or with a depth far off theirs; open or almost shut"""
    from scipy.ndimage import label,binary_dilation,distance_transform_edt,gaussian_filter,grey_closing,median_filter,zoom
    h,w=L['Depth'].shape[:2]; y0,y1,x0,x1=max(int(box[0]),0),min(int(box[1]),h),max(int(box[2]),0),min(int(box[3]),w)
    if y1-y0<40 or x1-x0<40: return 0
    y1-=(y1-y0)%4; x1-=(x1-x0)%4; I=np.s_[y0:y1,x0:x1]; z=L['Depth'][I][...,0].astype('f4'); v=sum(np.sqrt((L[k][I][...,:3].astype('f4')**2).sum(-1)) for k in ('mvp','mvn'))
    q=v[::2,::2]; c=zoom(grey_closing(q,size=(25,45)),2,order=1); m=v<.88*c-1e-7; r=zoom(median_filter(z[::4,::4],size=19),4,order=1); m|=np.abs(z-r)>.045*r
    lab,n=label(binary_dilation(m,iterations=1)); c=np.bincount(lab.ravel(),minlength=n+1); rim=set(np.unique(np.concatenate([lab[0],lab[-1],lab[:,0],lab[:,-1]]))); g=[i for i in range(1,n+1) if 5<c[i]<most and i not in rim]
    if not g: return 0
    b=binary_dilation(np.isin(lab,g),iterations=grow); iy,ix=distance_transform_edt(b,return_distances=False,return_indices=True)
    for k in ('Depth','mvp','mvn'):
        a=np.array(L[k]); q=a[I]; q[b]=q[iy[b],ix[b]]
        for _ in range(3): q[b]=gaussian_filter(q,(4,4)+(0,)*(q.ndim-2))[b]
        L[k]=a
    return int(b.sum())
def stalks(L,j,r=7):
    """warp.fields for thin, sharp stalks in front of a plain dark background: every pixel of a stalk lends its depth and motion r px around, which closes the gaps in the depth of a 2 px stalk"""
    fo,ap=j.get('fo'),j.get('ap',0.); z=np.minimum(np.ascontiguousarray(L['Depth'][...,0],'f4'),2000.); h,w=z.shape; f=w/2/(j['sensor']/2/j['lens']); R=np.full((h,w),2.,'f4')
    if fo: R=np.clip(np.abs(1/np.maximum(z,.02)-1/fo)*ap*f*.5+2.,2.,32.).astype('f4')
    R=warp._reach(z,R); R=np.where(R>0,np.maximum(R,r),0).astype('f4'); zz,ix=warp._spread(z,R,warp._levels(float(R.max()))); d,o=warp.dirs(j); p=o+d*zz[...,None]; Y,X=np.mgrid[0:h,0:w].astype('f8'); q=[]
    for a,m,l in (('mvp','mwp','lensp'),('mvn','mwn','lensn')): x,y=warp.project(p+(L[a][...,:3].reshape(-1,3)[ix.ravel()].reshape(h,w,3) if a in L else 0),j[m],j[l],j); q.append(np.ascontiguousarray(np.stack([x-X,y-Y],-1),'f4'))
    return zz,q[0],q[1]
def nest_fields(L,j):
    """stalks() in and right around the nest of dry grass, warp.fields for everything else (face, hair, beard, fur)"""
    A,B=warp.fields(L,j),stalks(L,j); d,o=warp.dirs(j); p=(o+d*A[0][...,None]-np.array(j['nest'])[:3])*np.array([1/.115,1/.115,1/.085]); q=o+d*B[0][...,None]-np.array(j['nest'])[:3]; q=q*np.array([1/.115,1/.115,1/.085]); m=(np.minimum((p*p).sum(-1),(q*q).sum(-1))<1)
    return tuple(np.ascontiguousarray(np.where(m if a.ndim==2 else m[...,None],b,a),'f4') for a,b in zip(A,B))
def driver(name,first,last,names,emit,fps,out,frames=None,k=.5,slack=1.2,alpha=True):
    """layers at `fps` -> temporal clean-up -> exact in-betweens at 24 fps -> emit(i,G,alpha,z,j)"""
    from earth import writer
    P=lambda n:f'{D}out/{name}/{n:04d}.exr'; R=int(24/fps); ff=writer(out) if out else None; res={}; C=len(names)*3; out_=PRE[name][1] if name in PRE else names
    def load(n):
        L,j=read(n if isinstance(n,str) else P(n)); G,_=layers(name,L,j,names)
        if name=='s11':
            v=np.linalg.inv(np.array(j['mw']))@np.r_[np.array(j['mouth'])[:3],1]; f=j['w']/2/(j['sensor']/2/j['lens'])/-v[2]; mx,my=j['w']/2+v[0]*f,j['h']/2-v[1]*f; heal(L,(my-.140*f,my-.078*f,mx-.045*f,mx+.088*f))
        a=cover(L) if alpha else np.ones(L['Combined'].shape[:2]+(1,),'f4')
        if name=='s10' and 'fo' not in j: j['fo']=float(np.linalg.norm(np.array(j['contact'])-np.array(j['mw'])[:3,3])); j['ap']=j['lens']/3200
        return warp.Frame(np.concatenate([G[q] for q in out_]+[a,L['Depth'][...,:1]],-1).astype('f4'),j,(nest_fields if name=='s11' else warp.fields)(L,j))
    def send(i,A,g,j,m):
        if frames is not None and i not in frames: return
        z=big(np.ascontiguousarray(A[...,C+1]),W0,H0,0); A=warp.shutter(A[...,:C+1],g,m/R,.5); A=up(A,W0,H0,.30); o=emit({q:A[...,c*3:c*3+3] for c,q in enumerate(out_)},np.clip(A[...,C:],0,1),z,j,j['t'])
        if ff: ff.stdin.write((np.clip(o,0,1)*65535+.5).astype('<u2').tobytes())
        else: res[i]=o
    pool=cf.ThreadPoolExecutor(1); t0=time.time(); a=load(first); fut=pool.submit(load,first+1)
    for n in range(first,last-1):
        b=fut.result(); fut=pool.submit(load,n+2) if n+2<last else None; b.A[...,:C+1]=taan(np.ascontiguousarray(b.A[...,:C+1]),np.ascontiguousarray(a.A[...,:C+1]),b.fp,k,slack); i=(n-first)*R; j,j2=a.j,b.j; send(i,a.A,a.g,j,a.fn)
        for q in range(1,R):
            hp=warp.halfpath(D,name,n) if q*2==R else None
            if hp and (frames is None or i+q in frames): h=load(hp); h.A[...,:C+1]=taan(np.ascontiguousarray(h.A[...,:C+1]),np.ascontiguousarray(a.A[...,:C+1]),h.fp,k,slack); send(i+q,h.A,h.g,h.j,h.fn*2)
            elif frames is None or i+q in frames: s=q/R; Q,g,m=warp.middle(a,b,s); jj=lerpcam(j,j2,s); [jj.__setitem__(e,(np.array(j[e])*(1-s)+np.array(j2[e])*s).tolist()) for e in ('nest','mouth','contact','tip') if e in j]; send(i+q,Q,g,jj,m)
        a=b
        if n%6==0: print(name,n,'/',last,round((time.time()-t0)/(n-first+1),2),'s per step',flush=True)
    send((last-1-first)*R,a.A,a.g,a.j,-a.fp)
    if ff: ff.stdin.close(); ff.wait(); print('DONE',flush=True)
    return res
def stage(shot):
    from sea import tone
    mm=lambda n:np.load(D+f'fire/{n}.npy',mmap_mode='r')
    if shot=='s10':
        js={}
        def ct(t): from glob import glob; f=f'{D}out/s10/{int(round(t*12)):04d}.json'; return json.load(open(f))['contact'] if os.path.exists(f) else [.002,-.015,.139]
        fl=Flint(ct); sk=mm('smoke10') if os.path.exists(D+'fire/smoke10.npy') else None; return ('moon','spark','ember'),(lambda G,a,z,j,t:tone(comp10(G,z,j,t,fl,sk),1.)),False
    if shot=='s11': ng=Night(); fi=mm('bundle'); lu=curve('bundle'); sk=mm('smoke11') if os.path.exists(D+'fire/smoke11.npy') else None; eb=Embers(); return ('moon','ember','fireA','fireB'),(lambda G,a,z,j,t:tone(comp11(G,a,z,j,t,ng,fi,lu,sk,eb),1.)),True
    if shot=='s08c':
        from finish import Breath
        br=Breath([.35,2.25],n=110); return ('sun','sky','flare'),(lambda G,a,z,j,t:tone(comp8c(G,a,z,j,t,br),.80)),False
    if shot=='s12': import sky; K=sky.Sky(); fi=mm('camp'); lu=curve('camp'); rs=Rising(); return ('moon','coal','fireA','fireB'),(lambda G,a,z,j,t:tone(comp12(G,a,z,j,t,K,fi,lu,rs),1.+.10*float(sm(4,8,t)))),True
if __name__=='__main__':
    from PIL import Image
    if sys.argv[1]=='still':
        # python nightfin.py still s11 hum/s11_1.3.exr,hum/s11_4.4.exr out.png [t override]
        names,emit,al=stage(sys.argv[2]); ims=[]
        for i,p in enumerate(sys.argv[3].split(',')):
            t0=time.time(); L,j=read(p); t=float(sys.argv[5].split(',')[i]) if len(sys.argv)>5 else j['t']; G,nm=layers(sys.argv[2],L,j,names); a=cover(L) if al else np.ones(L['Combined'].shape[:2]+(1,)); A=up(np.concatenate([G[q] for q in nm]+[a],-1).astype('f4'),W0,H0,.3); z=big(L['Depth'][...,0].astype('f4'),W0,H0,0); t1=time.time(); o=emit({q:A[...,c*3:c*3+3] for c,q in enumerate(nm)},np.clip(A[...,-1:],0,1),z,j,t); print(p,'prep',round(t1-t0,1),'comp',round(time.time()-t1,1),flush=True); ims.append(o)
        o=np.concatenate(ims,1) if len(ims)>1 else ims[0]; Image.fromarray((np.clip(o,0,1)*255+.5).astype('u1')).save(sys.argv[4])
    if sys.argv[1]=='go': names,emit,al=stage(sys.argv[2]); driver(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),names,emit,float(sys.argv[5]),D+f'out/{sys.argv[2]}.mkv',alpha=al)
