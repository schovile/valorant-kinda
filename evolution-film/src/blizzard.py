"""Ice-age weather for shot 9: backlit fog, layers of drifting snow at real depths, streaking flakes."""
import numpy as np, math
from numba import njit, prange
from finish import dirs
from forest_np import haze
rd=np.radians; SUN=np.array([math.cos(rd(163))*.985,math.sin(rd(163))*.985,.185]); SUN/=np.linalg.norm(SUN); BASE=np.array([.105,.158,.250]); GLOW=np.array([.98,.52,.20]); WIND=np.array([-.55,-.80,.10]); WIND/=np.linalg.norm(WIND)
def _tex(n=1024,seed=3):
    r=np.random.default_rng(seed); f=np.fft.fftfreq(n)*n; K=np.hypot(*np.meshgrid(f,f)); K[0,0]=1; a=np.fft.ifft2(np.fft.fft2(r.normal(0,1,(n,n)))*np.where(K<3,0,K**-1.25)*np.exp(-(K/260)**2)).real; return ((a-a.mean())/a.std()).astype('f4')
TEX=_tex()
def scol(d): mu=np.clip(d@SUN,0,1)[...,None]; return BASE+GLOW*(.03+.20*mu**4+.85*mu**22)
@njit(parallel=True,fastmath=True)
def drift(o,z,d,C,cam,fw,rt,wu,t,tex,D,A,gain):
    h,w,_=o.shape; n=tex.shape[0]
    for y in prange(h):
        for x in range(w):
            fd=d[y,x,0]*fw[0]+d[y,x,1]*fw[1]
            for k in range(len(D)-1,-1,-1):
                s=D[k]/fd; v=cam[2]+s*d[y,x,2]
                if v<0. or s>z[y,x]: continue
                u=(cam[0]+s*d[y,x,0])*rt[0]+(cam[1]+s*d[y,x,1])*rt[1]; q=0.; a=1.; m=0.
                for i in range(3):
                    f=2.3**i; U=(u-wu*t*(1.+.06*i))*f*34.+k*211.+i*97.; V=(v+.16*math.sin(u*.9-wu*t*.9+k))*f*205.+k*389.+i*57.; U-=math.floor(U/n)*n; V-=math.floor(V/n)*n; iu,iv=int(U),int(V); fu,fv=U-iu,V-iv; iu%=n; iv%=n; ju,jv=(iu+1)%n,(iv+1)%n; q+=a*((tex[iv,iu]*(1-fu)+tex[iv,ju]*fu)*(1-fv)+(tex[jv,iu]*(1-fu)+tex[jv,ju]*fu)*fv); m+=a; a*=.55
                q=q/m*1.25; g=min(max((q+.35)/1.7,0.),1.); g=g*g*(3-2*g); e=(.14+1.7*math.exp(-max(v-.15,0.)/.38)+.45*math.exp(-max(v,0.)/1.7)); al=min(A[k]*gain*e*g,.92)*min(max((z[y,x]-s)/.5,0.),1.)
                for c in range(3): o[y,x,c]=o[y,x,c]*(1-al)+C[y,x,c]*1.06*al
@njit(parallel=True,fastmath=True)
def streaks(o,X0,Y0,X1,Y1,R,E,col):
    h,w,_=o.shape; nb=12; bh=(h+nb-1)//nb
    for b in prange(nb):
        a0,a1=b*bh,min((b+1)*bh,h)
        for k in range(len(X0)):
            r=R[k]*1.7+1; y0=max(int(min(Y0[k],Y1[k])-r),a0); y1=min(int(max(Y0[k],Y1[k])+r)+1,a1)
            if y0>=y1: continue
            x0=max(int(min(X0[k],X1[k])-r),0); x1=min(int(max(X0[k],X1[k])+r)+1,w); dx,dy=X1[k]-X0[k],Y1[k]-Y0[k]; L2=dx*dx+dy*dy+1e-6
            for y in range(y0,y1):
                for x in range(x0,x1):
                    q=((x-X0[k])*dx+(y-Y0[k])*dy)/L2; q=min(max(q,0.),1.); d=math.sqrt((x-X0[k]-q*dx)**2+(y-Y0[k]-q*dy)**2)/R[k]
                    if d<1.7:
                        g=min(max((1.7-d)/1.1,0.),1.); g=g*g*(3-2*g)*E[k]*(.10+.90*(4*q*(1-q))**.8)
                        if g<=0: continue
                        for c in range(3): o[y,x,c]+=(col[k,c]*1.0-o[y,x,c]*.6)*g if g<1 else col[k,c]*g
class Flakes:
    def __init__(s,n=15000,box=(16,16,6.5),seed=4): r=np.random.default_rng(seed); s.p=r.random((n,3)); s.v=WIND*9.2+np.array([0,0,-1.5])+r.normal(0,.9,(n,3)); s.f=r.uniform(2,7,(n,3)); s.a=r.uniform(0,6.28,(n,3)); s.sz=.0010+.0022*r.random(n)**2.2; s.br=r.uniform(.35,1.25,n); s.box=np.array(box,float); s.n=n
    def draw(s,o,z,j,fo,ap=.006,gain=1.,sh=1/95.):
        t=j['t']; M=np.array(j['mw']); c=M[:3,3]; lo=c-s.box/2; w,h=j['w'],j['h']; f=w/2/(j['sensor']/2/j['lens']); pos=lambda q:s.p*s.box+s.v*q+.10*np.sin(s.f*q+s.a); p0=pos(t); off=np.floor((p0-lo)/s.box)*s.box; P=[]
        for q in (t-sh/2,t+sh/2): e=(pos(q)-off-c)@M[:3,:3]; P.append(e)
        d=-P[0][:,2]; d1=-P[1][:,2]; g=(d>.9)&(d1>.9); a,b=P[0][g],P[1][g]; d,d1=d[g],d1[g]; x0,y0,x1,y1=w/2+a[:,0]/d*f,h/2-a[:,1]/d*f,w/2+b[:,0]/d1*f,h/2-b[:,1]/d1*f; mx,my=(x0+x1)/2,(y0+y1)/2; m=(mx>-60)&(mx<w+60)&(my>-30)&(my<h+30); x0,y0,x1,y1,mx,my,d=(q[m] for q in (x0,y0,x1,y1,mx,my,d)); sz=s.sz[g][m]; br=s.br[g][m]; vis=z[np.clip(my,0,h-1).astype(int),np.clip(mx,0,w-1).astype(int)]>d; r0=sz/d*f; coc=np.abs(1/d-1/fo)*ap*f*.5; r=np.sqrt(r0**2+coc**2+.16); ln=np.hypot(x1-x0,y1-y0); e=gain*br*2.3*np.minimum(r0/r,1)**1.35*np.minimum(2.2*r/(ln+2.2*r),1)**.70*np.exp(-d*.06)*vis; k=e>.004; dd=np.stack([(mx-w/2)/f,-(my-h/2)/f,-np.ones_like(mx)],-1); dd/=np.linalg.norm(dd,axis=1)[:,None]; C=scol(dd@M[:3,:3].T)*1.9+.03; streaks(o,x0[k].astype('f8'),y0[k].astype('f8'),x1[k].astype('f8'),y1[k].astype('f8'),r[k].astype('f8'),np.minimum(e[k],.8).astype('f8'),C[k].astype('f8'))
LAY=np.array([2.2,3.2,4.6,6.2,8.2,10.8,14.,18.,24.,33.]); LA=np.array([.02,.03,.04,.05,.07,.17,.26,.33,.38,.42])
def weather(o,z,j,fl,fo=8.,gain=1.):
    d,_=dirs(j); M=np.array(j['mw']); cam=M[:3,3]; fw=-M[:3,2][:2]; fw=fw/np.linalg.norm(fw); rt=np.array([fw[1],-fw[0]]); q=o.astype('f4').copy(); C=scol(d).astype('f4'); gu=.85+.25*math.sin(1.3*j['t']+.5)+.12*math.sin(3.1*j['t']); drift(q,z.astype('f4'),d.astype('f4'),C,cam,fw,rt,float(WIND[:2]@rt)*10.5,float(j['t'])+20.,TEX,LAY,LA*gu,gain); fl.draw(q,z,j,fo); o[...]=q
def fog(rgb,z,d,j): t=np.minimum(z,400.); T=np.exp(-.034*np.maximum(t-8.,0)-.006*np.minimum(t,8.))[...,None]; return rgb*T+scol(d)*(1-T)
