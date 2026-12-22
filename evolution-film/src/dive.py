"""Shots 2-3 as one take: out of the cloud, down to the swell, through the surface, into the dark."""
from sea import *
from scipy.interpolate import PchipInterpolator as PI_
TT=16.0; FPS=24
# time, altitude (m, relative to local surface), pitch (deg), yaw (deg from sun), roll, fov, exposure
K=np.array([[0.0, 640,-64,-58,-7,60,.070],[1.0, 520,-58,-55,-6,60,.072],[2.5,205,-38,-49,-5,62,.074],[4.2,48,-17,-42,-3,64,.075],[5.6,10.5,-7,-37,-1.5,64,.075],[6.9,2.7,-3.0,-34,0,64,.076],[7.7,.80,-.5,-33,.5,64,.080],[8.25,-.05,2.5,-32,.8,64,.095],[8.8,-.75,11,-29,1.2,64,.125],
 [9.8,-2.6,31,-22,2,66,.135],[11.2,-8.0,43,-14,3,68,.150],[12.6,-19,34,-13,4,68,.175],[14.0,-37,10,-15,5,66,.21],[16.0,-70,-22,-18,6,64,.24]])
_y=PI_(K[:,0],np.arcsinh(K[:,1]/.5)); _o=[PI_(K[:,0],K[:,i]) for i in range(2,6)]; _e=PI_(K[:,0],np.log(K[:,6]))
def alt(t): return math.sinh(float(_y(t)))*.5
_ts=np.arange(0,TT+1,1/96.); _v=np.array([np.clip(.42*alt(t),0,150)+(3.2 if t<8 else 3.2*math.exp(-(t-8)*.55)+.35) for t in _ts]); _d=np.cumsum(_v)/96.
def cam(t,FF):
    p,yw,ro,fv=[math.radians(float(f(t))) for f in _o]; yaw=yw; look=np.array([math.sin(yaw)*math.cos(p),math.sin(p),math.cos(yaw)*math.cos(p)]); s=float(np.interp(t,_ts,_d)); pos=np.array([math.sin(-.62)*s,0,math.cos(-.62)*s]); a=alt(t)
    h=seah(FF,pos[0]+.11*look[0],pos[2]+.11*look[2]); w=math.exp(-max(abs(a)-1.2,0)/2.2); pos[1]=a+h*w; return pos,look,math.degrees(ro),math.degrees(fv)
def snowfield(n=2600,seed=3):
    r=np.random.default_rng(seed); return r.uniform(0,1,(n,3)),r.lognormal(0,.55,n),r.uniform(0,6.28,(n,3))
SN=snowfield()
@njit(parallel=True,fastmath=True)
def splats(img,px,py,rad,cr,cg,cb,soft):
    """additive soft discs"""
    H,W,_=img.shape; nb=8; bh=(H+nb-1)//nb
    for b in prange(nb):
        y0b,y1b=b*bh,min((b+1)*bh,H)
        for k in range(len(px)):
            r=rad[k]; y0=max(int(py[k]-r-1),y0b); y1=min(int(py[k]+r+2),y1b)
            if y0>=y1: continue
            x0=max(int(px[k]-r-1),0); x1=min(int(px[k]+r+2),W)
            for y in range(y0,y1):
                for x in range(x0,x1):
                    d=math.sqrt((x-px[k])**2+(y-py[k])**2)/r
                    if d<1:
                        e=(1-d)/soft; e=min(e,1.); e=e*e*(3-2*e)*(.72+.42*d*d); img[y,x,0]+=cr[k]*e; img[y,x,1]+=cg[k]*e; img[y,x,2]+=cb[k]*e
def basis(look,roll):
    Z=np.array(look,float); Z/=np.linalg.norm(Z); X=np.cross([0,1.,0],Z); X/=np.linalg.norm(X); Y=np.cross(Z,X); a=math.radians(roll); return X*math.cos(a)+Y*math.sin(a),Y*math.cos(a)-X*math.sin(a),Z
def marine_snow(img,t,pos,look,roll,fov,gain,box=5.0,focus=1.7,ap=.016):
    H,W,_=img.shape; X,Y,Z=basis(look,roll); u,s,ph=SN; drift=np.stack([.05*np.sin(.5*t+ph[:,0]),-.035*t*np.ones(len(s)),.05*np.cos(.43*t+ph[:,1])],-1)
    p=((u*box+drift-pos)%box)-box/2; z=p@Z; m=z>.16; x,y,z,s=(p@X)[m],(p@Y)[m],z[m],s[m]; f=W/2/math.tan(math.radians(fov)/2); sx=W/2+x/z*f; sy=H/2-y/z*f; sz=.0019*s
    coc=np.abs(1/z-1/focus)*ap*f; r0=sz/z*f; r=np.sqrt(r0**2+coc**2+.55**2)+.35; m=(sx>-r)&(sx<W+r)&(sy>-r)&(sy<H+r)&(r<H*.09); edge=np.clip((box/2-z)/(.3*box),0,1)
    b=(gain[None]*((r0**2+.12)/(r*r))[:,None]*edge[:,None]*np.exp(-z*.22)[:,None])[m]; tw=(.55+.45*np.sin(t*1.7+ph[:,2][:len(s)]))[m] if False else 1
    splats(img,sx[m],sy[m],r[m],b[:,0],b[:,1],b[:,2],.45); return img
class Bub:
    def __init__(s,t0=8.12,n=3400,seed=5):
        r=np.random.default_rng(seed); s.t0=t0-.12+np.abs(r.normal(0,.36,n)); big=r.uniform(0,1,n)<.10; s.r=np.where(big,np.clip(r.lognormal(-5.2,.42,n),.002,.0105),np.clip(r.lognormal(-6.7,.5,n),.0004,.004))
        s.p=np.stack([r.normal(0,.62,n),-.02-np.abs(r.normal(.0,.42,n)),.16+r.gamma(1.9,.34,n)],-1); s.ph=r.uniform(0,6.28,(n,2)); s.v=.17+.19*np.minimum(s.r/.004,1.4); s.w=r.uniform(5,10,n)
    def at(s,t,base,B):
        X,Y,Z=B; a=t-s.t0; m=(a>0)&(a<6.5); q=base+s.p[:,0:1]*X+s.p[:,2:3]*Z+np.c_[np.zeros(len(a)),s.p[:,1],np.zeros(len(a))]; q=q+np.c_[.012*np.sin(s.w*a+s.ph[:,0]),s.v*a-.42*(1-np.exp(-a*4.2)),.012*np.cos(s.w*a*.9+s.ph[:,1])]; return q[m],s.r[m],s.ph[m]*3+np.c_[a*s.w,a*s.w*.8][m]
@njit(parallel=True,fastmath=True)
def bubbles(img,src,px,py,rad,big,ph,X,Y,Z,topc,deep):
    """air in water: mirror rim beyond the critical angle, shrunken wide view inside, bright cap from the surface above. Larger ones flatten and wobble."""
    H,W,_=img.shape; nb=8; bh=(H+nb-1)//nb
    for b in prange(nb):
        y0b,y1b=b*bh,min((b+1)*bh,H)
        for k in range(len(px)):
            r=rad[k]; w=min(big[k]/.006,1.); asp=1-.34*w*w; cs,sn=math.cos(.35*w*math.sin(ph[k,0])),math.sin(.35*w*math.sin(ph[k,0])); soft=max(1.,.05*r)
            y0=max(int(py[k]-r*1.25-1),y0b); y1=min(int(py[k]+r*1.25+2),y1b); x0=max(int(px[k]-r*1.25-1),0); x1=min(int(px[k]+r*1.25+2),W)
            for y in range(y0,y1):
                for x in range(x0,x1):
                    ax,ay=(x-px[k])/r,(y-py[k])/r; dx,dy=ax*cs+ay*sn,(ay*cs-ax*sn)/asp; q=math.sqrt(dx*dx+dy*dy)+1e-6; th=math.atan2(dy,dx)
                    dfm=1+w*(.055*math.sin(2*th+ph[k,1])+.035*math.sin(3*th-ph[k,0]*1.3)+.02*math.sin(5*th+ph[k,1]*1.7)); dx/=dfm; dy/=dfm; q/=dfm
                    cov=min(max((1-q)*r/soft+.5,0.),1.)
                    if cov<=0: continue
                    q=min(q,.9995); nz=math.sqrt(1-q*q)
                    rx,ry,rz=2*nz*dx,-2*nz*dy,-(2*nz*nz-1); wy=rx*X[1]+ry*Y[1]+rz*Z[1]
                    c=nz; st2=q*q*1.7956
                    if st2>=1: F=1.
                    else: ct=math.sqrt(1-st2); a_=(1.34*c-ct)/(1.34*c+ct); b_=(c-1.34*ct)/(c+1.34*ct); F=.5*(a_*a_+b_*b_)
                    F=max(F,min(max((q-.66)/.16,0.),1.)**2); up=min(max(wy*.9+.06*math.sin(4*th+ph[k,1]),0.),1.); g=up*up*(3-2*up)
                    m=1.9; ux=min(max(px[k]+dx*r*m*(1+q*q),0),W-1); uy=min(max(py[k]+dy*r*m*(1+q*q),0),H-1); ix,iy=int(ux),int(uy)
                    for c_ in range(3):
                        e=deep[c_]+(topc[c_]-deep[c_])*(g**3 if c_==0 else g**2); v=e*F+src[iy,ix,c_]*(1-F)*.96; img[y,x,c_]=img[y,x,c_]*(1-cov)+v*cov
class Dive(R):
    def __init__(s): super().__init__(); s.b=Bub(); s.base=None
    def shot(s,t,W,H,spp,k=0,steps=72):
        ts=2.0+t; FF=sea.fields(ts); pos,look,roll,fov=cam(t,FF); a=alt(t); amb=1.0; o,dep=s.frame(ts,pos,look,roll,fov,W,H,spp=spp,steps=steps if a<3 else 8,k=k,FF=FF)
        B=basis(look,roll); f=W/2/math.tan(math.radians(fov)/2)
        if t>8.1:
            FB=FF; pb,lb,rb,_=cam(8.55,sea.fields(10.55)) if s.base is None else s.base; s.base=(pb,lb,rb,0); BB=basis([lb[0],0,lb[2]],0); q,r,ph=s.b.at(t,np.array([pb[0],.05,pb[2]]),BB); v=q-pos; z=v@B[2]; m=(z>.10)&(q[:,1]<-.02); v,z,r,ph=v[m],z[m],r[m],ph[m]; od=np.argsort(-z); v,z,r,ph=v[od],z[od],r[od],ph[od]
            px,py,rd=W/2+(v@B[0])/z*f,H/2-(v@B[1])/z*f,r/z*f; g=(px>-rd)&(px<W+rd)&(py>-rd)&(py<H+rd)&(rd>.30)&(rd<H*.055); dk=math.exp(-max(-pos[1],0)*.06)
            bubbles(o,o.copy(),px[g],py[g],np.maximum(rd[g],.6),r[g],ph[g],*B,np.array([7.,11.,13.])*dk,np.array([.05,.55,1.5])*dk)
        if t>8.6:
            d=max(-pos[1],0); li=np.exp(-(SA+SS*.4)*d*1.1)*np.array([2.6,3.6,4.2])*float(np.clip((t-8.6)/1.2,0,1)); marine_snow(o,t,pos,look,roll,fov,li)
        return o,math.exp(float(_e(t)))
if __name__=='__main__':
    from PIL import Image
    r=Dive(); W,H=(640,360)
    if sys.argv[1]=='one':
        for t in [float(x) for x in sys.argv[2].split(',')]:
            t0=time.time(); o,ev=r.shot(t,1920,1080,6,steps=80); Image.fromarray((tone(o,ev)*255).astype('u1')).save(f'sea/full_{t}.png'); print(t,round(time.time()-t0,2),'s',flush=True)
    if sys.argv[1]=='render':                       # render <out.mkv> <first> <last>
        from earth import writer
        a,b=int(sys.argv[3]),int(sys.argv[4]); ff=writer(sys.argv[2]); t0=time.time()
        for k in range(a,b):
            o,ev=r.shot(k/FPS,1920,1080,6,k=k,steps=80); ff.stdin.write((np.clip(tone(o,ev),0,1)*65535+.5).astype('<u2').tobytes())
            if k%24==0: print(k,'/',b,'alt %.1f'%alt(k/FPS),round((time.time()-t0)/(k-a+1),2),'s/frame',flush=True)
        ff.stdin.close(); ff.wait(); print('DONE',flush=True)
    if sys.argv[1]=='sheet':
        ims=[]
        for t in [float(x) for x in sys.argv[2].split(',')]:
            t0=time.time(); o,ev=r.shot(t,W,H,3); ims.append((tone(o,ev)*255).astype('u1')); print(t,'alt %.2f'%alt(t),round(time.time()-t0,2),'s',flush=True)
        while len(ims)%3: ims.append(ims[0]*0)
        Image.fromarray(np.concatenate([np.concatenate(ims[i:i+3],1) for i in range(0,len(ims),3)])).save(sys.argv[3])
