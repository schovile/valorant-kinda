"""Shot 4 - first cells, division, embryo, swimming larva."""
import numpy as np, math, ctypes as C, os, sys, time, concurrent.futures as cf
from numba import njit, prange
from scipy.interpolate import PchipInterpolator as PI_
D=os.path.dirname(os.path.abspath(__file__))+'/'; lib=C.CDLL(D+'libcell_final.so'); fp=lambda a:a.ctypes.data_as(C.POINTER(C.c_float)); ip=lambda a:a.ctypes.data_as(C.POINTER(C.c_int)); f3=lambda *v:fp(np.array(v,'f4')); I=C.c_int; F=C.c_float
NT=int(os.environ.get('NT','4')); pool=cf.ThreadPoolExecutor(NT)
def rows(fn,H,step=8): list(pool.map(lambda y:fn(y,min(y+step,H)),range(0,H,step)))
VOL=np.load(D+'sea/noise.npy').astype('f4'); ORG=np.load(D+'cellw/organ.npy').astype('f4'); NUC=np.array([.10,.05,-.06])
FPS=24; TT=15.0; L=np.array([.46,.60,.655]); L/=np.linalg.norm(L); sm=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((np.asarray(x,float)-a)/(b-a),0,1))
GEN=[(4.3,1.55),(6.0,1.25),(7.3,.95),(8.25,.75),(9.0,.62),(9.6,.52),(10.1,.46)]
def simulate(seed=3):
    """overdamped soft-body model: daughters push apart along a spindle axis, neighbours adhere and repel, late embryo hollows out"""
    f=D+'cellw/sim.npy'
    if os.path.exists(f): return np.load(f,allow_pickle=True)
    r=np.random.default_rng(seed); cells=[dict(p=np.zeros(3),R=1.,R0=1.,R1=1.,tb=-9.,dur=1.,ax=np.array([1.,0,0]),sib=-1,g=0,seed=.37,hue=.45,a=.4,b=.2,td=GEN[0][0],dd=GEN[0][1],w=np.zeros(2))]; out=[]; sub=10; dt=1/(FPS*sub)
    for k in range(int(TT*FPS)+2):
        for s in range(sub):
            t=(k+s/sub)/FPS
            for i in range(len(cells)):
                c=cells[i]
                if c['g']<len(GEN) and t>=c['td']:
                    g=c['g']+1; R1=c['R']*2**(-1/3)
                    if g==1: ax=np.array([.985,.12,.10])
                    elif g==2: ax=np.array([-.10,.98,.15])
                    elif g==3: ax=np.array([.12,-.15,.98])
                    else:
                        n=c['p']/(np.linalg.norm(c['p'])+1e-6); ax=np.cross(n,r.normal(size=3))+n*(.25*r.normal() if g>4 else .6*r.normal())
                    ax=ax/np.linalg.norm(ax); nd=GEN[g] if g<len(GEN) else (1e9,1.)
                    ch=[dict(p=c['p']+q*ax*1e-3,R=c['R'],R0=c['R'],R1=R1,tb=t,dur=c['dd'],ax=q*ax,sib=(len(cells) if q>0 else i),g=g,seed=r.uniform(0,9),hue=float(np.clip(c['hue']+r.normal(0,.10),0,1)),a=c['a']+(0 if g<3 else r.uniform(-1,1)),b=c['b']+(0 if g<3 else r.uniform(-1,1)),td=nd[0]+r.uniform(-.13,.16)*nd[1]*(1.5 if g>2 else .6),dd=nd[1]*r.uniform(.9,1.15),w=c['w']+r.normal(0,.12,2)) for q in (1,-1)]
                    cells[i]=ch[0]; cells.append(ch[1]); ch[0]['sib']=len(cells)-1; ch[1]['sib']=i
            n=len(cells)
            if n>1:
                P=np.array([c['p'] for c in cells]); u=np.array([np.clip((t-c['tb'])/c['dur'],0,1) for c in cells]); us=u*u*(3-2*u); R=np.array([c['R0']+(c['R1']-c['R0'])*v for c,v in zip(cells,us)]); sib=np.array([c['sib'] for c in cells])
                d=P[:,None]-P[None]; l=np.sqrt((d**2).sum(-1))+1e-9; rs=R[:,None]+R[None]; rest=rs*.865; ii=np.arange(n); grow=np.where(sib>=0,us,1.); rest[ii,sib]=np.where(u<1,rs[ii,sib]*.865*grow,rest[ii,sib]); x=(rest-l)/rs; fo=np.where(x>0,x*1.0,np.where(l<rs*1.12,x*.55,0.)); fo[ii,ii]=0; fo[ii,sib]*=2.2
                Fm=(d/l[...,None]*fo[...,None]*rs[...,None]).sum(1); Fm-=P*(.10 if n<16 else .05); h=float(sm(9.3,10.9,t)); e=float(sm(11.0,13.6,t))
                if h>0: ab=np.array([1+.42*e,1-.13*e,1-.13*e]); q=P/ab; rq=np.sqrt((q**2).sum(1))+1e-9; tgt=1.03; Fm+=(P/np.sqrt((P**2).sum(1))[:,None])*((tgt-rq)*.85*h)[:,None]
                P=P+Fm*dt*14
                for c,p,rr in zip(cells,P-P.mean(0)*.2,R): c['p']=p; c['R']=float(rr)
        t=k/FPS; A=np.zeros((len(cells),16),'f4')
        for i,c in enumerate(cells):
            u=np.clip((t-c['tb'])/c['dur'],0,1); pre=sm(c['td']-.62*c['dd'],c['td'],t) if c['g']<len(GEN) else 0; post=1-sm(.35,1.0,u); cond=float(max(pre,post if c['g']>0 else 0)); a=c['a']+c['w'][0]*(t-c['tb'] if c['tb']>0 else t)*.35; b=c['b']+c['w'][1]*(t-c['tb'] if c['tb']>0 else t)*.3
            Ry=np.array([[math.cos(a),0,-math.sin(a)],[0,1,0],[math.sin(a),0,math.cos(a)]]); Rx=np.array([[1,0,0],[0,math.cos(b),-math.sin(b)],[0,math.sin(b),math.cos(b)]]); nc=(Rx@Ry).T@NUC; kick=(1-u)*u*4*.34 if c['g']>0 else 0
            nc=nc*(1-.7*cond)+c['ax']*kick*.6; A[i]=[*c['p'],c['R'],math.cos(a),math.sin(a),math.cos(b),math.sin(b),*nc,.355-.10*cond,cond,c['seed'],c['hue'],c['g']]
        out.append(A)
    o=np.empty(len(out),object)
    for i,a in enumerate(out): o[i]=a
    np.save(f,o,allow_pickle=True); return o
@njit(parallel=True)
def neighbours(Cs,GN,K,gm,cs):
    n=len(Cs); o=np.full((GN*GN*GN,K),-1,np.int32); hd=cs*.8661
    for z in prange(GN):
        d=np.empty(n)
        for y in range(GN):
            for x in range(GN):
                for i in range(n): d[i]=math.sqrt((gm+(x+.5)*cs-Cs[i,0])**2+(gm+(y+.5)*cs-Cs[i,1])**2+(gm+(z+.5)*cs-Cs[i,2])**2)-Cs[i,3]
                od=np.argsort(d); b=(z*GN+y)*GN+x
                for q in range(min(K,n)):
                    if q<2 or d[od[q]]<d[od[0]]+2*hd+.12: o[b,q]=od[q]
    return o
class Micro:
    def __init__(s,n=150,seed=8):
        r=np.random.default_rng(seed); s.sim=simulate(); p=np.stack([r.uniform(-7.5,7.5,n),r.uniform(-4.4,4.4,n),r.uniform(-17,9,n)],-1); q=np.hypot(p[:,0],p[:,1]); m=(q>.8)&~((np.abs(p[:,2])<3.2)&(q<2.7))&~((p[:,2]>-6.5)&(p[:,2]<3.2)&(q<1.9)); p=p[m]; n=len(p); s.p=p; rod=r.uniform(size=n)<.55; s.r=np.where(rod,r.uniform(.055,.12,n),r.lognormal(-2.15,.45,n).clip(.05,.24)); s.h=np.where(rod,s.r*r.uniform(1.2,3.2,n),0); s.ax=r.normal(size=(n,3)); s.ax/=np.linalg.norm(s.ax,axis=1)[:,None]; s.v=r.normal(0,.055,(n,3)); s.w=r.normal(0,.5,(n,3)); s.sd=r.uniform(0,9,n)
        pal=np.array([[.22,.80,.66],[.42,.92,.28],[1.0,.66,.20],[.30,.66,1.0],[1.0,.42,.36]]); s.hu=pal[r.choice(5,n,p=[.34,.22,.16,.20,.08])]*r.uniform(.7,1.1,(n,1)); s.ph=r.uniform(0,6.28,(n,3))
        u=np.random.default_rng(2); s.dust=u.uniform(0,1,(2600,3)); s.ds=u.lognormal(0,.6,2600)
    def objs(s,t):
        n=len(s.p); M=np.zeros((n,16),'f4'); p=s.p+s.v*t+.05*np.sin(t*s.w+s.ph); a=s.ax+.35*np.sin(t*.5*s.w+s.ph[:,::-1]); a/=np.linalg.norm(a,axis=1)[:,None]; pos_,look_,*_r=camera(t); X_,Y_,Z_=basis(look_); q=p-pos_; z=q@Z_; x_,y_=q@X_,q@Y_; r_=np.hypot(x_,y_)+1e-6; k=sm(5.6,3.4,z)*(z>.05)*sm(7.4,8.6,t); rn=np.sqrt(r_**2+(k*.44*np.maximum(z,0))**2); p=p+(X_[None]*(x_/r_)[:,None]+Y_[None]*(y_/r_)[:,None])*(rn-r_)[:,None]; M[:,:3]=p; M[:,3]=s.r; M[:,4:7]=a; M[:,7]=s.h; M[:,8]=s.sd; M[:,9:12]=s.hu; return M
CAM=np.array([[0,-17.0,.0,.0,46,4.4,.075],[1.7,-13.0,.10,.02,46,4.4,.070],[3.4,-7.6,.12,.05,46,6.6,.060],[4.7,-6.0,.0,.0,46,5.5,.042],[6.5,-5.7,-.16,.04,46,5.2,.040],[8.4,-6.2,-.40,.08,46,5.6,.040],[10.4,-6.9,-.72,.12,46,6.1,.040],[12.6,-7.8,-.98,.13,46,7.0,.042],[15,-9.4,-1.12,.13,46,8.6,.045]]); _c=[PI_(CAM[:,0],CAM[:,i]) for i in range(1,7)]
def camera(t):
    z,az,el,fv,fo,ap=[float(f(t)) for f in _c]; R=-z; pos=np.array([math.sin(az)*math.cos(el)*R,math.sin(el)*R,-math.cos(az)*math.cos(el)*R]); drift=np.array([.10*math.sin(.7*t),.06*math.sin(.9*t+1),0]); up=float(sm(11.6,15,t)); tgt=np.array([-.55*up,-.42*up,0]); return pos+drift,tgt-pos-drift*.6,fv,fo,ap
def basis(look): Z=look/np.linalg.norm(look); X=np.cross([0,1.,0],Z); X/=np.linalg.norm(X); return X,np.cross(Z,X),Z
KC=np.array([.66,.63,.56]); FILL=np.array([.012,.050,.080])
def frame(m,t,W,H,spp,k=0):
    from dive import splats
    A=m.sim[min(int(round(t*FPS)),len(m.sim)-1)].copy(); up=float(sm(11.2,15,t)); rmax=float((np.linalg.norm(A[:,:3],axis=1)+A[:,3]).max())+.06; GN=20; gm=-rmax; cs=2*rmax/GN; K=8; G=neighbours(A.astype('f8'),GN,K,gm,cs); rm=float(A[:,3].mean()); kk=.055*rm
    LN=56; lst=2*rmax/(LN-1); LG=np.empty((LN,LN,LN),'f4'); rows(lambda a,b:lib.bake_light(fp(LG),I(LN),I(a),I(b),F(gm),F(lst),fp(A),I(len(A)),ip(G),I(GN),I(K),F(gm),F(1/cs),F(kk),f3(*L),F(.55),F(0)),LN,4)
    pos,look,fv,fo,ap=camera(t); X,Y,Z=basis(look); cam=np.array([*pos,*X,*Y,*Z],'f4'); tf=math.tan(math.radians(fv)/2)*H/W; M=m.objs(t); o=np.zeros((H,W,3),'f4')
    rows(lambda a,b:lib.cell_rows(fp(o),I(W),I(H),I(a),I(b),I(spp),I(k),fp(cam),F(tf),F(fo),F(ap),fp(A),I(len(A)),ip(G),I(GN),I(K),F(gm),F(1/cs),F(kk),fp(LG),I(LN),F(gm),F(1/lst),fp(VOL),fp(ORG),f3(0,0,0,rmax),fp(M),I(len(M)),f3(*L),f3(*KC),f3(*FILL),F(.105),F(.030*rm**.6),F(.42/rm**.5)),H)
    f_=W/2/math.tan(math.radians(fv)/2); box=11.; drift=np.stack([.10*np.sin(.35*t+m.ds*5),.05*t+.06*np.sin(.5*t+m.ds*9),.10*np.cos(.3*t+m.ds*7)],-1); q=((m.dust*box+drift-pos)%box)-box/2; z=q@Z; g=z>.5; x,y,z,s_=(q@X)[g],(q@Y)[g],z[g],m.ds[g]; sx,sy=W/2+x/z*f_,H/2-y/z*f_; r0=.0062*s_/z*f_; coc=np.abs(1/z-1/fo)*ap*f_; r=np.sqrt(r0**2+coc**2+.36)+.3; e=np.clip((box/2-z)/3,0,1)*np.exp(-.12*z)*((r0**2+.15)/(r*r)); mu=(q@L)[g]/np.linalg.norm(q,axis=1)[g]; e=e*(.35+1.6*np.clip(mu,0,1)**3); g=(sx>-r)&(sx<W+r)&(sy>-r)&(sy<H+r)&(r<H*.06)
    # dust behind the hero is hidden by it only approximately: dim where the frame is already bright
    d=np.zeros_like(o); splats(d,sx[g],sy[g],r[g],e[g]*.50,e[g]*.62,e[g]*.60,.5); o+=d*np.exp(-3*o.max(-1,keepdims=True))
    ci=float(sm(10.2,11.4,t))
    if ci>0:                                            # beating cilia on the outside of the swimming embryo
        n=A[:,:3]/(np.linalg.norm(A[:,:3],axis=1)[:,None]+1e-6); rg=np.random.default_rng(1); out=[]
        for j in range(9):
            jt=rg.normal(0,.34,(len(A),3)); v=n+jt; v/=np.linalg.norm(v,axis=1)[:,None]; base=A[:,:3]+v*A[:,3:4]*1.0; tg=np.cross(v,[.25,1.,.1]); tg/=np.linalg.norm(tg,axis=1)[:,None]+1e-6; ph=base@np.array([5.5,2.2,1.5])-t*9.5+rg.uniform(0,.8,len(A)); 
            for u in np.linspace(0,1,20): out.append(np.c_[base+v*(.27*u*ci)+tg*((.115*u**1.6)*np.sin(ph-u*1.5))[:,None],np.full(len(A),u),(v@-Z)])
        q=np.concatenate(out); w=q[:,3]; fc=q[:,4]; q=q[:,:3]-pos; z=q@Z; sx,sy=W/2+(q@X)/z*f_,H/2-(q@Y)/z*f_; r0=.0052/z*f_; coc=np.abs(1/z-1/fo)*ap*f_*.6; r=np.sqrt(r0**2+coc**2+.25)+.25; e=(1-.75*w)*np.exp(-((fc-.05)/.42)**2)*.19*ci*((r0**2+.12)/(r*r)); splats(o,sx,sy,r,e*.85,e,e*.98,.6)
    return o
if __name__=='__main__':
    from PIL import Image
    from sea import tone
    from oidn import denoise
    t0=time.time(); m=Micro(); print('sim',len(m.sim),'frames, final cells',len(m.sim[-1]),round(time.time()-t0,1),'s')
    if sys.argv[1]=='one':
        for t in [float(x) for x in sys.argv[2].split(',')]:
            t0=time.time(); o=frame(m,t,1280,720,int(sys.argv[3])); t1=time.time(); o=denoise(o); Image.fromarray((tone(o,1.0)*255).astype('u1')).save(f'cellw/full_{t}.png'); print(t,round(t1-t0,2),'+',round(time.time()-t1,2),'s',flush=True)
    if sys.argv[1]=='render':
        from earth import writer
        a,b,spp=int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]); ff=writer(sys.argv[2]); t0=time.time()
        for k in range(a,b):
            o=denoise(frame(m,k/FPS,1920,1080,spp,k)); ff.stdin.write((np.clip(tone(o,1.0),0,1)*65535+.5).astype('<u2').tobytes())
            if k%24==0: print(k,'/',b,round((time.time()-t0)/(k-a+1),2),'s/frame',flush=True)
        ff.stdin.close(); ff.wait(); print('DONE',flush=True)
    if sys.argv[1]=='sheet':
        W,H=640,360; ims=[]
        for t in [float(x) for x in sys.argv[2].split(',')]:
            t0=time.time(); o=frame(m,t,W,H,int(sys.argv[4])); o=denoise(o); ims.append((tone(o,1.0)*255).astype('u1')); print(t,round(time.time()-t0,2),'s',o.mean((0,1)).round(3),flush=True)
        while len(ims)%3: ims.append(ims[0]*0)
        Image.fromarray(np.concatenate([np.concatenate(ims[i:i+3],1) for i in range(0,len(ims),3)])).save(sys.argv[3])
