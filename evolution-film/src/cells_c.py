"""Shot 4, final version of the divisions: nothing may jump when a cell divides.   python cells_c.py render out/s04c.mkv 100 360 8
The cell model of cells_b.py, with these corrections: the embryo is centred by mass (not by the number of cells), a new pair pushes its
neighbours no harder than the mother did and gains strength while it separates, two daughters that still overlap have the same surface as
their mother, and the pattern inside turns from the mother's orientation to its own instead of jumping."""
import numpy as np, math, ctypes as C, os, sys, time
import cells_b as M
from cells_b import *
lib=C.CDLL(D+'libcell_c.so'); wrap=lambda x:(x+math.pi)%(2*math.pi)-math.pi
def simulate(seed=3):
    """cells_b.simulate with smooth births; same random numbers, so the divisions keep their times"""
    f=D+'cellw/sim_c.npy'
    if os.path.exists(f): return np.load(f,allow_pickle=True)
    ease=lambda u:u*u*u*(u*(6*u-15)+10); show=lambda c,t:(c['a']+c['w'][0]*(t-c['tb'] if c['tb']>0 else t)*.35+c['da']*(1-ease(uu(c,t))),c['b']+c['w'][1]*(t-c['tb'] if c['tb']>0 else t)*.3+c['db']*(1-ease(uu(c,t))),c['hue']+c['dh']*(1-ease(uu(c,t)))); uu=lambda c,t:min(max((t-c['tb'])/c['dur'],0),1)
    r=np.random.default_rng(seed); cells=[dict(p=np.zeros(3),R=1.,R0=1.,R1=1.,tb=-9.,dur=1.,ax=np.array([1.,0,0]),sib=-1,g=0,seed=.37,hue=.45,a=.4,b=.2,td=GEN[0][0],dd=GEN[0][1],w=np.zeros(2),da=0.,db=0.,dh=0.)]; out=[]; sub=10; dt=1/(FPS*sub)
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
                    ch=[dict(p=c['p']+q*ax*1e-3,R=c['R'],R0=c['R'],R1=R1,tb=t,dur=c['dd'],ax=q*ax,sib=(len(cells) if q>0 else i),g=g,seed=(r.uniform(0,9),c['seed'])[1],hue=float(np.clip(c['hue']+r.normal(0,.10),0,1)),a=c['a']+(0 if g<3 else r.uniform(-1,1)),b=c['b']+(0 if g<3 else r.uniform(-1,1)),td=nd[0]+r.uniform(-.13,.16)*nd[1]*(1.5 if g>2 else .6),dd=nd[1]*r.uniform(.9,1.15),w=c['w']+r.normal(0,.12,2)) for q in (1,-1)]
                    pa,pb,ph=show(c,t)
                    for q in ch: q['da'],q['db'],q['dh']=wrap(pa-q['a']),wrap(pb-q['b']),ph-q['hue']
                    cells[i]=ch[0]; cells.append(ch[1]); ch[0]['sib']=len(cells)-1; ch[1]['sib']=i
            n=len(cells)
            if n>1:
                P=np.array([c['p'] for c in cells]); u=np.array([np.clip((t-c['tb'])/c['dur'],0,1) for c in cells]); us=u*u*(3-2*u); R=np.array([c['R0']+(c['R1']-c['R0'])*v for c,v in zip(cells,us)]); sib=np.array([c['sib'] for c in cells])
                d=P[:,None]-P[None]; l=np.sqrt((d**2).sum(-1))+1e-9; rs=R[:,None]+R[None]; rest=rs*.865; ii=np.arange(n); grow=np.where(sib>=0,us,1.); rest[ii,sib]=np.where(u<1,rs[ii,sib]*.865*grow,rest[ii,sib]); x=(rest-l)/rs; fo=np.where(x>0,x*1.0,np.where(l<rs*1.12,x*.55,0.)); fo[ii,ii]=0; own=ii[(sib>=0)&(sib[sib]==ii)]; pair=fo[own,sib[own]]*(1+1.2*(1-us[own])); fo=fo*np.where(sib>=0,.5+.5*us,1.)[None]; fo[own,sib[own]]=pair   # the tie between sisters loosens to an ordinary contact
                Fm=(d/l[...,None]*fo[...,None]*rs[...,None]).sum(1); Fm-=P*(.10 if n<16 else .05); h=float(sm(9.3,10.9,t)); e=float(sm(11.0,13.6,t))
                if h>0: ab=np.array([1+.42*e,1-.13*e,1-.13*e]); q=P/ab; rq=np.sqrt((q**2).sum(1))+1e-9; tgt=1.03; Fm+=(P/np.sqrt((P**2).sum(1))[:,None])*((tgt-rq)*.85*h)[:,None]
                v=Fm*14; q=np.sqrt((v**2).sum(1))[:,None]+1e-9; P=P+v/q*np.tanh(q/VMAX)*VMAX*dt; mass=np.array([2.**-c['g'] for c in cells]); cen=(P*mass[:,None]).sum(0)/mass.sum()
                for c,p,rr in zip(cells,P-cen*.2,R): c['p']=p; c['R']=float(rr)
        t=k/FPS; A=np.zeros((len(cells),16),'f4'); P=np.array([c['p'] for c in cells]); mass=np.array([2.**-c['g'] for c in cells]); cm=(P*mass[:,None]).sum(0)/mass.sum(); kk=.055*float(np.mean([c['R'] for c in cells]))
        for i,c in enumerate(cells):
            u=np.clip((t-c['tb'])/c['dur'],0,1); pre=sm(c['td']-.62*c['dd'],c['td'],t) if c['g']<len(GEN) else 0; post=1-sm(.35,1.0,u); cond=float(max(pre,post if c['g']>0 else 0)); a,b,hue=show(c,t)
            Ry=np.array([[math.cos(a),0,-math.sin(a)],[0,1,0],[math.sin(a),0,math.cos(a)]]); Rx=np.array([[1,0,0],[0,math.cos(b),-math.sin(b)],[0,math.sin(b),math.cos(b)]]); nc=(Rx@Ry).T@NUC; kick=(1-u)*u*4*.34 if c['g']>0 else 0
            nc=nc*(1-.7*cond)+c['ax']*kick*.6; R=c['R']; rs=R-(kk*math.log1p(math.exp(-np.linalg.norm(c['p']-cells[c['sib']]['p'])/kk)) if c['sib']>=0 else 0); A[i]=[*(c['p']-cm),rs,math.cos(a),math.sin(a),math.cos(b),math.sin(b),*nc,.355-.10*cond,cond,c['seed'],hue,R]
        out.append(A)
    o=np.empty(len(out),object)
    for i,a in enumerate(out): o[i]=a
    np.save(f,o,allow_pickle=True); return o
VMAX=1.0                                                     # radii of the egg per second: water is thick at this scale
GONE=[86,142]                                                 # microbes that would drift right past the lens
class Micro(M.Micro):
    def __init__(s,**k): super().__init__(**k); s.sim=simulate(); s.gone=[]
    def objs(s,t):
        q=super().objs(t)
        for i in s.gone: q[i,:3]=(0,900,0)
        return q
def frame(m,t,W,H,spp,k=0):
    from dive import splats
    A=m.sim[min(int(round(t*FPS)),len(m.sim)-1)].copy(); rmax=float((np.linalg.norm(A[:,:3],axis=1)+A[:,15]).max())+.06; GN=20; gm=-rmax; cs=2*rmax/GN; K=8; G=neighbours(A.astype('f8'),GN,K,gm,cs); rm=float(A[:,15].mean()); kk=.055*rm
    LN=56; lst=2*rmax/(LN-1); LG=np.empty((LN,LN,LN),'f4'); rows(lambda a,b:lib.bake_light(fp(LG),I(LN),I(a),I(b),F(gm),F(lst),fp(A),I(len(A)),ip(G),I(GN),I(K),F(gm),F(1/cs),F(kk),f3(*L),F(.55),F(0)),LN,4)
    pos,look,fv,fo,ap=camera(t); X,Y,Z=basis(look); cam=np.array([*pos,*X,*Y,*Z],'f4'); tf=math.tan(math.radians(fv)/2)*H/W; Mb=m.objs(t); o=np.zeros((H,W,3),'f4')
    rows(lambda a,b:lib.cell_rows(fp(o),I(W),I(H),I(a),I(b),I(spp),I(k),fp(cam),F(tf),F(fo),F(ap),fp(A),I(len(A)),ip(G),I(GN),I(K),F(gm),F(1/cs),F(kk),fp(LG),I(LN),F(gm),F(1/lst),fp(VOL),fp(ORG),f3(0,0,0,rmax),fp(Mb),I(len(Mb)),f3(*L),f3(*KC),f3(*FILL),F(.105),F(.030*rm**.6),F(.42/rm**.5)),H)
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
    from sea import tone
    from oidn import denoise
    from earth import writer
    m=Micro(); m.gone=GONE; a,b,spp=int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]); ff=writer(sys.argv[2]); t0=time.time()
    for k in range(a,b):
        o=denoise(frame(m,k/FPS,1920,1080,spp,k)); ff.stdin.write((np.clip(tone(o,1.0),0,1)*65535+.5).astype('<u2').tobytes())
        if k%12==0: print(k,'/',b,round((time.time()-t0)/(k-a+1),2),'s/frame',flush=True)
    ff.stdin.close(); ff.wait(); print('DONE',flush=True)
