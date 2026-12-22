"""Anatomy of the hands that the base body lacks: knuckles, tendons, veins, joint folds, seated nails, pale palms."""
from hands import *
import scipy.sparse as sp
_ga=lambda x,w:np.exp(-(np.asarray(x)/w)**2)
class SubdMix:
    """two regions of the body at different subdivision levels; they share the same boundary curve, so no gap opens"""
    def __init__(s,A,B): s.A,s.B=A,B; s.nA=A.S.shape[0]; s.used=np.concatenate([A.used,B.used]); s.S=sp.block_diag([A.S,B.S]).tocsr(); s.F=np.concatenate([A.F,B.F+s.nA]); s.uv=np.concatenate([A.uv,B.uv])
    def __call__(s,v): return s.S@v[s.used]
def spline(P,n=160):
    from scipy.interpolate import CubicSpline
    P=np.array(P,float); t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]; return CubicSpline(t,P)(np.linspace(0,t[-1],n))
def vnoise(p,sz,seed=0):
    from tetra import n3
    return n3(np.asarray(p,float)*8.,sz*8.,seed)                                   # the noise volume is tuned for metres
class FineSkin(Skin):
    def __init__(s,b,crop,levels=2,mat=None,name='bodym',fine=4):
        V,F,T,UV=H.base(); arm=np.asarray(b.W[:,[i for i,n in enumerate(b.names) if n.startswith(('lowerarm02','wrist','finger','metacarpal'))]].sum(1)).ravel(); isB=(arm[F]>.5).all(1); c=b.v[F].mean(1); k=(F<13380).all(1)&crop(c); old=H.Subd
        def mk(F_,T_,UV_,nv,lv): return SubdMix(old(F[k&~isB],T[k&~isB],UV,len(V),levels),old(F[k&isB],T[k&isB],UV,len(V),fine))
        H.Subd=mk
        try: super().__init__(b,crop,levels,mat,name)
        finally: H.Subd=old
        nA=s.sd.nA; s.nA=nA; r=s.rest[nA:]; FB=s.sd.B.F; m=len(FB); s.VF=sp.csr_matrix((np.ones(4*m),(FB.ravel(),np.repeat(np.arange(m),4))),shape=(len(r),m)); s.FB=FB; n0=s.nrmB(r); h=np.zeros(len(r)); js=np.zeros(len(r)); jd=np.zeros(len(r)); jp=np.zeros(len(r)); pal=np.zeros(len(r)); vein=np.zeros(len(r)); near=np.full(len(r),9.); nl=s.at['nail'][nA:]
        for sd in 'LR':
            f,pn,a=palm(b,sd); W_=b.head[f'wrist.{sd}']; J={i:b.head[f'finger{i}-1.{sd}'] for i in range(1,6)}; Lh=np.linalg.norm(J[3]-W_); q=r-W_; X,Y,Z=q@a,q@f,q@pn; side=(np.linalg.norm(q,axis=1)<.30)&(np.sign(r[:,0])==np.sign(W_[0])); dn=-(n0@pn); dors=sm(-.05,.55,dn)*side; hand=side*sm(-.045,.0,Y)
            pal=np.maximum(pal,side*sm(.05,.75,n0@pn+.25*sm(.0,.02,Y-Lh))*sm(-.012,.004,Y))
            for i in (2,3,4,5):                                   # knuckles, valleys between them, tendons that run back to the wrist
                p=r-J[i]; x,y=p@a,p@f; h+=.0021*_ga(x,.0066)*_ga(y+.001,.0080)*dors
                if i<5: mid=(J[i]+J[i+1])/2; p2=r-mid; h-=.0015*_ga(p2@a,.0040)*_ga(p2@f-.004,.0085)*dors
                w0=W_+a*(3.4-i)*.0052; d=J[i]-w0; ln=np.linalg.norm(d); d/=ln; t=((r-w0)@d)/ln; dl=(r-w0)@np.cross(d,pn); h+=.00125*_ga(dl,.0019)*sm(.22,.55,t)*sm(1.03,.86,t)*dors*(.6 if i==5 else 1.)
            U=lambda u,v:np.array([v*.030,u*Lh]); r_=np.random.default_rng(5 if sd=='L' else 9); jit=lambda P:[U(u+r_.normal(0,.012),v+r_.normal(0,.03)) for u,v in P]; nets=(((1.02,-.62),(.80,-.50),(.58,-.42),(.36,-.46),(.10,-.30),(-.25,-.25),(-.70,-.35)),((1.0,.30),(.84,.22),(.66,.30),(.46,.24),(.26,.46),(.02,.66),(-.35,.62),(-.8,.45)),((1.0,-.16),(.85,-.10),(.72,-.18),(.58,-.40)),((.66,.30),(.58,.08),(.49,-.12),(.42,-.44)),((.62,1.05),(.46,.86),(.24,.72),(.02,.66)),((.10,-.30),(-.02,-.05),(-.18,.18),(-.35,.62)))
            pts=np.concatenate([np.c_[spline(jit(P)),np.full(160,1.-.16*k_)] for k_,P in enumerate(nets)]); dd,ii=cKDTree(pts[:,:2]).query(np.stack([X,Y],-1)); g=_ga(dd,.00155)*pts[ii,2]*sm(.25,.75,dn)*side; g*=.8+.2*np.clip(1+vnoise(r,.02,3),0,1.6); h+=.00085*g; vein=np.maximum(vein,g)
            for i in range(1,6):                                  # joints: folds on the back, creases on the inside, slightly thicker bones
                dirs=[(lambda q_:q_/np.linalg.norm(q_))(b.tail[f'finger{i}-{k_}.{sd}']-b.head[f'finger{i}-{k_}.{sd}']) for k_ in (1,2,3)]; up=-pn
                if i==1: d3=dirs[2]; x_=np.cross(d3,-a*.6+pn*.8); up=np.cross(d3,x_); up/=np.linalg.norm(up); up=up if up@(-pn*.7+a*.2)>0 else -up
                for k_,(jw,js_) in {1:(.0056,1.),2:(.0044,.8)}.items():
                    Jt=b.head[f'finger{i}-{k_+1}.{sd}']; d=dirs[k_-1]+dirs[k_]; d/=np.linalg.norm(d); u_=up-d*(up@d); u_/=np.linalg.norm(u_); w_=np.cross(u_,d); p=r-Jt; y=p@d; dist=np.linalg.norm(p,axis=1); on=(dist<.022)&(np.abs(p@w_)<.0135); un=n0@u_; e=_ga(y,jw)
                    h+=on*(.00085*js_*e*sm(-.35,.35,un)+.0006*js_*e*sm(.2,.9,np.abs(n0@w_))); better=on&(dist<near); near=np.where(better,dist,near); js=np.where(better,y,js); jd=np.where(better,js_*_ga(y,jw*.98)*sm(.02,.50,un),jd); jp=np.where(better,js_*_ga(y,.0040)*sm(-.05,-.5,un),jp)
                for k_ in (1,2): A_,B_=b.head[f'finger{i}-{k_}.{sd}'],b.head[f'finger{i}-{k_+1}.{sd}']; d=dirs[k_-1]; y=(r-(A_+B_)/2)@d; rad=np.linalg.norm((r-(A_+B_)/2)-y[:,None]*d,axis=1); h-=.00055*_ga(y,.0085)*(rad<.0135)*(np.abs(y)<.02)*(k_==2 or i==1)
            p=r-W_; y=p@f; b_=side&(np.abs(y)<.020)&(near>1); js=np.where(b_,y,js); jp=np.where(b_,.75*_ga(y,.0065)*sm(.1,.6,n0@pn),jp); jd=np.where(b_,.28*_ga(y+.002,.0085)*sm(.1,.7,dn),jd)
        ed=nl*(1-nl)*4; h+=.00042*sm(.35,.95,nl)-.00050*ed; h+=.00007*vnoise(r,.0075,1)+.00003*vnoise(r,.0030,2); full=lambda q_:np.concatenate([np.zeros(nA),q_]); s.h=h
        for k_,q_ in dict(js=js,jd=jd,jp=jp,pal=np.clip(pal,0,1),vein=vein,hd=(near<9).astype(float)*0+np.clip(sum((np.linalg.norm(r-b.head[f'wrist.{sd}'],axis=1)<.23)*1. for sd in 'LR'),0,1)).items(): attr(s.o.data,k_,full(q_))
    def nrmB(s,v): fn=np.cross(v[s.FB[:,2]]-v[s.FB[:,0]],v[s.FB[:,3]]-v[s.FB[:,1]]); n=s.VF@fn; return n/np.maximum(np.linalg.norm(n,axis=1),1e-12)[:,None]
    def set(s,full=None):
        c=s.b.posed() if full is None else full; q=s.sd(c)
        if hasattr(s,'h'): v=q[s.nA:]; q[s.nA:]=v+s.nrmB(v)*s.h[:,None]
        s.q=q; s.o.data.vertices.foreach_set('co',q.astype('f4').ravel()); s.o.data.update(); return q
