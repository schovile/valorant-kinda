"""A complete early human: skin, head, eyes, hair, beard, pelt, arm hair. Hair groups are bound rigidly to bones."""
from hands import *
from handskin import FineSkin
from lashes import Lashes
import batch
def unit(v): v=np.array(v,float); return v/np.linalg.norm(v)
def furmat(name='pelt',col=(.085,.050,.028)):
    return hairmat(col,name,.42,tuple(np.array(col)*1.9))
class Man:
    def __init__(s,targets,seed=0,pose=None,head_level=3,body_level=2,hair=1300,kids=40,beard=2300,bkids=17,hair_len=(.11,.21),beard_len=(.020,.056),pelt=5200,pkids=14,arm=5000,tone_=(.155,.078,.044),haircol=(.012,.008,.006),peltcol=(.085,.050,.028),wrinkle=.85,dirt=.7,crop=None,garment='one',aov=True,expr=None,name='m',hair_rad=.000045,pelt_len=(.030,.070),pelt_rad=.000085,pelt_spread=.0060,hand_level=None):
        s.name=name; s.b=b=H.Body(targets); s.rng=rng=np.random.default_rng(seed); s.expr=expr or {}; s.mats=[]; s.groups=[]
        if pose: pose(s)
        b.fk(); s.G0={k:(R.copy(),t.copy()) for k,(R,t) in b.G.items()}; full=b.posed(); sk=skinmat(tone_,dirt,name=name+'skin'); hd=skinmat(tone_,dirt,name=name+'hide'); s.mats+=[sk]
        s.h=Head(b,head_level,wr=wrinkle,seed=seed) if head_level else None; ct=crop or (lambda c:np.ones(len(c),bool)); cr_=lambda c:~((c[:,2]>1.50)&(np.abs(c[:,0])<.115))&ct(c) if head_level else ct(c); s.body=FineSkin(b,cr_,body_level,sk,name+'body',hand_level) if hand_level else Skin(b,cr_,body_level,sk,name+'body'); s.body.set(full)
        if s.h: v,n=s.h.verts(full); s.head=qmesh(name+'head',v,s.h.sd.F,s.h.sd.uv,sk,dict(rest=s.h.rest,nail=np.zeros(len(v)),**s.h.at)); s.hq=v; em=eye_mats(); s.eyes=Eyes(b,em); s.mats+=em
        bv=s.body.q; bn=H.normals(bv,s.body.sd.F); BF=s.body.sd.F; r=s.body.rest; hm=hairmat(haircol,name+'hair'); s.mats.append(hm)
        if s.h:
            hv,hn=v,n; F=s.h.sd.F; tr=cKDTree(np.concatenate([hv[::3],bv[::3]])); tv,tn=np.concatenate([hv[::3],bv[::3]]),np.concatenate([hn[::3],bn[::3]]); Rh=b.G['head'][0]; loc=lambda w:np.array(w,float)@Rh.T
            def G_(mask,*a,**k): P,R=grow2(hv,hn,F,mask,*a,tree=tr,tv=tv,tn=tn,**k); return P,R
            if hair: P,R=G_(s.h.scalp,hair,kids,hair_len,rng,lambda p,q:nrm(loc(np.stack([np.sign(((p-b.at('head'))@Rh)[:,0])*.35,np.full(len(p),.75),np.full(len(p),-.25)],-1))),grav=1.25,lift=.24,curl=(.0019,.014),wild=.58,rad=hair_rad,spread=.0036,taper=.94,frizz=.0003,fly=.07); s.bind('hair',P,R,hm,'head')
            if beard: mz=s.h.mz; P,R=G_(s.h.beard,beard,bkids,beard_len,rng,lambda p,q:nrm(loc(np.stack([np.sign(((p-b.at('head'))@Rh)[:,0])*.18,np.full(len(p),-.12),np.full(len(p),-1.)],-1))),grav=.35,lift=.42,curl=(.0012,.008),wild=.50,seg=16,spread=.0026,taper=.92,frizz=.00025,fly=.08,rad=hair_rad,lenf=lambda rr:np.where(rr[:,2]>mz+.004,.42,1.)*np.interp(np.abs(rr[:,0]),[0,.05,.075],[1.1,.8,.45]),rest=s.h.rest); s.bind('beard',P,R,hm,'head')
            hl_=lambda p:(p-b.at('head'))@Rh; hb=hairmat(tuple(np.array(haircol)*.42),name+'browm',.40,tuple(np.array(haircol)*.55)); s.mats.append(hb)
            def browdir(p,q):
                l=hl_(p); u=np.clip((np.abs(l[:,0])-.010)/.048,0,1); th=np.radians(np.interp(u,[0,.22,.5,1],[78,42,14,-14])); d=loc(np.stack([np.sign(l[:,0])*np.cos(th),.10*u,np.sin(th)],-1)); d=d-q*(d*q).sum(1)[:,None]; return nrm(d)
            P,R=G_(s.h.brow,430,5,(.0055,.0105),rng,browdir,grav=.05,lift=.10,curl=(.0002,.02),wild=.10,seg=8,spread=.0009,frizz=.00008,clear=.0004,vol=.0012,jit=.14,rad=.000048,taper=.5); s.bind('brow',P,R,hb,'head')
            if beard: P,R=G_(s.h.stub,900,1,(.0022,.0085),rng,lambda p,q:nrm(loc(np.stack([np.sign(hl_(p)[:,0])*.35,np.full(len(p),.05),np.full(len(p),-.9)],-1))),grav=.15,lift=.30,curl=(.0002,.02),wild=.25,seg=6,spread=.0,frizz=.00008,clear=.0003,vol=.002,rad=.000042); s.bind('stub',P,R,hb,'head')
            s.lash=Lashes(b,hb,rng,name+'lash',rad=.000072)
        tr=cKDTree(bv[::2])
        if pelt:                                                  # one-shoulder animal skin
            x,y,z=r.T; ax=np.abs(x); cut=1.375+.66*x if garment=='one' else np.full(len(x),1.52); g=(z<cut+.012*np.sin(x*60)+.01*np.sin(y*47))&(z>.62+.03*np.sin(x*45)+.02*np.sin(y*61))&(ax<.30)&((ax<.215)|(z<1.0)); hd2=nodemat(name+'hide2',lambda N,L,b_:(setattr(b_.inputs['Base Color'],'default_value',(.035,.022,.014,1)),setattr(b_.inputs['Roughness'],'default_value',.9))); s.mats.append(hd2); me=s.body.o.data; me.materials.append(hd2); fm_=g[BF].all(1); me.polygons.foreach_set('material_index',fm_.astype('i4')); me.update(); pm=furmat(name+'pelt',peltcol); s.mats.append(pm); P,R=grow2(bv,bn,BF,g,pelt,pkids,pelt_len,rng,lambda p,q:np.tile(unit((0,-.15,-1)),(len(p),1)),grav=.55,lift=.40,curl=(.0016,.022),wild=.45,seg=12,spread=pelt_spread,taper=.88,fly=.05,frizz=.0004,clear=.004,rad=pelt_rad,tree=tr,tv=bv[::2],tn=bn[::2]); s.bind('pelt',P,R,pm,'spine02'); ed=g&(np.abs(z-cut)<.020)&(z>1.0) if garment=='one' else g&(z>1.47); 
            if ed[BF].all(1).sum()>20: P,R=grow2(bv,bn,BF,ed,int(pelt*.36),pkids+4,(pelt_len[0]*1.15,pelt_len[1]*1.15),rng,lambda p,q:nrm(np.tile(unit((-.35,-.25,-.35)),(len(p),1))+rng.normal(0,.45,(len(p),3))),grav=.45,lift=.50,curl=(.0018,.024),wild=.45,seg=12,spread=.0055,frizz=.0006,clear=.005,rad=pelt_rad*1.12,tree=tr,tv=bv[::2],tn=bn[::2]); s.bind('peltedge',P,R,pm,'spine02')
        if arm:
            for sd in 'LR':
                for bone,k,L_ in ((f'lowerarm01.{sd}',.42,(.008,.019)),(f'lowerarm02.{sd}',.42,(.007,.017)),(f'wrist.{sd}',.16,(.004,.009))):
                    wv=np.asarray((s.body.sd.S@b.W[s.body.sd.used][:,b.names.index(bone)]).todense()).ravel(); f0,pn,_=palm(b,sd); m=(wv>.5)&((H.normals(r,BF)@(-pn))>-.25)
                    if bone.startswith('wrist'): m&=((H.normals(r,BF)@(-pn))>.35)
                    if m.sum()<30: continue
                    d=b.G[bone][0]@unit(b.head[f'wrist.{sd}']-b.head[f'lowerarm01.{sd}']); P,R=grow2(bv,bn,BF,m,int(arm*k/2),1,L_,rng,lambda p,q,d=d:np.tile(d,(len(p),1)),grav=.12,lift=.26,curl=(.0002,.02),wild=.22,seg=7,spread=.0,frizz=.00008,clear=.0004,rad=.000030,tree=tr,tv=bv[::2],tn=bn[::2]); s.bind('arm'+bone,P,R,hm,bone)
        if aov: [batch.aov_material(m) for m in s.mats]
    def bind(s,n,P,R,mat,bone):
        o=curves(s.name+n,P,R,mat); s.groups.append((o,P.reshape(-1,3).astype('f4'),bone)); s.root=getattr(s,'root',{})
        if s.h and bone=='head' and n in('beard','brow','stub'):
            _,i=cKDTree(s.hq).query(P[:,0]); s.root[len(s.groups)-1]=(i,s.hq[i].copy(),P.shape[1])
    def set(s,full=None,look=None,yaw=0,pitch=0):
        """update everything from the current bone rotations"""
        b=s.b; b.fk(); full=b.posed() if full is None else full; s.body.set(full)
        if s.h: s.hq,_=s.h.verts(full); s.head.data.vertices.foreach_set('co',s.hq.astype('f4').ravel()); s.head.data.update(); s.eyes.set(look,yaw,pitch); s.lash.set(full)
        s.mg=[]
        for gi,(o,P,bone) in enumerate(s.groups):
            R0,t0=s.G0[bone]; R,t=b.G[bone]; A=R@R0.T; q=P@A.T.astype('f4')+(t-A@t0).astype('f4')
            if gi in s.root: i,r0,m_=s.root[gi]; q=q+np.repeat((s.hq[i]-(r0@A.T+t-A@t0)).astype('f4'),m_,0)
            o.data.points.foreach_set('position',q.ravel()); o.data.update_tag(); s.mg.append(q)
    def movers(s): return [(s.body.o,lambda:s.body.q)]+([(s.head,lambda:s.hq),(s.lash.o,lambda:s.lash.q)] if s.h else [])+[(g[0],lambda i=i:s.mg[i]) for i,g in enumerate(s.groups)]
def nrm(d): return d/np.linalg.norm(d,axis=1)[:,None]
def grow2(v,n,F,mask,ng,kids,length,rng,comb,tree,tv,tn,lenf=None,rest=None,**k):
    """grow() against any collision surface, with length by rest position"""
    import people as pe
    st={}
    def comb2(r0,nn): st['r0']=r0; return comb(r0,nn)
    ln=None
    if lenf is not None:
        t=cKDTree(v[::2]); rr=rest[::2]; ln=lambda r0:lenf(rr[t.query(r0)[1]])
    class T:                                                       # query surface points directly
        def query(s,p): return tree.query(p)
    vv=np.repeat(tv,3,0) if False else None; return pe.grow(v,n,F,mask,ng,kids,length,rng,comb2,lenfn=ln,tree=T(),cl=(tv,tn),**k)
