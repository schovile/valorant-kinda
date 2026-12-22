"""Finger posing, knapped flint, dry-grass tinder."""
from people import *
from mathutils import Matrix
def palm(b,sd):
    """rest-pose hand frame: finger direction, palm normal (out of the palm), towards thumb"""
    h=b.head; f=h[f'finger3-1.{sd}']-h[f'wrist.{sd}']; f/=np.linalg.norm(f); a=h[f'finger2-1.{sd}']-h[f'finger5-1.{sd}']; a-=f*(a@f); a/=np.linalg.norm(a); n=np.cross(a,f)*(1 if sd=='L' else -1); return f,n/np.linalg.norm(n),a
def curl(b,sd,fl,spread=(0,0,0,0),thumb=(20,25,30),opp=30,tw=0.):
    """fl: per finger (index..little) three flexion angles in degrees; thumb: base, middle, tip; opp: swing of the thumb across the palm"""
    f,n,a=palm(b,sd)
    for i,(an,sp_) in enumerate(zip(fl,spread)):
        for k in range(3):
            B=f'finger{i+2}-{k+1}.{sd}'; d=b.tail[B]-b.head[B]; d/=np.linalg.norm(d); ax=np.cross(d,n); ax/=np.linalg.norm(ax); R=H.axisR(ax,an[k])
            if k==0 and sp_: R=R@H.axisR(n,sp_*(1 if sd=='L' else -1))
            b.R[B]=R
    for k in range(3):
        B=f'finger1-{k+1}.{sd}'; d=b.tail[B]-b.head[B]; d/=np.linalg.norm(d); nn=np.cross(np.cross(d,-a),d); nn/=np.linalg.norm(nn); ax=np.cross(d,nn*.75+n*.65); ax/=np.linalg.norm(ax); R=H.axisR(ax,thumb[k])
        if k==0: R=H.axisR(f,opp*(1 if sd=='L' else -1))@H.axisR(d,tw)@R
        b.R[B]=R
def handframe(fdir,pn):
    f=np.array(fdir,float); f/=np.linalg.norm(f); n=np.array(pn,float); n-=f*(n@f); n/=np.linalg.norm(n); return f,n
def set_hand(b,sd,fdir,pn):
    """point the fingers along fdir with the palm facing pn (world), twisting the forearm part of the way"""
    f0,n0,_=palm(b,sd); f,n=handframe(fdir,pn); A=np.stack([f0,n0,np.cross(f0,n0)],1); B=np.stack([f,n,np.cross(f,n)],1); R=B@A.T; b.fk(); lo=f'lowerarm02.{sd}'; Gp=b.G[f'lowerarm01.{sd}'][0]; d=b.head[f'wrist.{sd}']-b.head[lo]; d/=np.linalg.norm(d); rel=Gp.T@R; ax=d; q=rel@ax; tw=between_t(rel,ax); b.R[lo]=H.axisR(ax,tw*.6); b.fk(); b.R[f'wrist.{sd}']=b.G[lo][0].T@R; b.fk()
def between_t(R,ax):
    """twist angle of R about ax in degrees"""
    u=np.cross(ax,[1,0,0] if abs(ax[0])<.9 else [0,1,0]); u/=np.linalg.norm(u); v=R@u; w=R@ax; S_=H.between_vec(w,ax); v=S_@v; return math.degrees(math.atan2(np.cross(u,v)@ax,u@v))
def flint(seed,size=(.055,.036,.026),n=46,res=90):
    r=np.random.default_rng(seed); t=np.linspace(0,np.pi,res); a=np.linspace(0,2*np.pi,2*res,endpoint=False); T,A=np.meshgrid(t,a,indexing='ij'); d=np.stack([np.sin(T)*np.cos(A),np.sin(T)*np.sin(A),np.cos(T)],-1).reshape(-1,3); N=r.normal(0,1,(n,3)); N/=np.linalg.norm(N,axis=1)[:,None]; h=r.uniform(.66,1.0,n); c=d@N.T; R=np.where(c>.05,h/np.maximum(c,.05),9.); s=np.sort(R,1); k=.018; R=-k*np.log(np.exp(-R/k).sum(1)); v=d*R[:,None]; q=np.argmax(d@N.T/h,1); cc=(v-N[q]*h[q][:,None]); rr=np.linalg.norm(cc,axis=1); v+=N[q]*(.0022*np.sin(rr*34+.6*np.sin(cc[:,0]*9))*np.exp(-rr*2.6)-.045*np.exp(-(rr/.35)**2))[:,None]
    g=np.arange(res*2*res).reshape(res,2*res); F=np.stack([g[:-1],np.roll(g,-1,1)[:-1],np.roll(g,-1,1)[1:],g[1:]],-1).reshape(-1,4); return v*np.array(size),F
def flintmat(name='flint',col=(.050,.047,.045)):
    def f(N,L,b):
        n=N_(N,L); P=n('TexCoord').outputs['Object']; c=n.ramp(n.noise(P,55,6,.6),[(.3,tuple(np.array(col)*.5)),(.6,col),(.8,tuple(np.array(col)*2.2))]); cx=n.rng(n.noise(P,17,7,.62),.56,.63); c=n.mix(cx,c,(.42,.37,.29)); L.new(c,b.inputs['Base Color']); L.new(n.rng(cx,0,1,.22,.85),b.inputs['Roughness']); bp=n('Bump',i={'Strength':.5,'Distance':.0012,'Height':n.noise(P,240,6,.65)}); L.new(bp.outputs[0],b.inputs['Normal']); b.inputs['Coat Weight'].default_value=.15
    return nodemat(name,f)
def straw(n,rng,center,R=.075,h=.035,L_=(.05,.16),m=14,fluff=1.):
    """a loose bird's-nest of dry grass"""
    a=rng.uniform(0,2*np.pi,n); rad=R*np.sqrt(rng.uniform(.0,1,n))*rng.lognormal(0,.16,n); z=h*(.15+.85*(rad/R)**2)*rng.uniform(.0,1.15,n)+.004; c=np.stack([rad*np.cos(a),rad*np.sin(a),z],-1); tn=np.stack([-np.sin(a),np.cos(a),0*a],-1)*np.where(rng.random(n)<.5,1,-1)[:,None]+rng.normal(0,.85,(n,3))*np.array([1,1,.42]); tn/=np.linalg.norm(tn,axis=1)[:,None]; L=rng.uniform(*L_,n); s=np.linspace(-.5,.5,m); inw=-np.stack([np.cos(a),np.sin(a),-.15*np.ones(n)],-1); P=c[:,None]+tn[:,None]*(L[:,None]*s[None])[...,None]+inw[:,None]*((L[:,None]*s[None])**2*(1.5+5*rng.random(n))[:,None])[...,None]; P+=np.cumsum(rng.normal(0,.0009*fluff,P.shape),1); P[...,2]=np.maximum(P[...,2],.0015+.002*rng.random((n,1))); return P+np.array(center),(rng.uniform(.00022,.00075,n)[:,None]*(1-.5*np.abs(s*2)**3)[None])
def strawmat(name='straw',col=(.40,.27,.12)):
    def f(N,L,b):
        n=N_(N,L); i=n('HairInfo'); c=n.mix(n.math('POWER',i.outputs['Random'],1.4),tuple(np.array(col)*.45),tuple(np.array(col)*1.35)); L.new(c,b.inputs['Base Color']); b.inputs['Roughness'].default_value=.55; b.inputs['Transmission Weight'].default_value=.0; b.inputs['Subsurface Weight'].default_value=.2; b.inputs['Subsurface Scale'].default_value=.001
    return nodemat(name,f)
class Skin:
    """whole-body or cropped fine mesh"""
    def __init__(s,b,crop,levels=2,mat=None,name='bodym'):
        V,F,T,UV=H.base(); c=b.v[F].mean(1); k=(F<13380).all(1)&crop(c); s.b=b; s.sd=H.Subd(F[k],T[k],UV,len(V),levels); r=s.sd(b.v); g=lambda n:np.zeros(len(r)); s.rest=r
        kn=np.zeros(len(r)); nl=np.zeros(len(r)); f_=np.full(len(r),9.)
        for sd in 'LR':
            for i in range(1,6):
                for q in (1,2,3): kn+=.8*np.exp(-(np.linalg.norm(r-b.head[f'finger{i}-{q}.{sd}'],axis=1)/.0085)**2)
        nm=np.zeros(len(r))
        for sd in 'LR':
            _,pn,_a=palm(b,sd)
            for i in range(1,6):
                B=f'finger{i}-3.{sd}'; tl=b.tail[B]; d=tl-b.head[B]; d/=np.linalg.norm(d); up=-pn if i>1 else None
                if up is None: x=np.cross(d,-_a*.6+pn*.8); up=np.cross(d,x)*1.0; up/=np.linalg.norm(up); up=up if up@(-pn*.7-_a*-.2)>0 else -up
                up=up-d*(up@d); up/=np.linalg.norm(up); w=np.cross(up,d); q=r-(tl-d*.0045); X,Y,Z=q@w,q@d,q@up; sz=.0072 if i==1 else (.0056 if i<5 else .0047); e=np.sqrt((X/sz)**2+(np.maximum(np.abs(Y+.001),0)/(sz*1.12))**2); nm=np.maximum(nm,sm(1.12,.90,e)*(Z>.0012))
        s.at=dict(nail=nm,red=np.clip(kn,0,1)*.6,lip=nl,dark=np.clip(kn,0,1)*.35,cav=np.zeros(len(r)),oil=np.zeros(len(r))); s.kn=np.clip(kn,0,1); s.o=qmesh(name,r,s.sd.F,s.sd.uv,mat,dict(rest=r,**s.at))
    def set(s,full=None): c=s.b.posed() if full is None else full; s.q=s.sd(c); s.o.data.vertices.foreach_set('co',s.q.astype('f4').ravel()); s.o.data.update(); return s.q
def chain(b,sd,i,Rs):
    """points along finger i for joint rotations Rs, in the rest frame of the hand"""
    B=[f'finger{i}-{k+1}.{sd}' for k in range(3)]; R=np.eye(3); t=np.zeros(3); P=[]
    for k in range(3): h=b.head[B[k]]; R2=R@Rs[k]; t=R@h+t-R2@h; R=R2; P.append([R@(h*(1-u)+b.tail[B[k]]*u)+t for u in (.15,.4,.65,.9)])
    return np.array(P)
def grasp(b,sd,half,off=(0,.012,.030),fr=.0085,lim=((78,95,60),)*4,loose=(0,0,0,0),spread=(-3,0,3,8),seed=0,tgt=(.55,-.15,.55)):
    """close every finger on an ellipsoid held in the palm. off: stone centre from the middle knuckle along (across, finger, palm normal)"""
    f,n,a=palm(b,sd); c=b.head[f'finger3-1.{sd}']+a*off[0]+f*off[1]+n*off[2]; A=np.stack([a,f,n]); hs=np.array(half)+fr; imp=lambda P:np.linalg.norm(((P-c)@A.T)/hs,axis=-1)
    for i in range(4):
        ax=[];an=[0,0,0]
        for k in range(3): B=f'finger{i+2}-{k+1}.{sd}'; d=b.tail[B]-b.head[B]; d/=np.linalg.norm(d); x=np.cross(d,n); ax.append(x/np.linalg.norm(x))
        S0=H.axisR(n,spread[i]*(1 if sd=='L' else -1)); mk=lambda an:[H.axisR(ax[0],an[0])@S0,H.axisR(ax[1],an[1]),H.axisR(ax[2],an[2])]
        for k in range(3):
            q=0
            while q<lim[i][k]-loose[i]:
                an[k]=q+2
                if imp(chain(b,sd,i+2,mk(an))[k:]).min()<1.0: an[k]=q; break
                q+=2
        for k,R in enumerate(mk(an)): b.R[f'finger{i+2}-{k+1}.{sd}']=R
        print(sd,'finger',i+2,an,end=' | ')
    r=np.random.default_rng(seed); ds=[]; ax=[]
    for k in range(3): B=f'finger1-{k+1}.{sd}'; d=b.tail[B]-b.head[B]; d/=np.linalg.norm(d); ds.append(d); nn=np.cross(np.cross(d,-a),d); nn/=np.linalg.norm(nn); x=np.cross(d,nn*.6+n*.8); ax.append(x/np.linalg.norm(x))
    T=c+a*half[0]*tgt[0]+f*half[1]*tgt[1]+n*half[2]*tgt[2]; best=(1e9,)
    for it in range(2600):
        if best[0]<1e8 and it>1300: q=np.array(best[1])+r.normal(0,1,6)*np.array([5,5,5,4,5,5])
        else: q=np.array([r.uniform(-15,70),r.uniform(-45,45),r.uniform(-20,45),r.uniform(-20,40),r.uniform(0,60),r.uniform(0,55)])
        q=np.clip(q,[-20,-50,-25,-25,0,0],[75,50,50,45,65,60]); Rs=[H.axisR(f,q[0]*(1 if sd=='L' else -1))@H.axisR(ds[0],q[1])@H.axisR(np.cross(ds[0],ax[0]),q[2])@H.axisR(ax[0],q[3]),H.axisR(ax[1],q[4]),H.axisR(ax[2],q[5])]; P=chain(b,sd,1,Rs); I_=imp(P); tip=P[2,3]; e=np.linalg.norm(tip-T)/.01+abs(imp(tip)-1.02)*14+60*np.maximum(1.0-I_,0).sum()+.0006*(q**2).sum()/10
        if e<best[0]: best=(e,q.tolist(),Rs)
    for k in range(3): b.R[f'finger1-{k+1}.{sd}']=best[2][k]
    print(sd,'thumb',np.round(best[1]),round(best[0],2)); s_=dict(c=c,A=A,half=half); return s_
def stone_world(b,sd,g):
    """matrix that puts a stone modelled along (across,finger,normal) into the closed hand"""
    R,t=b.G[f'wrist.{sd}']; m=Matrix.Identity(4); M_=np.eye(4); M_[:3,:3]=R@g['A'].T; M_[:3,3]=R@g['c']+t; return M_
if __name__=='__main__':
    W,HH,spp=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]); t0=time.time(); s=reset(W,HH,spp,4,4); b=H.Body(H.early_human(age=.42,seed=3,**{'hands/l-hand-fingers-diameter-incr':.5,'hands/r-hand-fingers-diameter-incr':.5})); m=skinmat(dirt=.8)
    # kneeling, leaning over the tinder at the origin, facing the camera (-y)
    b.move=np.array([0,.60,-.54]); [b.rot(n,[1,0,0],a) for n,a in (('root',22),('spine05',10),('spine04',11),('spine03',11),('spine02',8),('spine01',5),('neck01',-6),('head',-8))]; b.fk()
    print('shoulder',b.at('upperarm01.L').round(3),'wristlen',np.linalg.norm(b.head['wrist.L']-b.head['upperarm01.L']).round(3))
    for sd,sg in (('L',1),('R',-1)): b.ik(f'upperarm01.{sd}',f'lowerarm01.{sd}',f'wrist.{sd}',(sg*.100,.105,.185),(sg*.62,.30,.42))
    HL,HR=(.043,.031,.022),(.036,.027,.021); gl=grasp(b,'L',HL); gr=grasp(b,'R',HR,seed=1)
    set_hand(b,'L',(-.66,-.66,-.05),(-.50,.25,.80)); set_hand(b,'R',(.48,-.62,-.52),(.72,.28,-.52))
    for sd,g,w in (('L',gl,(.040,-.012,.120)),('R',gr,(-.036,-.018,.165))):                    # move the wrist until the stone sits where it should
        for _ in range(4): b.fk(); c=b.G[f'wrist.{sd}'][0]@g['c']+b.G[f'wrist.{sd}'][1]; wr=b.at(f'wrist.{sd}')+(np.array(w)-c); sg=1 if sd=='L' else -1; Rw=b.G[f'wrist.{sd}'][0]; b.ik(f'upperarm01.{sd}',f'lowerarm01.{sd}',f'wrist.{sd}',wr,(sg*.62,.30,.42)); set_hand(b,sd,*(((-.66,-.66,-.05),(-.50,.25,.80)) if sd=='L' else ((.48,-.62,-.52),(.72,.28,-.52))))
        print(sd,'stone at',c.round(3),'want',w)
    sk=Skin(b,lambda c:(np.abs(c[:,0])>.33)&(c[:,2]>.9),2,m); sk.set(); fm=flintmat()
    for sd,g,sz,sn in (('L',gl,HL,3),('R',gr,HR,8)): v,F=flint(sn,np.array(sz)*1.12); o=qmesh('fl'+sd,v,F,None,fm); o.matrix_world=Matrix(stone_world(b,sd,g).tolist())
    rng=np.random.default_rng(2); P,R=straw(2600,rng,(0,-.02,0)); curves('straw',P,R,strawmat()); bpy.ops.mesh.primitive_plane_add(size=4); bpy.context.object.data.materials.append(nodemat('dirt',lambda N,L,b:(setattr(b.inputs['Base Color'],'default_value',(.06,.042,.028,1)),setattr(b.inputs['Roughness'],'default_value',.9))))
    def area(loc,tgt,size,en,col): l=bpy.data.lights.new('a','AREA'); l.energy=en; l.size=size; l.color=col; o=link(bpy.data.objects.new('a',l)); o.location=loc; o.rotation_euler=(V(tgt)-V(loc)).to_track_quat('-Z','Y').to_euler()
    area((-.6,-.7,.9),(0,0,.1),.5,14,(1,.95,.88)); world((.5,.6,.7),.5); 
    ims=[]; passes()
    for p_,t_,f_ in (((-.16,-.52,.27),(0,.03,.12),50),((-.52,-.12,.30),(0,.05,.17),55)): cam(p_,t_,f_,fstop=11,focus=.55); L=rlayers(D+'hum/hands.exr'); ims.append(tone(L['Combined'][...,:3],.9))
    save(np.concatenate(ims,1),D+'hum/hands.png'); print('render',round(time.time()-t0,1))
