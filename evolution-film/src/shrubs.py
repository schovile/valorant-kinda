"""Bare thorn shrubs, dry grass and weathered boulders for the camp."""
from fireshots import *
def grow_branch(p,d,L,seg,rng,bend,up):
    """[k,3] roots, directions -> [k,seg,3] wandering branches"""
    k=len(p); P=[p]; st=(L/(seg-1))[:,None]; w=rng.normal(0,1,(k,3)); q=p.copy()
    for i in range(seg-1): w=.72*w+.69*rng.normal(0,1,(k,3)); d=d+w*bend+np.array([0,0,1.])*up; d=d/np.linalg.norm(d,axis=1)[:,None]; q=q+d*st; P.append(q)
    return np.stack(P,1)
def child(P,R,n,rng,lo,ang,ratio,L_,seg,bend,up):
    """side shoots from existing branches"""
    k,m=P.shape[:2]; i=np.repeat(np.arange(k),n); u=lo+(1-lo)*rng.random(k*n)**.85; x=u*(m-1); a=np.minimum(x.astype(int),m-2); f=(x-a)[:,None]; p=P[i,a]*(1-f)+P[i,a+1]*f; t=P[i,a+1]-P[i,a]; t/=np.linalg.norm(t,axis=1)[:,None]; o=rng.normal(0,1,(k*n,3)); o-=t*(o*t).sum(1)[:,None]; o/=np.linalg.norm(o,axis=1)[:,None]; th=np.radians(rng.normal(ang,11,k*n))[:,None]; d=t*np.cos(th)+o*np.sin(th); L=rng.uniform(*L_,k*n)*(1.15-.55*u); Q=grow_branch(p,d,L,seg,rng,bend,up); r0=(R[i,a]*(1-f[:,0])+R[i,a+1]*f[:,0])*ratio*rng.uniform(.8,1.1,k*n); return Q,r0[:,None]*(1-.72*np.linspace(0,1,seg)[None]**1.2)
def shrub_data(name,rng,mat,leaf,stems=8,h=1.0):
    a=np.arange(stems)*2.4+rng.normal(0,.3,stems); tl=np.radians(rng.uniform(12,58,stems)); d=np.stack([np.cos(a)*np.sin(tl),np.sin(a)*np.sin(tl),np.cos(tl)],-1); p=d*[.05,.05,0]+rng.normal(0,.015,(stems,3))*[1,1,0]; S=10
    P0=grow_branch(p,d,h*rng.uniform(.65,1.1,stems),S,rng,.10,.03); R0=rng.uniform(.009,.016,stems)[:,None]*h*(1-.75*np.linspace(0,1,S)[None]); P1,R1=child(P0,R0,8,rng,.18,42,.62,(.24*h,.50*h),S,.13,.035); P2,R2=child(P1,R1,7,rng,.15,44,.58,(.10*h,.24*h),S,.16,.03); P3,R3=child(P2,R2,5,rng,.12,46,.60,(.035*h,.11*h),S,.18,.01)
    P=np.concatenate([P0,P1,P2,P3]); R=np.maximum(np.concatenate([R0,R1,R2,R3]),.00045); grow.k=0; o=curves(name,P,R,mat)
    e=P3[rng.random(len(P3))<.42]; k=len(e); c=e[np.arange(k),rng.integers(4,S,k)]; n=rng.normal(0,1,(k,3)); n/=np.linalg.norm(n,axis=1)[:,None]; t=np.cross(n,rng.normal(0,1,(k,3))); t/=np.linalg.norm(t,axis=1)[:,None]; b=np.cross(n,t); L=rng.uniform(.010,.024,k)[:,None]*h; W=L*rng.uniform(.28,.5,(k,1)); cu=rng.uniform(-.5,.7,(k,1))*L
    v=np.stack([c,c+t*L*.5+b*W+n*cu*.4,c+t*L+n*cu,c+t*L*.5-b*W+n*cu*.4],1).reshape(-1,3); me=bpy.data.meshes.new(name+'leaf'); me.from_pydata(v.tolist(),[],np.arange(4*k).reshape(-1,4).tolist()); me.materials.append(leaf); return o,me,len(P)
def shrubs(hz,rng,spots):
    bark=nodemat('bark',lambda N,L,b:(lambda n:(L.new(n.mix(n.math('POWER',n('HairInfo').outputs['Random'],1.5),(.050,.036,.025),(.150,.115,.085)),b.inputs['Base Color']),setattr(b.inputs['Roughness'],'default_value',.85)))(N_(N,L))); leaf=nodemat('dryleaf',lambda N,L,b:(lambda n:(L.new(n.mix(n.noise(n('TexCoord').outputs['Object'],38,2),(.060,.040,.016),(.21,.135,.050)),b.inputs['Base Color']),setattr(b.inputs['Roughness'],'default_value',.7)))(N_(N,L))); V_=[shrub_data(f'shrub{i}',rng,bark,leaf,int(rng.integers(6,10))) for i in range(4)]; print('shrub strands',[q[2] for q in V_])
    for o,_,_ in V_: o.hide_render=True
    for x,y,sc,cnt in spots:
        for _ in range(cnt):
            o,me,_n=V_[int(rng.integers(0,4))]; px,py=x+rng.normal(0,.28),y+rng.normal(0,.22); z=float(hz(px,py))-.03; r=(rng.normal(0,.10),rng.normal(0,.10),rng.uniform(0,6.28)); k=sc*float(rng.uniform(.65,1.1))
            for d in (o.data,me): q=bpy.data.objects.new('shr',d); link(q); q.location=(px,py,z); q.rotation_euler=r; q.scale=(k,k,k*float(rng.uniform(.9,1.15)))
def tufts(hz,rng,centres,n=70,h=(.14,.42)):
    """clumps of dry grass"""
    P=[];R=[]; s=np.linspace(0,1,9)
    for x,y,k in centres:
        m=int(n*k); a=rng.uniform(0,6.28,m); rr=np.abs(rng.normal(0,.035,m)); b=np.stack([x+rr*np.cos(a),y+rr*np.sin(a)],-1); z=hz(b[:,0],b[:,1])-.004; L=rng.uniform(*h,m)*k; ln=rng.uniform(.10,.75,m)*L; aa=a+rng.normal(0,.5,m); Q=np.zeros((m,9,3)); Q[...,0]=b[:,:1]+(np.cos(aa)*ln)[:,None]*s**1.9; Q[...,1]=b[:,1:]+(np.sin(aa)*ln)[:,None]*s**1.9; Q[...,2]=z[:,None]+(L[:,None]*(s-.22*(ln/L)[:,None]*s**2.6)); P.append(Q); R.append(rng.uniform(.0007,.0017,(m,1))*(1-.8*s[None]**1.5))
    grow.k=0; curves('tufts',np.concatenate(P),np.concatenate(R),strawmat('tuft',(.27,.19,.095)))
def boulder(name='boulder'):
    def f(N,L,b):
        n=N_(N,L); P=n('TexCoord').outputs['Object']; a=n.noise(P,2.6,9,.66); e=n.noise(P,11,8,.70); fi=n.noise(P,55,6,.7); ck=n('TexVoronoi',feature='DISTANCE_TO_EDGE',i={'Vector':n('VectorMath',operation='ADD',i={0:P,1:n('VectorMath',operation='SCALE',i={0:n.noise(P,4,6,.65,1),'Scale':.55}).outputs[0]}).outputs[0],'Scale':2.1}).outputs[0]; cr=n.rng(ck,.0,.045); c=n.ramp(n.math('ADD',n.math('MULTIPLY',a,.6),n.math('MULTIPLY',e,.4)),[(.34,(.032,.027,.023)),(.50,(.095,.078,.062)),(.66,(.185,.155,.125))]); c=n.mix(n.rng(n.noise(P,7,8,.75),.56,.66,0,.7),c,(.075,.080,.050)); c=n.mix(n.math('MULTIPLY',n.math('SUBTRACT',1.,cr),.75),c,(.014,.011,.009)); c=n.mix(n.rng(fi,.56,.70,0,.5),c,(.24,.21,.175)); L.new(c,b.inputs['Base Color']); b.inputs['Roughness'].default_value=.88
        h=n.math('ADD',n.math('ADD',n.math('MULTIPLY',e,.55),n.math('MULTIPLY',fi,.16)),n.math('MULTIPLY',cr,.30)); L.new(n('Bump',i={'Strength':1.,'Distance':.055,'Height':h}).outputs[0],b.inputs['Normal'])
    return nodemat(name,f)
