"""Shots 10 and 11: striking flint over dry grass, then blowing the ember into flame."""
from man import *
from critters import tubes, mesh
import json
from scipy.ndimage import gaussian_filter
TG=lambda:H.early_human(age=.42,seed=3,**{'hands/l-hand-fingers-diameter-incr':.5,'hands/r-hand-fingers-diameter-incr':.5})
def area(loc,tgt,size,en,col,grp,shape=None):
    l=bpy.data.lights.new(grp,'AREA'); l.energy=en; l.size=size; l.color=col; o=link(bpy.data.objects.new(grp,l)); o.location=loc; o.rotation_euler=(V(tgt)-V(loc)).to_track_quat('-Z','Y').to_euler(); o.lightgroup=grp; return o
def point(loc,r,en,col,grp): l=bpy.data.lights.new(grp,'POINT'); l.energy=en; l.shadow_soft_size=r; l.color=col; o=link(bpy.data.objects.new(grp,l)); o.location=loc; o.lightgroup=grp; return o
def gnoise(x,y,seed=0):
    r=np.random.default_rng(seed); o=0
    for f,a in ((2.3,.030),(6.,.014),(15.,.006),(38.,.0028),(80.,.0014)): t=r.uniform(0,6.28,6); k=r.normal(0,1,(3,2)); k/=np.linalg.norm(k,axis=1)[:,None]; o=o+a*sum(np.sin(f*(k[i,0]*x+k[i,1]*y)+t[i]+1.3*np.sin(f*.6*(k[i,1]*x-k[i,0]*y)+t[i+3])) for i in range(3))/1.7
    return o
def dirt(N,L,b):
    n=N_(N,L); P=n('TexCoord').outputs['Object']; c=n.ramp(n.noise(P,14,9,.68),[(.32,(.018,.012,.008)),(.52,(.055,.037,.023)),(.72,(.125,.090,.058))]); c=n.mix(n.rng(n.noise(P,120,4),.55,.68,0,.6),c,(.16,.125,.085)); L.new(c,b.inputs['Base Color']); b.inputs['Roughness'].default_value=.92; bp=n('Bump',i={'Strength':.8,'Distance':.004,'Height':n.noise(P,260,6,.7)}); L.new(bp.outputs[0],b.inputs['Normal'])
def camp_ground(rng,size=1.7,n=420,litter=2600,twigs=90,stones=170,clear=.0):
    g=np.linspace(-size,size,n); g=np.sign(g)*np.abs(g/size)**1.5*size; X,Y=np.meshgrid(g,g+.2); Z=gnoise(X,Y,3)-.006; q=np.arange(n*n).reshape(n,n); F=np.stack([q[:-1,:-1],q[:-1,1:],q[1:,1:],q[1:,:-1]],-1).reshape(-1,4); o=qmesh('ground',np.stack([X,Y,Z],-1).reshape(-1,3),F,None,nodemat('dirt',dirt)); hz=lambda x,y:gnoise(np.asarray(x,float),np.asarray(y,float),3)-.006
    xy=rng.normal(0,.42,(litter,2))+[0,.1]; a=rng.uniform(0,6.28,litter); L_=rng.uniform(.03,.16,litter); s=np.linspace(-.5,.5,9); P=np.stack([xy[:,:1]+np.cos(a)[:,None]*L_[:,None]*s,xy[:,1:]+np.sin(a)[:,None]*L_[:,None]*s,np.zeros((litter,9))],-1); P[...,:2]+=np.cumsum(rng.normal(0,.0012,(litter,9,2)),1); P[...,2]=hz(P[...,0],P[...,1])+.0015+np.abs(rng.normal(0,.004,(litter,1)))+rng.normal(0,.03,(litter,1))*s[None]*L_[:,None]; curves('litter',P,np.broadcast_to(rng.uniform(.0003,.0009,(litter,1)),P.shape[:2]).copy(),strawmat('litter',(.22,.15,.075)))
    xy=rng.normal(0,.40,(twigs,2))+[0,.15]; xy=xy[np.hypot(*xy.T)>clear]; k=len(xy); a=rng.uniform(0,6.28,k); L_=rng.uniform(.05,.24,k); s=np.linspace(-.5,.5,14); P=np.stack([xy[:,:1]+np.cos(a)[:,None]*L_[:,None]*s,xy[:,1:]+np.sin(a)[:,None]*L_[:,None]*s,np.zeros((k,14))],-1); P+=np.cumsum(rng.normal(0,.0022,P.shape),1)*[1,1,.4]; P[...,2]+=hz(P[...,0],P[...,1])+.006; v,f=tubes(P,np.broadcast_to(rng.uniform(.0018,.0060,(k,1)),(k,14))*(1-.3*np.abs(s*2)**2),7); mesh('twigs',v,f,nodemat('twig',lambda N,L,b:(lambda n:(L.new(n.ramp(n.noise(n('TexCoord').outputs['Object'],60,6,.7),[(.3,(.020,.013,.009)),(.7,(.13,.09,.06))]),b.inputs['Base Color']),setattr(b.inputs['Roughness'],'default_value',.85)))(N_(N,L))))
    from herd import rockm
    rk=lib_asset('rock1l'); rk.data.materials.clear(); rk.data.materials.append(nodemat('cstone',lambda N,L,b:(lambda n:(L.new(n.ramp(n.noise(n('TexCoord').outputs['Object'],3,8,.65),[(.3,(.035,.030,.026)),(.7,(.17,.145,.12))]),b.inputs['Base Color']),setattr(b.inputs['Roughness'],'default_value',.8)))(N_(N,L))))
    for i in range(stones):
        x,y=rng.normal(0,.55,2)+[0,.1]
        if np.hypot(x,y)<max(clear,.10): continue
        inst(rk,(x,y,float(hz(x,y))+.001),tuple(rng.uniform(0,6.28,3)),float(rng.lognormal(-4.6,.55)))
    return hz,rk
def noend(P,R,rel,reach=9.,lim=.972):
    """drop strands that point straight at the camera at some moment: seen end-on they render as bright specks"""
    d=P[:,-1]-P[:,0]; d/=np.linalg.norm(d,axis=1)[:,None]; c=P.mean(1); w=np.zeros(len(P))
    for q in rel: v=q-c; v/=np.linalg.norm(v,axis=1)[:,None]; w=np.maximum(w,np.abs((d*v).sum(1)))
    k=(w<lim)&(np.linalg.norm(P,axis=2).max(1)<reach); return P[k],R[k]
# ------------------------------------------------------------------ shot 10
def cam10(t): k=float(sm(-.8,5.4,t)); return np.array([.135-.085*k,-.515+.095*k,.225+.015*k])
def cam11(t): k=float(sm(-1.5,7.5,t)); return np.array([-.70+.22*k,-.86-.01*k,.965+.040*k])
HL,HR=(.049,.036,.025),(.044,.032,.023); LH=((-.66,-.66,-.05),(-.50,.25,.80)); RH=((.48,-.62,-.52),(.72,.28,-.52)); STRIKES=(.55,1.35,2.15)
def strike(t):
    """right-hand stone offset: lift, fast glancing blow, follow through"""
    o=np.zeros(3); tilt=0
    for i,s in enumerate(STRIKES):
        u=t-s; up=np.exp(-((u+.20)/.17)**2) if u<0 else 0; dn=np.clip((u+.075)/.10,0,1.0); back=sm(.10,.55,u) if u>0 else 0; w=(u>-.62)&(u<.62)
        if w: o+=np.array([-.020,.012,.052])*up*(1-dn)+np.array([.030,-.016,-.050])*(dn*(1-back)); tilt+=-13*up*(1-dn)+17*dn*(1-back)
    return o,tilt
def pose10(m,t):
    b=m.b; b.R={k:v for k,v in b.R.items() if k.startswith('finger')} if hasattr(m,'gl') else {}; b.move=np.array([0,.60,-.54])
    br=math.sin(2*math.pi*t/3.1); [b.rot(n,[1,0,0],a) for n,a in (('root',22),('spine05',10),('spine04',11),('spine03',11+.5*br),('spine02',8),('spine01',5),('neck01',2),('neck02',3),('head',4+1.5*math.sin(.8*t)))]
    if not hasattr(m,'gl'): m.gl=grasp(b,'L',HL); m.gr=grasp(b,'R',HR,seed=1)
    for sd,sg in (('L',1),('R',-1)): b.ik(f'upperleg01.{sd}',f'lowerleg01.{sd}',f'foot.{sd}',(sg*.17,.78,.075),(sg*.26,-.6,.02))
    o,tl=strike(t); away=float(sm(2.75,3.9,t)); jo=np.zeros(3)
    for s in STRIKES: u=t-s; jo+=np.array([.004,-.002,-.007])*math.exp(-abs(u)/.07)*(u>-.02)
    TL=np.array([.040,-.012,.120])+jo+away*np.array([.075,.045,.050]); TR=np.array([-.036,-.018,.158])+o+away*np.array([-.075,.05,.035]); Rt=H.axisR([1,-.35,0],-tl); rh=tuple(tuple(Rt@np.array(q)) for q in RH)
    for sd,g,w,h_ in (('L',m.gl,TL,LH),('R',m.gr,TR,rh)):
        sg=1 if sd=='L' else -1; el=(sg*.62,.30,.42); b.ik(f'upperarm01.{sd}',f'lowerarm01.{sd}',f'wrist.{sd}',w,el); set_hand(b,sd,*h_)
        for _ in range(5): c=b.G[f'wrist.{sd}'][0]@g['c']+b.G[f'wrist.{sd}'][1]; wr=b.at(f'wrist.{sd}')+(w-c); b.ik(f'upperarm01.{sd}',f'lowerarm01.{sd}',f'wrist.{sd}',wr,el); set_hand(b,sd,*h_)
    m.contact=(TL+TR)/2; m.err=np.linalg.norm(b.G['wrist.R'][0]@m.gr['c']+b.G['wrist.R'][1]-TR)
def reset10(w,h,spp,threads):
    s=reset(w,h,spp,threads,3); batch.aov_setup(); vl=s.view_layers[0]; vl.cycles.denoising_store_passes=True; s.cycles.use_denoising=False; return s,vl
def build10(w,h,spp,threads=4):
    s,vl=reset10(w,h,spp,threads); [vl.lightgroups.add(name=n) for n in ('moon','spark','ember')]; rng=np.random.default_rng(6); m=Man(TG(),3,lambda m:pose10(m,0),head_level=2,hair=500,kids=26,beard=900,bkids=14,pelt=5200,pkids=13,arm=7000,hair_rad=.00007,hand_level=4); fm=flintmat(col=(.115,.105,.095)); batch.aov_material(fm); st=[]
    for sd,g,sz,sn in (('L',m.gl,HL,3),('R',m.gr,HR,8)): v,F=flint(sn,np.array(sz)*1.12); o=qmesh('fl'+sd,v,F,None,fm); st.append((o,v,sd,g))
    r10=[cam10(t) for t in np.linspace(0,5.3,12)]; P,R=noend(*straw(3400,rng,(0,-.02,0)),r10); sm_=strawmat(); curves('straw',P,R,sm_); P,R=noend(*straw(1500,rng,(0,-.02,.004),R=.030,h=.020,L_=(.02,.06),fluff=2.2),r10); curves('fuzz',P,R*.42,strawmat('fuzz',(.46,.33,.17)))
    def em(N,L,b): n=N_(N,L); P_=n('TexCoord').outputs['Object']; r=n.rng(n.noise(P_,210,5,.7),.42,.62); e=n('Emission',i={'Color':n.ramp(r,[(0,(1,.06,.004)),(.6,(1,.22,.02)),(1,(1,.50,.12))]),'Strength':n.math('MULTIPLY',n.math('POWER',r,2.),900.)}); L.new(e.outputs[0],[q for q in N if q.type=='OUTPUT_MATERIAL'][0].inputs[0])
    P,R=straw(420,rng,(.002,-.026,.010),R=.0115,h=.010,L_=(.008,.024),fluff=2.); e_=curves('coal',P,R*.55,nodemat('coal',em)); e_.lightgroup='ember'; camp_ground(rng,clear=.10)
    area((-.55,.95,1.05),(0,.1,.15),.35,34.,(.40,.58,1.),'moon'); area((.9,.35,.9),(0,.1,.15),.5,7.,(.42,.60,1.),'moon'); area((-.7,-.9,.75),(0,0,.12),.7,2.6,(.38,.55,1.),'moon'); sp_=point((0,-.03,.125),.010,2.4,(1,.62,.25),'spark'); em_=point((.002,-.028,.030),.012,.35,(1,.30,.06),'ember'); wd=world((.05,.08,.15),.05); wd.lightgroup='moon'; c=cam((-.16,-.52,.27),(0,.03,.12),50,fstop=3.2,focus=.55); passes(); s.cycles.use_light_tree=True
    def pose(t):
        pose10(m,t); m.set(yaw=0,pitch=12)
        for o,v,sd,g in st: M_=stone_world(m.b,sd,g); o.matrix_world=Matrix(M_.tolist()); g['w']=v@M_[:3,:3].T+M_[:3,3]
        sp_.location=V(m.contact+np.array([.0,-.022,-.018])); k=float(sm(-.8,5.4,t)); p=V(cam10(t)); f=float(sm(2.2,3.6,t)); a=V((.0,.012-.020*f,.118-.062*f)); c.location=p; c.rotation_euler=(a-p).to_track_quat('-Z','Y').to_euler(); c.data.lens=46+9*k; ft=m.contact*(1-f)+np.array([0,-.03,.02])*f; c.data.dof.focus_distance=float((V(ft)-p).length)
    return s,c,pose,m.movers()+[(o,(lambda g=g:g['w'])) for o,v,sd,g in st],m
# ------------------------------------------------------------------ shot 11
EX=lambda n:H.toz(H.target('expression/units/african/'+n)); TX=lambda n:H.toz(H.target(n))
def env11(t):
    """timeline shared with compositing and sound: blow strength, ember heat, flame"""
    b1=float(sm(.55,.80,t)*sm(1.95,1.70,t)); b2=float(sm(2.55,2.80,t)*sm(3.75,3.50,t)); blow=max(b1*.85,b2); fire=float(sm(3.42,4.05,t)); return blow,fire
def heat11(t):
    q=np.linspace(max(t-1.6,0),t,40); w=np.exp(-(t-q)/.28); return .30+1.25*float((np.array([env11(x)[0] for x in q])*w).sum()/w.sum())*(1+.35*float(sm(2.5,3.5,t)))
NEST=np.array([0,-.185,.868])
def nest11(t): _,f=env11(t); k=float(sm(3.5,4.6,t)); return NEST+np.array([-.012*k,-.032*k,-.020*k])+np.array([.0015*math.sin(1.3*t),.001*math.sin(1.7*t),.003*math.sin(1.1*t)])
def pose11(m,t):
    b=m.b; b.R={}; blow,fire=env11(t); rec=float(sm(3.50,4.35,t)); lean=float(sm(.1,.7,t)*sm(3.5,4.1,t)*-1+0)*-1; b.move=np.array([0,.40,-.54]); br=math.sin(2*math.pi*t/2.0-.6)
    [b.rot(n,[1,0,0],a) for n,a in (('root',8),('spine05',5),('spine04',5),('spine03',5+.6*br),('spine02',3-1.5*rec+1.0*blow),('spine01',2-1.5*rec),('neck01',-2+1.5*blow-2*rec),('neck02',-3+1.5*blow-1.5*rec),('neck03',-3-1*rec),('head',-2+2.0*blow-5*rec+.8*math.sin(1.1*t)))]; b.rot('head',[0,0,1],-5+4*rec+1.2*math.sin(.7*t)); b.rot('head',[0,1,0],2.5*math.sin(.45*t+.5))
    for sd,sg in (('L',1),('R',-1)): b.ik(f'upperleg01.{sd}',f'lowerleg01.{sd}',f'foot.{sd}',(sg*.17,.60,.075),(sg*.26,-.8,.02))
    c=nest11(t)
    for sd,sg in (('L',1),('R',-1)):
        curl(b,sd,[(20,24,16),(24,26,18),(28,30,20),(33,34,24)],(-4,0,3,8),(4,14,18),10); fd,pn=(-sg*.52,-.80,.10),(-sg*.42,.18,.88); K=b.head[f'finger3-1.{sd}']; f0,n0,a0=palm(b,sd); loc=K+n0*.013-f0*.012; w=c+np.array([sg*.036,.012,-.034]); el=(sg*.42,.30,.50); b.ik(f'upperarm01.{sd}',f'lowerarm01.{sd}',f'wrist.{sd}',w+np.array([sg*.03,.07,-.01]),el); set_hand(b,sd,fd,pn)
        for _ in range(5): q=b.G[f'wrist.{sd}'][0]@loc+b.G[f'wrist.{sd}'][1]; b.ik(f'upperarm01.{sd}',f'lowerarm01.{sd}',f'wrist.{sd}',b.at(f'wrist.{sd}')+(w-q),el); set_hand(b,sd,fd,pn)
    if not hasattr(m,'ex'): m.ex={n:EX(n) for n in ('mouth-pursing','mouth-protusion','mouth-open','mouth-corner-puller','eye-left-closure','eye-right-closure','eye-left-opened-up','eye-right-opened-up','eyebrows-left-up','eyebrows-right-up','eyebrows-left-inner-up','eyebrows-right-inner-up','eyebrows-left-down','eyebrows-right-down','mouth-part-later')}; m.ck=TX('cheek/l-cheek-volume-incr')+TX('cheek/r-cheek-volume-incr')
    bl=sum(math.exp(-((t-q)/.055)**2) for q in (.28,2.25,4.75)); wd=float(sm(3.55,3.85,t)); dn=.34*(1-wd); W={'mouth-pursing':.85*blow,'mouth-protusion':.55*blow,'mouth-open':.10+.05*(1-blow)+.12*wd*(1-float(sm(4.6,5.6,t))),'mouth-corner-puller':.55*float(sm(4.5,5.6,t)),'eyebrows-left-down':.45*blow*(1-wd),'eyebrows-right-down':.45*blow*(1-wd),'eyebrows-left-up':.55*wd,'eyebrows-right-up':.50*wd,'eyebrows-left-inner-up':.30*wd,'eyebrows-right-inner-up':.35*wd,'eye-left-opened-up':.45*wd,'eye-right-opened-up':.45*wd}; cl=min(dn+.10*blow+bl,1.); W['eye-left-closure']=cl; W['eye-right-closure']=cl; b.shape=sum(w*m.ex[n] for n,w in W.items())+m.ck*.8*blow; b.fk(); m.mouth=b.at('jaw',True)
    m.look=c+np.array([0,.0,.02+.075*fire])
def build11(w,h,spp,threads=4):
    s,vl=reset10(w,h,spp,threads); s.render.film_transparent=True; [vl.lightgroups.add(name=n) for n in ('moon','ember','fireA','fireB')]; rng=np.random.default_rng(7); m=Man(TG(),3,lambda m:pose11(m,0),head_level=3,hair=1150,kids=42,beard=1500,bkids=26,pelt=5200,pkids=18,arm=5000,hair_len=(.09,.22),hair_rad=.000105,wrinkle=.60,pelt_rad=.00012,hand_level=3); c0=nest11(0)
    r11=[cam11(t)-nest11(t) for t in np.linspace(0,6.5,14)]; P,R=noend(*straw(2300,rng,(0,0,-.022),R=.052,h=.036,L_=(.04,.12)),r11,.092); P2,R2=noend(*straw(1500,rng,(0,0,-.012),R=.028,h=.022,L_=(.02,.055),fluff=2.2),r11); ng=[(curves('straw',P,R,strawmat()),P),(curves('fuzz',P2,R2*.42,strawmat('fuzz',(.46,.33,.17))),P2)]
    def em(N,L,b): n=N_(N,L); P_=n('TexCoord').outputs['Object']; r=n.rng(n.noise(P_,190,5,.7),.42,.62); e=n('Emission',i={'Color':n.ramp(r,[(0,(1,.06,.004)),(.6,(1,.22,.02)),(1,(1,.50,.12))]),'Strength':n.math('MULTIPLY',n.math('POWER',r,2.),700.)}); L.new(e.outputs[0],[q for q in N if q.type=='OUTPUT_MATERIAL'][0].inputs[0])
    P3,R3=straw(520,rng,(0,0,-.002),R=.016,h=.014,L_=(.010,.030),fluff=2.); e_=curves('coal',P3,R3*.55,nodemat('coal',em)); e_.lightgroup='ember'; ng.append((e_,P3)); mv=[]
    for o,_ in ng: batch.aov_material(o.data.materials[0])
    e1=point(c0,.013,.80,(1,.27,.05),'ember'); fA=point(c0,.045,4.6,(1,.46,.15),'fireA'); fB=point(c0,.035,4.6,(1,.50,.18),'fireB'); area((.75,1.0,1.75),(0,0,1.05),.30,9.5,(.40,.58,1.),'moon'); area((-1.0,.75,1.5),(0,0,1.05),.35,3.6,(.42,.60,1.),'moon'); area((-1.3,-1.2,1.6),(0,0,1.),.8,.9,(.38,.55,1.),'moon'); wd=world((.04,.07,.14),.05); wd.lightgroup='moon'; c=cam((-.70,-.80,1.0),(0,0,1),58,fstop=7.1,focus=1.); passes()
    def pose(t):
        pose11(m,t); m.set(look=m.look); ct=nest11(t); mv[:]=[]
        for o,P in ng: q=P.reshape(-1,3)+ct; o.data.points.foreach_set('position',q.astype('f4').ravel()); o.data.update_tag(); mv.append(q)
        e1.location=V(ct+np.array([0,-.004,.022])); fA.location=V(ct+np.array([-.018,-.012,.085])); fB.location=V(ct+np.array([.020,.012,.135])); k=float(sm(-1.5,7.5,t)); p=V(cam11(t)); a=V((-.016+.008*k,-.105,.957+.010*k)); c.location=p; c.rotation_euler=(a-p).to_track_quat('-Z','Y').to_euler(); c.data.lens=48+7*k; ey=(m.b.at('eye.R')+m.b.at('eye.L'))/2; c.data.dof.focus_distance=float((V(ey)-p).length)-.012
    return s,c,pose,m.movers()+[(o,(lambda i=i:mv[i])) for i,(o,_) in enumerate(ng)],m
def layers(L,names):
    from oidn import denoise
    al,no=L['Denoising Albedo'][...,:3].copy(),L['Denoising Normal'][...,:3].copy(); return {g:denoise(L['Combined_'+g][...,:3].copy(),al.copy(),no.copy()) for g in names}
if __name__=='__main__':
    import sys
    w,h=(int(q) for q in sys.argv[2].split('x')); spp=int(sys.argv[3]); t0=time.time(); s,c,pose,mov,m=(build11 if '11' in sys.argv[1] else build10)(w,h,spp); print('build',round(time.time()-t0,1),flush=True)
    if sys.argv[1]=='go10': s.render.threads=int(sys.argv[6]); batch.go('s10',pose,int(sys.argv[4]),int(sys.argv[5]),mov,info=lambda t:dict(contact=[float(q) for q in m.contact]))
    if sys.argv[1]=='go11': s.render.threads=int(sys.argv[6]); batch.go('s11',pose,int(sys.argv[4]),int(sys.argv[5]),mov,info=lambda t:dict(nest=nest11(t).tolist(),mouth=[float(q) for q in m.mouth]))
    if sys.argv[1]=='t11':
        ims=[]
        for t in [float(q) for q in sys.argv[4].split(',')]: t0=time.time(); pose(t); json.dump(dict(t=t,mw=batch.cmat(),lens=c.data.lens,sensor=c.data.sensor_width,w=w,h=h,nest=nest11(t).tolist(),mouth=[float(q) for q in m.mouth]),open(D+f'hum/s11_{t}.json','w')); print('mouth',m.mouth-nest11(t)); L=rlayers(D+f'hum/s11_{t}.exr'); print(t,'render',round(time.time()-t0,1),flush=True); G=layers(L,('moon','ember','fireA','fireB')); f=env11(t)[1]; ims.append(tone(G['moon']+G['ember']*heat11(t)*(1-.6*f)+(G['fireA']+G['fireB'])*f+(1-L['Combined'][...,3:4])*np.array([.004,.006,.012]),1.))
        save(np.concatenate(ims,1),D+'hum/s11.png')
    if sys.argv[1]=='t10':
        ims=[]
        for t in [float(q) for q in sys.argv[4].split(',')]: t0=time.time(); pose(t); json.dump(dict(t=t,mw=batch.cmat(),lens=c.data.lens,sensor=c.data.sensor_width,w=w,h=h,contact=[float(q) for q in m.contact]),open(D+f'hum/s10_{t}.json','w')); L=rlayers(D+f'hum/s10_{t}.exr'); print(t,'render',round(time.time()-t0,1),'reach err',round(m.err,4),flush=True); G=layers(L,('moon','spark','ember')); print({k:v.mean().round(4) for k,v in G.items()}); e=float(sm(2.2,3.8,t)); u=[t-q for q in STRIKES if t>=q-.02]; f=math.exp(-min(u)/.09) if u else 0; ims+=[tone(G['moon']+G['spark']*.9*f+G['ember']*.7*e,1.)]
        save(np.concatenate(ims,1),D+'hum/s10.png')
