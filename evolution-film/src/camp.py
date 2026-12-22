"""Shot 12 - the band around the fire under the Milky Way."""
from fireshots import *
from shrubs import shrubs,tufts,boulder
import json
def Rz(d): return H.axisR([0,0,1],d)
def place(b,az,loc,tilt,pel):
    """root orientation: face -y turned by az, leaning forward by tilt; pelvis height pel"""
    s_=np.array(loc,float); b.R={}; b.rot('root',[1,0,0],tilt); b.R['root']=Rz(az)@b.R['root']; r=b.head['root']; b.move=np.array([s_[0],s_[1],pel])-np.array([0,0,0])-np.array([0,0,0]); b.move=np.array([s_[0],s_[1],pel+s_[2]])-r+np.zeros(3); return lambda p:Rz(az)@np.array(p,float)+s_
def spine(b,az,a,yaw=0,neck=(0,0),roll=0):
    """extra bend along the spine in the body's own frame"""
    for n,k in (('spine05',.2),('spine04',.25),('spine03',.25),('spine02',.18),('spine01',.12)): b.R[n]=H.axisR([1,0,0],a*k)@H.axisR([0,0,1],yaw*k)@H.axisR([0,1,0],roll*k)
    for n,k in (('neck01',.25),('neck02',.2),('neck03',.2),('head',.35)): b.R[n]=H.axisR([0,0,1],neck[0]*k)@H.axisR([1,0,0],neck[1]*k)
def limb(b,W,arm=None,leg=None):
    """arm/leg: dict side -> (target, hint) in the body's frame"""
    for sd,(t,h) in (leg or {}).items(): b.ik(f'upperleg01.{sd}',f'lowerleg01.{sd}',f'foot.{sd}',W(t),W(h))
    for sd,(t,h) in (arm or {}).items(): b.ik(f'upperarm01.{sd}',f'lowerarm01.{sd}',f'wrist.{sd}',W(t),W(h))
relax=[(18,24,14),(22,28,16),(26,32,18),(30,36,20)]
def kind_pose(m,kind,az,loc,t):
    b=m.b; p=m.ph; br=math.sin(2*math.pi*t/3.4+p); sw=math.sin(.5*t+p); hd=(m.look0[0]+5*math.sin(.33*t+p*2),m.look0[1]+2.5*math.sin(.47*t+p))
    if kind=='squat':
        W=place(b,az,loc,18,.30); spine(b,az,34+.8*br,2*sw,hd); limb(b,W,leg={'L':((.17,-.10,.075),(.36,-1.2,.75)),'R':((-.17,-.05,.075),(-.36,-1.2,.75))}); limb(b,W,arm={'L':((.17,-.60+.02*sw,.42),(.55,.0,.2)),'R':((-.13,-.66,.46+.012*br),(-.55,.0,.2))})
    if kind=='cross':
        W=place(b,az,loc,-4,.115); spine(b,az,26+.8*br,2*sw,hd); limb(b,W,leg={'L':((-.10,-.36,.07),(.62,-.75,.18)),'R':((.12,-.44,.07),(-.62,-.75,.18))}); limb(b,W,arm={'L':((.16,-.36,.20),(.6,.05,.1)),'R':((-.12,-.38,.22),(-.6,.05,.1))})
    if kind=='knees':
        W=place(b,az,loc,-10,.115); spine(b,az,42+.8*br,2*sw,hd); limb(b,W,leg={'L':((.11,-.50,.075),(.16,-.6,1.6)),'R':((-.11,-.47,.075),(-.16,-.6,1.6))}); limb(b,W,arm={'L':((-.03,-.55,.34),(.75,-.2,.2)),'R':((.03,-.53,.31),(-.75,-.2,.2))})
    if kind=='kneel':
        W=place(b,az,loc,14,.42); spine(b,az,20+.8*br,2*sw,hd); limb(b,W,leg={'L':((.16,.28,.075),(.24,-1.2,.02)),'R':((-.16,.28,.075),(-.24,-1.2,.02))}); limb(b,W,arm={'L':((.16,-.42,.40),(.55,.0,.2)),'R':((-.10,-.62-.03*math.sin(.9*t),.40+.02*sw),(-.55,.05,.35))})
    if kind=='stand':
        W=place(b,az,loc,3,.945); spine(b,az,7+.6*br,3*sw,hd,2); limb(b,W,leg={'L':((.13,.05,.075),(.20,-1.5,.5)),'R':((-.16,-.10,.075),(-.26,-1.5,.5))}); limb(b,W,arm={'L':((.27,-.06,.86),(.6,.6,1.1)),'R':((-.36,-.30,1.22),(-.8,.2,.8))}); m.hand=W((-.36,-.36,1.2))
    for sd in 'LR':
        curl(b,sd,relax if not (kind=='stand' and sd=='R') else [(55,60,30)]*4,(-3,0,3,7),(8,14,14),18)
        if kind in('squat',): set_hand(b,sd,Rz(az)@np.array([(-.15 if sd=='L' else .15),-.95,.12]),Rz(az)@np.array([0,-.25,-1.]))
        if kind=='kneel' and sd=='R': set_hand(b,sd,Rz(az)@np.array([.1,-.95,-.1]),Rz(az)@np.array([.8,0,-.5]))
CAST=[ # kind, azimuth, position, body, look (yaw,pitch), seed, hair, garment, colours
 ('squat',   66,( -1.18, .52,0), dict(age=.35,seed=11),(8,-6),11,'one',(.012,.008,.006),(.090,.052,.028)),
 ('kneel',  -60,(  1.10, .62,0), dict(age=.25,seed=12),(-6,4),12,'one',(.014,.009,.006),(.110,.070,.040)),
 ('cross',   14,( -.36,1.42,0), dict(age=.30,female=1.,muscle=.45,brow=.72,seed=13),(6,2),13,'full',(.013,.008,.005),(.060,.036,.022)),
 ('knees',  -23,(  .58,1.34,0), dict(age=.80,muscle=.3,seed=14),(-4,-2),14,'full',(.110,.100,.092),(.120,.085,.055)),
 ('stand',   38,( -1.35,1.75,0), dict(age=.30,seed=15),(10,14),15,'one',(.011,.007,.005),(.070,.040,.022)),
 ('knees', -143,(  .92,-1.22,0), dict(age=.35,seed=16),(18,-4),16,'full',(.012,.008,.006),(.100,.062,.036))]
def build12(w,h,spp,threads=4,only=None):
    s,vl=reset10(w,h,spp,threads); s.render.film_transparent=True; [vl.lightgroups.add(name=n) for n in ('moon','coal','fireA','fireB')]; rng=np.random.default_rng(9); P_=[]
    for i,(k,az,loc,bd,lk,seed,gm,hc,pc) in enumerate(CAST):
        if only is not None and i not in only: continue
        fem=bd.get('female',0)>.5; hz0=float(gnoise(np.array(loc[0]),np.array(loc[1]),3)-.006); loc=(loc[0],loc[1],hz0)
        def ps(m,k=k,az=az,loc=loc,lk=lk,seed=seed): m.ph=seed*1.7; m.look0=lk; kind_pose(m,k,az,loc,0)
        m=Man(H.early_human(**bd),seed,ps,head_level=2,body_level=1,hair=1000,kids=15,beard=0 if fem else (900 if i!=1 else 420),bkids=11,hair_len=(.18,.36) if fem else (.10,.24),beard_len=(.03,.10) if i==3 else (.015,.05),pelt=4600,pkids=11,pelt_len=(.045,.115),pelt_rad=.00036,pelt_spread=.0042,arm=0,garment=gm,haircol=hc,peltcol=pc,hair_rad=.00030,wrinkle=.6,name=f'p{i}',dirt=.8); m.pose=ps; m.args=(k,az,loc); P_.append(m); print('person',i,k,'polys',len(m.body.sd.F),flush=True)
    # fire: ring of stones, burning logs, coals
    hz,rk=camp_ground(rng,size=7.,n=520,litter=5200,twigs=60,stones=0,clear=.45); rk2=lib_asset('rock2l'); rk2.data.materials.clear(); rk2.data.materials.append(rk.data.materials[0])
    for i in range(15): a=2*math.pi*i/15+rng.normal(0,.08); r=.40+rng.normal(0,.025); inst(rk if i%2 else rk2,(r*math.cos(a),r*math.sin(a),float(hz(r*math.cos(a),r*math.sin(a)))+.005),tuple(rng.uniform(0,6.28,3)),float(rng.uniform(.055,.095)))
    for i in range(260): x,y=rng.normal(0,2.3,2)+[0,.6]; (None if np.hypot(x,y)<.5 else inst(rk,(x,y,float(hz(x,y))),tuple(rng.uniform(0,6.28,3)),float(rng.lognormal(-3.9,.6))))
    bm=boulder(); big=[rk.data.copy(),rk2.data.copy()]; [(q.materials.clear(),q.materials.append(bm)) for q in big]
    def inst2(k_,loc,rot,sc): q=bpy.data.objects.new('boul',big[k_]); link(q); q.location=loc; q.rotation_euler=rot; q.scale=(sc,)*3
    for x,y,k_,sc in ((-3.4,2.9,0,1.6),(-2.5,3.9,1,1.5),(3.1,3.4,0,1.9),(4.3,2.4,1,1.7),(1.6,4.6,0,1.4),(-4.6,1.2,1,1.5),(-.6,5.6,0,2.0),(5.6,4.8,0,2.6),(-6.2,4.6,0,2.8)): inst2(k_,(x,y,float(hz(x,y))-.10),(rng.uniform(-.2,.2),rng.uniform(-.2,.2),rng.uniform(0,6.28)),sc)
    lg=[];rr=[]
    for i in range(9): a=2*math.pi*i/9+rng.normal(0,.2); L_=rng.uniform(.36,.62); r1=np.array([math.cos(a),math.sin(a),0]); up=rng.uniform(.09,.19) if i%3 else .04; u=np.linspace(0,1,24); lg.append(r1*(L_*(1-u))[:,None]+np.array([0,0,1.])*(.035+up*u)[:,None]+np.cumsum(rng.normal(0,.0016,(24,3)),0)); rr.append(rng.uniform(.018,.036)*(1+.10*np.sin(u*20+i))*(1-.15*u))
    v,f=tubes(np.array(lg),np.array(rr),18); d=np.linalg.norm(v[:,:2],axis=1)
    def burnt(N,L,b):
        n=N_(N,L); g=n('NewGeometry').outputs['Position']; r=n('VectorMath',operation='LENGTH',i={0:g}).outputs['Value']; k=n.rng(r,.34,.17); no=n.noise(g,48,7,.7); c=n.mix(k,n.ramp(n.noise(g,30,6),[(.3,(.030,.020,.013)),(.7,(.13,.085,.055))]),(.006,.005,.005)); L.new(c,b.inputs['Base Color']); b.inputs['Roughness'].default_value=.9; bp=n('Bump',i={'Strength':1.,'Distance':.006,'Height':no}); L.new(bp.outputs[0],b.inputs['Normal'])
    mesh('logs',v,f,nodemat('logs',burnt))
    def coal(N,L,b): n=N_(N,L); g=n('NewGeometry').outputs['Position']; r=n.rng(n.noise(g,42,6,.72),.40,.66); e=n('Emission',i={'Color':n.ramp(r,[(0,(.6,.02,.0)),(.5,(1,.13,.01)),(1,(1,.42,.08))]),'Strength':n.math('MULTIPLY',n.math('POWER',r,2.4),42.)}); L.new(e.outputs[0],[q for q in N if q.type=='OUTPUT_MATERIAL'][0].inputs[0])
    cm=nodemat('coalm',coal); cm.cycles.emission_sampling='NONE'
    for i in range(130): a=rng.uniform(0,6.28); r=.19*math.sqrt(rng.random()); q=inst(rk,(r*math.cos(a),r*math.sin(a),.012+.035*(1-r/.19)*rng.random()),tuple(rng.uniform(0,6.28,3)),float(rng.uniform(.010,.026)))
    ck=rk.data.copy(); ck.materials.clear(); ck.materials.append(cm)
    for i in range(110): a=rng.uniform(0,6.28); r=.17*math.sqrt(rng.random()); q=bpy.data.objects.new('ck',ck); link(q); q.location=(r*math.cos(a),r*math.sin(a),.014+.045*(1-r/.17)*rng.random()); q.rotation_euler=tuple(rng.uniform(0,6.28,3)); q.scale=(float(rng.uniform(.010,.024)),)*3; q.lightgroup='coal'
    sp=next((m for m in P_ if m.args[0]=='stand'),None)
    if sp: hn=sp.hand; v,f=tubes(np.array([[hn+np.array([.02,.0,-1.0-.14]),hn+np.array([.0,.0,0]),hn+np.array([-.03,-.01,.95])]]),np.array([[.014,.013,.010]]),10); mesh('spear',v,f,nodemat('spear',lambda N,L,b:(setattr(b.inputs['Base Color'],'default_value',(.10,.065,.04,1)),setattr(b.inputs['Roughness'],'default_value',.7)))); v,F=flint(5,(.022,.010,.060)); o=qmesh('tipf',v,F,None,flintmat('ftip')); o.location=V(hn+np.array([-.032,-.01,1.0]))
    r3=np.random.default_rng(31); shrubs(hz,r3,((-2.7,3.1,1.0,3),(2.5,3.7,1.2,3),(-4.0,2.2,1.0,3),(3.9,2.9,1.15,3),(.7,5.0,1.5,3),(-1.5,5.2,1.4,3),(5.3,3.7,1.7,4),(-5.6,3.4,1.7,4),(-3.3,5.4,1.6,3),(2.9,6.2,1.9,3),(-7.4,5.0,2.0,4),(7.6,5.2,2.0,4)))
    xy=[(float(x),float(y),float(k)) for x,y,k in zip(r3.uniform(-6,6,150),r3.uniform(1.6,6.5,150),r3.uniform(.55,1.25,150)) if np.hypot(x,y)>2.1]+[(float(x),float(y),float(k)) for x,y,k in zip(r3.uniform(-4.5,4.5,46),r3.uniform(-2.6,1.4,46),r3.uniform(.35,.75,46)) if np.hypot(x,y-.2)>2.0 and not (abs(x+.6)<.9 and y<-1.)]; tufts(hz,r3,xy)
    point((0,0,.12),.05,3.0,(1,.25,.05),'coal'); fA=point((-.03,.02,.40),.11,46.,(1,.44,.14),'fireA'); fB=point((.04,-.02,.66),.13,46.,(1,.48,.17),'fireB'); area((4.,6.,6.),(0,1,.6),1.2,230.,(.40,.58,1.),'moon'); wd=world((.05,.085,.17),.10); wd.lightgroup='moon'; c=cam((0,-4,1.2),(0,0,.6),32,fstop=4,focus=4.); passes()
    def pose(t):
        for m in P_: kind_pose(m,*m.args,t); m.set(look=(0,0,.42))
        k=float(sm(-1.5,8.6,t)); u=float(sm(3.4,8.4,t)); p=V((-.95+.75*k,-3.55-1.55*k,1.02+.95*k)); a=V((0,.35,.66)); az,el=math.atan2((a-p).x,(a-p).y),math.atan2((a-p).z,math.hypot((a-p).x,(a-p).y)); el=el+math.radians(43)*u; d=V((math.sin(az)*math.cos(el),math.cos(az)*math.cos(el),math.sin(el))); c.location=p; c.rotation_euler=d.to_track_quat('-Z','Y').to_euler(); c.data.lens=33-5*k; c.data.dof.focus_distance=float((V((0,.2,.6))-p).length)
    mv=[]
    for m in P_: mv+=m.movers()
    return s,c,pose,mv,P_
if __name__=='__main__':
    w,h=(int(q) for q in sys.argv[2].split('x')); spp=int(sys.argv[3]); t0=time.time(); only=[int(q) for q in os.environ['ONLY'].split(',')] if 'ONLY' in os.environ else None; s,c,pose,mov,P_=build12(w,h,spp,only=only); print('build',round(time.time()-t0,1),flush=True)
    if sys.argv[1]=='go12': s.render.threads=int(sys.argv[6]); batch.go('s12',pose,int(sys.argv[4]),int(sys.argv[5]),mov,fps=float(sys.argv[7]) if len(sys.argv)>7 else 6)
    if sys.argv[1]=='t12':
        ims=[]
        for t in [float(q) for q in sys.argv[4].split(',')]: t0=time.time(); pose(t); json.dump(dict(t=t,mw=batch.cmat(),lens=c.data.lens,sensor=c.data.sensor_width,w=w,h=h),open(D+f'hum/s12_{t}.json','w')); L=rlayers(D+f'hum/s12_{t}.exr'); print(t,'render',round(time.time()-t0,1),flush=True); G=layers(L,('moon','coal','fireA','fireB')); ims.append(tone(G['moon']+G['coal']+(G['fireA']+G['fireB'])*1.0+(1-L['Combined'][...,3:4])*np.array([.006,.010,.022]),1.))
        save(np.concatenate(ims,1),D+'hum/s12.png')
