"""Misty Cretaceous forest: ground, ferns, tree ferns, conifer trunks."""
from cyc import *
from scipy.ndimage import gaussian_filter, map_coordinates
def sm(a,b,x): t=np.clip((np.asarray(x,float)-a)/(b-a),0,1); return t*t*(3-2*t)
def nodemat(name,build):
    m=bpy.data.materials.new(name); m.use_nodes=True; nt=m.node_tree; build(nt.nodes,nt.links,nt.nodes['Principled BSDF']); return m
def bark(N,L,b):
    tc=N.new('ShaderNodeTexCoord'); mp=N.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value=(5,5,.7); L.new(tc.outputs['Object'],mp.inputs[0]); n=N.new('ShaderNodeTexNoise'); n.inputs['Scale'].default_value=1.6; n.inputs['Detail'].default_value=7; n.inputs['Roughness'].default_value=.68; L.new(mp.outputs[0],n.inputs[0]); r=N.new('ShaderNodeValToRGB'); r.color_ramp.elements[0].position=.36; r.color_ramp.elements[0].color=(.012,.009,.007,1); r.color_ramp.elements[1].position=.70; r.color_ramp.elements[1].color=(.10,.075,.052,1); L.new(n.outputs[0],r.inputs[0])
    mo=N.new('ShaderNodeTexNoise'); mo.inputs['Scale'].default_value=1.1; mo.inputs['Detail'].default_value=5; L.new(tc.outputs['Object'],mo.inputs[0]); mr=N.new('ShaderNodeMapRange'); mr.inputs[1].default_value=.50; mr.inputs[2].default_value=.66; L.new(mo.outputs[0],mr.inputs[0]); mx=N.new('ShaderNodeMix'); mx.data_type='RGBA'; L.new(mr.outputs[0],mx.inputs[0]); L.new(r.outputs[0],mx.inputs[6]); mx.inputs[7].default_value=(.030,.052,.012,1); L.new(mx.outputs[2],b.inputs['Base Color']); bp=N.new('ShaderNodeBump'); bp.inputs['Strength'].default_value=.9; bp.inputs['Distance'].default_value=.05; L.new(n.outputs[0],bp.inputs['Height']); L.new(bp.outputs[0],b.inputs['Normal']); b.inputs['Roughness'].default_value=.85
def soil(N,L,b):
    tc=N.new('ShaderNodeTexCoord'); n=N.new('ShaderNodeTexNoise'); n.inputs['Scale'].default_value=2.2; n.inputs['Detail'].default_value=9; n.inputs['Roughness'].default_value=.7; L.new(tc.outputs['Object'],n.inputs[0]); r=N.new('ShaderNodeValToRGB'); r.color_ramp.elements[0].position=.36; r.color_ramp.elements[0].color=(.016,.011,.007,1); r.color_ramp.elements[1].position=.68; r.color_ramp.elements[1].color=(.055,.052,.020,1); L.new(n.outputs[0],r.inputs[0]); L.new(r.outputs[0],b.inputs['Base Color']); bp=N.new('ShaderNodeBump'); bp.inputs['Strength'].default_value=1; bp.inputs['Distance'].default_value=.10; L.new(n.outputs[0],bp.inputs['Height']); L.new(bp.outputs[0],b.inputs['Normal']); b.inputs['Roughness'].default_value=.9
def hgt(x,y): return .30*np.sin(x*.11+1.2)*np.cos(y*.09)+.16*np.sin(x*.31+y*.22)+.07*np.sin(x*.83-y*.71+2)
def ground(size=160,n=200,fn=hgt,center=(0,0)):
    g=np.linspace(-size/2,size/2,n); X,Y=np.meshgrid(g+center[0],g+center[1]); Z=fn(X,Y); v=np.stack([X,Y,Z],-1).reshape(-1,3); i=np.arange(n*n).reshape(n,n); f=np.stack([i[:-1,:-1],i[:-1,1:],i[1:,1:],i[1:,:-1]],-1).reshape(-1,4); me=bpy.data.meshes.new('ground'); me.from_pydata(v.tolist(),[],f.tolist()); 
    for p in me.polygons: p.use_smooth=True
    o=link(bpy.data.objects.new('ground',me)); me.materials.append(nodemat('soil',soil)); return o
def trunk(rng,r=.5,h=30,mat=None):
    a,b=28,60; th=np.linspace(0,2*np.pi,a,endpoint=False); z=np.linspace(0,1,b)**1.4*h; T,Z=np.meshgrid(th,z); fl=1+1.5*np.exp(-Z/(r*2.0))*(.6+.4*np.cos(T*5+rng.uniform(0,6))); R=r*(1-.55*Z/h)*fl*(1+.05*np.sin(T*7+Z*.7)+.03*np.sin(T*13-Z*1.3)); bend=rng.normal(0,.35,2); X=R*np.cos(T)+bend[0]*(Z/h)**2*2; Y=R*np.sin(T)+bend[1]*(Z/h)**2*2; v=np.stack([X,Y,Z-.4],-1).reshape(-1,3); i=np.arange(a*b).reshape(b,a); f=np.stack([i[:-1],np.roll(i,-1,1)[:-1],np.roll(i,-1,1)[1:],i[1:]],-1).reshape(-1,4)
    me=bpy.data.meshes.new('trunk'); me.from_pydata(v.tolist(),[],f.tolist()); me.materials.append(mat); 
    for p in me.polygons: p.use_smooth=True
    return me
def darken(o,k,sat=.8):
    """tone the generated leaf colours towards older, less saturated green"""
    for m in o.data.materials:
        for n in m.node_tree.nodes:
            for i in n.inputs:
                if i.type=='RGBA' and not i.is_linked and 'olor' in i.name:
                    c=np.array(i.default_value[:3]); l=c@[.25,.6,.15]; c=(l+(c-l)*sat)*k; i.default_value=(*c,1)
def plant(rng,ferns,n,area,avoid,smin=.55,smax=1.35,fn=hgt,dens=None):
    k=0; tries=0
    while k<n and tries<n*30:
        tries+=1; x,y=rng.uniform(area[0],area[1]),rng.uniform(area[2],area[3])
        if avoid(x,y): continue
        if dens is not None and rng.uniform()>dens(x,y): continue
        s=rng.uniform(smin,smax); inst(ferns[rng.integers(len(ferns))],(x,y,float(fn(x,y))-.05),(rng.normal(0,.10),rng.normal(0,.10),rng.uniform(0,6.28)),s); k+=1
def canopy(rng,ferns,x,y,h0,h1,n,s=(1.8,3.2)):
    """hanging boughs around a tall trunk"""
    for i in range(n):
        a=rng.uniform(0,6.28); z=rng.uniform(h0,h1); inst(ferns[rng.integers(len(ferns))],(x+.5*math.cos(a),y+.5*math.sin(a),z),(rng.normal(0,.35),rng.normal(0,.35),rng.uniform(0,6.28)),rng.uniform(*s))
def treefern(rng,trunkmesh,ferns,loc,h,s=1.):
    t=bpy.data.objects.new('tf',trunkmesh); link(t); k=h/10.1; t.location=loc; t.scale=(k*rng.uniform(.8,1.2)*1.1,)*2+(k,); a=rng.uniform(0,6.28); t.rotation_euler=(0,0,a); bpy.context.view_layer.update(); mw=t.matrix_world; tv=np.array([v.co for v in trunkmesh.vertices]); top=V(tv[tv[:,2]>tv[:,2].max()-.15].mean(0)); p=mw@top
    for q in range(2): inst(ferns[rng.integers(len(ferns))],p-V((0,0,.25+.12*q)),(rng.normal(0,.12),rng.normal(0,.12),rng.uniform(0,6.28)),s*rng.uniform(1.05,1.4))
def haze(rgb,z,d,sun_d,cam_z,dens=.030,hs=9.,glow=(1.0,.68,.36),base=(.20,.275,.35),amb=1.,clear=0.):
    """analytic height fog, brighter and warmer towards the sun"""
    t=np.minimum(z,400.); t=np.where(t>clear,.10*clear+(t-clear)*1.15,.10*t) if clear>0 else t; dz=d[...,2]; a=dens*np.exp(-cam_z/hs); q=dz*t/hs; k=np.where(np.abs(q)<1e-3,1-q/2,(1-np.exp(-np.clip(q,-20,20)))/np.where(np.abs(q)<1e-3,1,q)); od=a*t*k; T=np.exp(-od)[...,None]; mu=np.clip(d@np.array(sun_d),-1,1)[...,None]; c=np.array(base)*amb+np.array(glow)*(.10+.42*np.clip(mu,0,1)**3+.9*np.clip(mu,0,1)**14); return rgb*T+c*(1-T),T[...,0],c
def godrays(img,mask,sx,sy,n=64,reach=.75,gain=.5):
    """screen-space light shafts: bright gaps smeared away from the sun position (pixels)"""
    h,w=mask.shape; q=4; m=mask[:h//q*q,:w//q*q].reshape(h//q,q,w//q,q).mean((1,3)); hh,ww=m.shape; Y,X=np.mgrid[0:hh,0:ww].astype('f4'); cx,cy=sx/q,sy/q; acc=np.zeros_like(m); rng=np.random.default_rng(0); j=rng.uniform(0,1,m.shape)
    for i in range(n): f=1-reach*(i+j)/n; acc+=map_coordinates(m,[cy+(Y-cy)*f,cx+(X-cx)*f],order=1,mode='constant')*(1-i/n)
    acc=gaussian_filter(acc/n*2,1.1); from PIL import Image; return np.asarray(Image.fromarray(acc.astype('f4')).resize((w,h),Image.BICUBIC))*gain
