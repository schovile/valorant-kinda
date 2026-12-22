"""Render posed shots to per-frame EXR layers. True per-vertex displacement to the neighbouring frames is rendered as two extra layers."""
from cyc import *
import json, time
AOVS=('mvp','mvn')
def aov_setup(): 
    v=bpy.context.scene.view_layers[0]
    for n in AOVS: a=v.aovs.add(); a.name=n; a.type='COLOR'
def aov_material(m):
    nt=m.node_tree
    for n in AOVS: a=nt.nodes.new('ShaderNodeAttribute'); a.attribute_name=n; o=nt.nodes.new('ShaderNodeOutputAOV'); o.aov_name=n; nt.links.new(a.outputs['Vector'],o.inputs['Color'])
def set_attr(me,name,d):
    a=me.attributes.get(name) or me.attributes.new(name,'FLOAT_VECTOR','POINT'); a.data.foreach_set('vector',d.astype('f4').ravel())
def cmat(): bpy.context.view_layer.update(); return [list(r) for r in bpy.context.scene.camera.matrix_world]
def go(name,posefn,first,last,movers=(),fps=12,step=1,info=None):
    """posefn(t) poses everything; movers: [(object, fn()->world-space Nx3)] sampled after each pose"""
    half=os.environ.get('HALF'); dq=.5 if half else 1; ks=[int(q)+.5 for q in open(half).read().split()] if half else range(first,last,step)          # HALF=list file: true in-between moments of fast motion
    out=f'{D}out/{name}{"h" if half else ""}/'; os.makedirs(out,exist_ok=True); s=bpy.context.scene; s.render.image_settings.exr_codec='ZIP'; t0=time.time(); n=0
    for k in ks:
        f=f'{out}{int(k):04d}.exr'
        if os.path.exists(f) and os.path.exists(f[:-4]+'.json'): continue
        S=[]
        for q in (-1,1,0): posefn((k+q*dq)/fps); c=s.camera; S.append((cmat(),c.data.lens,[fn().copy() for _,fn in movers]))
        for i,(o,_) in enumerate(movers): set_attr(o.data,'mvp',S[0][2][i]-S[2][2][i]); set_attr(o.data,'mvn',S[1][2][i]-S[2][2][i]); (o.data.update if hasattr(o.data,'update') else o.data.update_tag)()
        j=dict(t=k/fps,mw=S[2][0],lens=S[2][1],mwp=S[0][0],lensp=S[0][1],mwn=S[1][0],lensn=S[1][1],sensor=c.data.sensor_width,w=s.render.resolution_x,h=s.render.resolution_y); j.update(dict(fo=c.data.dof.focus_distance,ap=c.data.lens/1000/c.data.dof.aperture_fstop) if c.data.dof.use_dof else {}); j.update(info(k/fps) if info else {})
        s.cycles.seed=int(k*2) if half else k; s.render.filepath=out+f'_tmp{first}.exr'; bpy.ops.render.render(write_still=True); os.replace(out+f'_tmp{first}.exr',f); json.dump(j,open(f[:-4]+'.json','w')); n+=1
        if n%6==1: print(name,k,'/',ks[-1] if half else last,round((time.time()-t0)/n,1),'s/frame',flush=True)
    print(name,'DONE',flush=True)
def read(path):
    import OpenEXR
    f=OpenEXR.File(path,separate_channels=True); o={}
    for q in f.parts:
        for k,c in q.channels.items():
            p=k.split('.')
            if p[-2]!='Noisy Image': o.setdefault(p[-2],{})[p[-1]]=np.asarray(c.pixels,'f4')
    r={k:np.stack([d[x] for x in ('R','G','B','A','X','Y','Z','W','V') if x in d],-1) for k,d in o.items()}
    if 'Mist' in r: r['Depth']=np.clip(r['Mist'],0,1)**2*MISTD
    return r,json.load(open(path[:-4]+'.json'))
