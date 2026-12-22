"""Shared Cycles helpers."""
import bpy, math, os, sys, numpy as np, mathutils
from mathutils import Vector as V, Matrix, Euler, Quaternion
D=os.path.dirname(os.path.abspath(__file__))+'/'
def reset(w=960,h=540,spp=8,threads=4,bounces=4,denoise=True):
    bpy.ops.wm.read_factory_settings(use_empty=True); s=bpy.context.scene; s.render.engine='CYCLES'; c=s.cycles; c.device='CPU'; c.samples=spp; c.use_denoising=denoise; c.use_adaptive_sampling=False; c.max_bounces=bounces; c.diffuse_bounces=min(bounces,2); c.glossy_bounces=2; c.transmission_bounces=min(bounces,4); c.transparent_max_bounces=12; c.caustics_reflective=False; c.caustics_refractive=False; c.sample_clamp_indirect=4; c.sample_clamp_direct=0
    s.render.resolution_x=w; s.render.resolution_y=h; s.render.resolution_percentage=100; s.render.threads_mode='FIXED'; s.render.threads=threads; s.render.use_persistent_data=True; s.view_settings.view_transform='Raw'; s.render.image_settings.file_format='OPEN_EXR'; s.render.image_settings.color_depth='16'; s.render.fps=24; return s
def link(o): bpy.context.scene.collection.objects.link(o); return o
def cam(loc,target,lens=50,fstop=None,focus=None):
    c=bpy.data.cameras.new('cam'); c.lens=lens; o=link(bpy.data.objects.new('cam',c)); o.location=loc; o.rotation_euler=(V(target)-V(loc)).to_track_quat('-Z','Y').to_euler(); bpy.context.scene.camera=o; c.clip_end=5000; c.clip_start=.01
    if fstop: c.dof.use_dof=True; c.dof.aperture_fstop=fstop; c.dof.focus_distance=focus or (V(target)-V(loc)).length
    return o
def sun(direction,energy=4,color=(1,.9,.75),angle=.02):
    l=bpy.data.lights.new('sun','SUN'); l.energy=energy; l.color=color; l.angle=angle; o=link(bpy.data.objects.new('sun',l)); o.rotation_euler=(-V(direction)).to_track_quat('-Z','Y').to_euler(); return o
def world(color=(.5,.6,.7),strength=.6):
    w=bpy.data.worlds.new('w'); bpy.context.scene.world=w; w.use_nodes=True; b=w.node_tree.nodes['Background']; b.inputs[0].default_value=(*color,1); b.inputs[1].default_value=strength; return w
def gso(name):
    bpy.ops.wm.obj_import(filepath=f'{D}dl/gso/{name}/visual_geometry.obj',forward_axis='Y',up_axis='Z'); o=bpy.context.selected_objects[0]; o.name=name; return o
def exr(path):
    im=bpy.data.images.load(path); w,h=im.size; a=np.empty(w*h*im.channels,'f4'); im.pixels.foreach_get(a); a=a.reshape(h,w,im.channels)[::-1].copy(); bpy.data.images.remove(im); return a
def render(path):
    s=bpy.context.scene; s.render.filepath=path; bpy.ops.render.render(write_still=True); return exr(path)
def tone(x,ev=1.):
    x=np.maximum(x[...,:3]*ev,0).astype('f4'); l=(x@np.array([.25,.60,.15],'f4'))[...,None]; w=1-np.exp(-np.maximum(l-.35,0)*.55); x=np.maximum(l+(x-l)*(1.04-.62*w),0); a=np.clip(x*(2.51*x+.03)/(x*(2.43*x+.59)+.14),0,1); return np.where(a<=.0031308,a*12.92,1.055*np.maximum(a,1e-9)**(1/2.4)-.055)
def save(a,path):
    from PIL import Image
    Image.fromarray((np.clip(a,0,1)*255+.5).astype('u1')).save(path)
MISTD=160.
def passes(vector=False):
    s=bpy.context.scene; v=s.view_layers[0]; v.use_pass_mist=True; v.use_pass_z=False; v.use_pass_vector=vector; ms=s.world.mist_settings; ms.start=0; ms.depth=MISTD; ms.falloff='INVERSE_QUADRATIC'
    try: s.render.image_settings.media_type='MULTI_LAYER_IMAGE'
    except Exception: pass
    s.render.image_settings.file_format='OPEN_EXR_MULTILAYER'; s.render.image_settings.color_depth='16'
def rlayers(path):
    """render and return {pass: HxWxC float32}"""
    import OpenEXR
    s=bpy.context.scene; s.render.filepath=path; bpy.ops.render.render(write_still=True); f=OpenEXR.File(path,separate_channels=True); ch={k:c for q in f.parts for k,c in q.channels.items()}; o={}
    for k,c in ch.items():
        p=k.split('.'); o.setdefault(p[-2],{})[p[-1]]=np.asarray(c.pixels,'f4')
    r={}
    for k,d in o.items():
        if k=='Noisy Image': continue
        order=[x for x in ('R','G','B','A','X','Y','Z','W','V') if x in d]; r[k]=np.stack([d[x] for x in order],-1)
    if 'Mist' in r: r['Depth']=np.clip(r['Mist'],0,1)**2*MISTD
    return r
def lib_asset(name):
    with bpy.data.libraries.load(f'{D}ig/{name}.blend') as (a,b): b.objects=[n for n in a.objects if n=='ASSET']
    return b.objects[0]
def inst(o,loc,rot=(0,0,0),scale=1.,name=None):
    q=bpy.data.objects.new(name or o.name+'_i',o.data); link(q); q.location=loc; q.rotation_euler=rot; q.scale=(scale,)*3 if np.isscalar(scale) else scale; return q
def rays(camo,w,h):
    """unit view directions per pixel"""
    c=camo.data; tx=c.sensor_width/2/c.lens; ty=tx*h/w; x=(np.arange(w)+.5)/w*2-1; y=1-(np.arange(h)+.5)/h*2; X,Y=np.meshgrid(x*tx,y*ty); d=np.stack([X,Y,-np.ones_like(X)],-1); n=np.linalg.norm(d,axis=-1,keepdims=True); m=np.array(camo.matrix_world.to_3x3()); return (d/n)@m.T,(n[...,0])
