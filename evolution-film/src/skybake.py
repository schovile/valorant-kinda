# bake Blender's multiple-scattering atmosphere to a lat-long HDR (no sun disc) : python skybake.py elevation out.npy [aerosol]
import bpy,sys,math,numpy as np,os
el=float(sys.argv[1]); out=sys.argv[2]; aer=float(sys.argv[3]) if len(sys.argv)>3 else 1.0
bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene
sc.render.engine='CYCLES'; sc.cycles.samples=1; sc.cycles.use_denoising=False; sc.cycles.pixel_filter_type='BOX'
w=bpy.data.worlds.new('w'); sc.world=w; nt=w.node_tree or (setattr(w,'use_nodes',True) or w.node_tree)
bg=nt.nodes.get('Background') or nt.nodes.new('ShaderNodeBackground'); o=nt.nodes.get('World Output') or nt.nodes.new('ShaderNodeOutputWorld')
sky=nt.nodes.new('ShaderNodeTexSky'); sky.sky_type='MULTIPLE_SCATTERING'; sky.sun_disc=False; sky.sun_elevation=math.radians(el); sky.sun_rotation=0; sky.altitude=10
for k,v in (('aerosol_density',aer),('dust_density',aer),('ozone_density',1.6)):
    if hasattr(sky,k): setattr(sky,k,v)
nt.links.new(sky.outputs[0],bg.inputs[0]); bg.inputs[1].default_value=1; nt.links.new(bg.outputs[0],o.inputs[0])
c=bpy.data.cameras.new('c'); c.type='PANO'
c.panorama_type='EQUIRECTANGULAR' if hasattr(c,'panorama_type') else None
co=bpy.data.objects.new('c',c); co.rotation_euler=(math.pi/2,0,0); sc.collection.objects.link(co); sc.camera=co
sc.render.resolution_x=1024; sc.render.resolution_y=512; sc.view_settings.view_transform='Raw'
sc.render.image_settings.file_format='OPEN_EXR'; f=os.path.abspath(out.replace('.npy','.exr')); sc.render.filepath=f; bpy.ops.render.render(write_still=True)
im=bpy.data.images.load(f); a=np.array(im.pixels[:],'f4').reshape(512,1024,4)[::-1,:,:3]
np.save(out,a); el_=np.arccos(np.linspace(1,-1,2)); th=(np.arange(512)+.5)/512*np.pi; up=th<np.pi/2
E=(a[up]*(np.cos(th[up])*np.sin(th[up]))[:,None,None]).sum((0,1))*(np.pi/512)*(2*np.pi/1024); print('sky irradiance',E,'zenith',a[2,0],'horizon',a[254,0],a[254,512])
