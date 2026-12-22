# venv (5.3): python look_asset.py out.png a.blend b.blend ...   quick turntable-free preview of generated assets
from cyc import *
import time
out,files=sys.argv[1],sys.argv[2:]; s=reset(480,480,6,3,4); world((.6,.7,.85),.8); sun((-.5,-.7,.7),4); c=cam((0,-3,1),(0,0,0),45); ims=[]
for f in files:
    t=time.time()
    with bpy.data.libraries.load(D+f) as (a,b): b.objects=[n for n in a.objects if n=='ASSET']
    o=b.objects[0]; link(o); o.location=(0,0,0); bpy.context.view_layer.update(); bb=np.array([o.matrix_world@V(q) for q in o.bound_box]); ctr=(bb.min(0)+bb.max(0))/2; L=(bb.max(0)-bb.min(0)); R=max(L)*1.45; c.location=V(ctr)+V((.35,-1,.38)).normalized()*R*1.1; c.rotation_euler=(V(ctr)-c.location).to_track_quat('-Z','Y').to_euler(); ims.append(tone(render(D+'dino/a.exr'),.8)); print(f,L.round(2),len(o.data.polygons),round(time.time()-t,1),'s',flush=True); bpy.data.objects.remove(o)
save(np.concatenate(ims,1),out)
