# python lite.py in.blend out.blend target_polys   make a lighter copy of an asset
import bpy, sys, time
i,o,n=sys.argv[1],sys.argv[2],int(sys.argv[3]); t=time.time(); bpy.ops.wm.read_factory_settings(use_empty=True)
with bpy.data.libraries.load(i) as (a,b): b.objects=['ASSET']
x=bpy.data.objects['ASSET']; bpy.context.scene.collection.objects.link(x); k=len(x.data.polygons)
if k>n:
    m=x.modifiers.new('d','DECIMATE'); m.ratio=n/max(k,1)/ (2 if len(x.data.polygons[0].vertices)==4 else 1); dg=bpy.context.evaluated_depsgraph_get(); me=bpy.data.meshes.new_from_object(x.evaluated_get(dg)); x.modifiers.clear(); x.data=me
    for p in me.polygons: p.use_smooth=True
bpy.data.libraries.write(o,{x},compress=False); print(i,k,'->',len(x.data.polygons),round(time.time()-t,1),'s')
