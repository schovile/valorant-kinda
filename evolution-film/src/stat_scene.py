# list the unique meshes a scene really sends to the renderer
import sys, importlib, collections
m=importlib.import_module(sys.argv[1]); r=m.build(320,180,1,sub=1); import bpy
r[2](0.0) if callable(r[2]) else None
dg=bpy.context.evaluated_depsgraph_get(); C=collections.Counter(); P={}
for i in dg.object_instances:
    o=i.object
    if o.type!='MESH': continue
    k=o.data.name; C[k]+=1; P.setdefault(k,(len(o.data.polygons),[ (x.name,x.type) for x in o.modifiers],[a.name for a in o.data.attributes if not a.name.startswith('.')],[mm.name for mm in o.data.materials if mm]))
for k,n in sorted(C.items(),key=lambda q:-P[q[0]][0])[:22]: print(P[k][0],'polys x',n,k,P[k][1][:3],P[k][2][:8],P[k][3][:3])
print('unique',len(C),'sum polys',sum(P[k][0] for k in C),'instances',sum(C.values()))
print('images',[(i.name,tuple(i.size)) for i in bpy.data.images])
