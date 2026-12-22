# venv311: python gen_asset.py module:Class seed out.blend [key=value ...]
import sys, time, os, logging
import bpy, gin, numpy as np
sys.argv, argv = [sys.argv[0]], sys.argv[1:]
from infinigen.core import init, surface
from infinigen.core.util import blender as butil
from infinigen.core.util.math import FixedSeed
import importlib, infinigen_examples
mod, cls = argv[0].split(':'); seed = int(argv[1]); out = argv[2]; kw = {k: float(v) for k, v in (a.split('=') for a in argv[3:])}
butil.clear_scene(); 
try:
    from pathlib import Path
    init.apply_gin_configs(config_folders=[Path(infinigen_examples.__file__).parent/'configs_nature'], configs=['base_nature.gin'], overrides=[], skip_unknown=True)
except Exception as e: print('gin:', type(e).__name__, str(e)[:200])
t = time.time()
with FixedSeed(seed):
    F = getattr(importlib.import_module(mod), cls)(seed)
    try: o = F.spawn_asset(0, **kw)
    except Exception as e:
        import traceback; traceback.print_exc(); raise SystemExit(1)
    try: F.finalize_assets([o])
    except Exception as e: print('finalize', e)
bpy.context.view_layer.update()
def walk(o):
    yield o
    for c in o.children: yield from walk(c)
n = 0
for q in walk(o):
    if q.type == 'MESH':
        for m in list(q.modifiers):
            try: butil.apply_modifiers(q)
            except Exception as e: print('mod', e)
            break
        n += len(q.data.polygons)
dg = bpy.context.evaluated_depsgraph_get(); inst = sum(1 for i in dg.object_instances if i.is_instance)
print(cls, 'type', o.type, 'polys', n, 'instances', inst, 'dims', tuple(round(x, 2) for x in o.dimensions), 'children', len(o.children_recursive), 'mats', [m.name for q in walk(o) if q.type == 'MESH' for m in q.data.materials][:6], round(time.time() - t, 1), 's')
o.name = 'ASSET'
bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out), compress=True)
