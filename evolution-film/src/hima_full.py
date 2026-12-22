# Full-resolution 00:40 UTC scan (closest to the Sentinel-2 overpass at 00:47): 1 km RGB disk + 0.5 km crop around the target
import numpy as np,time,sys
from hsd import *
t=time.time(); Q=40000.0
which=sys.argv[1]
if which=='gb':
    for b,n in ((2,'g'),(1,'b')):
        a,m=disk('20260702','0040',b,1,threads=2); np.save(f'hima/full_{n}.npy',(np.clip(a,0,1.6)*Q).astype('u2'))
else:
    a,m=disk('20260702','0040',3,1,threads=2)
    np.save('hima/full_r.npy',(np.clip(a.reshape(11000,2,11000,2).mean((1,3)),0,1.6)*Q).astype('u2'))
    np.save('hima/r05_crop.npy',(np.clip(a[9000:13400,9800:14200],0,1.6)*Q).astype('u2'))   # 0.5 km, rows/cols offset (9000,9800)
print(which,round(time.time()-t),'s',m)
