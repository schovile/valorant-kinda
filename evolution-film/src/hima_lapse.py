# 20-minute steps, 18:50 -> 00:50 UTC, box-averaged to 2750 px disks (float16 RGB reflectance)
import numpy as np,time,os,sys
from hsd import *
slots=[]
for k in range(19):
    m=18*60+50+20*k; d='20260701' if m<1440 else '20260702'; m%=1440
    slots.append((d,f'{m//60:02d}{m%60:02d}'))
for d,h in slots[::-1]:
    f=f'hima/lapse_{d}_{h}.npy'
    if os.path.exists(f): continue
    t=time.time()
    try:
        ch=[disk(d,h,b,8 if b==3 else 4,threads=3)[0] for b in (3,2,1)]
        np.save(f+'.tmp.npy',np.stack(ch,-1).astype('f2')); os.rename(f+'.tmp.npy',f); print(d,h,'ok',round(time.time()-t),'s',flush=True)
    except Exception as e: print(d,h,'FAILED',repr(e)[:120],flush=True)
print('DONE',flush=True)
