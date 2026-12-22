"""Which 12 fps steps move too far for computed in-betweens?   python halflist.py s10 15  -> out/s10/half.txt"""
import sys,glob,numpy as np
from finish import read,flows,D
n,lim=sys.argv[1],float(sys.argv[2])
if n=='s07': from dayfin import water_read as read   # depth behind the see-through water surface is unusable
r=[]; fs=sorted(glob.glob(f'{D}out/{n}/[0-9]*.exr'))
for f in fs[:-1]:
    L,j=read(f); fl=flows(L,j)[1]; m=np.hypot(fl[...,0],fl[...,1]); k=int(f[-8:-4])
    if np.percentile(m,99)>lim: r.append(k)
open(f'{D}out/{n}/half.txt','w').write(' '.join(map(str,r))); print(n,len(r),'of',len(fs)-1,'steps need a true in-between:',r)
