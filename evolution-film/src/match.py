# colour-match Sentinel-2 (surface reflectance) to Himawari (top of atmosphere) on common 4 km cells
import numpy as np,math
from earth import *
m=np.load('s2/m100.npy').astype('f4'); L=np.load('hima/lapse_20260702_0050.npy').astype('f4')
n=40; h,w=m.shape[0]//n*n,m.shape[1]//n*n
ok=(m[:h,:w,2]>0).reshape(h//n,n,w//n,n).mean((1,3)); s=m[:h,:w].reshape(h//n,n,w//n,n,3).mean((1,3))
# inverse mapping: walk a lat/lon grid
lat=np.radians(np.linspace(-4.6,-.2,900)); lon=np.radians(np.linspace(143.7,146.9,700))
import numba
@numba.njit
def pairs(lat,lon,s,ok,L):
    o=[]
    for la in lat[::3]:
        for lo in lon[::3]:
            E,N=utm55s(la,lo); x=(E-130000)/4000; y=(9980000-N)/4000
            if 0<x<s.shape[1]-1 and 0<y<s.shape[0]-1 and ok[int(y),int(x)]>.999:
                gx,gy,v=geos_px(la,lo,1.0); a=L[int(gy/4+.5),int(gx/4+.5)]; b=s[int(y),int(x)]
                o.append((a[0],a[1],a[2],b[0],b[1],b[2]))
    return o
p=np.array(pairs(lat,lon,s,ok,L)); print(p.shape)
for c in range(3):
    x,y=p[:,3+c],p[:,c]
    # robust: match quantiles, insensitive to the few minutes of cloud drift
    q=np.linspace(.05,.97,40); a=np.polyfit(np.quantile(x,q),np.quantile(y,q),1); print('RGB'[c],'gain %.3e bias %.4f'%tuple(a),'corr %.2f'%np.corrcoef(x,y)[0,1],'ocean TOA %.3f'%np.quantile(y,.05))
