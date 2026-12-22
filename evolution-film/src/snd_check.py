import numpy as np,sys
from scipy.io import wavfile
sr,x=wavfile.read(sys.argv[1]); x=x/2**31
p=np.abs(x).max(1); w=sr//2; m=[p[i:i+w].max() for i in range(0,len(p)-w,w)]; print('peaks >.78 at (s):',[i/2 for i,v in enumerate(m) if v>.78]); print('stereo corr',np.corrcoef(x[::50].T)[0,1].round(2),'dc',x.mean(0).round(5),'nan',np.isnan(x).sum())
from scipy.signal import butter,sosfiltfilt
y=x.mean(1)[::2]; r=sr/2; B=((20,60),(60,120),(120,300),(300,1000),(1000,3000),(3000,9000)); q=[sosfiltfilt(butter(3,b,'band',fs=r,output='sos'),y) for b in B]
print('band dB        ',' '.join(f'{a}-{b}'.rjust(9) for a,b in B))
for a,b in ((0,10),(10,22),(23,30),(31,37),(38,51),(51,58),(58,64),(66,71),(71,79),(79,82),(85,90),(90,93),(94,104)):
    i,j=int(a*r),int(b*r); print(f'{a:3d}-{b:3d} s total {20*np.log10(np.sqrt((y[i:j]**2).mean())):.0f} |',' '.join(f'{20*np.log10(np.sqrt((v[i:j]**2).mean())+1e-9):9.0f}' for v in q))
