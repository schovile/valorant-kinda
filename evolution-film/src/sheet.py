# python sheet.py in.mkv out.png cols width t0,t1,...|every=SECONDS   fast contact sheet by seeking (intra-only files)
import sys, subprocess, numpy as np, concurrent.futures as cf
from PIL import Image
f,out,cols,w,ts=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]
if ts.startswith('every='):
    n=int(subprocess.run(['ffprobe','-v','error','-count_packets','-select_streams','v','-show_entries','stream=nb_read_packets','-of','csv=p=0',f],capture_output=True,text=True).stdout.strip().strip(',')); s=float(ts[6:]); T=list(np.arange(0,(n-1)/24,s))
else: T=[float(x) for x in ts.split(',')]
h=w*9//16
def g(t):
    r=subprocess.run(['ffmpeg','-v','error','-threads','1','-ss',f'{t:.4f}','-i',f,'-frames:v','1','-vf',f'scale={w}:{h}:flags=area','-f','rawvideo','-pix_fmt','rgb24','-'],capture_output=True).stdout
    return np.frombuffer(r,'u1').reshape(h,w,3) if len(r)==w*h*3 else np.zeros((h,w,3),'u1')
with cf.ThreadPoolExecutor(4) as p: I=list(p.map(g,T))
while len(I)%cols: I.append(I[0]*0)
Image.fromarray(np.concatenate([np.concatenate(I[i:i+cols],1) for i in range(0,len(I),cols)])).save(out); print(len(T),'frames')
