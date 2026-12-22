"""Put newly rendered true in-betweens into a finished shot without finishing all of it again:   python patch.py s09 [step step from-to ...]
Without steps: every step with a true half-step. With steps: those, computed again from their neighbours where there is no true one.
Only the frames between those steps change; the steps before them are run first so that the temporal clean-up has its history. The old file is kept as *_old.mkv."""
import sys,os,glob,time,subprocess as sp,numpy as np
from finish import D
W,H=1920,1080; name=sys.argv[1]; have=[int(os.path.basename(f)[:4]) for f in sorted(glob.glob(f'{D}out/{name}h/[0-9]*.exr'))]; want=sorted(int(q) for a in sys.argv[2:] for q in (range(int(a.split('-')[0]),int(a.split('-')[-1])+1))) or have; N=len(glob.glob(f'{D}out/{name}/[0-9]*.exr')); new={}; t0=time.time()
groups=[]
for q in want:
    if groups and q-groups[-1][-1]<=9: groups[-1].append(q)
    else: groups.append([q])
def compute(g):
    """the in-betweens of one group of steps, as 16 bit pictures by frame number"""
    a,b=max(g[0]-6,0),min(g[-1]+2,N); fr={(q-a)*2+1 for q in g}; print(name,'steps',g[0],'to',g[-1],':',len(g),'frames, from step',a,flush=True)
    if name in('s09','s08a','s08b','s07'): import dayfin,finish; q,over,ev=dayfin.shot(name,name); O=finish.play(name,a,b,q,over,ev=ev,frames=fr)
    elif name=='s06': import reef_finish; O=reef_finish.main(name,a,b,None,frames=fr)
    else: import nightfin; names,emit,al=nightfin.stage(name); O=nightfin.driver(name,a,b,names,emit,12.,None,frames=fr,alpha=al)
    return {a*2+i:(np.clip(v,0,1)*65535+.5).astype('<u2') for i,v in O.items()}
if len(groups)==1: new=compute(groups[0])
else:                                                                                 # groups do not depend on each other: two at a time
    import multiprocessing as mp
    with mp.get_context('fork').Pool(2,maxtasksperchild=1) as pool:
        for o in pool.imap_unordered(compute,groups): new.update(o)
print(len(new),'frames computed',round(time.time()-t0),'s',flush=True)
old=f'{D}out/{name}.mkv'; tmp=f'{D}out/{name}_new.mkv'; r=sp.Popen(['ffmpeg','-v','error','-i',old,'-fps_mode','passthrough','-pix_fmt','rgb48le','-f','rawvideo','-'],stdout=sp.PIPE)
from earth import writer
w=writer(tmp); n=0; d=[]
while True:
    b=r.stdout.read(W*H*6)
    if len(b)<W*H*6: break
    if n in new: v=new[n]; d.append((n,round(float(np.abs(v[::4,::4].astype('f4')-np.frombuffer(b,'<u2').reshape(H,W,3)[::4,::4]).mean()/257),2))); b=v.tobytes()
    w.stdin.write(b); n+=1
w.stdin.close(); w.wait(); r.wait(); assert len(d)==len(new),(len(d),len(new)); k=f'{D}out/{name}_old.mkv'
if os.path.exists(k): os.remove(old)
else: os.rename(old,k)
os.rename(tmp,old); print('frames in file',n,'| replaced (frame, mean change of 255):',d); print('PATCHED',flush=True)
