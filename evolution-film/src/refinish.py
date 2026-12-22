"""Finish a whole night shot again from its renders, in two halves side by side:   python refinish.py s11
The second half starts five steps early, so that the temporal clean-up has its history. The old file is kept as *_before.mkv."""
import sys,os,glob,time,numpy as np,multiprocessing as mp
from finish import D
name=sys.argv[1]; fps=12.; W=5; N=len(glob.glob(f'{D}out/{name}/[0-9]*.exr')); t0=time.time()
def half(a):
    """true frames s0 to s1-1 and what lies between them (the last half: with the very last frame) as 16 bit pictures by frame number"""
    import nightfin
    s0,s1=a; first,last=max(s0-W,0),s1+1; want={(n-first)*2+q for n in range(s0,s1) for q in (0,1)}|({(s1-first)*2} if s1==N-1 else set())
    names,emit,al=nightfin.stage(name); O=nightfin.driver(name,first,last,names,emit,fps,None,frames=want,alpha=al); return {first*2+i:(np.clip(v,0,1)*65535+.5).astype('<u2') for i,v in O.items()}
if __name__=='__main__':
    from earth import writer
    m=(N-1+W)//2+1; F={}
    with mp.get_context('fork').Pool(2,maxtasksperchild=1) as pool:
        for o in pool.imap_unordered(half,[(0,m),(m,N-1)]): F.update(o); print(len(F),'frames after',round(time.time()-t0),'s',flush=True)
    assert sorted(F)==list(range(2*N-1)),'frames missing'; new=f'{D}out/{name}_new.mkv'; w=writer(new)
    for i in range(2*N-1): w.stdin.write(F.pop(i).tobytes())
    w.stdin.close(); w.wait(); os.replace(f'{D}out/{name}.mkv',f'{D}out/{name}_before.mkv'); os.replace(new,f'{D}out/{name}.mkv'); print('REFINISHED',2*N-1,'frames',round(time.time()-t0),'s',flush=True)
