"""Shot 4: floating specks used to switch off in one frame when they came too close to the lens (blur wider than 65 px) or left the box they
live in. Here they fade instead. Works on finished frames: the old layer of dust is taken out of the linear light and the new one put in.
python dustfix.py IN.mkv FIRST_K OUT.mkv [from to]     FIRST_K = frame of the shot at which IN starts"""
import numpy as np, math, sys, subprocess as sp
import cells_b as M
from cells_b import camera,basis,L,FPS
from dive import splats
from sea import tone
W,H=1920,1080; u=np.random.default_rng(2); DUST=u.uniform(0,1,(2600,3)); DS=u.lognormal(0,.6,2600); sm=lambda a,b,x:(lambda q:q*q*(3-2*q))(np.clip((x-a)/(b-a),0,1))
def layers(t):
    """(old layer, new layer) of dust in linear light"""
    pos,look,fv,fo,ap=camera(t); X,Y,Z=basis(look); f_=W/2/math.tan(math.radians(fv)/2); box=11.; ds=DS
    drift=np.stack([.10*np.sin(.35*t+ds*5),.05*t+.06*np.sin(.5*t+ds*9),.10*np.cos(.3*t+ds*7)],-1); q=((DUST*box+drift-pos)%box)-box/2; z=q@Z; g=z>.5; q=q[g]; z=z[g]; s_=ds[g]
    sx,sy=W/2+(q@X)/z*f_,H/2-(q@Y)/z*f_; r0=.0062*s_/z*f_; coc=np.abs(1/z-1/fo)*ap*f_; r=np.sqrt(r0**2+coc**2+.36)+.3; e=np.clip((box/2-z)/3,0,1)*np.exp(-.12*z)*((r0**2+.15)/(r*r)); mu=(q@L)/np.linalg.norm(q,axis=1); e=e*(.35+1.6*np.clip(mu,0,1)**3)
    vis=(sx>-r)&(sx<W+r)&(sy>-r)&(sy<H+r); old=vis&(r<H*.06); fade=(1-sm(H*.026,H*.058,r))*sm(0,1.5,box/2-np.abs(q).max(1)); ch=np.abs(fade-1)>1e-4
    a=np.zeros((H,W,3),'f4'); b=np.zeros((H,W,3),'f4'); i=old&ch; splats(a,sx[i],sy[i],r[i],e[i]*.50,e[i]*.62,e[i]*.60,.5); e=e*fade; splats(b,sx[i],sy[i],r[i],e[i]*.50,e[i]*.62,e[i]*.60,.5)
    k=old&~ch; c=np.zeros((H,W,3),'f4'); splats(c,sx[k],sy[k],r[k],e[k]*.50,e[k]*.62,e[k]*.60,.5); return a+c,b+c
_x=np.concatenate([np.linspace(0,.02,4000,endpoint=False),np.linspace(.02,1,6000,endpoint=False),np.geomspace(1,400,6000)]).astype('f8')
_a=np.clip(_x*(2.51*_x+.03)/(_x*(2.43*_x+.59)+.14),0,1); _t=np.where(_a<=.0031308,_a*12.92,1.055*np.maximum(_a,1e-9)**(1/2.4)-.055); _n=int(np.argmax(_t>=1-1e-7)) or len(_t)
def lin(v):
    """inverse of sea.tone: first the curve, then the desaturation of bright colours (fixed point)"""
    y=np.interp(v,_t[:_n],_x[:_n]).astype('f4'); w3=np.array([.25,.60,.15],'f4'); l=(y@w3)[...,None]           # tone keeps the luminance: x' = l+(x-l)*s, so l(x') = l(x)
    s=1.04-.62*(1-np.exp(-np.maximum(l-.35,0)*.55)); return l+(y-l)/s
def fix(v,t):
    """v: picture 0..1"""
    a,b=layers(t); d=np.abs(a-b).max(-1)>2e-5
    if not d.any(): return v,0
    ys,xs=np.where(d); y0,y1,x0,x1=ys.min(),ys.max()+1,xs.min(),xs.max()+1; p=v[y0:y1,x0:x1]; o=lin(p); a=a[y0:y1,x0:x1]; b=b[y0:y1,x0:x1]; h=np.exp(-3*o.max(-1,keepdims=True))
    for _ in range(6): h=np.exp(-3*np.maximum(o-a*h,0).max(-1,keepdims=True))
    n=np.maximum(o+(b-a)*h,0); r=v.copy(); m=d[y0:y1,x0:x1][...,None]; r[y0:y1,x0:x1]=np.where(m,p+(tone(n)-tone(o)),p); return np.clip(r,0,1),int(d.sum())
def read(f,a,n):
    r=sp.Popen(['ffmpeg','-v','error','-ss',f'{max(a-.5,0)/FPS:.5f}','-i',f,'-frames:v',str(n),'-fps_mode','passthrough','-pix_fmt','rgb48le','-f','rawvideo','-'],stdout=sp.PIPE); N=W*H*6
    while True:
        b=r.stdout.read(N)
        if len(b)<N: break
        yield (np.frombuffer(b,'<u2').reshape(H,W,3)/65535).astype('f4')
    r.wait()
if __name__=='__main__':
    from earth import writer
    f,k0,out=sys.argv[1],int(sys.argv[2]),sys.argv[3]; a,b=(int(sys.argv[4]),int(sys.argv[5])) if len(sys.argv)>5 else (0,100000); ff=writer(out); n=0
    for v in read(f,a,b-a):
        r,c=fix(v,(k0+a+n)/FPS); ff.stdin.write((r*65535+.5).astype('<u2').tobytes()); n+=1
        if n%20==0: print(k0+a+n,c,flush=True)
    ff.stdin.close(); ff.wait(); print('DONE',n,'frames',flush=True)
