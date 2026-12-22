"""Assemble the film: transitions, vignette, grain, credits, encode.
python edit.py OUT.mkv|OUT.mp4 [names,comma] [first last] [crf]"""
import numpy as np, sys, os, subprocess as sp, threading, queue, math, time
from numba import njit, prange
from edl import *
D=os.path.dirname(os.path.abspath(__file__))+'/'; W,H=1920,1080; NB=W*H*6
class Src:
    """sequential decoder with read-ahead"""
    def __init__(s,parts,skip=0):
        s.q=queue.Queue(4); s.p=parts; s.skip=skip; s.stop=False; threading.Thread(target=s.run,daemon=True).start()
    def run(s):
        k=s.skip
        for f,a,b in s.p:
            n=b-a
            if k>=n: k-=n; continue
            a0=a+k; p=sp.Popen(['ffmpeg','-v','error','-threads','2','-ss',f'{max(a0-.25,0)/24:.6f}','-i',D+'out/'+f,'-frames:v',str(b-a0),'-f','rawvideo','-pix_fmt','rgb48le','-'],stdout=sp.PIPE,bufsize=NB)
            for _ in range(b-a0):
                d=p.stdout.read(NB)
                if len(d)<NB: print('short read',f,flush=True); s.q.put(None); return
                s.q.put(np.frombuffer(d,'<u2').reshape(H,W,3))
                if s.stop: p.kill(); return
            p.stdout.close(); p.wait(); k=0
        s.q.put(None)
    def get(s):
        x=s.q.get()
        if x is None: raise EOFError
        return x
@njit(parallel=True,fastmath=True)
def mixf(a,b,w,o):
    k=1/65535.
    for y in prange(a.shape[0]):
        for x in range(a.shape[1]):
            for c in range(3):
                # dissolve in roughly linear light, so highlights carry over like on film
                p,q=a[y,x,c]*k,b[y,x,c]*k; o[y,x,c]=math.sqrt(p*p*(1-w)+q*q*w)
@njit(parallel=True,fastmath=True)
def tof(a,o,g):
    for y in prange(a.shape[0]):
        for x in range(a.shape[1]):
            for c in range(3): o[y,x,c]=a[y,x,c]/65535.*g
@njit(parallel=True,fastmath=True)
def finish(o,N,oy,ox,vig,gr,out):
    h,w,_=o.shape; n,m=N.shape[:2]
    for y in prange(h):
        v=(y/h-.5)
        for x in range(w):
            u=(x/w-.5); r=(u*u*1.15+v*v*.85)*2; f=1-vig*r*r*1.6; l=.3*o[y,x,0]+.6*o[y,x,1]+.1*o[y,x,2]; l=min(max(l,0.),1.); g=gr*(.35+2.6*l*(1-l)); g0=N[(y+oy)%n,(x+ox)%m,0]; yy=(y+oy+331)%n; xx=(x+ox+173)%m
            for c in range(3): q=o[y,x,c]*f+g*(.75*g0+.45*N[yy,xx,c]); out[y,x,c]=min(max(q,0.),1.)*65535.+.5
@njit(parallel=True,fastmath=True)
def zoomv(a,o,z,al,li,amt):
    """zoom into a, cloud on top"""
    h,w,_=a.shape; ih,iw=al.shape
    for y in prange(h):
        for x in range(w):
            sx=(x-w/2)/z+w/2; sy=(y-h/2)/z+h/2; i=min(max(int(sx),0),w-2); j=min(max(int(sy),0),h-2); fx,fy=sx-i,sy-j; u=min((x+.5)*iw/w-.5,iw-1.001); v=min((y+.5)*ih/h-.5,ih-1.001); u=max(u,0.); v=max(v,0.); p,q=int(u),int(v); gx,gy=u-p,v-q
            A=((al[q,p]*(1-gx)+al[q,p+1]*gx)*(1-gy)+(al[q+1,p]*(1-gx)+al[q+1,p+1]*gx)*gy)*amt; L=(li[q,p]*(1-gx)+li[q,p+1]*gx)*(1-gy)+(li[q+1,p]*(1-gx)+li[q+1,p+1]*gx)*gy
            for c in range(3):
                b=((a[j,i,c]*(1-fx)+a[j,i+1,c]*fx)*(1-fy)+(a[j+1,i,c]*(1-fx)+a[j+1,i+1,c]*fx)*fy)/65535.; t=(.885,.925,.965)[c]*L; t=t/(1+max(t-.9,0.)*1.2); o[y,x,c]=math.sqrt(b*b*(1-A)+t*t*A)
def credits_plate():
    from PIL import Image, ImageDraw, ImageFont
    im=Image.new('RGB',(W,H)); d=ImageDraw.Draw(im); F=lambda s:ImageFont.truetype(next(p for p in (os.path.join(os.path.dirname(os.path.abspath(__file__)),'fonts/Figtree-Regular.ttf'),'/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf','/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf') if os.path.exists(p)),s)
    L=['Earth: Himawari-9 (JMA/NOAA open data) \u00b7 contains modified Copernicus Sentinel data 2026','Milky Way: ESA/Gaia/DPAC star counts','Animal scans: Google Scanned Objects (CC BY 4.0), re-rigged and re-shaded','Human base mesh: MakeHuman (CC0) \u00b7 plants and rocks: Infinigen (BSD-3)','Rendered with Blender Cycles and custom renderers']
    for i,l in enumerate(L): f=F(26); w=d.textlength(l,font=f); d.text(((W-w)/2,H/2-110+i*46),l,font=f,fill=(172,168,160))
    return np.asarray(im).astype('u2')*257
sm=lambda a,b,x:(lambda t:t*t*(3-2*t))(min(max((x-a)/(b-a),0),1))
def main(out,names=None,first=0,last=None,crf=14,cred=True):
    T,n=timeline(names); full=names is None; tot=n+(CREDITS if full and cred else 0); last=min(last or tot,tot); rng=np.random.default_rng(1); from scipy.ndimage import gaussian_filter as gf
    N=rng.normal(0,1,(1301,2111,3)).astype('f4'); N=np.stack([gf(N[...,c],.62,mode='wrap') for c in range(3)],-1); N/=N.std(); veil=None
    enc=['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb48le','-s',f'{W}x{H}','-r','24','-i','-','-vf','scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int','-pix_fmt','yuv420p10le' if out.endswith('.mkv') else 'yuv420p','-c:v','libx264','-preset','medium' if out.endswith('.mkv') else 'slow','-crf',str(crf),'-tune','film','-x264-params','aq-mode=3:colorprim=bt709:transfer=bt709:colormatrix=bt709','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',out]; ff=sp.Popen(enc,stdin=sp.PIPE); src={}; o=np.empty((H,W,3),'f4'); u16=np.empty((H,W,3),'u2'); t0=time.time(); cr=None; prev=None
    def grab(q,f):
        k=q['name']
        if k not in src: src[k]=[Src(q['parts'],f-q['start']),f]
        assert src[k][1]==f,(k,src[k][1],f); src[k][1]+=1; return src[k][0].get()
    for f in range(first,last):
        act=[q for q in T if q['start']<=f<q['start']+q['len']]; g=1.; vig,gr=.10,.0105
        if not act:                                                        # gap or credits
            p=[q for q in T if q['start']+q['len']<=f][-1]; e=f-p['start']-p['len']
            if p['trans']=='flash': w=(1. if e<9 else 1-sm(9,30,e)); o[:]=np.array([1.,.985,.955],'f4')*w**1.6
            elif p['trans']=='end': cr=credits_plate() if cr is None else cr; tof(cr,o,sm(4,24,e)*sm(CREDITS-2,CREDITS-22,e))
            else: o[:]=0
        elif len(act)==1:
            q=act[0]; a=grab(q,f); e=f-q['start']; r=q['len']-1-e; u=None
            if q['trans']=='veil' and r<30: u=-(r+1)/24.; z=1+.55*(1-(r+1)/31.)**2.2
            i=T.index(q)
            if i and T[i-1]['trans']=='veil' and e<30: u=e/24.; z=1.
            if u is not None:
                from veil import Veil
                veil=veil or Veil(); l,al=veil.at(u); zoomv(a,o,z,al[...,0].astype('f4'),l[...,0].astype('f4'),sm(-1.25,-.95,u) if u<0 else sm(1.22,.85,u))
            else:
                g=sm(-1,26,e) if i==0 else 1.
                if i and (T[i-1]['trans']=='black' or q['name']=='s09'): g*=sm(-2,22,e)
                if q['trans']=='black': g*=sm(-1,20,r)
                if q['trans']=='end' and full: g*=sm(-1,40,r)
                if q['trans']=='end' and not full: g*=sm(-1,18,r)
                tof(a,o,g)
        else:
            a,b=grab(act[0],f),grab(act[1],f); d=act[0]['d']; e=f-act[1]['start']; mixf(a,b,sm(0,1,(e+1)/(d+1)),o)
        for k in [k for k in src if not any(k==q['name'] for q in act)]:
            if f>=next(q['start']+q['len'] for q in T if q['name']==k): del src[k]
        finish(o,N,int(rng.integers(1301)),int(rng.integers(2111)),vig,gr,u16); ff.stdin.write(u16.tobytes())
        if f%48==0: print(f,'/',last,[q['name'] for q in act],round((time.time()-t0)/(f-first+1),3),'s/frame',flush=True)
    ff.stdin.close(); ff.wait(); print('DONE',last-first,'frames',flush=True)
if __name__=='__main__':
    a=sys.argv; main(a[1],a[2].split(',') if len(a)>2 and a[2] not in('-','all') else None,int(a[3]) if len(a)>3 else 0,int(a[4]) if len(a)>4 and int(a[4])>0 else None,int(a[5]) if len(a)>5 else 14)
