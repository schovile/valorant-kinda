"""Finishing of the daylight land shots (s07 walking fish, s08a herd, s08b T. rex).   python dayfin.py go s07 0 62 | still s07 out.png 10,60"""
import sys, os, json, math, threading, numpy as np
from finish import *
from finish import dirs, sunpx, Motes, Breath
from forest_np import haze, godrays
from dive import splats
from scipy.ndimage import map_coordinates
import oidn
D=os.path.dirname(os.path.abspath(__file__))+'/'; LK=threading.Lock(); sm=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((np.asarray(x,float)-a)/(b-a),0,1)); n_=lambda v:np.array(v,float)/np.linalg.norm(v)
FISH_SUN=n_([.50,.80,.27]); from shots_np import REX_SUN,HERD_SUN,HERD_BASE,HERD_GLOW
from scipy.ndimage import median_filter, uniform_filter, maximum_filter, minimum_filter
import finish as _F, warp as _W
_read0=_F.read
def water_read(path):
    """depth behind a see-through water surface is unusable: take it from the plane z=0 there"""
    L,j=_read0(path); d,o=dirs(j); z=L['Depth'][...,0]; oz=np.array(j['mw'])[2,3]; dz=d[...,2]; tp=np.where(dz<-1e-4,oz/np.maximum(-dz,1e-4),1e4); bad=(z<.30)|(z>tp*1.03); zc=np.where(bad,tp,z); med=median_filter(zc,7); wat=uniform_filter(bad.astype('f4'),9)>.12; an=(np.abs(L['mvp'][...,:3]).max(-1)>1e-5)&~bad; rel=np.abs(zc-med)/med; q=np.where(wat&~an,np.where(np.abs(med-tp)<.12*tp,tp,med),np.where((rel>.10)&(uniform_filter((rel>.10).astype('f4'),5)<.35),med,zc)); q=np.minimum(q,MISTD); L['Depth']=q[...,None].astype('f4'); L['Mist']=np.sqrt(q/MISTD)[...,None].astype('f4'); return L,j
def pond_fields(L,j,close=11,med=5):
    """warp.fields for the pond: specks of wrong depth in the still water go, and every soft edge belongs to its surface over the full width of the blur"""
    fo,ap=j['fo'],j['ap']; z=np.minimum(np.ascontiguousarray(L['Depth'][...,0],'f4'),2000.); h,w=z.shape; f=w/2/(j['sensor']/2/j['lens']); an=sum(np.abs(L[k][...,:3]).max(-1) for k in ('mvp','mvn') if k in L)>1e-5
    c=minimum_filter(maximum_filter(np.where(an,2000.,z),close),close); z=np.where(~an&(c>z*1.08)&(c<1999.),c,z).astype('f4')
    R=_W._reach(z,np.clip(np.abs(1/np.maximum(z,.02)-1/fo)*ap*f*.8+4.,2.,32.).astype('f4')); zz,ix=_W._spread(z,R,_W._levels(float(R.max()))); s=median_filter(zz,med); bad=np.abs(s-zz)>.05*s; r=med//2
    for y,x in zip(*np.where(bad)): y0,x0=max(y-r,0),max(x-r,0); q=np.abs(zz[y0:y+r+1,x0:x+r+1]-s[y,x]); a,b=np.unravel_index(q.argmin(),q.shape); ix[y,x]=ix[y0+a,x0+b]
    zz=np.where(bad,s,zz).astype('f4'); d,o=dirs(j); p=o+d*zz[...,None]; Y,X=np.mgrid[0:h,0:w].astype('f8'); r=[]
    for a,m,l in (('mvp','mwp','lensp'),('mvn','mwn','lensn')):
        x,y=_W.project(p+(L[a][...,:3].reshape(-1,3)[ix.ravel()].reshape(h,w,3) if a in L else 0),j[m],j[l],j); r.append(np.ascontiguousarray(np.stack([x-X,y-Y],-1),'f4'))
    return zz,r[0],r[1]
def pond_calm(L,j):
    """still, blurred ground of the bank and the surroundings of the animal (see finish.CALM)"""
    z=L['Depth'][...,0]; h,w=z.shape; d,o=dirs(j); up_=uniform_filter((o+d*z[...,None])[...,2],7); R=np.abs(1/np.maximum(z,.02)-1/j['fo'])*j['ap']*w/2/(j['sensor']/2/j['lens'])*.5
    an=sum(np.abs(L[k][...,:3]).max(-1) for k in ('mvp','mvn') if k in L)>1e-5; live=np.clip(uniform_filter(maximum_filter(an.astype('f4'),49),15),0,1); still=uniform_filter(sm(.0015,.006,up_)*sm(2.,4.,R),9)*(1-live); return still.astype('f4'),live.astype('f4')
def clean_depth(L):
    with LK: m=oidn.denoise(np.repeat(np.clip(L['Mist'],0,1),3,-1),L.get('Denoising Albedo'),L.get('Denoising Normal'),hdr=False)[...,0]
    L['Depth']=(np.clip(m,0,1)**2*MISTD)[...,None].astype('f4'); return L['Depth'][...,0]
def foliage(x,k=.42):
    """real leaves are duller and yellower than rendered ones"""
    r,g,b=x[...,0],x[...,1],x[...,2]; m=(np.clip((g-np.maximum(r,b))/(g+1e-5)*3.2,0,1)*k)[...,None]; l=(x@np.array([.25,.6,.15],'f4'))[...,None]; return x*(1-m)+m*l*np.array([1.10,1.03,.62],'f4')
def grade_(SUN,cz,dens,hs,clear,glow,base,zg,gg,gt):
    def f(L,j):
        z=clean_depth(L); rgb=foliage(L['Combined'][...,:3]); d,o=dirs(j); q,T,c=haze(rgb,z,d,SUN,cz,dens=dens,hs=hs,clear=clear,**({} if glow is None else dict(glow=glow,base=base))); s=sunpx(j,SUN)
        if s is None: return q.astype('f4')
        g=godrays(q,np.clip((z-zg)/60,0,1)*np.clip(d@SUN,0,1)**2,*s,gain=1.0); return (q+g[...,None]*np.array([1.4,.98,.55])*gg*(1-gt*T[...,None])).astype('f4')
    return f
def track(name,key):
    """key of all frame records as a function of time"""
    fs=sorted(glob.glob(f'{D}out/{name}/[0-9]*.json')); J=[json.load(open(f)) for f in fs]; t=np.array([q['t'] for q in J]); A=np.array([np.array(q[key],float) for q in J]); return lambda x:(lambda u:(lambda i:A[i]*(1-(u-i))+A[min(i+1,len(A)-1)]*(u-i))(int(u)))(float(np.clip(np.interp(x,t,np.arange(len(t))),0,len(t)-1)))
class Drips:
    """water running off the animal: beads that let go, stretch and fall back"""
    def __init__(s,tr,T,seed=3):
        r=np.random.default_rng(seed); s.e=[]
        n=tr(0.).shape[0]
        for i in range(n):
            t=r.uniform(-.4,.2)
            while t<T: k=.15+2.6*math.exp(-max(t-.9,0)/.9)*(t>.25)+(.4 if t<.25 else 0); t+=r.exponential(1/k); s.e.append((t,i,r.normal(0,.010,3),r.normal(0,.05,3),r.uniform(.0008,.0019),.30*r.uniform(.3,1.4)))
        s.tr=tr
    def draw(s,o,z,j,col,floor):
        t=j['t']; M=np.array(j['mw']); w,h=j['w'],j['h']; f=w/2/(j['sensor']/2/j['lens']); X=[];Y=[];R=[];E=[]
        for t0,i,dp,v,r,b in s.e:
            a=t-t0
            if a<-.12 or a>.45: continue
            p0=s.tr(t0)[i]+dp*np.array([1,1,.1])
            for q in np.linspace(-.007,.007,28):
                aa=max(a+q,0) if a>0 else 0; p=(p0+v*aa+np.array([0,0,-4.9*aa*aa])) if a>0 else s.tr(t)[i]+dp*np.array([1,1,.1])+np.array([0,0,-.004*(1+a/.12)])
                if p[2]<floor(p[0]): break
                c=(p-M[:3,3])@M[:3,:3]; d=-c[2]; x,y=w/2+c[0]/d*f,h/2-c[1]/d*f
                if d<.1 or not(1<x<w-2 and 1<y<h-2) or z[int(y),int(x)]<np.linalg.norm(c)-.03: continue
                X.append(x);Y.append(y);R.append(max(r/d*f,.75));E.append(b*min(1,(r/d*f/.75)**2)*(.05 if a<=0 else .15)*7/28)
        if X: X,Y,R,E=(np.array(q,'f8') for q in (X,Y,R,E)); splats(o,X,Y,R+.35,E*col[0],E*col[1],E*col[2],.7)
def shot(name,src=None):
    """grade, particle overlay, exposure, first/last"""
    src=src or name
    if name=='s07': _F.read=water_read; _W.fields=pond_fields; _F.CALM=pond_calm
    if name=='s07':
        gb=grade_(FISH_SUN,.2,.030,9.,6.,HERD_GLOW,HERD_BASE,40,.40,.7)
        def g(L,j):
            c=L['Combined'].copy(); e=np.maximum(c[...,1]-1.02*c[...,0],0)*(L['Depth'][...,0]<8); c[...,1]-=.6*e; c[...,0]+=.15*e; return gb(dict(L,Combined=c),j)      # the water plants at the rock: olive instead of bright green
        dr=Drips(track(src,'drip'),5.2); mo=Motes(700,(5,5,1.6),5,.0011,.05); fl=lambda x:-.17*(x-.1) if x>.1 else 0.
        fl=lambda x:0. if x>.05 else .05*(.05-x)
        def over(o,z,j): dr.draw(o,z,j,np.array([1.6,1.35,1.0]),fl); mo.draw(o,z,j,FISH_SUN,np.array([1.3,.95,.6]),1.2,gain=.30)
        return g,over,.85
    if name=='s09':
        import blizzard as B
        def g(L,j): z=clean_depth(L); d,o=dirs(j); return B.fog(L['Combined'][...,:3],z,d,j).astype('f4')
        fl=B.Flakes(); return g,(lambda o,z,j:B.weather(o,z,j,fl)),.86
    if name=='s08a':
        g=grade_(HERD_SUN,1.3,.027,11.,14.,HERD_GLOW,HERD_BASE,60,.45,.7); mo=Motes(1500,(18,18,7),6,.0022,.10)
        return g,(lambda o,z,j:mo.draw(o,z,j,HERD_SUN,np.array([1.3,.95,.6]),14.,gain=.5)),.8
    if name=='s08b':
        g=grade_(REX_SUN,1.6,.030,12.,17.,None,None,45,.50,.75); mo=Motes(1500,(16,16,7),7,.0022,.08); tr=track(src,'tip'); ez=lambda a,b,t:float(sm(a,b,t)); yaw=lambda t:math.radians(-14-14+46*ez(2.9,4.7,t)+2.2*math.sin(1.3*t)+3*ez(5.6,5.9,t)); dw=lambda t:(-math.cos(yaw(t)),-math.sin(yaw(t)),-.10)
        B=[(Breath([.45],2,150,.9),dw(.7)),(Breath([3.6],3,260,1.9),dw(4.5)),(Breath([5.65],4,150,.8),dw(6.))]
        def over(o,z,j):
            mo.draw(o,z,j,REX_SUN,np.array([1.3,.95,.6]),11.,gain=.5)
            for b,d in B: b.draw(o,z,tr,j,d,np.array([1.25,1.05,.82]),.85)
        return g,over,.8
if __name__=='__main__':
    if sys.argv[1]=='one':                                                # one frame: python dayfin.py one s09 dino/m_2.2.exr out.png
        from PIL import Image
        from sea import tone
        g,over,ev=shot(sys.argv[2],'t07' if sys.argv[2]=='s07' else 't08'); L,j=_F.read(sys.argv[3]); o=g(L,j).copy(); over(o,L['Depth'][...,0],j); Image.fromarray((np.clip(tone(up(o),ev),0,1)*255+.5).astype('u1')).save(sys.argv[4]); sys.exit()
    m,name=sys.argv[1:3]; src=os.environ.get('SRC',name); g,over,ev=shot(name,src)
    if m=='go': a,b=int(sys.argv[3]),int(sys.argv[4]); play(src,a,b,g,over,ev=ev,outfile=D+f'out/{name}.mkv')
    else:
        from PIL import Image
        want=[int(q) for q in sys.argv[4].split(',')]; fs=sorted(glob.glob(f'{D}out/{src}/[0-9]*.exr')); a,b=int(os.path.basename(fs[0])[:4]),int(os.path.basename(fs[-1])[:4])+1; O=play(src,a,b,g,over,ev=ev,frames=want); Image.fromarray((np.concatenate([O[q] for q in want],1)*255+.5).astype('u1')).save(sys.argv[3])
