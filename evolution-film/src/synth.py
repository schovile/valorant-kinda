"""Small synthesizer: wavetable pads, choir, plucks, bells, brass, drums, reverb, and natural-sound generators. 48 kHz stereo."""
import numpy as np, math
from numba import njit
from scipy.signal import fftconvolve, butter, sosfilt, sosfiltfilt
SR=48000; TS=4096
rng=np.random.default_rng(11)
hz=lambda m:440*2**((m-69)/12)
def table(f,p,nmax,even=1.):
    n=int(min(nmax,15000/max(f,20))); x=np.arange(TS)/TS*2*np.pi; r=np.random.default_rng(3); o=sum((even if k%2==0 else 1.)*np.sin(k*x+r.uniform(0,.6))/k**p for k in range(1,max(n,1)+1)); return (o/np.sqrt((o**2).mean())*.35).astype('f4')
@njit(fastmath=True)
def osc(tab,f,n,ph,vr,vd,dph,out):
    """wavetable oscillator with vibrato rate vr (Hz), depth vd (fraction)"""
    p=ph*TS; w=2*math.pi*vr/SR
    for i in range(n):
        k=int(p); a=p-k; out[i]=tab[k%TS]*(1-a)+tab[(k+1)%TS]*a; p+=f*(1+vd*math.sin(w*i+dph))*TS/SR
        if p>=TS: p-=TS
    return out
def env(n,a,r,shape=1.):
    e=np.ones(n,'f4'); A=min(int(a*SR),n//2); R=min(int(r*SR),n-A); 
    if A: e[:A]=(.5-.5*np.cos(np.linspace(0,np.pi,A)))**shape
    if R: e[n-R:]*=(.5+.5*np.cos(np.linspace(0,np.pi,R)))**shape
    return e
class Mix:
    def __init__(s,T): s.n=int(T*SR); s.dry=np.zeros((s.n,2),'f4'); s.wet=np.zeros((s.n,2),'f4'); s.und=np.zeros((s.n,2),'f4')
    def add(s,x,t,g=1.,wet=0.,pan=0.,dry=1.):
        """x mono or stereo at time t; equal-power pan -1..1"""
        i=int(t*SR); x=np.asarray(x,'f4')
        if x.ndim==1: a=(pan+1)*np.pi/4; x=np.stack([x*math.cos(a)*1.414,x*math.sin(a)*1.414],1)
        if i<0: x=x[-i:]; i=0
        m=min(len(x),s.n-i)
        if m<=0: return
        if dry: s.dry[i:i+m]+=x[:m]*g*dry
        if wet: s.wet[i:i+m]+=x[:m]*g*wet
def pad(m,dur,a=2.,r=2.5,p=1.6,nmax=20,v=6,cents=9.,bright=None,vib=0.,seed=0,even=1.):
    """detuned ensemble note, stereo; bright: optional callable 0..1 over normalised time opening the tone"""
    r_=np.random.default_rng(seed+int(m*7)); n=int(dur*SR); f=hz(m); t1=table(f,p,nmax,even); t0=table(f,p+1.1,max(nmax//3,3),even); o=np.zeros((n,2),'f4'); b=np.zeros(n,'f4'); u=np.linspace(0,1,n,dtype='f4'); B=bright(u).astype('f4') if bright else .6
    for k in range(v):
        ff=f*2**(r_.normal(0,cents/2)/1200); ph=r_.random(); x=osc(t1,ff,n,ph,4.6+r_.random(),vib*.006,r_.random()*6,b.copy()); y=osc(t0,ff,n,ph,4.6,vib*.006,0.,b.copy()); w=.72+.28*np.sin(2*np.pi*r_.uniform(.07,.31)*np.arange(n,dtype='f4')/SR+r_.uniform(0,6)); q=(x*B+y*(1-B))*w; a_=(r_.uniform(-.85,.85)+1)*np.pi/4; o[:,0]+=q*math.cos(a_); o[:,1]+=q*math.sin(a_)
    return o*env(n,a,r)[:,None]/math.sqrt(v)
def eq(x,curve):
    """zero-phase FFT equaliser; curve(freqs)->gain"""
    X=np.fft.rfft(x,axis=0); f=np.fft.rfftfreq(len(x),1/SR); g=curve(np.maximum(f,1)); return np.fft.irfft(X*(g[:,None] if x.ndim>1 else g),len(x),axis=0).astype('f4')
bell_=lambda f,c,w,g:g*np.exp(-(np.log2(f/c)/w)**2)
def choir(m,dur,a=1.6,r=2.4,seed=0,v=9,vowel='a'):
    F={'a':((720,.22,1.),(1180,.18,.62),(2750,.22,.22),(3500,.2,.12)),'o':((430,.25,1.),(820,.2,.55),(2600,.22,.10)),'u':((330,.3,1.),(700,.25,.30),(2400,.2,.05))}[vowel]; x=pad(m,dur,a,r,1.05,40,v,13.,None,1.,seed+50); n=len(x); br=np.random.default_rng(seed).normal(0,.05,(n,2)).astype('f4')*np.abs(x).mean()*2.; return eq(x+br*env(n,a,r)[:,None],lambda f:.10+sum(bell_(f,c,w,g) for c,w,g in F))*2.2
def pluck(m,dur=2.6,vel=1.,kind='harp',seed=0):
    f=hz(m); n=int(dur*SR); t=np.arange(n,dtype='f4')/SR; r=np.random.default_rng(seed+int(m)); o=np.zeros(n,'f4')
    if kind=='harp':
        for k in range(1,15):
            if k*f*(1+.0003*k*k)>15000: break
            o+=np.sin(2*np.pi*k*f*math.sqrt(1+.00012*k*k)*t+r.uniform(0,.4))*np.exp(-t*(.9+.45*k+f/900))*math.sin(k*np.pi*.27)/k**1.15*(.55+.45*vel)**(k*.5)
    if kind=='kalimba':
        for q,a,d in ((1,1.,2.2),(2.0,.12,3.4),(5.42,.24,9.),(9.1,.07,16.)): o+=a*np.sin(2*np.pi*q*f*t)*np.exp(-t*d)
        o+=r.normal(0,1,n).astype('f4')*np.exp(-t*160)*.05
    if kind=='bell':
        for q,a,d in ((.5,.35,.55),(1,1.,.8),(1.19,.35,1.1),(1.5,.25,1.3),(2.0,.55,1.4),(2.74,.25,2.2),(3.76,.16,3.0),(5.1,.08,4.5)): o+=a*np.sin(2*np.pi*q*f*t+r.uniform(0,6))*np.exp(-t*d)
        o*=.45
    o[:96]*=np.linspace(0,1,96); o*=env(n,.0,min(.4,dur*.3)); return o*vel*.5
def brass(m,dur,a=.7,r=1.2,seed=0,peak=.55): return pad(m,dur,a,r,.95,28,5,7.,lambda u:np.clip(u/peak,0,1)**1.6*np.clip((1-u)/(1-peak),0,1)**.7*.85,.35,seed+90)
def strings(m,dur,a=1.2,r=1.6,seed=0,b=.5): return pad(m,dur,a,r,1.15,30,8,12.,lambda u:b*np.maximum(np.sin(np.pi*np.clip(u,0,1)),0)**.6+.12,.8,seed+30,.9)
def sub(m,dur,a=1.5,r=2.): f=hz(m); n=int(dur*SR); t=np.arange(n,dtype='f4')/SR; x=np.sin(2*np.pi*f*t)+.35*np.sin(4*np.pi*f*t+.3)+.12*np.sin(6*np.pi*f*t); return x*env(n,a,r)*.4*(1+.12*np.sin(2*np.pi*.17*t))
def drum(f0=52,f1=38,dur=2.2,click=.3,noise=.25,dec=2.4,seed=0):
    n=int(dur*SR); t=np.arange(n,dtype='f4')/SR; f=f1+(f0-f1)*np.exp(-t*14)+f0*1.2*np.exp(-t*90); x=np.sin(2*np.pi*np.cumsum(f)/SR)*np.exp(-t*dec); r=np.random.default_rng(seed); q=lp(r.normal(0,1,n).astype('f4'),420)*np.exp(-t*7)*noise*3+hp(lp(r.normal(0,1,n).astype('f4'),3200),500)*np.exp(-t*60)*click; return (x+q)*env(n,.0008,.3)*.8
def flute(notes,seed=0):
    """legato line [(midi,start,dur)] with glides, breath and late vibrato; returns mono starting at the first note"""
    t0=notes[0][1]; T=max(s+d for _,s,d in notes)-t0+.6; n=int(T*SR); f=np.zeros(n); g=np.zeros(n)
    for i,(m,s,d) in enumerate(notes): a=int((s-t0)*SR); b=min(int((s-t0+d)*SR),n); f[a:b]=hz(m); e=env(b-a,.09 if i else .28,.22); g[a:b]=np.maximum(g[a:b],e*(.86+.14*np.sin(np.linspace(0,np.pi,b-a))))
    last=hz(notes[0][0]); idx=np.where(f>0)[0]; f=np.interp(np.arange(n),idx,f[idx]); k=int(.035*SR); f=np.convolve(np.pad(f,(k,k),'edge'),np.hanning(2*k+1)/np.hanning(2*k+1).sum(),'valid'); g=np.convolve(np.pad(g,(k//2,k//2),'edge'),np.ones(k//2*2+1)/(k//2*2+1),'valid'); r=np.random.default_rng(seed); v=np.zeros(n)
    for m,s,d in notes: a=int((s-t0)*SR); b=min(int((s-t0+d)*SR),n); u=np.arange(b-a)/SR; v[a:b]=np.clip((u-.35)/.7,0,1)
    t=np.arange(n)/SR; ff=f*(1+.0085*v*np.sin(2*np.pi*5.1*t+.6*np.sin(.9*t))); ph=2*np.pi*np.cumsum(ff)/SR; x=np.sin(ph)+.32*np.sin(2*ph+.4)*g+.16*np.sin(3*ph+.9)*g**2+.05*np.sin(4*ph); br=bp(r.normal(0,1,n).astype('f4'),900,5200)*.16*(.5+.5*g); return ((x*(1+.05*v*np.sin(2*np.pi*5.1*t+1.2))+br)*g*.30).astype('f4')
# ---- filters and noise
lp=lambda x,f,o=2:sosfilt(butter(o,min(f,SR*.45),'low',fs=SR,output='sos'),x,axis=0).astype('f4')
hp=lambda x,f,o=2:sosfilt(butter(o,f,'high',fs=SR,output='sos'),x,axis=0).astype('f4')
bp=lambda x,a,b,o=2:sosfilt(butter(o,[a,min(b,SR*.45)],'band',fs=SR,output='sos'),x,axis=0).astype('f4')
def noise(n,color=0.,seed=0,ch=2):
    """color 0 white, 1 pink, 2 brown"""
    r=np.random.default_rng(seed); X=np.fft.rfft(r.normal(0,1,(n,ch)),axis=0); f=np.fft.rfftfreq(n,1/SR); X*=(np.maximum(f,20)/20)[:,None]**(-color/2); x=np.fft.irfft(X,n,axis=0); return (x/x.std()*.25).astype('f4')
def slow(n,rate,seed=0,lo=0.,hi=1.):
    """smooth random control signal"""
    r=np.random.default_rng(seed); k=int(n/SR*rate)+6; x=r.random(k); u=np.arange(n)/SR*rate; i=u.astype(int); f=u-i; f=f*f*(3-2*f); return (lo+(hi-lo)*(x[i]*(1-f)+x[i+1]*f)).astype('f4')
@njit(fastmath=True)
def svf(x,fc,q,mode,out):
    """time-varying state variable filter (0 low, 1 band, 2 high)"""
    n,c=x.shape
    for k in range(c):
        a=0.; b=0.
        for i in range(n):
            g=math.tan(math.pi*min(fc[i],20000.)/SR); r=1/q; h=(x[i,k]-(r+g)*a-b)/(1+g*(g+r)); y=g*h+a; a=g*h+y; z=g*y+b; b=g*y+z; out[i,k]=z if mode==0 else (y if mode==1 else h)
    return out
sweep=lambda x,fc,q=.8,mode=0:svf(x.astype('f4'),np.broadcast_to(np.asarray(fc,'f8'),(len(x),)).copy(),q,mode,np.zeros_like(x,'f4'))
def reverb(x,rt=3.6,pre=.028,bright=.5,seed=5):
    n=int(rt*1.25*SR); r=np.random.default_rng(seed); t=np.arange(n)/SR; w=r.normal(0,1,(n,2)); lo=lp(w,350); mi=bp(w,350,2600); hi=hp(w,2600); ir=lo*np.exp(-6.9*t/(rt*1.1))[:,None]+mi*np.exp(-6.9*t/rt)[:,None]+hi*np.exp(-6.9*t/(rt*.42))[:,None]*bright; ir*=np.minimum(t/.045,1)[:,None]**.7
    for d,g in ((.013,.5),(.021,.42),(.034,.35),(.047,.28),(.061,.22)): ir[int(d*SR),r.integers(2)]+=g*8
    ir/=np.sqrt((ir**2).sum(0)); ir=np.pad(ir,((int(pre*SR),0),(0,0))); return np.stack([fftconvolve(x[:,c],ir[:,c])[:len(x)] for c in range(2)],1).astype('f4')
# ---- natural sounds
def bubble(f,dur=.09,rise=.5,seed=0): n=int(dur*SR); t=np.arange(n)/SR; ff=f*(1+rise*t/dur); return (np.sin(2*np.pi*np.cumsum(ff)/SR)*np.exp(-t/dur*4.5)*np.minimum(t/.003,1)).astype('f4')
def bubbles(T,rate,seed=0,lo=260,hi=1500):
    r=np.random.default_rng(seed); n=int(T*SR); o=np.zeros((n,2),'f4'); t=0.
    while True:
        t+=r.exponential(1/max(rate(t),.05)) if callable(rate) else r.exponential(1/rate)
        if t>=T-.2: break
        b=bubble(math.exp(r.uniform(math.log(lo),math.log(hi))),r.uniform(.03,.13),r.uniform(.15,.9))*r.lognormal(-1.2,.7); i=int(t*SR); a=r.uniform(.1,1.47); m=min(len(b),n-i); o[i:i+m,0]+=b[:m]*math.cos(a); o[i:i+m,1]+=b[:m]*math.sin(a)
    return o
def crackle(T,rate,seed=0):
    """fire: random snaps with short resonances; rate(t) per second"""
    r=np.random.default_rng(seed); n=int(T*SR); o=np.zeros((n,2),'f4'); t=0.
    while True:
        t+=r.exponential(1/max(rate(t),.2))
        if t>=T-.1: break
        d=r.lognormal(-5.3,.7); k=int(min(d*9,.09)*SR)+40; u=np.arange(k)/SR; f=math.exp(r.uniform(math.log(500),math.log(6500))); x=(r.normal(0,1,k)*.6+np.sin(2*np.pi*f*u))*np.exp(-u/d)*r.lognormal(-1.9,1.0); i=int(t*SR); a=r.uniform(.25,1.32); m=min(k,n-i); o[i:i+m,0]+=x[:m]*math.cos(a); o[i:i+m,1]+=x[:m]*math.sin(a)
    return np.tanh(o*1.2)
def growl(dur,f0=38,seed=0,form=((170,.35,1.),(390,.3,.7),(860,.3,.35),(1900,.4,.10)),rough=.5,contour=None):
    """glottal pulses with jitter, sub-harmonics and noise through throat resonances"""
    n=int(dur*SR); r=np.random.default_rng(seed); u=np.linspace(0,1,n); c=contour(u) if contour else 1+.25*np.sin(np.pi*u); f=f0*c*(1+.10*(slow(n,9,seed)-.5)+.05*(slow(n,31,seed+1)-.5)); ph=np.cumsum(f)/SR; q=ph%1; g=np.where(q<.42,np.sin(np.pi*q/.42)**2,0)-.18; g*=1-rough*.7*(slow(n,17,seed+2))*(np.floor(ph)%2); ns=r.normal(0,1,n)*(.25+.75*np.clip(g+.18,0,1))*rough*.55; x=(g+ns).astype('f4'); y=eq(x,lambda k:sum(bell_(k,a,w,h) for a,w,h in form)+.05*np.exp(-k/1500)); y=y/np.abs(y).max(); return np.tanh(y*1.8)*env(n,.12,.35)
