"""Directional wind-sea from the Elfouhaily unified spectrum, three band-split FFT cascades."""
import numpy as np, scipy.fft as sf
G=9.81
def spectrum(k,phi,U,Om=.84):
    k=np.maximum(k,1e-6); kp=G*Om**2/U**2; km=370.; c=np.sqrt(G/k*(1+(k/km)**2)); cp=np.sqrt(G/kp); cm=.23; us=np.sqrt(1e-3*(.81+.065*U))*U
    LPM=np.exp(-1.25*(kp/k)**2); g=1.7; s=.08*(1+4/Om**3); J=g**np.exp(-(np.sqrt(k/kp)-1)**2/(2*s*s))
    Bl=.5*.006*np.sqrt(Om)*cp/c*LPM*J*np.exp(-Om/np.sqrt(10)*(np.sqrt(k/kp)-1))
    am=.01*(1+(np.log(us/cm) if us<cm else 3*np.log(us/cm))); Bh=.5*max(am,.002)*cm/c*np.exp(-.25*(k/km-1)**2)*LPM
    D=np.tanh(np.log(2)/4+4*(c/cp)**2.5+.13*us/cm*(cm/c)**2.5)
    return (Bl+Bh)/k**4*(1+D*np.cos(2*phi))/(2*np.pi)*np.where(np.cos(phi)>0,1.85,.15)
class Sea:
    def __init__(s,U=6.5,wind=0.0,Ls=(420.,56.7,7.67),N=512,seed=5,choppy=1.15,swell=.35):
        s.N,s.Ls,s.ch=N,Ls,choppy; r=np.random.default_rng(seed); s.c=[]; cut=[0]+[2*np.pi/L*9 for L in Ls[1:]]+[1e9]
        for i,L in enumerate(Ls):
            f=np.fft.fftfreq(N)*N*2*np.pi/L; kx,kz=np.meshgrid(f,f); k=np.hypot(kx,kz); a=np.arctan2(kz,kx)-wind
            P=spectrum(k,a,U)*((k>=cut[i])&(k<cut[i+1]))*(2*np.pi/L)**2; P[0,0]=0
            if i==0 and swell:   # a long, low swell crossing the wind sea
                ks=2*np.pi/95; a2=np.arctan2(kz,kx)-wind-.9; P+=swell**2/16*np.exp(-((k-ks)/(.16*ks))**2/2)*np.maximum(np.cos(a2),0)**14*(2*np.pi/L)**2/(.4*ks*ks*.35)*(k>0)
            h0=np.sqrt(P/2)*(r.normal(size=(N,N))+1j*r.normal(size=(N,N))); kk=np.maximum(k,1e-6); w=np.sqrt(G*k*(1+(k/370)**2))
            s.c.append((h0,np.conj(np.roll(np.flip(h0,(0,1)),1,(0,1))),kx,kz,kk,w))
    def fields(s,t):
        """per cascade: float32 (N,N,8) = height, dx, dz, slope x, slope z, jacobian, 0, 0"""
        o=[]
        for h0,hm,kx,kz,kk,w in s.c:
            e=np.exp(1j*w*t); h=(h0*np.conj(e)+hm*e)/np.sqrt(2)*s.N*s.N; q=s.ch
            f=lambda A,B:sf.ifft2((A+1j*B).astype('c8'),workers=4)
            a=f(h,1j*kx/kk*h*q*1); b=f(1j*kz/kk*h*q,1j*kx*h); c=f(1j*kz*h,-kx*kx/kk*h*q); d=f(-kz*kz/kk*h*q,-kx*kz/kk*h*q)
            J=(1+c.imag)*(1+d.real)-d.imag**2
            o.append(np.stack([a.real,a.imag,b.real,b.imag,c.real,J,0*J,0*J],-1).astype('f4'))
        return o
if __name__=='__main__':
    import time
    s=Sea(); t=time.time(); F=s.fields(3.); print('fft',round(time.time()-t,3),'s'); 
    for L,f in zip(s.Ls,F): print(L,'Hs %.3f'%(4*f[...,0].std()),'mss %.4f'%(f[...,3].var()+f[...,4].var()),'J min %.2f'%f[...,5].min(),'disp %.2f'%np.abs(f[...,1]).max())
