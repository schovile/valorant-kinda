import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter
def haze(rgb,z,d,sun_d,cam_z,dens=.030,hs=9.,glow=(1.0,.68,.36),base=(.20,.275,.35),amb=1.,clear=0.):
    """analytic height fog, brighter and warmer towards the sun"""
    t=np.minimum(z,400.); t=np.where(t>clear,.10*clear+(t-clear)*1.15,.10*t) if clear>0 else t; dz=d[...,2]; a=dens*np.exp(-cam_z/hs); q=dz*t/hs; k=np.where(np.abs(q)<1e-3,1-q/2,(1-np.exp(-np.clip(q,-20,20)))/np.where(np.abs(q)<1e-3,1,q)); od=a*t*k; T=np.exp(-od)[...,None]; mu=np.clip(d@np.array(sun_d),-1,1)[...,None]; c=np.array(base)*amb+np.array(glow)*(.10+.42*np.clip(mu,0,1)**3+.9*np.clip(mu,0,1)**14); return rgb*T+c*(1-T),T[...,0],c
def godrays(img,mask,sx,sy,n=64,reach=.75,gain=.5):
    """screen-space light shafts: bright gaps smeared away from the sun position (pixels)"""
    h,w=mask.shape; q=4; m=mask[:h//q*q,:w//q*q].reshape(h//q,q,w//q,q).mean((1,3)); hh,ww=m.shape; Y,X=np.mgrid[0:hh,0:ww].astype('f4'); cx,cy=sx/q,sy/q; acc=np.zeros_like(m); rng=np.random.default_rng(0); j=rng.uniform(0,1,m.shape)
    for i in range(n): f=1-reach*(i+j)/n; acc+=map_coordinates(m,[cy+(Y-cy)*f,cx+(X-cx)*f],order=1,mode='constant')*(1-i/n)
    acc=gaussian_filter(acc/n*2,1.1); from PIL import Image; return np.asarray(Image.fromarray(acc.astype('f4')).resize((w,h),Image.BICUBIC))*gain
