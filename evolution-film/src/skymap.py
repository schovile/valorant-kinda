"""Gaia DR3 star counts (HEALPix) -> equirectangular galactic map of the Milky Way; FITS parsed by hand"""
import numpy as np, re, sys, math
def fits(p):
    b=open(p,'rb').read(); o=0; H=[]
    while o<len(b):
        h={}; end=False
        while not end:
            for i in range(36):
                c=b[o+i*80:o+i*80+80].decode('ascii','replace')
                if c.startswith('END'): end=True; break
                if c[8:10]=='= ': h[c[:8].strip()]=c[10:].split('/')[0].strip().strip("'").strip()
            o+=2880
        n=0
        if int(h.get('NAXIS',0))>0: n=abs(int(h['BITPIX']))//8
        for i in range(int(h.get('NAXIS',0))): n*=int(h[f'NAXIS{i+1}'])
        H.append((h,b[o:o+n])); o+=(n+2879)//2880*2880
    return H
def nest2xyf(p,ns): 
    f=p//(ns*ns); q=p%(ns*ns); x=np.zeros_like(q); y=np.zeros_like(q)
    for i in range(int(math.log2(ns))): x|=((q>>(2*i))&1)<<i; y|=((q>>(2*i+1))&1)<<i
    return x,y,f
def ang2xyf(ns,z,phi):
    """fractional position on a base face"""
    tt=(phi/(math.pi/2))%4; za=np.abs(z); eq=za<=2/3; x=np.zeros_like(z); y=np.zeros_like(z); f=np.zeros(z.shape,int)
    t1=ns*(.5+tt); t2=ns*z*.75; jp=t1-t2; jm=t1+t2; ip=np.floor(jp/ns).astype(int); im=np.floor(jm/ns).astype(int); fe=np.where(ip==im,(ip%4)+4,np.where(ip<im,ip%4,(im%4)+8)); xe=jm-im*ns; ye=ns-(jp-ip*ns)
    nt=np.minimum(tt.astype(int),3); tp=tt-nt; tm=ns*np.sqrt(np.maximum(3*(1-za),0)); jp2=np.minimum(tp*tm,ns-1e-6); jm2=np.minimum((1-tp)*tm,ns-1e-6); no=z>=0; xp=np.where(no,ns-jm2,jp2); yp=np.where(no,ns-jp2,jm2); fp=np.where(no,nt,nt+8)
    return np.where(eq,xe,xp),np.where(eq,ye,yp),np.where(eq,fe,fp)
if __name__=='__main__':
    for h,d in fits(sys.argv[1]): print({k:h[k] for k in h if k in('XTENSION','BITPIX','NAXIS','NAXIS1','NAXIS2','TFORM1','TTYPE1','ORDERING','NSIDE','COORDSYS','INDXSCHM','EXTNAME','TFIELDS')},len(d))
    h,d=[q for q in fits(sys.argv[1]) if len(q[1])>1000][0]; fm=h.get('TFORM1','K'); ty={'K':'>i8','J':'>i4','D':'>f8','E':'>f4'}[re.sub(r'\d','',fm)[0]]; m=np.frombuffer(d,ty).astype('f8'); ns=int(round(math.sqrt(m.size/12))); print('nside',ns,'sum',m.sum()/1e9,'max',m.max(),'min',m.min(),h.get('ORDERING'))
    g=np.zeros((12,ns,ns)); x,y,f=nest2xyf(np.arange(m.size),ns); g[f,x,y]=m
    # galactic grid -> equatorial (ICRS)
    W,H=4096,2048; l=np.radians((np.arange(W)+.5)/W*360-180); b=np.radians(90-(np.arange(H)+.5)/H*180); L,B=np.meshgrid(l,b); v=np.stack([np.cos(B)*np.cos(L),np.cos(B)*np.sin(L),np.sin(B)],-1); A=np.array([[-0.0548755604,-0.8734370902,-0.4838350155],[0.4941094279,-0.4448296300,0.7469822445],[-0.8676661490,-0.1980763734,0.4559837762]]); e=v@A; z=np.clip(e[...,2],-1,1); phi=np.arctan2(e[...,1],e[...,0])%(2*np.pi)
    x,y,f=ang2xyf(ns,z,phi); out=np.zeros((H,W)); x0=np.clip(x-.5,0,ns-1.001); y0=np.clip(y-.5,0,ns-1.001); i,j=x0.astype(int),y0.astype(int); u,w=x0-i,y0-j; out=(g[f,i,j]*(1-u)+g[f,np.minimum(i+1,ns-1),j]*u)*(1-w)+(g[f,i,np.minimum(j+1,ns-1)]*(1-u)+g[f,np.minimum(i+1,ns-1),np.minimum(j+1,ns-1)]*u)*w
    area=4*math.pi/(12*ns*ns)*(180/math.pi)**2; out/=area; np.save(sys.argv[2],out.astype('f4')); print('stars per sq degree',np.percentile(out,[1,50,90,99,99.9]).round())
    from PIL import Image
    im=np.clip((np.log10(out+1)-3)/3.2,0,1)**1.6; Image.fromarray((im*255).astype('u1')).resize((1600,800)).save(sys.argv[2].replace('.npy','.png'))
