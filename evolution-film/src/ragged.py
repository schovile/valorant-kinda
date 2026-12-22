"""computed in-betweens whose edges are rougher than those of the true frames before and after:  python ragged.py PART.mkv FIRST_FILM_FRAME"""
import subprocess as sp,numpy as np,sys,cv2,edl
cv2.setNumThreads(1); f,k0=sys.argv[1],int(sys.argv[2]); W,H=1920,1080; r=sp.Popen(['nice','-n','1','ffmpeg','-v','error','-threads','2','-i',f,'-fps_mode','passthrough','-vf','format=gray','-f','rawvideo','-'],stdout=sp.PIPE); E=[]
while True:
    b=r.stdout.read(W*H)
    if len(b)<W*H: break
    a=np.frombuffer(b,'u1').reshape(H,W); h=np.abs(a.astype('f4')-cv2.medianBlur(a,5)); h=np.maximum(h-3,0); E.append(cv2.resize(h[:1072],(120,67),interpolation=cv2.INTER_AREA))
E=np.stack(E); n=len(E); k=np.ones((7,7),'u1'); D=np.stack([cv2.dilate(e,k) for e in E]); T=edl.timeline()[0]; st=[(q['name'],q['start']) for q in T]; x=np.zeros((n,67,120),'f4')
own=lambda i:[q for q in st if q[1]<=i][-1]
for i in range(1,n-1):
    if (k0+i-own(k0+i)[1])%2: x[i]=E[i]-np.maximum(D[i-1],D[i+1])*1.10-.12
np.save('chk/rag_'+f.split('/')[-1][:-4]+'.npy',x.astype('f2')); s=np.clip(x,0,None).sum((1,2)); o=np.argsort(-s)[:22]
print(f,n,'frames; roughest in-betweens (shot, film frame, sum, worst block y,x, its excess):'); print('  ',[(own(k0+int(i))[0],k0+int(i),round(float(s[i]),1),tuple(int(v)*16 for v in np.unravel_index(x[i].argmax(),x[i].shape)),round(float(x[i].max()),1)) for i in o if s[i]>.3])
