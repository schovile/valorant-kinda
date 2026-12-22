"""python flsheet.py name dx t0,t1.. H cam_dist centre_z fov -> fire/<name>.png"""
from flame import *; from sea import tone; from PIL import Image
A=np.load(D+f'fire/{sys.argv[1]}.npy',mmap_mode='r'); dx=float(sys.argv[2]); H=int(sys.argv[4]); d=float(sys.argv[5]); cz=float(sys.argv[6]); fv=float(sys.argv[7]); tau=float(sys.argv[8]) if len(sys.argv)>8 else 26.
ims=[tone(view(np.asarray(A[int(q)]),int(H*.72),H,cam=(0,-d,cz+.15*d),tgt=(0,0,cz),dx=dx,fov=fv,step=dx*.5,tau=tau)[...,:3],1.) for q in sys.argv[3].split(',')]; Image.fromarray((np.concatenate(ims,1)*255).astype('u1')).save(D+f'fire/{sys.argv[1]}.png')
