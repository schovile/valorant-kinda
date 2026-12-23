"""Narration over the finished film sound:  python narrate.py MODEL.onnx VOICES.bin snd/all.wav OUT.wav [VOICE]
Voice: Kokoro (open model). The film sound dips under every line. Also writes OUT_dry.wav (voice alone) and OUT.srt."""
import sys,numpy as np,soundfile as sf
from scipy.signal import resample_poly,butter,sosfilt
from scipy.ndimage import uniform_filter1d
from kokoro_onnx import Kokoro
SR=48000
#      starts at (s), latest end (s), line
LINES=[(2.2,9.0,"This is our world. A blue ocean, turning in the dark."),
       (9.6,15.6,"For most of its history, there were no eyes to see it."),
       (16.2,22.4,"And yet, beneath this water, something extraordinary was about to begin."),
       (26.8,32.0,"Nearly four billion years ago, life took hold in the sea."),
       (38.9,42.6,"It started small. A single living cell."),
       (43.3,48.5,"Then one became two. And two became many."),
       (52.4,57.6,"Together, cells became bodies. Drifting. Pulsing. Alive."),
       (59.4,64.2,"The seas filled with hunters, and the hunted."),
       (66.3,69.8,"Then, something left the water behind."),
       (71.2,75.2,"Its descendants would become giants."),
       (76.8,82.9,"For more than a hundred and sixty million years, dinosaurs ruled the land."),
       (83.8,86.4,"Until the sky caught fire."),
       (89.3,94.1,"Ages later, in a world of ice, new giants roamed the earth."),
       (95.3,98.0,"And then, a spark."),
       (100.6,104.6,"One species learned to hold the fire."),
       (107.2,110.4,"From a single cell, to this."),
       (111.0,114.2,"The story is still being written.")]
if __name__=='__main__':
    model,voices,film,out=sys.argv[1:5]; voice=sys.argv[5] if len(sys.argv)>5 else 'am_michael'
    k=Kokoro(model,voices); mu,sr=sf.read(film,dtype='float32',always_2d=True); assert sr==SR; N=len(mu); mu=mu[:,:2]
    lo=butter(2,180,'low',fs=SR,output='sos'); hp=butter(2,65,'high',fs=SR,output='sos'); db=lambda x:20*np.log10(np.sqrt((x**2).mean())+1e-9)
    y=np.zeros(N); cut=np.zeros(N); srt=[]; last=0; w=int(.5*SR)
    ts=lambda t:'%02d:%02d:%02d,%03d'%(t//3600,t//60%60,t%60,t*1000%1000)
    for i,(at,end,x) in enumerate(LINES):
        a,r=k.create(x,voice=voice,speed=.86,lang='en-us'); g=np.gcd(SR,r); a=resample_poly(np.asarray(a,'f4').ravel(),SR//g,r//g)
        a=sosfilt(hp,a); a=a+.35*sosfilt(lo,a); a/=np.sqrt((a**2).mean()); a=np.tanh(a*.55)/.55; a*=10**(-18/20)/np.sqrt((a**2).mean())
        e=at+len(a)/SR; assert at>=last and e<=end,(x,round(e,2),end); last=e; p=int(at*SR); q=p+len(a); y[p:q]+=a
        need=min(max(db(mu[p:q])+30,6),14); cut[max(p-w//2,0):q+w//2]=np.maximum(cut[max(p-w//2,0):q+w//2],need)
        print(f'{at:6.1f} {e:6.1f}  film {db(mu[p:q]):6.1f} dB, lowered by {need:4.1f}  {x}'); srt.append(f'{i+1}\n{ts(at)} --> {ts(e+.3)}\n{x}\n')
    cut=uniform_filter1d(cut,w); m=mu*(10**(-cut/20))[:,None]+y[:,None]; pk=np.abs(m).max(); print('peak %.3f'%pk)
    if pk>.89: m=np.where(np.abs(m)>.7,np.sign(m)*(.7+.19*np.tanh((np.abs(m)-.7)/.19)),m)
    sf.write(out,m.astype('f4'),SR,subtype='PCM_24'); sf.write(out[:-4]+'_dry.wav',y.astype('f4'),SR); open(out[:-4]+'.srt','w').write('\n'.join(srt))
