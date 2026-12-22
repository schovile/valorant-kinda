"""Build the film page: python page/build.py FILM.mp4   -> page/site/ (stills + index.html). The two videos are encoded separately."""
import subprocess, sys, os, json, html
os.chdir(os.path.dirname(os.path.abspath(__file__))+'/..'); sys.path.insert(0,'.')
from edl import timeline, FPS, CREDITS
film=sys.argv[1]; out='page/site'; os.makedirs(out,exist_ok=True); T,n=timeline(); S={q['name']:q['start']/FPS for q in T}
# name, shot, offset of the jump, offset of the still, title, text
CH=[('earth','s01',0,5.0,'Earth','Seen from space, with real clouds'),('ocean','s02',.6,6.2,'Into the ocean','Through the surface and down'),('cells','s04',1.0,4.6,'The first cells','One divides, then many hold together'),('jelly','s05',.9,4.2,'Drifters','Jellyfish in open water'),('reef','s06',.2,3.2,'The sea floor','Trilobites, sea lilies and a shark'),('shore','s07',.1,3.4,'First steps','A fish walks out of the water'),('herd','s08a',.5,3.2,'The herd','Triceratops at a misty lake'),('rex','s08b',0,4.4,'The hunter','Tyrannosaurus in the morning fog'),('impact','s08c',0,2.5,'The impact','A light that ends an age'),('ice','s09',.3,2.6,'Ice age','Mammoths in a blizzard'),('flint','s10',0,1.42,'Sparks','Two stones over dry grass'),('flame','s11',0,5.2,'The first flame','An ember is blown into fire'),('camp','s12',.6,4.2,'Around the fire','A band under the Milky Way')]
def still(t,name,w,q): subprocess.run(['ffmpeg','-v','error','-y','-ss',f'{t:.3f}','-i',film,'-frames:v','1','-vf',f'scale={w}:-2:flags=lanczos','-q:v',str(q),f'{out}/{name}.jpg'],check=True)
mm=lambda t:f'{int(t)//60}:{int(t)%60:02d}'
cards=[]
for i,(k,s,a,b,ti,tx) in enumerate(CH):
    still(S[s]+b,k,640,4); t=S[s]+a; cards.append(f'<li><button type="button" data-t="{t:.2f}"><img src="{k}.jpg" width="640" height="360" alt="" loading="lazy"><span class="n">{html.escape(ti)}</span><span class="x">{html.escape(tx)}</span><span class="t">{mm(t)}</span></button></li>')
still(S['s11']+5.2,'poster',1600,3); total=(n+CREDITS)/FPS
page=open('page/template.html').read().replace('@@CARDS@@','\n      '.join(cards)).replace('@@LENGTH@@',f'{int(total)//60} min {int(round(total))%60} s'); open(out+'/index.html','w').write(page); print('chapters',len(CH),'length',round(total,1))
