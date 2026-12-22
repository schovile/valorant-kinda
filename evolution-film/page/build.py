"""Build the film page: python page/build.py MASTER.mp4   -> page/site/ (stills + index.html).
The videos page/site/film-480.mp4, film-720.mp4 and film-1080.mp4 are made by deliver.sh and must be there first: their sizes go into the page."""
import subprocess, sys, os, html
os.chdir(os.path.dirname(os.path.abspath(__file__))+'/..'); sys.path.insert(0,'.')
from edl import timeline, FPS, CREDITS
film=sys.argv[1]; out='page/site'; os.makedirs(out,exist_ok=True); T,n=timeline(); S={q['name']:q['start']/FPS for q in T}; total=(n+CREDITS)/FPS
# name, shot, offset of the jump, offset of the still, title, text
CH=[('earth','s01',0,5.0,'Bumi','Dari luar angkasa, dengan awan asli'),('ocean','s02',.6,6.2,'Ke dalam laut','Menembus permukaan, terus turun'),('cells','s04',1.0,4.6,'Sel pertama','Satu membelah, lalu banyak yang menyatu'),('jelly','s05',.9,4.2,'Ubur-ubur','Melayang di laut lepas'),('reef','s06',.2,3.2,'Dasar laut','Trilobit, lili laut, dan seekor hiu'),('shore','s07',.1,3.4,'Langkah pertama','Seekor ikan berjalan keluar dari air'),('herd','s08a',.5,3.2,'Kawanan','Triceratops di danau berkabut'),('rex','s08b',0,4.4,'Sang pemburu','Tyrannosaurus di kabut pagi'),('impact','s08c',0,2.5,'Tumbukan','Cahaya yang mengakhiri sebuah zaman'),('ice','s09',.3,2.6,'Zaman es','Mammoth di tengah badai salju'),('flint','s10',0,1.42,'Percikan','Dua batu di atas rumput kering'),('flame','s11',0,5.2,'Api pertama','Bara ditiup sampai menyala'),('camp','s12',.6,4.2,'Mengelilingi api','Sekelompok manusia di bawah Bima Sakti')]
# id, file, label, name inside a sentence, type for canPlayType
Q=[('q480','film-480.mp4','Ringan','versi ringan','video/mp4; codecs="avc1.4d401e, mp4a.40.2"'),('q720','film-720.mp4','HD','versi HD','video/mp4; codecs="avc1.64001f, mp4a.40.2"'),('q1080','film-1080.mp4','Full HD','versi Full HD','video/mp4; codecs="av01.0.08M.10, mp4a.40.2"')]
def still(t,name,w,q):
    p=f'{out}/{name}.jpg'
    if os.path.exists(p) and os.path.getmtime(p)>max(os.path.getmtime(film),os.path.getmtime('page/build.py'),os.path.getmtime('edl.py')): return   # already made from this film
    subprocess.run(['ffmpeg','-v','error','-y','-ss',f'{t:.3f}','-i',film,'-frames:v','1','-vf',f'scale={w}:-2:flags=lanczos','-q:v',str(q),p],check=True)
mm=lambda t:f'{int(t)//60}:{int(t)%60:02d}'; mb=lambda n:(f'{n/1e6:.1f}' if n<1e7 else f'{n/1e6:.0f}').replace('.',',')+' MB'
cards=[]
for k,s,a,b,ti,tx in CH:
    still(S[s]+b,k,640,4); t=S[s]+a; cards.append(f'<li><button type="button" data-t="{t:.2f}"><img src="{k}.jpg" width="640" height="360" alt="" loading="lazy"><span class="n">{html.escape(ti)}</span><span class="x">{html.escape(tx)}</span><span class="t">{mm(t)}</span></button></li>')
still(S['s11']+5.2,'poster',1600,3); sizes=[]
for i,f,label,name,typ in Q:
    n_=os.path.getsize(f'{out}/{f}'); sizes.append(f'<button type="button" id="{i}" data-file="{f}" data-size="{n_}" data-rate="{n_*8/total/1e6:.2f}" data-name="{name}" data-type="{html.escape(typ)}">{label}, {mb(n_)}</button>')
page=open('page/template.html').read().replace('@@SIZES@@','\n    '.join(sizes)).replace('@@CARDS@@','\n      '.join(cards)).replace('@@LENGTH@@',f'{int(round(total))//60} menit {int(round(total))%60} detik'); open(out+'/index.html','w').write(page); print('chapters',len(CH),'length',round(total,1),'sizes',[q.split('>')[1].split('<')[0] for q in sizes])
