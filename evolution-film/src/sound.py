"""Soundtrack of the film: score + sound design, locked to edl.py.   python sound.py out.wav [names]"""
import sys, time
from synth import *
from edl import *
def build(names=None):
    T_,nf=timeline(names); st={q['name']:q['start']/FPS for q in T_}; en={q['name']:(q['start']+q['len'])/FPS for q in T_}; full=names is None; T=nf/FPS+(CREDITS/FPS if full else 0)+.3; mu,fx=Mix(T),Mix(T); has=lambda n:n in st; N=lambda *a:[a_ for a_ in a]
    # ================================================================= score
    def chord(notes,t,d,g=.1,a=2.,r=2.5,kind=pad,wet=.55,**k):
        for i,m in enumerate(notes): mu.add(kind(m,d,a,r,seed=int(t*10)+i*3,**k),t,g*(.92 if i else 1.),wet)
    if has('s01'):
        # space: open fifths, very slow; a high shimmer as the terminator slides away
        mu.add(sub(26,15.,3.5,4.),0,.62,.10); mu.add(sub(38,12.,4.,4.),2.5,.20,.15)
        chord((50,57,62),.4,11.5,.15,4.5,4.,p=1.7,nmax=14); chord((64,69),3.5,9.5,.075,4.,4.,choir,.8,vowel='u'); chord((74,76),6.,8.,.030,3.5,4.,p=2.2,nmax=6,wet=.9)
        for i,(t,m,v) in enumerate(((3.2,81,.5),(5.0,76,.42),(6.7,86,.5),(8.4,83,.4),(9.9,81,.5),(11.3,88,.42),(12.7,86,.40))): mu.add(pluck(m,4.5,v,'bell',i),t,.105,1.1,rng.uniform(-.6,.6),.55)
        # falling towards the planet: harmony starts to move
        mu.add(sub(34,5.6,1.6,1.8),10.9,.42,.12); chord((46,53,58,62,65),10.8,6.2,.115,2.2,2.2,p=1.5,nmax=18); chord((69,74),11.2,5.8,.060,2.,2.2,choir,.7)
        mu.add(sub(36,4.8,1.2,1.4),15.6,.40,.12); chord((48,55,60,64,67),15.6,5.0,.115,1.7,1.7,p=1.45,nmax=20); chord((72,76),15.8,4.6,.060,1.6,1.8,choir,.7)
        e=st.get('s02',en['s01']); mu.add(sub(38,e-19.3+1.,1.2,1.2),19.3,.42,.12); chord((50,57,62,66,69,74),19.2,e-19.2+1.6,.110,1.8,1.8,p=1.35,nmax=24); chord((74,78,81),19.6,e-19.6+1.5,.055,2.,1.6,choir,.8); mu.add(brass(50,e-19.4+.9,1.6,1.2,1,.86),19.4,.075,.5); mu.add(brass(57,e-19.4+.9,1.6,1.2,2,.86),19.4,.065,.5)
    if has('s02'):
        t=st['s02']; X=t+8.2                                              # the moment we go under
        chord((55,62,66,69,74),t+.8,4.6,.075,1.8,2.2,p=1.5,nmax=20); mu.add(sub(31,4.4,1.,1.6),t+.8,.34,.1); chord((57,61,64,69,73),t+4.7,4.0,.080,1.4,.9,p=1.4,nmax=22); mu.add(sub(33,3.9,1.,.7),t+4.7,.36,.1); mu.add(brass(57,3.7,2.4,.35,3,.95),t+4.6,.060,.4)
        # under water: everything darkens
        mu.add(sub(26,9.5,.25,4.),X,.62,.2); chord((50,53,57,64),X+.3,8.2,.085,2.2,3.,p=2.3,nmax=9,wet=.9); chord((65,69),X+1.6,6.6,.045,2.6,3.,choir,1.,vowel='u')
        for i,(d,m) in enumerate(((1.4,77),(2.9,74),(4.6,69),(6.1,65))): mu.add(pluck(m,5.,.5,'bell',i+9),X+d,.12,1.3,rng.uniform(-.5,.5),.35)
    if has('s04'):
        t=st['s04']; ch=[((38,50,57,65,69,76),2.6,3.2),((34,53,58,62,69,74),5.6,3.0),((41,53,57,60,67,72),8.4,2.9),((36,52,55,60,64,74),11.1,3.0),((38,50,57,65,69,76),13.8,2.6)]
        for i,(c,s,d) in enumerate(ch): mu.add(sub(c[0]-12 if c[0]>36 else c[0],d+1.2,.9,1.3),t+s,.32,.1); chord(c[1:5],t+s,d+1.3,.062,1.3,1.6,p=1.7,nmax=14)
        # each division multiplies the notes
        P=[69,72,74,76,77,79,81,84,86,88]; k=0
        for d,n in ((4.3,2),(6.0,4),(7.3,6),(8.25,8),(9.0,10),(9.6,12)):
            for i in range(n): tt=t+d+.10+i*(.30 if n<4 else .19 if n<8 else .115); m=P[(i*2+k)%len(P)]-(12 if i%3==0 else 0); mu.add(pluck(m,2.4,.75-.03*i,'kalimba' if i%2 else 'harp',k),tt,.17,.6,math.sin(k*1.7)*.6); k+=1
        # then the pulse of a living thing
        beat=.375; c_=[(74,69,77,72,76,69,77,81),(74,70,77,74,81,70,77,82),(72,69,77,76,81,69,77,84),(72,67,76,74,79,67,76,84)]
        for i in range(int((min(en['s04'],T)-t-10.6)/beat)+ (20 if has('s05') else 0)):
            tt=t+10.75+i*beat; c=c_[(i//8)%4]; v=.34+.12*(i%4==0)+.10*math.sin(i*.4); mu.add(pluck(c[i%8],2.2,v,'harp',i),tt,.16*min(1,(i+2)/8),.55,.5*math.sin(i*.8))
    if has('s05'):
        t=st['s05']; mu.add(sub(29,4.6,1.2,1.5),t+.4,.40,.1); chord((53,57,60,64,67),t+.3,4.9,.080,1.6,1.8,p=1.6,nmax=16); chord((69,72,76),t+.6,4.8,.060,1.6,2.,choir,.8); mu.add(sub(36,3.8,.9,1.6),t+4.4,.36,.1); chord((52,55,60,67,71),t+4.3,4.2,.078,1.4,2.,p=1.6,nmax=16); chord((67,72,76),t+4.5,4.,.058,1.5,2.,choir,.8)
        mu.add(flute([(76,t+1.2,1.4),(77,t+2.6,.7),(76,t+3.3,.7),(72,t+4.,1.5),(74,t+5.5,.7),(76,t+6.2,1.9)],1),t+1.2,.17,.9,-.15)
    if has('s06'):
        t=st['s06']; mu.add(sub(38,5.6,.5,1.6),t+.9,.40,.1); chord((50,57,62,65),t+.8,4.4,.070,1.2,1.8,p=1.7,nmax=14)
        for i in range(12): mu.add(drum(66,50,.9,.10,.12,6.,i),t+1.0+i*.375,(.16 if i%4 else .26)*min(1,(i+3)/8),.35,.25*(-1)**i)
        for i in range(12): mu.add(pluck((62,69,65,72,62,70,65,74)[i%8],1.8,.4,'harp',i),t+1.0+i*.375,.12,.5,.4*math.sin(i))
        mu.add(strings(38,3.0,1.8,.5,3,.8),t+4.1,.13,.4); mu.add(strings(39,2.7,1.9,.4,4,.8),t+4.4,.085,.4); mu.add(sub(26,2.9,1.4,.5),t+4.2,.40,.1)
    if has('s07'):
        t=st['s07']; mu.add(sub(31,3.3,.8,1.),t+.1,.38,.1); chord((50,55,58,62,65),t+.2,2.9,.075,1.3,1.3,p=1.6,nmax=16); mu.add(sub(29,3.1,.7,1.1),t+2.7,.40,.1); chord((53,57,60,64,69),t+2.7,2.9,.080,1.1,1.3,p=1.5,nmax=18); chord((69,72),t+2.9,2.7,.050,1.2,1.3,choir,.8); mu.add(brass(53,2.6,.9,.8,7,.8),t+3.0,.045,.5)
        mu.add(flute([(62,t+.75,1.25),(65,t+2.0,.6),(67,t+2.65,.75),(69,t+3.4,1.7)],5),t+.75,.19,1.,.1)
    if has('s08a'):
        t=st['s08a']; mu.add(drum(48,34,3.4,.12,.3,1.5,1),t+.15,.62,.5); mu.add(drum(48,34,2.8,.12,.3,1.7,2),t+2.95,.50,.5)
        for (c,s,d) in (((34,46,53,58,62,65,70),0,3.3),((36,48,55,60,64,67,72),2.9,3.3)): mu.add(sub(c[0],d,.4,1.),t+s,.42,.1); chord(c[1:4],t+s,d,.085,.8,1.1,brass,.5); chord(c[3:],t+s,d+.3,.060,.9,1.3,strings,.6)
        chord((74,77),t+.5,3.,.040,1.2,1.4,choir,.8); chord((76,79),t+3.1,2.9,.042,1.,1.3,choir,.8)
    if has('s08b'):
        t=st['s08b']; mu.add(sub(26,7.8,.6,1.2),t,.52,.12); chord((38,45),t+.2,7.6,.085,1.2,1.4,strings,.5,b=.35); chord((50,51),t+2.8,4.9,.030,2.2,1.4,strings,.7,b=.4)
        for i,(s,g) in enumerate(((.05,.45),(.50,.30),(2.95,.42),(3.4,.28),(4.75,.42),(5.2,.28),(6.4,.46),(6.85,.32))): mu.add(drum(50,36,2.,.10,.22,3.,i+20),t+s,g*.62,.45)
    if has('s08c'):
        t=st['s08c']; F=t+3.12; d=F-t+.35
        for i,(m,g) in enumerate(((38,.10),(44,.06),(50,.07),(51,.05),(57,.05),(63,.04),(69,.03),(70,.03))): x=strings(m,d,d*.8,.12,i,1.); mu.add(x,t,g*1.5,.35)
        n=int(d*SR); u=np.linspace(0,1,n); r=sweep(noise(n,1,5),180+5200*u**3,1.1,1)*(u**2.6)[:,None]*np.clip((1-u)/.03,0,1)[:,None]; mu.add(r,t,.75,.4)
    if has('s09'):
        t=st['s09']; mu.add(sub(26,5.2,1.2,1.8),t-.4,.42,.15); chord((38,45,50),t-.3,5.0,.080,1.4,1.8,strings,.6,b=.45); chord((57,62,65),t+.1,4.6,.050,1.6,1.9,p=1.9,nmax=12,wet=.9); chord((69,74),t+.8,4.2,.038,1.6,2.,choir,1.,vowel='u'); mu.add(brass(50,3.4,1.6,1.2,9,.8),t+.9,.040,.6); mu.add(flute([(74,t+.7,1.1),(72,t+1.8,.55),(69,t+2.35,1.0),(65,t+3.35,.6),(64,t+3.95,1.5)],6),t+.7,.15,1.1,-.1)
    if has('s10'):
        t=st['s10']; mu.add(sub(26,6.4,2.2,2.2),t+.9,.26,.15); chord((50,57),t+2.3,4.6,.045,2.,2.2,p=2.1,nmax=8,wet=.9)
    if has('s11'):
        t=st['s11']; I=t+3.50                                             # it catches
        chord((50,57,62),t+.2,3.9,.050,1.4,1.2,p=1.9,nmax=10,wet=.9); mu.add(flute([(69,t+.35,1.15),(72,t+1.5,.55),(74,t+2.05,1.35)],2),t+.35,.17,.9,.12)
        E=(st['s12']-I+2.8) if has('s12') else 3.; mu.add(sub(26,E,.5,1.6),I-.1,.46,.12); chord((50,57,62,66,69),I-.15,E,.092,.9,1.9,p=1.45,nmax=20); chord((74,78,81),I,E,.060,1.1,1.9,choir,.8); mu.add(flute([(78,I+.15,1.3),(76,I+1.45,.55),(74,I+2.0,1.5)],3),I+.15,.19,.9,.1)
        for i,m in enumerate((62,69,74,78,81,86)): mu.add(pluck(m,3.2,.7,'harp',i),I+.02+i*.075,.22,.7,-.5+i*.2)
    if has('s12'):
        t=st['s12']; E=T-t; ch=[((33,49,57,61,64,69),1.7,2.4),((35,50,54,59,66,69),3.9,2.4),((31,50,55,59,62,71),6.1,2.4),((38,50,57,62,66,69,74),8.3,max(E-8.4,2.))]
        for i,(c,s,d) in enumerate(ch): mu.add(sub(c[0],d+.7,.5,1.2 if i<3 else 2.6),t+s,.44,.12); chord(c[1:],t+s,d+.8,.078,.8,1.2 if i<3 else 2.8,p=1.4,nmax=22); chord([m+12 for m in c[-3:]],t+s,d+.8,.050,.9,1.3 if i<3 else 2.8,choir,.9); chord(c[1:3],t+s,d+.5,.055,.7,1.1 if i<3 else 2.6,strings,.6)
        mu.add(flute([(81,t+1.85,1.3),(78,t+3.15,.6),(76,t+3.75,.55),(78,t+4.3,1.5),(81,t+5.8,.5),(83,t+6.3,1.2),(81,t+7.5,.6),(78,t+8.1,2.6)],4),t+1.85,.19,1.,.1)
        arp=((57,64,69,73,76,73,69,64),(59,66,69,74,78,74,69,66),(55,62,67,71,74,71,67,62),(62,69,74,78,81,78,74,69))
        for i in range(int((E-2.2)/.275)): s=1.7+i*.275; c=arp[min(int((s-1.7)/2.2),3)]; mu.add(pluck(c[i%8]+(12 if s>6 and i%2 else 0),2.6,.42+.1*(i%4==0),'harp',i),t+s,.15*min(1,max(0,(E-s)/4)),.6,.55*math.sin(i*.7))
        for i,(s,m) in enumerate(((4.4,93),(5.9,90),(7.2,98),(8.6,95),(9.7,93),(10.6,102))): (mu.add(pluck(m,4.,.4,'bell',i+40),t+s,.055,1.3,(-1)**i*.6,.4) if s<E-1 else None)
    # ================================================================= sound design
    if has('s01'):
        e=en['s01']; n=int((e+.8)*SR); t=np.arange(n)/SR; r=noise(n,2,1); fx.add(lp(r,90)*(np.clip(t/4,0,1)*(.5+.5*slow(n,.4,3)))[:,None],0,.32); w=np.clip((t-(e-8.5))/8.5,0,1)**2.2*np.clip((e+.75-t)/.75,0,1); fx.add(sweep(noise(n,1,2),180+900*w+350*slow(n,1.2,4)*w,.75,1)*w[:,None],0,1.35,.15)
        q=np.exp(-((t-(e-.05))/.55)**2); fx.add(sweep(noise(n,.6,7),500+1500*q,.6,0)*q[:,None],0,.42,.1)
    if has('s02'):
        t0=st['s02']; X=8.2; n=int(8.6*SR); t=np.arange(n)/SR; w=np.clip(1-t/6.5,0,1)**1.3*.8+.2; en_=np.clip((X+.02-t)/.05,0,1); fx.add(sweep(noise(n,1,12),260+700*w+300*slow(n,1.,14),.7,1)*(w*en_*np.clip(t/.1,0,1))[:,None],t0,1.0,.1)
        s=np.clip((t-2.2)/4.6,0,1)**1.6; sw=.45+.55*(.5+.5*np.sin(2*np.pi*t/2.9+1.))**1.5; fx.add((bp(noise(n,.8,15),160,5200)*(sw*s*en_)[:,None]+lp(noise(n,1.6,16),220)*(s*en_)[:,None]*.9),t0,.95,.12); lap=np.zeros((n,2),'f4'); b=bubbles(8.4,lambda q:1+9*max(q-5.6,0),17,500,2300)[:n]; lap[:len(b)]=b; fx.add(lap*en_[:,None],t0,.30,.2)
        # plunge
        m=int(3.2*SR); u=np.arange(m)/SR; sp_=sweep(noise(m,.5,18),4200*np.exp(-u*3.6)+190,.7,0)*(np.exp(-u*2.3)*np.minimum(u/.012,1))[:,None]; fx.add(sp_,t0+X-.02,1.35,.35); fx.add(drum(70,31,2.6,.1,.4,2.2,5),t0+X,.55,.3); fx.add(bubbles(4.6,lambda q:75*math.exp(-q*1.15)+2,19,180,1300)*1.,t0+X+.02,.55,.35)
    if has('s02') or has('s04') or has('s05') or has('s06'):
        a=st['s02']+8.2 if has('s02') else min(st[k] for k in ('s04','s05','s06') if has(k)); b=max(en[k] for k in ('s02','s04','s05','s06') if has(k)); n=int((b-a)*SR); t=np.arange(n)/SR; g=np.clip(t/.8,0,1)*np.clip((n/SR-t)/.6,0,1); fx.add((lp(noise(n,1.8,21),180)*(.7+.3*slow(n,.35,22))[:,None]+bp(noise(n,1,23),200,520)*(.18*slow(n,.5,24))[:,None])*g[:,None],a,.62); fx.add(lp(bubbles(b-a,1.3,25,220,900),1200)[:n]*g[:len(g),None],a,.20,.6)
    if has('s04'):
        t0=st['s04']
        for i,(d,L) in enumerate(((4.3,1.5),(6.0,1.2),(7.3,.95),(8.25,.75),(9.0,.6),(9.6,.5),(10.1,.45))): n=int(L*SR); u=np.arange(n)/n; f=95-42*u+14*np.sin(u*9); x=np.sin(2*np.pi*np.cumsum(f)/SR)*np.sin(np.pi*u)**1.3; sq=sweep(noise(n,1.2,30+i),240+500*np.sin(np.pi*u)**2,2.2,1)*(np.sin(np.pi*u)**2*(.6+.4*np.sin(2*np.pi*13*u*L)))[:,None]; fx.add(x.astype('f4'),t0+d,.34,.15); fx.add(sq,t0+d,.50,.3)
        for i in range(int(12.6/.92)):                                    # a heartbeat-like pulse grows out of the dark
            s=2.4+i*.92; (fx.add(drum(58,42,.7,.0,.05,7.,i),t0+s,.20*min(1,(i+1)/6),.15),fx.add(drum(52,38,.7,.0,.05,8.,i+50),t0+s+.21,.13*min(1,(i+1)/6),.15))
    if has('s05'):
        t0=st['s05']
        for i,(s,f,d,g) in enumerate(((1.6,310,2.1,.05),(5.0,240,2.6,.055))): n=int(d*SR); u=np.arange(n)/n; ff=f*(1+.45*np.sin(np.pi*u)*np.cos(u*3.1)); x=(np.sin(2*np.pi*np.cumsum(ff)/SR)+.3*np.sin(4*np.pi*np.cumsum(ff)/SR))*np.sin(np.pi*u)**1.5; fx.add(x.astype('f4'),t0+s,g*.6,2.2,-.5+i,.25)
    if has('s06'):
        t0=st['s06']; r=np.random.default_rng(6); n=int(7.*SR); o=np.zeros((n,2),'f4')
        for _ in range(170): i=int(r.uniform(.3,6.6)*SR); k=int(.004*SR); x=r.normal(0,1,k)*np.exp(-np.arange(k)/SR*1500)*r.lognormal(-2.6,.7); a=r.uniform(0,1.57); o[i:i+k,0]+=x*math.cos(a); o[i:i+k,1]+=x*math.sin(a)
        fx.add(hp(o,1800),t0,.45,.5); m=int(3.4*SR); u=np.arange(m)/SR; q=np.exp(-((u-2.25)/.62)**2); fx.add(sweep(noise(m,1.4,41),130+520*q,.9,0)*q[:,None],t0+3.75,1.15,.2)
    if has('s07'):
        t0=st['s07']; n=int(5.6*SR); t=np.arange(n)/SR; g=np.clip(t/.6,0,1)*np.clip((5.5-t)/.8,0,1); fx.add(bp(noise(n,.9,171),200,2200)*(g*(.20+.30*slow(n,.5,172)))[:,None],t0,.30); lap=.35+.65*(.5+.5*np.sin(2*np.pi*t/1.72+.4))**2; fx.add(bp(noise(n,.8,173),350,3600)*(g*lap*(.5+.5*slow(n,2.2,174)))[:,None],t0,.34,.15); q=lp(bubbles(5.6,lambda x:3+16*math.exp(-((x-.9)/.5)**2),175,350,1500),3500)[:n]; fx.add(q*g[:len(q),None],t0,.20,.25)
        w=int(1.9*SR); u=np.arange(w)/w; fx.add(sweep(noise(w,.7,176),420+1300*np.sin(np.pi*u),.8,1)*(np.sin(np.pi*u)**1.7)[:,None],t0+.15,.75,.2)                              # the head breaks the surface
        r=np.random.default_rng(177)
        for _ in range(46): x=.9+4.3*r.beta(1.,1.9); fx.add(bubble(r.uniform(900,3100),r.uniform(.025,.06),r.uniform(.2,.7)),t0+x,r.uniform(.05,.17),.45,r.uniform(-.7,.7))
        for i,(x,p) in enumerate(((.65,.25),(1.51,-.25),(2.37,.3),(3.23,-.3),(4.09,.35),(4.95,-.35))):                                                                       # fins pressed into wet mud
            m=int(.42*SR); u=np.arange(m)/SR; k=.6+.08*i; fx.add((sweep(noise(m,.9,180+i),900*np.exp(-u*9)+190,1.3,1)*(np.minimum(u/.02,1)*np.exp(-u*9))[:,None]),t0+x-.02,1.5*k,.2,p); fx.add((sweep(noise(m,.5,190+i),500+2600*u/.42,2.2,1)*(np.exp(-((u-.20)/.055)**2))[:,None]),t0+x+.02,.30*k,.2,p); fx.add(drum(84,52,.35,.05,.2,16.,i),t0+x,.20*k,.15,p)
        for x,d,f0,f1,g_ in ((1.75,.55,1500,520,.42),(2.75,.95,480,1500,.50),(4.05,.80,1300,480,.36)):                                                                    # its first breaths of air
            m=int(d*SR); u=np.arange(m)/m; fx.add((sweep(noise(m,.5,int(x*100)),f0+(f1-f0)*u,1.5,1)*(np.sin(np.pi*u)**1.3*(.75+.25*np.sin(2*np.pi*34*u*d)))[:,None]),t0+x,g_,.2)
    if has('s08a') or has('s08b') or has('s08c'):
        a=min(st[k] for k in ('s08a','s08b','s08c') if has(k)); b=max(en[k] for k in ('s08a','s08b','s08c') if has(k)); n=int((b-a)*SR); t=np.arange(n)/SR; g=np.clip(t/.7,0,1)*np.clip((n/SR-t)/.3,0,1); fx.add(bp(noise(n,1,51),220,2400)*(g*(.25+.35*slow(n,.6,52)))[:,None],a,.42); r=np.random.default_rng(53)
        # insects and distant calls
        c=np.arange(n)/SR; ins=np.sin(2*np.pi*5150*c)*(np.maximum(np.sin(2*np.pi*31*c),0)**2)*(np.sin(2*np.pi*.8*c)>-.3)+.7*np.sin(2*np.pi*4380*c)*np.maximum(np.sin(2*np.pi*22*c+1),0)**2; fx.add((ins*g*(.4+.6*slow(n,.3,54))).astype('f4'),a,.0055,.6,.3)
        for i in range(13):
            s=r.uniform(.6,b-a-2.8); f=r.uniform(900,2300); d=r.uniform(.12,.34); m=int(d*SR); u=np.arange(m)/m; k=r.integers(1,4)
            for q in range(k): ff=f*(1+r.uniform(-.25,.35)*u+.06*np.sin(2*np.pi*u*r.uniform(2,6))); fx.add((np.sin(2*np.pi*np.cumsum(ff)/SR)*np.sin(np.pi*u)**1.5).astype('f4'),a+s+q*(d+.07),.010,2.6,r.uniform(-.9,.9),.3)
    if has('s08a'):
        t0=st['s08a']; low=((95,.35,1.),(240,.3,.75),(520,.35,.35),(1200,.4,.08))
        fx.add(growl(1.7,58,61,low,.35,lambda u:.85+.35*np.sin(np.pi*u)**.7),t0+1.25,.20,.8,-.35); fx.add(growl(1.5,49,62,low,.35,lambda u:.9+.28*np.sin(np.pi*u)),t0+3.7,.16,.9,.4)
        for s,p in ((2.5,-.5),(4.4,.6)): m=int(.75*SR); u=np.arange(m)/m; f=1150*(1+.35*np.sin(np.pi*u)**.6)*(1+.03*np.sin(2*np.pi*27*u)); x=np.sign(np.sin(2*np.pi*np.cumsum(f)/SR))*.4+np.sin(2*np.pi*np.cumsum(f)/SR); fx.add(bp((x*np.sin(np.pi*u)**.8).astype('f4'),700,4200),t0+s,.016,2.8,p,.3)
        for i in range(9): fx.add(drum(44,32,.9,.05,.5,6.,70+i),t0+.5+i*.58+r.uniform(-.06,.06),.13,.3,r.uniform(-.5,.5))
    if has('s08b'):
        t0=st['s08b']; fx.add(drum(46,27,2.6,.22,1.1,2.3,80),t0+1.78,1.05,.45); m=int(.9*SR); u=np.arange(m)/SR; fx.add(bp(noise(m,.4,81),300,3800)*(np.exp(-u*7)*np.minimum(u/.01,1))[:,None],t0+1.80,.30,.3); fx.add(crackle(.9,lambda q:60*math.exp(-q*5),82),t0+1.82,.16,.3)
        for s,d,g in ((.45,1.1,.30),(5.55,.9,.22)): m=int(d*SR); u=np.arange(m)/m; fx.add(sweep(noise(m,.7,83),420+700*np.sin(np.pi*u),1.1,1)*(np.sin(np.pi*u)**1.4)[:,None],t0+s,g*1.6,.3)
        fx.add(growl(2.9,31,84,rough=.75,contour=lambda u:.8+.55*np.sin(np.pi*u**.8)),t0+3.35,.52,.45); fx.add(growl(1.3,40,85,rough=.8,contour=lambda u:1.1-.4*u),t0+6.1,.30,.45)
    if has('s08c'):
        t0=st['s08c']; F=3.12; m=int((F+.3)*SR); u=np.linspace(0,1,m); fx.add((lp(noise(m,1.8,91),120)*2.2+bp(noise(m,1,92),120,900)*.9)*(u**2.4*np.clip((1-u)/.04,0,1))[:,None],t0,1.6,.2); m2=int(1.1*SR); v=np.arange(m2)/m2; fx.add(sweep(noise(m2,.7,93),420+650*np.sin(np.pi*v),1.1,1)*(np.sin(np.pi*v)**1.4)[:,None],t0+.45,.45,.3); fx.add(growl(1.2,36,94,rough=.7,contour=lambda q:1.15-.35*q),t0+2.0,.24,.4)
        m=int(4.2*SR); w=np.arange(m)/SR; fx.add(drum(60,22,4.,.5,1.6,1.15,95),t0+F,.95,.55); fx.add(sweep(noise(m,1.2,96),2600*np.exp(-w*2.6)+70,.7,0)*(np.exp(-w*1.7))[:,None],t0+F,1.45,.5); fx.add((np.sin(2*np.pi*5600*w)*np.exp(-w*1.1)*np.minimum(w/.2,1)).astype('f4'),t0+F+.12,.014,.3)
    if has('s09'):
        t0=st['s09']-.9; n=int(6.9*SR); t=np.arange(n)/SR; g=np.clip(t/1.3,0,1)*np.clip((6.7-t)/1.0,0,1); gu=.55+.45*slow(n,.55,201); fx.add((bp(noise(n,.8,202),160,1800)*(g*(.5+.6*slow(n,1.1,203)))[:,None]),t0,.52,.1); fx.add(sweep(noise(n,.5,204),330+520*gu+90*slow(n,3.,205),7.,1)*(g*gu**1.6)[:,None],t0,.40,.35); fx.add(sweep(noise(n,.5,206),560+760*slow(n,.5,207),9.,1)*(g*slow(n,.7,208)**1.8)[:,None],t0,.24,.4); fx.add(hp(noise(n,.1,209),3500)*(g*(.25+.75*gu))[:,None],t0,.075,.1)
        for i,(x,p) in enumerate(((.31,-.2),(.82,-.35),(1.33,.15),(1.85,.05),(2.36,-.15),(2.87,-.3),(3.38,.2),(3.90,.1),(4.41,-.1))):                                    # heavy feet in deep snow
            m=int(.55*SR); u=np.arange(m)/SR; k=.7+.06*i; gr=slow(m,95,210+i)**2; fx.add(bp(noise(m,.4,220+i),500,5200)*(np.minimum(u/.05,1)*np.exp(-np.maximum(u-.05,0)*8)*gr)[:,None],st['s09']+x-.04,.62*k,.2,p); fx.add(drum(50,34,.7,.0,.25,7.,230+i),st['s09']+x,.34*k,.25,p)
        fx.add(growl(1.9,27,240,((78,.3,1.),(170,.3,.7),(420,.35,.25)),.30,lambda u:1.+.22*np.sin(np.pi*u)),st['s09']+2.2,.30,.6,.1)
    if has('s10') or has('s11') or has('s12'):
        a=min(st[k] for k in ('s10','s11','s12') if has(k)); b=T; n=int((b-a)*SR); t=np.arange(n)/SR; g=np.clip(t/1.2,0,1)*np.clip((n/SR-t)/2.5,0,1); cr=np.sin(2*np.pi*4250*t+2*np.sin(2*np.pi*4*t))*(np.maximum(np.sin(2*np.pi*27*t),0)**1.5)*((t*1.9)%1<.42)+.6*np.sin(2*np.pi*3820*t)*(np.maximum(np.sin(2*np.pi*24*t+1),0)**1.5)*((t*1.63+.4)%1<.38); fx.add((cr*g).astype('f4'),a,.0085,.5,-.4); fx.add(bp(noise(n,1,101),150,1100)*(g*(.25+.5*slow(n,.45,102)))[:,None],a,.26)
    if has('s10'):
        t0=st['s10']
        for i,(s,v) in enumerate(((.55,.75),(1.35,.9),(2.15,1.2))):
            m=int(.5*SR); u=np.arange(m)/SR; r=np.random.default_rng(110+i); x=sum(a_*np.sin(2*np.pi*f*r.uniform(.97,1.03)*u+r.uniform(0,6))*np.exp(-u*d) for f,a_,d in ((1480,.5,60),(2230,.8,75),(3360,.8,85),(4710,.6,110),(6900,.4,150)))+r.normal(0,1,m)*np.exp(-u*230)*1.3; fx.add((x*np.minimum(u/.0004,1)).astype('f4'),t0+s-.004,.42*v,.35,.05); sc=bp(noise(m,.0,115+i),1800,9000)*(np.exp(-((u-.030)/.022)**2))[:,None]; fx.add(sc,t0+s,1.0*v,.2); fz=hp(noise(m,.0,120+i),4200)*(np.exp(-u*11)*np.minimum(u/.01,1))[:,None]*slow(m,60,i)[:,None]; fx.add(fz,t0+s+.01,.34*v,.2); fx.add(drum(150,95,.3,.1,.2,22,i),t0+s,.16*v,.2)
        fx.add(crackle(2.9,lambda q:1+9*q/2.9,130),t0+2.3,.09,.2)
    if has('s11'):
        t0=st['s11']; n=int(6.4*SR); t=np.arange(n)/SR; S_=lambda a,b,x:(lambda q:q*q*(3-2*q))(np.clip((x-a)/(b-a),0,1)); bl=np.maximum(S_(.55,.80,t)*S_(1.95,1.70,t)*.8,S_(2.55,2.80,t)*S_(3.75,3.50,t)); fx.add((bp(noise(n,.35,141),280,3600)*.8+sweep(noise(n,.6,142),700+500*bl,1.6,1)*.5)*(bl*(.85+.15*slow(n,14,143)))[:,None],t0,.62,.12)
        for s,d in ((.12,.42),(2.12,.42)): m=int(d*SR); u=np.arange(m)/m; fx.add(bp(noise(m,.3,144),500,4200)*(np.sin(np.pi*u)**1.6)[:,None],t0+s,.20,.12)
        fx.add(crackle(6.4,lambda q:3+16*float(np.interp(q,[0,.6,1.9,2.6,3.5,4.2,6.4],[.1,.5,.4,.8,1.6,1.3,1.1])),145),t0,.22,.15); m=int(1.5*SR); u=np.arange(m)/SR; fx.add(sweep(noise(m,.8,146),160+1500*np.exp(-((u-.42)/.20)**2),.8,0)*(np.clip(u/.35,0,1)**1.5*np.exp(-np.maximum(u-.42,0)*3.2))[:,None],t0+3.30,1.5,.25)
        k=np.clip((t-3.5)/.5,0,1); fx.add(lp(noise(n,1.3,147),420)*(k*(.55+.45*slow(n,11,148))*np.clip((6.4-t)/.5,0,1))[:,None],t0,.55,.1)
    if has('s12'):
        t0=st['s12']; d=T-t0; n=int(d*SR); t=np.arange(n)/SR; g=np.clip(t/.6,0,1)*np.interp(t,[0,3.4,8.,d-1.,d],[1,1,.42,.2,0]); c=crackle(d,lambda q:26.,151); fx.add(c*g[:len(c),None],t0,.30,.22); fx.add((lp(noise(n,1.4,152),380)*(.5+.5*slow(n,9,153))[:,None]+bp(noise(n,.8,154),400,1800)*(.10*slow(n,13,155))[:,None])*g[:,None],t0,.80,.12)
        for i,(s,v) in enumerate(((2.2,.6),(4.7,.8),(6.1,.5),(7.3,.55))): fx.add(crackle(.35,lambda q:70*math.exp(-q*12),160+i),t0+s,.42*v,.3)
    return mu,fx,st,en,T
def master(mu,fx,T,verbose=True):
    t0=time.time(); m=mu.dry+reverb(mu.wet,4.2,.03,.45)*.62; f=fx.dry+reverb(fx.wet,2.6,.02,.6,9)*.5; tilt=lambda P,G:(lambda k:np.interp(np.log2(k),np.log2(P),G)); m=eq(hp(m,24),tilt((30,55,110,260,1100,7000,16000),(.26,.40,.85,1.30,2.0,2.1,1.6))); f=eq(hp(f,22),tilt((25,50,120,400,2500,9000),(.42,.62,.95,1.25,1.35,1.1)))
    rms=lambda x:np.sqrt((x**2).mean())
    # the music ducks a little under loud events
    e=np.sqrt(sosfiltfilt(butter(2,3.,'low',fs=SR,output='sos'),(f**2).mean(1)).clip(0)); duck=1/(1+1.6*np.clip(e-.05,0,.5)); x=m*duck[:,None]*1.0+f
    x=x*10**(-1.5/20); pk=np.abs(x).max(1); w=int(.004*SR); from scipy.ndimage import maximum_filter1d,uniform_filter1d; g=np.minimum(1,.80/np.maximum(maximum_filter1d(pk,2*w+1),1e-6)); g=uniform_filter1d(np.minimum.reduce([g,np.r_[g[w:],np.ones(w)]]),2*w+1); x=x*g[:,None]; n=len(x); fo=int(.25*SR); x[-fo:]*=np.linspace(1,0,fo)[:,None]
    if verbose: print('music rms',rms(m).round(3),'fx rms',rms(f).round(3),'peak before limiter',pk.max().round(2),'mean limiter gain',g.mean().round(3),round(time.time()-t0,1),'s')
    return x.astype('f4')
def write(path,x):
    from scipy.io import wavfile
    wavfile.write(path,SR,(np.clip(x,-1,1)*(2**31-1)).astype('i4'))
if __name__=='__main__':
    t0=time.time(); names=sys.argv[2].split(',') if len(sys.argv)>2 and sys.argv[2]!='all' else None; mu,fx,st,en,T=build(names); print('synth',round(time.time()-t0,1),'s, length',round(T,2)); x=master(mu,fx,T); write(sys.argv[1],x)
    b=[np.sqrt((x[int(i*SR):int((i+2)*SR)]**2).mean()) for i in np.arange(0,T-1,2)]; print('dB per 2 s:',' '.join(f'{20*math.log10(max(v,1e-5)):.0f}' for v in b))
