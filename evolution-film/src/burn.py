"""fire simulations: camp = campfire (shot 12), bundle = burning grass in his hands (shot 11)"""
from flame import *
def sm(a,b,x): t=min(max((x-a)/(b-a),0),1); return t*t*(3-2*t)
w=sys.argv[1]
if w=='camp': run('camp',int(sys.argv[2]),70,Fire((92,92,150),.0112,3,buoy=15.,cool=2.1,eps=.05,visc=.030,kap=.006),spots(5,11,.20,.085),sub=4)
if w=='bundle':
    # t0 of the clip = 3.30 s of the shot; the flame catches with a small burst
    run('bundle',int(sys.argv[2]),1,Fire((76,76,124),.0031,4,buoy=15.,cool=6.4,eps=.02,visc=.050,kap=.030,wind=(.30,-.35)),spots(21,13,.047,.0165,1.6,4.2),sub=8,env=lambda t:sm(.10,.55,t)*(1+.12*math.exp(-((t-.6)/.2)**2)))

def blow11(t): b1=sm(.55,.80,t)*sm(1.95,1.70,t); b2=sm(2.55,2.80,t)*sm(3.75,3.50,t); return max(b1*.85,b2)
if w=='smoke11':
    # smoke from the smouldering bundle; he blows from +y (behind) towards -y, slightly down
    O=(0,.14)
    def jet(t,dt,f):
        k=blow11(t)
        n=f.n; y=(np.arange(n[1])-(n[1]-1)/2)*f.dx-O[1]; x=(np.arange(n[0])-(n[0]-1)/2)*f.dx; z=np.arange(n[2])*f.dx; wob=.012*math.sin(9*t)
        if k>.01: zc=.020-.35*(y); g=np.exp(-((x[:,None,None]-wob)/.030)**2-((z[None,None]-zc[None,:,None])/.030)**2)*np.clip((.13-y)/.03,0,1)[None,:,None]*np.exp(-np.maximum(-y,0)/.10)[None,:,None]; a=dt*k*26.; f.V-=(a*g).astype('f4'); f.W-=(a*.25*g).astype('f4')
        f.U+=(dt*.10*np.sin(1.7*t+z*9)[None,None]*(f.Y>.004)).astype('f4'); f.V+=(dt*.08*np.sin(1.1*t+z*7+1)[None,None]*(f.Y>.004)).astype('f4')
    s0=spots(12,5,.022,.011,.4,1.6); run('smoke11',int(sys.argv[2]),40,Fire((56,104,132),.0046,6,buoy=3.2,cool=.9,eps=.03,visc=.030,kap=.004,smoke=True,force=jet,off=O,base=3),s0,sub=3,env=lambda t:(.42+.45*blow11(t)*.6)*(1-.75*sm(3.45,3.9,t)))
if w=='smoke10':
    def dr(t,dt,f): z=np.arange(f.n[2])*f.dx; f.U+=(dt*.14*np.sin(1.3*t+z*11)[None,None]*(f.Y>.004)).astype('f4'); f.V+=(dt*.10*np.sin(.9*t+z*8+2)[None,None]*(f.Y>.004)).astype('f4')
    run('smoke10',int(sys.argv[2]),1,Fire((68,68,128),.0036,9,buoy=2.6,cool=.8,eps=.03,visc=.040,kap=.004,smoke=True,force=dr,base=3),spots(3,3,.010,.009,.4,1.4),sub=3,env=lambda t:.62*sm(.1,1.5,t))
