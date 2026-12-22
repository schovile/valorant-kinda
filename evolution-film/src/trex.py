"""T. rex: scanned figure rescaled to 12 m, bent along its own spine curve, re-shaded as living skin."""
from cyc import *
import bmesh
def sm(a,b,x): t=np.clip((np.asarray(x,float)-a)/(b-a),0,1); return t*t*(3-2*t)
def load_dino(name,length,axis=0,flip=False,merge=1e-6):
    o=gso(name); me=o.data; bm=bmesh.new(); bm.from_mesh(me); bmesh.ops.remove_doubles(bm,verts=bm.verts,dist=merge); bm.to_mesh(me); bm.free()
    n=len(me.vertices); co=np.empty(n*3,'f4'); me.vertices.foreach_get('co',co); co=co.reshape(-1,3).astype('f8'); mn,mx=co.min(0),co.max(0); k=length/(mx-mn)[axis]; co=(co-np.array([(mn[0]+mx[0])/2,(mn[1]+mx[1])/2,mn[2]]))*k
    if flip: co=co*np.array([-1,-1,1])
    me.vertices.foreach_set('co',co.astype('f4').ravel()); setrest(me,co); me.update()
    for p in me.polygons: p.use_smooth=True
    return o,co
def setrest(me,co):
    """remember the undeformed position of every vertex, so that procedural skin detail stays glued to the body"""
    a=me.attributes.get('rest') or me.attributes.new('rest','FLOAT_VECTOR','POINT'); a.data.foreach_set('vector',np.asarray(co,'f4').ravel())
def skin(name,tex,scale_bump=.012,rough=.52,tint=(1,1,1),micro=55.,sss=.04,sat=1.,val=1.,wet=0.):
    m=bpy.data.materials.new(name); m.use_nodes=True; nt=m.node_tree; N=nt.nodes; L=nt.links; b=N['Principled BSDF']; t=N.new('ShaderNodeTexImage'); t.image=bpy.data.images.load(tex); t.interpolation='Cubic'
    hs=N.new('ShaderNodeHueSaturation'); hs.inputs['Saturation'].default_value=sat; hs.inputs['Value'].default_value=val; L.new(t.outputs[0],hs.inputs['Color']); mx=N.new('ShaderNodeMix'); mx.data_type='RGBA'; mx.blend_type='MULTIPLY'; mx.inputs[0].default_value=1; L.new(hs.outputs[0],mx.inputs[6]); mx.inputs[7].default_value=(*tint,1); L.new(mx.outputs[2],b.inputs['Base Color'])
    bw=N.new('ShaderNodeRGBToBW'); L.new(t.outputs[0],bw.inputs[0]); tc=N.new('ShaderNodeAttribute'); vo=N.new('ShaderNodeTexVoronoi'); vo.feature='DISTANCE_TO_EDGE'; vo.inputs['Scale'].default_value=micro; tc.attribute_name='rest'; L.new(tc.outputs['Vector'],vo.inputs['Vector'])
    pw=N.new('ShaderNodeMath'); pw.operation='POWER'; pw.inputs[1].default_value=.35; L.new(vo.outputs[0],pw.inputs[0]); b1=N.new('ShaderNodeBump'); b1.inputs['Strength'].default_value=.55; b1.inputs['Distance'].default_value=scale_bump*3.2; L.new(bw.outputs[0],b1.inputs['Height']); b2=N.new('ShaderNodeBump'); b2.inputs['Strength'].default_value=.30; b2.inputs['Distance'].default_value=.006; L.new(pw.outputs[0],b2.inputs['Height']); L.new(b1.outputs[0],b2.inputs['Normal']); L.new(b2.outputs[0],b.inputs['Normal'])
    no=N.new('ShaderNodeTexNoise'); no.inputs['Scale'].default_value=1.7; no.inputs['Detail'].default_value=3; L.new(tc.outputs['Vector'],no.inputs['Vector']); mr=N.new('ShaderNodeMapRange'); mr.inputs[1].default_value=.3; mr.inputs[2].default_value=.7; mr.inputs[3].default_value=rough-.14-wet; mr.inputs[4].default_value=rough+.12-wet; L.new(no.outputs[0],mr.inputs[0]); L.new(mr.outputs[0],b.inputs['Roughness'])
    b.inputs['Subsurface Weight'].default_value=sss; b.inputs['Subsurface Radius'].default_value=(.12,.04,.02); b.inputs['Specular IOR Level'].default_value=.45; return m
class Spine:
    """bend a mesh along its own centre line. curvature is given per control station as (yaw,pitch,roll) in degrees accumulated away from the pelvis"""
    def __init__(s,co,stations,body_z,pelvis_x,leg_z,leg_x):
        s.co=co; s.st=np.array(stations,float); s.xp=pelvis_x; x=co[:,0]; g=np.linspace(x.min(),x.max(),61); c=[]
        for q in g:
            m=(np.abs(x-q)<.30)&(co[:,2]>np.interp(q,body_z[0],body_z[1])); c.append(co[m].mean(0) if m.sum()>3 else [q,np.nan,np.nan])
        c=np.array(c); ok=~np.isnan(c[:,1]); cy=np.interp(g,g[ok],c[ok,1]); cz=np.interp(g,g[ok],c[ok,2]); k=np.ones(5)/5; pad=lambda a:np.convolve(np.r_[[a[0]]*2,a,[a[-1]]*2],k,'valid'); s.g=g; s.C=np.stack([g,pad(cy),pad(cz)],-1)
        leg=sm(leg_z[1],leg_z[0],co[:,2])*sm(leg_x[0]-.5,leg_x[0]+.2,x)*sm(leg_x[1]+.5,leg_x[1]-.2,x); s.sx=x*(1-leg)+pelvis_x*leg
    def pose(s,yaw,pitch,roll,root=(0,0,0),lift=0.):
        """arrays per station; positive station side = +x (tail), negative = head; values are total angles reached at that station relative to the pelvis"""
        g=s.g; f=lambda v:np.interp(g,s.st,v); from_=np.radians(np.stack([f(yaw),f(pitch),f(roll)],-1)); k=np.array([.06,.24,.40,.24,.06]); from_=np.stack([np.convolve(np.pad(from_[:,i],2,'edge'),k,'valid') for i in range(3)],-1)
        cy,sy=np.cos(from_[:,0]),np.sin(from_[:,0]); cp,sp=np.cos(from_[:,1]),np.sin(from_[:,1]); cr,sr=np.cos(from_[:,2]),np.sin(from_[:,2]); Z=np.zeros_like(cy); O=Z+1
        Rz=np.stack([np.stack([cy,-sy,Z],-1),np.stack([sy,cy,Z],-1),np.stack([Z,Z,O],-1)],-2); Ry=np.stack([np.stack([cp,Z,sp],-1),np.stack([Z,O,Z],-1),np.stack([-sp,Z,cp],-1)],-2); Rx=np.stack([np.stack([O,Z,Z],-1),np.stack([Z,cr,-sr],-1),np.stack([Z,sr,cr],-1)],-2); R=Rz@Ry@Rx
        i0=int(np.argmin(np.abs(g-s.xp))); C=s.C; N=C.copy()
        for i in range(i0+1,len(g)): N[i]=N[i-1]+(R[i-1]+R[i])/2@(C[i]-C[i-1])
        for i in range(i0-1,-1,-1): N[i]=N[i+1]+(R[i+1]+R[i])/2@(C[i]-C[i+1])
        u=(s.sx-g[0])/(g[1]-g[0]); i=np.clip(u.astype(int),0,len(g)-2); w=(u-i)[:,None]; Cc=C[i]*(1-w)+C[i+1]*w; Nc=N[i]*(1-w)+N[i+1]*w; Rm=R[i]*(1-w[...,None])+R[i+1]*w[...,None]; q=s.co-Cc; return Nc+np.einsum('nij,nj->ni',Rm,q)+np.array(root)+np.array([0,0,lift])
def longtail(co,x0=2.6,grow=.52,slim=.93):
    """the scanned figure ends in a raised stump: lengthen the tail, let it taper, and carry it level"""
    x=co[:,0]; xe=x.max(); m=(x>x0-.4)&(co[:,2]>1.9); g=np.linspace(x0-.2,xe-.02,30); C=np.array([co[m&(np.abs(x-q)<.17)][:,1:].mean(0) for q in g]); py,pz=(np.polyfit(g,C[:,i],3) for i in range(2)); q=x>x0; X=x[q]; u=(X-x0)/(xe-x0); xn=x0+(xe-x0)*(u+grow*u**2); o=co.copy(); sc=1-slim*u**1.7
    for i,p,kp in ((1,py,.45),(2,pz,.30)):
        c=np.polyval(p,X); c0=np.polyval(p,x0); s0=np.polyval(np.polyder(p),x0); line=c0+s0*(X-x0); new=c0+s0*(xn-x0)*(1-.35*u)+kp*(c-line)*(1-.5*u); o[q,i]=new+(co[q,i]-c)*sc
    o[q,0]=xn; return o
class Rex:
    ST=[-6.2,-4.7,-4.1,-3.5,-2.9,-2.0,-1.0,0.,1.0,2.2,3.4,4.9,7.9]
    def __init__(s,sub=2):
        s.o,s.co=load_dino('Dino_3',12.); s.co=longtail(s.co); s.o.data.vertices.foreach_set('co',s.co.astype('f4').ravel()); setrest(s.o.data,s.co); s.o.data.update(); s.o.data.materials.clear(); s.o.data.materials.append(skin('rex',D+'dl/gso/Dino_3/texture.png',rough=.50,tint=(.86,.80,.70),sat=.80,micro=9.,wet=.02)); s.sp=Spine(s.co,s.ST,([-6,-4.3,-3.3,-2.4,2.2,3.0,6],[2.9,3.1,2.9,2.75,2.75,2.5,3]),0.,(2.3,3.0),(-2.7,2.3))
        m=s.o.modifiers.new('s','SUBSURF'); m.levels=0; m.render_levels=sub
    def set(s,head_yaw=0,head_pitch=0,head_roll=0,tail_yaw=0,tail_pitch=0,breath=0,root=(0,0,0)):
        z=np.zeros(13); y=z.copy(); p=z.copy(); r=z.copy(); y[:6]=np.array([1,1,.82,.52,.24,.05])*head_yaw; p[:6]=np.array([1,1,.70,.40,.16,.03])*head_pitch; r[:6]=np.array([1,1,.6,.25,.05,0])*head_roll; y[8:]=np.array([.04,.18,.42,.72,1.])*tail_yaw; p[8:]=np.array([.03,.14,.36,.68,1.])*tail_pitch
        q=s.sp.pose(y,p,r,root); x=s.co[:,0]; b=np.exp(-((x+1.6)/1.3)**2)*sm(2.4,3.2,s.co[:,2]); q[:,1]+=np.sign(s.co[:,1])*np.minimum(np.abs(s.co[:,1])*2,1)*b*breath*.055; q[:,2]-=b*breath*.03*sm(4.,2.6,s.co[:,2]); s.q=q; me=s.o.data; me.vertices.foreach_set('co',q.astype('f4').ravel()); me.update()
if __name__=='__main__':
    import time
    s=reset(640,400,8,4,3); x=Rex(1); world((.55,.65,.8),.55); sun((.35,.65,.35),5,(1,.86,.66)); c=cam((0,-12,3),(0,0,3),45); ims=[]
    print('spine y',x.sp.C[::6,1].round(2),'z',x.sp.C[::6,2].round(2))
    for hy,hp,ty,(a,b) in [(0,0,0,((-1,-17,3.2),(0,0,2.8))),(38,0,-25,((-1,-17,3.2),(0,0,2.8))),(-30,-12,25,((-1,-17,3.2),(0,0,2.8))),(38,6,0,((-10,-9,3.4),(-4.2,-.6,3.9))),(20,-6,0,((-9.5,-4.6,4.0),(-5,-.6,4.1))),(0,0,0,((-9,-3,3.6),(-5,0,4.1)))]:
        x.set(hy,hp,0,ty,0); c.location=a; c.rotation_euler=(V(b)-V(a)).to_track_quat('-Z','Y').to_euler(); t=time.time(); ims.append(tone(render(D+'dino/v.exr'),.9)); print(round(time.time()-t,1),'s',flush=True)
    save(np.concatenate([np.concatenate(ims[:3],1),np.concatenate(ims[3:],1)]),D+'dino/rex1.png')
