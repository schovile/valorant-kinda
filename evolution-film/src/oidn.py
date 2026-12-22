import ctypes as C, numpy as np, os
_d=os.path.dirname(os.path.abspath(__file__)); L=C.CDLL(_d+'/mamba/envs/tools/lib/libOpenImageDenoise.so'); P=C.c_void_p
L.oidnNewDevice.restype=P; L.oidnNewFilter.restype=P; L.oidnNewFilter.argtypes=[P,C.c_char_p]; L.oidnGetDeviceError.argtypes=[P,C.POINTER(C.c_char_p)]; L.oidnGetDeviceError.restype=C.c_int
for f in ('oidnCommitDevice','oidnCommitFilter','oidnExecuteFilter','oidnReleaseFilter'): getattr(L,f).argtypes=[P]; getattr(L,f).restype=None
L.oidnSetSharedFilterImage.argtypes=[P,C.c_char_p,P,C.c_int]+[C.c_size_t]*5; L.oidnSetFilterBool.argtypes=[P,C.c_char_p,C.c_bool]; L.oidnSetFilterInt.argtypes=[P,C.c_char_p,C.c_int]; L.oidnSetDeviceInt.argtypes=[P,C.c_char_p,C.c_int]; L.oidnSetDeviceBool.argtypes=[P,C.c_char_p,C.c_bool]
dev=L.oidnNewDevice(1); L.oidnSetDeviceInt(dev,b'numThreads',int(os.environ.get('NT','4'))); L.oidnSetDeviceBool(dev,b'setAffinity',False); L.oidnCommitDevice(dev); _c={}
def denoise(img,albedo=None,normal=None,hdr=True):
    img=np.ascontiguousarray(img,'f4'); h,w=img.shape[:2]; out=np.empty_like(img); f=L.oidnNewFilter(dev,b'RT')
    for n,a in ((b'color',img),(b'albedo',albedo),(b'normal',normal),(b'output',out)):
        if a is not None: a=np.ascontiguousarray(a,'f4'); _c[n]=a; L.oidnSetSharedFilterImage(f,n,a.ctypes.data,3,w,h,0,0,0)
    L.oidnSetFilterBool(f,b'hdr',hdr); L.oidnCommitFilter(f); L.oidnExecuteFilter(f); e=C.c_char_p(); c=L.oidnGetDeviceError(dev,C.byref(e)); L.oidnReleaseFilter(f)
    if c: raise RuntimeError(e.value)
    return out
