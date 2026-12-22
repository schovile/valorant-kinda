"""Minimal reader for Himawari Standard Data (AHI L1b full disk) on the NOAA open-data buckets."""
import urllib.request,bz2,struct,numpy as np,concurrent.futures as cf,re,os
def bucket(date): return 'noaa-himawari8' if date<'20221213' else 'noaa-himawari9'
def fetch(url,tries=4):
    for i in range(tries):
        try: return urllib.request.urlopen(url,timeout=60).read()
        except Exception as e: err=e
    raise err
def seg(date,hm,band,s,cache=None):
    b=bucket(date); sat='H08' if b.endswith('8') else 'H09'; r='R05' if band==3 else ('R10' if band in(1,2,4) else 'R20')
    n=f'HS_{sat}_{date}_{hm}_B{band:02d}_FLDK_{r}_S{s:02d}10.DAT.bz2'
    u=f'https://{b}.s3.amazonaws.com/AHI-L1b-FLDK/{date[:4]}/{date[4:6]}/{date[6:]}/{hm}/{n}'
    d=bz2.decompress(fetch(u))
    hl=struct.unpack_from('<I',d,70)[0]
    # block 2: size, block 3: projection, block 5: calibration
    o=struct.unpack_from('<H',d,1)[0]; nc,nl=struct.unpack_from('<HH',d,o+5)
    o3=o+struct.unpack_from('<H',d,o+1)[0]; sublon,cfac,lfac,coff,loff=struct.unpack_from('<dIIff',d,o3+3)
    o4=o3+struct.unpack_from('<H',d,o3+1)[0]; nav=struct.unpack_from('<12d',d,o4+3)
    o5=o4+struct.unpack_from('<H',d,o4+1)[0]
    bandno,wl,bits,err,out,gain,const,calb=struct.unpack_from('<HdHHHddd',d,o5+3)
    a=np.frombuffer(d,'<u2',nc*nl,hl).reshape(nl,nc)
    bad=(a==err)|(a==out)
    ref=(a.astype('f4')*gain+const)*calb
    ref[bad]=0
    return s,np.maximum(ref,0),dict(sublon=sublon,cfac=cfac,lfac=lfac,coff=coff,loff=loff,nav=nav,wl=wl,shape=(nl,nc))
def disk(date,hm,band,step=1,segs=range(1,11),threads=8):
    """Full-disk reflectance, box-averaged by `step`."""
    parts={}
    def job(s):
        s,r,m=seg(date,hm,band,s)
        if step>1:
            h,w=r.shape; r=r[:h//step*step,:w//step*step].reshape(h//step,step,w//step,step).mean((1,3))
        return s,r,m
    with cf.ThreadPoolExecutor(threads) as ex:
        for s,r,m in ex.map(job,segs): parts[s]=r; meta=m
    return np.concatenate([parts[s] for s in sorted(parts)]),meta
