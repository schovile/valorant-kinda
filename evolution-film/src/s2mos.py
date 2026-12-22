import os,sys,time,numpy as np,concurrent.futures as cf
os.environ.update(CURL_CA_BUNDLE='/root/.ccr/ca-bundle.crt',GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_TIMEOUT='20',GDAL_HTTP_MAX_RETRY='3',GDAL_CACHEMAX='256')
import rasterio
from rasterio.windows import from_bounds,Window
from rasterio.warp import reproject,Resampling
from rasterio.transform import from_origin
B='/vsicurl/https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/'
T=[f'55M{a}{b}' for a in 'BCD' for b in 'RSTUV']+['54MYB','54MZB','54MZC','54MZD','54MZE']
def path(t,b): return f"{B}{t[:2]}/{t[2]}/{t[3:]}/2026/7/S2C_{t}_20260702_0_L2A/{b}.tif"
def mosaic(x0,y1,w,h,res,tiles=T,bands=('B04','B03','B02'),workers=20):
    """x0,y1 = west,north edge in EPSG:32755; returns uint16 (h,w,3). Reads overviews only."""
    out=np.zeros((h,w,len(bands)),'u2'); dst=from_origin(x0,y1,res,res)
    def job(a):
        t,i=a
        for k in range(3):
            try:
                with rasterio.open(path(t,bands[i])) as d:
                    b=d.bounds
                    if d.crs.to_epsg()==32755:
                        l,r=max(b.left,x0),min(b.right,x0+w*res); bo,to=max(b.bottom,y1-h*res),min(b.top,y1)
                        if l>=r or bo>=to: return i,None,0,0
                        c0,c1=round((l-x0)/res),round((r-x0)/res); r0,r1=round((y1-to)/res),round((y1-bo)/res)
                        a=d.read(1,window=from_bounds(l,bo,r,to,d.transform),out_shape=(r1-r0,c1-c0),resampling=Resampling.average if res>10 else Resampling.nearest)
                        return i,a,r0,c0
                    n=int(round((b.right-b.left)/max(res,10)))
                    a=d.read(1,out_shape=(n,n),resampling=Resampling.average); o=np.zeros((h,w),'u2')
                    reproject(a,o,src_transform=from_origin(b.left,b.top,(b.right-b.left)/n,(b.top-b.bottom)/n),src_crs=d.crs,dst_transform=dst,dst_crs='EPSG:32755',src_nodata=0,dst_nodata=0,resampling=Resampling.bilinear)
                    return i,o,0,0
            except Exception as e: err=e
        print('fail',t,bands[i],repr(err)[:100],flush=True); return i,None,0,0
    jobs=[(t,i) for t in tiles for i in range(len(bands))]
    with cf.ThreadPoolExecutor(workers) as ex:
        for i,a,r0,c0 in ex.map(job,jobs):
            if a is None: continue
            o=out[r0:r0+a.shape[0],c0:c0+a.shape[1],i]; m=(o==0)&(a>0); o[m]=a[m]
    return out
if __name__=='__main__':
    t=time.time()
    m=mosaic(130000,9980000,3400,4800,100); np.save('s2/m100.npy',m); print(m.shape,round(time.time()-t),'s',[int(np.percentile(m[...,i][m[...,i]>0],p)) for i in range(3) for p in (1,50,99.5)])
    from PIL import Image
    im=(np.clip((m.astype('f4')-0)/9000,0,1)**(1/2.2)*255).astype('u1'); Image.fromarray(im).resize((1133,1600),Image.LANCZOS).save('s2/m100.jpg',quality=88)
