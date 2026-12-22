# find low-to-moderate cloud Sentinel-2 scenes over atolls near the Himawari sub-satellite point
import urllib.request,re,json,concurrent.futures as cf
B='https://sentinel-cogs.s3.us-west-2.amazonaws.com/'
def get(u): return urllib.request.urlopen(u,timeout=20).read()
def ls(p):
    s=get(B+'?list-type=2&delimiter=/&max-keys=1000&prefix='+p).decode()
    return re.findall('<CommonPrefixes><Prefix>(.*?)</Prefix>',s)
import math
def utm(lat,lon):
    import subprocess
    z=int((lon+180)//6)+1; return z
# MGRS tiles: Hermit/Ninigo Is. (55MBT/54M..), Palau 53P, Ulithi 54P, Woleai 55N?, Coral sea reefs 56K
zones=['54/M','55/M','53/P','53/N','54/P','54/N','55/N','56/K','55/K']
def sq(z): return z,[x.split('/')[-2] for x in ls(f'sentinel-s2-l2a-cogs/{z}/')]
with cf.ThreadPoolExecutor(9) as ex:
    for z,s in ex.map(sq,zones): print(z,len(s),' '.join(s)[:300])
