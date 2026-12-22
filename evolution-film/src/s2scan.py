import urllib.request,re,json,concurrent.futures as cf,sys
B='https://sentinel-cogs.s3.us-west-2.amazonaws.com/'
def get(u):
    for i in range(3):
        try: return urllib.request.urlopen(u,timeout=20).read()
        except Exception as e: err=e
    raise err
def ls(p):
    s=get(B+'?list-type=2&delimiter=/&max-keys=1000&prefix='+p).decode()
    return re.findall('<CommonPrefixes><Prefix>(.*?)</Prefix>',s)
tiles=sys.argv[1].split(',')
jobs=[]
with cf.ThreadPoolExecutor(48) as ex:
    yrs=[y for r in ex.map(lambda t: ls(f'sentinel-s2-l2a-cogs/{t}/'),tiles) for y in r if int(y.split('/')[-2])>=2020]
    mons=[m for r in ex.map(ls,yrs) for m in r]
    scs=[s for r in ex.map(ls,mons) for s in r]
    def meta(s):
        n=s.split('/')[-2]
        try:
            j=json.loads(get(B+s+n+'.json')); p=j['properties']
            return (n,p.get('eo:cloud_cover'),p.get('datetime'),p.get('sentinel:data_coverage',p.get('s2:nodata_pixel_percentage')),s)
        except Exception as e: return None
    res=[r for r in ex.map(meta,scs) if r]
json.dump(res,open('s2_'+sys.argv[2]+'.json','w'))
print(sys.argv[2],len(scs),len(res))
ok=[r for r in res if r[1] is not None and 2<r[1]<22 and (r[3] or 0)>97]
ok.sort(key=lambda r:r[1])
for r in ok[:14]: print(r[:4])
