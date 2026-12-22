import urllib.request,re,json,concurrent.futures as cf
B='https://sentinel-cogs.s3.us-west-2.amazonaws.com/'
def get(u): return urllib.request.urlopen(u,timeout=20).read()
def ls(p):
    s=get(B+'?list-type=2&delimiter=/&max-keys=1000&prefix='+p).decode()
    return re.findall('<CommonPrefixes><Prefix>(.*?)</Prefix>',s)
tiles=[f'55/M/{a}{b}' for a in 'ABCD' for b in 'RSTUV']+[f'55/N/{a}{b}' for a in 'ABCD' for b in 'ABC']+[f'54/M/{a}{b}' for a in 'XYZ' for b in 'BCDE']+[f'54/M/{a}{b}' for a in 'WXYZ' for b in 'STUV']+[f'54/N/{a}{b}' for a in 'YZ' for b in 'FGH']
def f(t):
    try: return [s for s in ls(f'sentinel-s2-l2a-cogs/{t}/2026/7/') if '_20260702_' in s]
    except Exception as e: return []
with cf.ThreadPoolExecutor(32) as ex: r=[x for y in ex.map(f,tiles) for x in y]
for s in r:
    j=json.loads(get(B+s+s.split('/')[-2]+'.json')); p=j['properties']; print(s,p['datetime'],p.get('eo:cloud_cover'),p.get('s2:nodata_pixel_percentage'),[round(v,2) for v in j['bbox']])
