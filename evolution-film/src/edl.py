"""One timeline for picture and sound. Frame numbers at 24 fps."""
FPS=24
#      name   parts [(file, first, last)]                               transition into the next shot
SHOTS=[('s01',[('s01.mkv',0,456),('s01b.mkv',0,86)],                    ('veil',0)),
       ('s02',[('s02.mkv',0,384)],                                      ('dissolve',34)),
       ('s04',[('s04d0.mkv',0,100),('s04d1.mkv',0,140),('s04d2.mkv',0,120)],('dissolve',32)),
       ('s05',[('s05.mkv',0,192)],                                      ('dissolve',26)),
       ('s06',[('s06.mkv',0,171)],                                      ('black',20)),
       ('s07',[('s07.mkv',0,123)],                                      ('dissolve',22)),
       ('s08a',[('s08a.mkv',0,135)],                                    ('cut',0)),
       ('s08b',[('s08b.mkv',0,183)],                                    ('cut',0)),
       ('s08c',[('s08c.mkv',0,87)],                                     ('flash',52)),
       ('s09',[('s09.mkv',0,115)],                                      ('black',18)),
       ('s10',[('s10.mkv',0,123)],                                      ('cut',0)),
       ('s11',[('s11.mkv',0,153)],                                      ('dissolve',18)),
       ('s12',[('s12.mkv',0,209)],                                      ('end',0))]
CREDITS=84
def timeline(names=None):
    """[(name, parts, start, length, transition, gap)] ; dissolves overlap, black/flash insert frames between two shots"""
    T=[];t=0; S=[s for s in SHOTS if names is None or s[0] in names]
    for i,(n,p,(k,d)) in enumerate(S):
        L=sum(b-a for _,a,b in p); T.append(dict(name=n,parts=p,start=t,len=L,trans=k if i<len(S)-1 else 'end',d=d if i<len(S)-1 else 0)); t+=L
        if i<len(S)-1: t+={'dissolve':-d,'black':d,'flash':d}.get(k,0)
    return T,t
def starts(names=None): return {q['name']:q['start']/FPS for q in timeline(names)[0]}
if __name__=='__main__':
    T,n=timeline()
    for q in T: print(q['name'],round(q['start']/FPS,2),'->',round((q['start']+q['len'])/FPS,2),q['trans'],q['d'])
    print('total',n,round(n/FPS,2),'s + credits',CREDITS/FPS)
