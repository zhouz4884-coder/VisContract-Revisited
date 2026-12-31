"""Supplemental audit with fixed predeclared evidence levels. Never replaces main labels."""
from bands import *
from blind import start,mask,annotation
from itertools import product

def value_type(x):
    s=clean(x)
    if re.fullmatch(DATE,s):return 'date'
    if re.fullmatch(CONTACT,s):return 'phone'
    if ratio(s)==1.:return 'numeric'
    if ratio(s)==0.:return 'letters'
    return 'mixed'
def occ(x,target):
    sy=fold(target)
    if not sy:return set()
    ans=set()
    for k,(line,loc,y) in enumerate(x.lines):
        buf='';pos=[]
        for i,c in enumerate(line):
            z=fold(c)
            pos.extend([i]*len(z));buf+=z
        offset=0
        while (j:=buf.find(sy,offset))>=0:
            offset=j+1
            a=pos[j];b=pos[j+len(sy)-1]
            if ((a==0 or not line[a-1].isalnum()) and (b+1==len(line) or not line[b+1].isalnum())
                and '|' not in line[a:b+1]):
                ans.add((k,loc[a],loc[b],y))
    return ans
def unique(x):
    # Overlapping answer aliases in a single row are one field.
    if not x:return None
    l,a,b,r=min(x)
    for k,u,v,ys in x:
        if k!=l or b<u or v<a:return None
        a,b=min(a,u),max(b,v)
    return l,a,b,r
def classify_more(blind,refs,m):
    grids={}
    out=[]
    for uid,(j,t,a,hist,cut) in blind.items():
        if j not in grids:grids[j]=list(map(layout,loadbox(j)['layouts']+getband(j)['pages']))
        alias=refs[j,t]
        rejected=fold(a) in set(map(fold,refs[j,1-t]|alias)) or cut or not a
        short=len(fold(a))<3
        counts=collections.Counter()
        for i,x in enumerate(grids[j]):
            bins=occ(x,a)
            by={z:occ(x,z) for z in alias}
            refs_pos=set().union(*by.values())
            tip=unique(bins);target=unique(refs_pos)
            counts['visible']+=int(bool(bins))
            counts['unique']+=int(tip is not None)
            counts['target_visible']+=int(bool(refs_pos))
            counts['target_unique']+=int(target is not None)
            counts['multi']+=int(bool(bins) and tip is None)
            counts['target_multi']+=int(bool(refs_pos) and target is None)
            counts['strict']+=int(x.hits(a)==1)
            if i>=2:counts['band']+=int(tip is not None)
            if not rejected and tip and target:
                k,u,v,y=tip;ii,b,c,z=target
                if k==ii and not(v<b or u>c):continue
                counts['both']+=1
                if any(value_type(label)==value_type(a) for label,points in by.items() if points):
                    counts['same_form']+=1
                    col=k!=ii and min(abs(b-u),abs(c-v))<=2*x.H and abs(k-ii)<=14
                    row=k==ii and max(u-c,b-v)>=2*x.H
                    if col or row:counts['aligned']+=1
        fields='visible unique target_visible target_unique multi target_multi strict band both same_form aligned'.split()
        stable=not short and not rejected and not counts['multi'] and not counts['target_multi'] and counts['aligned']>=2
        out.append(dict(blind_id=uid,short=int(short),excluded=int(bool(rejected)),**{k:counts[k] for k in fields},stable_proxy=int(stable)))
    return out
def run():
    log('supplement_link_begin',version=H(file(HERE/'supplement.py')))
    b,g,m,refs,q,grade,strata=start()
    blind,_=mask(b,g,m)
    old={int(r['blind_id']):r for r in csv.DictReader(io.StringIO(file(HERE/'blind_labels.csv').decode()))}
    check(len(old)==len(blind))
    rows=classify_more(blind,refs,m)
    sha=emit(HERE/'corroboration.csv',rows)
    put(HERE/'corroboration.seal.json',jd(dict(version=manifest(),procedure=H(file(HERE/'supplement.py')),source=H(file(HERE/'p1.binding.json')),n=len(rows),sha=sha,protocol=SUPPL)))
    log('supplement_link_finished',sha=sha)
if __name__=='__main__':
    try:run()
    except Exception:failure('supplement_link');sys.exit(1)

