"""R14 P1. Deterministic offline OCR. All labels except exact, stop, empty
and string normalization are candidates. This module never takes model/arm names."""
import collections, re, math, statistics as st, unicodedata as ud, io, base64, json, subprocess
from pathlib import Path
from PIL import Image, ImageOps

def text(s):
    return ' '.join(s.casefold().split())
def fold(s):
    return ''.join(c for c in ud.normalize('NFKC',text(s)) if c.isalnum())
def ratio(s):
    return sum(c.isdigit() for c in s) / max(1,len(fold(s)))
def clean(s):
    return ud.normalize('NFKC',text(s)).strip(' \t|:;')
class Reader:
    def __init__(self):
        self.pipe=subprocess.Popen(['powershell.exe','-NoProfile','-NonInteractive','-File',str(Path(__file__).with_name('win_ocr.ps1'))],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
    def __call__(self,raw,second=False):
        with Image.open(io.BytesIO(raw)) as x:
            x=ImageOps.exif_transpose(x).convert('L')
            fac=min(2.25,(2250 if second else 1660)/max(x.size))
            x=x.resize((int(x.width*fac),int(x.height*fac)), Image.Resampling.LANCZOS)
            if second:x=ImageOps.autocontrast(x,cutoff=1)
            x=x.convert('RGB')
            blob=io.BytesIO();x.save(blob,format='PNG')
        self.pipe.stdin.write(base64.b64encode(blob.getvalue())+b'\n')
        self.pipe.stdin.flush()
        rec=json.loads(base64.b64decode(self.pipe.stdout.readline()))
        self.language=rec['engine']
        return Layout(rec['words'])
    def close(self):
        self.pipe.stdin.close()
        self.pipe.wait(timeout=15)
        if self.pipe.returncode:raise RuntimeError('local OCR exit')
MONTH=r'(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*'
DATE=rf'(?:\b(?:\d{{1,2}}[./-]){{2}}\d{{2,4}}\b|\b(?:19|20)\d\d[-/]\d{{1,2}}[-/]\d{{1,2}}\b|\b{MONTH}\s+\d\d?(?:[,.]?\s+(?:19|20)?\d\d)?\b|\b\d\d?[- /]{MONTH}[- /](?:19|20)?\d\d\b)'
CONTACT=r'(?:\+?\d{0,2}\s*\(?\d{3}\)?[ .-]?\d{3}[ .-]\d{4}\b)'
FAMILY=[
('date',r'\b(?:dates?|dated|when|day|month)\b',DATE),
('year',r'\byear\b',r'\b(?:19|20)\d{2}\b'),
('phone',r'\b(?:telephone|tel|phone|fax|mobile|extension)\b',CONTACT),
('url',r'\b(?:site|website|url|e[- ]?mail)\b',r'\b[\w.+-]+@[\w.-]+\.\w+|\bwww\.[\w.-]+'),
('time',r'\btime\b',r'\b\d{1,2}:\d{2}\s*(?:am|pm)?'),
('pct',r'\b(?:percent|percentage|proportion)\b|%',r'\b\d{1,3}(?:\.\d+)?\s*%'),
('amount',r'\b(?:cost|price|budget|amount|money|dollars?|total|income|sales|paid|revenue|fees?|balance|bill|salary|charge|worth)\b',r'[$£€]?\s*(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\b'),
('id',r'\b(?:id|no|number|code|serial|invoice|bates|zip|account|order|reference|ref|identifier)\b',r'(?<!\w)(?:[a-z]{0,5}[-/#]?)?\d{2,}(?:[-./]\d+)*(?:[a-z]{0,5})(?!\w)'),
('number',r'\b(?:how many|how much|quantity|count|units?|pages?|volume|size|weight|average|rate|population)\b',r'\b(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\b'),
('address',r'\b(?:address|location|city|town|street|state)\b',r'\b\d+\s+(?:[a-z.\-]+\s+){1,5}(?:ave|avenue|street|st|road|rd|lane|parkway|place|plaza|drive|boulevard|dr)\b'),
('person',r'\b(?:who|from whom|to whom|whose|name|names|author|person|sent by|signed|addressed to|sender|recipient|company|organization|director|president|chairman)\b',r'\b[a-z]{2,}(?: +[a-z.]{1,20}){1,4}\b')]
STOP=set("what is are who which the and does for how many this that their according with from document shown mentioned page there date name was where top bottom address number table paper letter first last each under have right left value".split())
def terms(s):
    return set(re.findall(r'\b[a-z]{3,}\b',s))-STOP
def kind(q):
    q=clean(q)
    for typ,pattern,span in FAMILY:
        if re.search(pattern,q):return typ,span
    return 'unspecified',None

class Layout:
    def __init__(self,words):
        words=[(clean(s),x,y,w,h) for s,x,y,w,h in words if s.strip() and w and h]
        self.n=len(words)
        self.H=st.median([a[4] for a in words] or [1])
        lines=[]
        for w in sorted(words,key=lambda z:z[2]+z[4]/2):
            yc=w[2]+w[4]/2
            if not lines or abs(lines[-1][0]-yc)>.55*self.H:
                lines.append((yc,[]))
            lines[-1][1].append(w)
        self.lines=[]
        for y,ws in lines:
            s='';xs=[];prev=None
            for word,x,_,width,h in sorted(ws,key=lambda z:z[1]):
                if prev is not None:
                    gap=x-prev
                    sep='' if gap<=.16*self.H else (' | ' if gap>1.9*self.H else ' ')
                    s+=sep;xs.extend([x]*len(sep))
                s+=word;xs.extend([x+i*width/max(1,len(word)) for i in range(len(word))])
                prev=x+width
            self.lines.append((s,xs,y))
        self.quality=sum(len(fold(a)) for a,_,_ in self.lines)>=60 and self.n>=16
    def extract(self,q):
        typ,pattern=kind(q)
        keys=terms(clean(q))
        loc=[]
        if pattern:
            for i,(s,xs,y) in enumerate(self.lines):
                for m in re.finditer(pattern,s):
                    a=m.start()+len(m[0])-len(m[0].lstrip());b=m.end()-1
                    value=clean(m[0])
                    if a>b or len(fold(value))<2:continue
                    if typ=='person' and len(terms(value))<2:continue
                    loc.append((i,xs[a],xs[b],value))
        pair=set()
        for idx,(i,x,x2,val) in enumerate(loc):
            s=self.lines[i][0]
            for j,y,y2,val2 in loc[idx+1:]:
                if val==val2 or fold(val)==fold(val2):continue
                t=self.lines[j][0]
                # Same column, different row labels. Nearby headings anchor the question.
                if i!=j and abs(j-i)<=14 and min(abs(x-y),abs(x2-y2))<=2*self.H:
                    a,b=terms(s)-terms(val),terms(t)-terms(val2)
                    local=set().union(*(terms(self.lines[k][0]) for k in range(max(0,min(i,j)-4),max(i,j)+1)))
                    if a and b and a!=b and ((keys&local) or (a&b)):
                        pair.add(frozenset((val,val2)))
                # Same row: separate column headers need an explicit question anchor.
                if i==j and abs(y-x)>3*self.H and i>0:
                    p=self.lines[i-1][0]
                    if ' | ' in p and len(terms(p))>=2 and keys&(terms(p)|terms(s)):
                        pair.add(frozenset((val,val2)))
        layer='candidate' if pair else ('not_detected' if self.quality and pattern and loc else 'unknown')
        return dict(kind=typ,layer=layer,pairs=pair,fields=collections.Counter(v for _,_,_,v in loc))
    def hits(self,a):
        if not a:return 0
        needle=re.compile(r'(?<!\w)'+re.escape(a)+r'(?!\w)')
        return sum(len(needle.findall(s)) for s,_,_ in self.lines)
def lev(s,t):
    # independent dynamic-programming review
    row=list(range(len(t)+1))
    for i,c in enumerate(s,1):
        last=row;row=[i]
        for j,d in enumerate(t,1):
            row.append(min(row[-1]+1,last[j]+1,last[j-1]+(c!=d)))
    return row[-1]
def classify(item,layout,field,dist):
    a,alias,qother,cut=item
    correct=a in alias
    formatflag=bool(a and fold(a) and fold(a) in {fold(z) for z in alias} and not correct)
    d=min(dist(a,z) for z in alias)
    near=bool(a and not correct and any(0<dist(a,z)<=min(2,max(len(z),len(a))//4) for z in alias))
    other=bool(a and a in qother and not correct)
    occ=layout.hits(a)
    hits=[z for z in alias if layout.hits(z)==1 and field['fields'][z]==1]
    haspair=any(frozenset((z,a)) in field['pairs'] for z in hits)
    candidate=bool(not correct and not other and not cut and not formatflag and occ==1 and len(fold(a))>=3 and field['fields'][a]==1 and haspair)
    cat=('correct' if correct else 'cut' if cut else 'empty' if not a else 'format' if formatflag else
         'other_question' if other else 'comp_candidate' if candidate else 'ambiguous' if occ>1 else
         'visible_other' if occ==1 else 'char_candidate' if near else 'unknown')
    return dict(primary=cat,correct=int(correct),cut=int(cut),empty=int(not a),fmt=int(formatflag),other=int(other),
                comp=int(candidate),near=int(near),exact_hit=min(2,occ),target_hit=int(bool(hits)),pair=int(haspair),
                no_ocr_hit=int(occ==0 and bool(a)),distance=min(99,d))

