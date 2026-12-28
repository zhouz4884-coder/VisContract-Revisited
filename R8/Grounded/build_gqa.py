from select_gqa import *
from PIL import Image
import io, math, sys, zipfile
SEED='gqa-r8-balanced-val-color-left-right-v1'
def digest(*args):return hashlib.sha256('|'.join(map(str,(SEED,)+args)).encode()).hexdigest()
def valid_rows(data):
 for iid,g,c,p,r in pairs(data,amin=.01,amax=.3):
  if c!='color|hposition' or not(p['att'] and r['att'] and p['direct'] and r['direct']):continue
  col,hor=(p,r) if p['cat']=='color' else (r,p)
  if 'filter' in col['program']+hor['program']:continue
  if any(x['program'].count('->')!=1 for x in (col,hor)):continue
  if any(col['answer'].lower() in x['q'].lower() or hor['answer'].lower() in x['q'].lower() for x in (col,hor)):continue
  if not(hor['boxes'][0][0]>=.5 or hor['boxes'][0][2]<=.5): continue
  yield dict(iid=iid,g=g,c=col,h=hor)
def distance(s,a):
 def center(z):return (z[0]+z[2])/2
 def v(u,v):return abs(math.log(u['area']/v['area']))+.4*abs(center(u['boxes'][0])-center(v['boxes'][0]))
 return v(s['c'],a['c'])+v(s['h'],a['h'])
def choose(data):
 rows=list(valid_rows(data));used=set();selected=[]
 print('eligible pairs',collections.Counter((x['g'],x['h']['answer']) for x in rows),flush=True)
 for side in ['left','right']:
  same=sorted([x for x in rows if x['g']=='same' and x['h']['answer']==side],key=lambda z:digest('same',z['iid'],z['h']['sid'],z['c']['sid']))
  apart=[x for x in rows if x['g']=='apart' and x['h']['answer']==side]
  m=0
  for s in same:
   if s['iid'] in used:continue
   pool=[a for a in apart if a['iid'] not in used and a['iid']!=s['iid'] and a['c']['answer']==s['c']['answer']]
   if not pool:continue
   a=min(pool,key=lambda a:(distance(s,a),digest('apart',a['iid'],a['h']['sid'],a['c']['sid'])))
   for x in (s,a):
    used.add(x['iid'])
    x['pair']=m+(0 if side=='left' else 24)
    x['order']='ch' if m%2==0 else 'hc'
    selected.append(x)
   m+=1
   if m==24:break
  assert m==24,m
 return sorted(selected,key=lambda x:digest('shuffle',x['iid']))
def images(rows):
 keys=image_index(); dest=CACHE/'images';dest.mkdir(exist_ok=True)
 obj=None
 for j,x in enumerate(rows):
  iid=x['iid']; path=dest/(iid+'.jpg');offset,n,ns,crc=keys[iid]
  if not path.exists():
   if obj is None:obj=RangeZip(URL+'images.zip')
   if j:time.sleep(1.05)
   data=fetch_member(obj,'images/'+iid+'.jpg',offset,n)
   path.write_bytes(data)
  data=path.read_bytes()
  assert len(data)==ns and zlib.crc32(data)==crc
  with Image.open(io.BytesIO(data)) as im:
   im.load()
   if list(im.size)!=x['c']['wh']:print('dimensions',iid,list(im.size),x['c']['wh'],flush=True)
  print('checked',j+1,iid,flush=True)
 if obj:obj.ss.close()
if __name__=='__main__':
 if '--resume' in sys.argv:
  rows=read(CACHE/'selection.json')
 else:
  src=read(CACHE/'subjects.json') if '--reuse' in sys.argv else subjects()
  rows=choose(src)
  write(CACHE/'selection.json',rows)
 images(rows)

