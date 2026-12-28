"""Make a deterministic model input and two separate, offline-only annotation files."""
from select_gqa import *
import zipfile, io, math
from PIL import Image
def key(q):return 'r8gqa:'+q['sid']
def put(z,n,d):z.writestr(zipfile.ZipInfo(n,date_time=(1980,1,1,0,0,0)),d)
def region_safe(q):
 # At integer boundaries only, preserve the original rectangle under floor/ceil.
 out=[]
 for k,(v,n) in enumerate(zip(q['boxes'][0],q['wh']*2)):
  target=round(v*n)
  fn=math.floor if k<2 else math.ceil
  a=math.nextafter(v,1. if k<2 else 0.) if fn(v*n)!=target else v
  assert fn(a*n)==target and 0<=a<=1 and abs(a-v)<2e-16
  out.append(a)
 return out
def generate():
 rows=read(CACHE/'selection.json')
 assert len(rows)==96
 src=[];boxes=[];refs={};decoded=set();count=collections.Counter()
 for j,x in enumerate(rows):
  iid=x['iid'];data=(CACHE/'images'/(iid+'.jpg')).read_bytes()
  im=Image.open(io.BytesIO(data))
  assert im.format=='JPEG' and im.getexif().get(274,1)==1 and list(im.size)==x['c']['wh']==x['h']['wh'],(j,iid,im.size)
  pixels=hashlib.sha256(im.convert('RGB').tobytes()).hexdigest()
  assert pixels not in decoded;decoded.add(pixels)
  image_hash=hashlib.sha256(data).hexdigest()
  items=[x[ty] for ty in x['order']]
  src.append(dict(id=str(j),sha=image_hash,qs=[dict(id=key(q),q=q['q']) for q in items]))
  boxes.append(dict(index=j,sha=image_hash,boxes=[region_safe(q) for q in items]))
  for q in items:
   assert key(q) not in refs
   refs[key(q)]=dict(index=j,source_image=iid,object_id=q['oid'],task=q['cat'],answer=q['answer'],group=x['g'],pair=x['pair'])
  count[x['g'],x['order'],x['h']['answer']]+=1
 assert len(refs)==192 and len(count)==8 and set(count.values())=={12}
 with zipfile.ZipFile(ROOT/'gqa96.zip','w',compression=zipfile.ZIP_STORED) as z:
  for j,x in enumerate(rows):
   put(z,str(j)+'.jpg',(CACHE/'images'/(x['iid']+'.jpg')).read_bytes())
  put(z,'index.json',json.dumps(src,separators=(',',':'),ensure_ascii=False).encode('utf8'))
 write(ROOT/'gqa96.json',[dict(index=j,**record) for j,record in enumerate(src)])
 write(ROOT/'gqa_boxes.json',boxes)
 write(ROOT/'gqa_refs.local.json',refs)
 print('package',len(src),'unique pixels',len(decoded),'qids',len(refs),flush=True)
if __name__=='__main__':generate()
