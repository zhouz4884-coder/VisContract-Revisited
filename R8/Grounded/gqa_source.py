"""Read byte ranges of the original GQA Stanford ZIPs. No full archive downloads."""
import time, requests, struct, io, zipfile, zlib, sys, json, hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
CACHE=ROOT/'public'
CACHE.mkdir(exist_ok=True)
URL='https://downloads.cs.stanford.edu/nlp/data/gqa/'
class RangeZip(io.RawIOBase):
 def __init__(self,url):
  self.url=url
  self.q=0
  self.ss=requests.Session()
  self.ss.trust_env=False
  self.size=0
  if url.endswith('/images.zip'):
   z=self.fetch(0,4)
   assert z.startswith(b'PK')
 def fetch(self,k,n):
  for attempt in range(9):
   try:
    r=self.ss.get(self.url,headers={'Range':f'bytes={k}-{k+n-1}','Accept-Encoding':'identity'},timeout=(8,20),stream=True)
    if r.status_code==206:
     assert r.headers['Content-Range'].startswith(f'bytes {k}-{k+n-1}/')
     self.size=int(r.headers['Content-Range'].split('/')[-1]);assert len(r.content)==n
     return r.content
    code=r.status_code;r.close();print("retry",code,flush=True)
    if code in (401,403,404):raise ValueError(code)
   except requests.RequestException as e:print(type(e).__name__,flush=True)
   time.sleep(min(attempt+1,6))
  raise IOError(self.url)
 def tell(self):return self.q
 def seekable(self):return True
 def seek(self,pos,whence=0):
  self.q=(0,self.q,self.size)[whence]+pos
  return self.q
 def read(self,n=-1):
  n=self.size-self.q if n<0 else min(n,self.size-self.q)
  if n<=0:return b''
  z=self.fetch(self.q,n)
  self.q+=len(z)
  return z

def fetch_member(obj,name,offset,n):
 raw=obj.fetch(offset,n+len(name)+256)
 assert raw[:4]==b'PK\x03\x04'
 method=struct.unpack_from('<H',raw,8)[0]
 crc,nz,ns=struct.unpack_from('<III',raw,14)
 assert nz==n and method in (8,0)
 ln,le=struct.unpack_from('<HH',raw,26)
 assert raw[30:30+ln].decode()==name
 start=30+ln+le
 data=raw[start:start+n]
 if method==8:data=zlib.decompress(data,-15)
 assert zlib.crc32(data)==crc and len(data)==ns
 return data
def annotations():
 for archive,name,offset,n in [('questions1.2.zip','val_balanced_questions.json',1483312121,15301838),('sceneGraphs.zip','val_sceneGraphs.json',39245065,5579435),('sceneGraphs.zip','readme.txt',0,188)]:
  path=CACHE/name
  if not path.is_file():
   obj=RangeZip(URL+archive)
   path.write_bytes(fetch_member(obj,name,offset,n))
   obj.ss.close()
  print(name,path.stat().st_size,hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
def image_index():
 path=CACHE/'image_ranges.json'
 if not path.exists():
  obj=RangeZip(URL+'images.zip')
  with zipfile.ZipFile(obj) as z:
   keys={i.filename[7:-4]:[i.header_offset,i.compress_size,i.file_size,i.CRC] for i in z.infolist() if i.filename.startswith('images/') and i.filename.endswith('.jpg')}
  obj.ss.close()
  path.write_text(json.dumps(keys),encoding='utf8')
  print('images',obj.size,len(keys),flush=True)
 return json.loads(path.read_text(encoding='utf8'))
if __name__=='__main__':
 annotations()
 image_index()

