"""Only enumerated, anonymized outcomes and fitting summaries may leave the host."""
from lock14 import *
from zipfile import ZipFile,ZIP_DEFLATED
import re
def collect(train,test,results,stage):
 allow=[]
 for tag,n in [('B',35),('Q',28)]:
  allow.extend(f'public/{k}/{tag}/env.json'for k in ['capA','crossA'])
  allow.extend(f'public/capA/{tag}/{i:02d}.json' for i in range(12))
  allow.extend(f'public/crossA/{tag}/{i:02d}.json' for i in range(2))
  allow.extend(f'public/{train}/{tag}/params_{i}.json' for i in range(12))
  allow.extend(f'public/{train}/{tag}/layer{i:02d}.json' for i in range(n))
  allow.extend(f'public/{test}/{tag}/sites{i:02d}.json' for i in range(n))
 allow.extend(results+'/'+file+'.json' for file in ['cal_screen','cal_gate','audit','independent'])
 allowed={}
 def check(v):
  if isinstance(v,dict):
   for key,w in v.items():
    assert key.lower() not in ('uuid','password','api_key','answer','tokens','prompt','text','qid','parent_id','src','path','sequence','history','secret'),key
    check(w)
  elif isinstance(v,list):
   for z in v:check(z)
  elif isinstance(v,str):assert not re.search(r'(?:/media/|/home/|/Users/|@10\.|ghp_|-----BEGIN|[A-Z]:\\)',v)
 with ZipFile(Z/(stage+'.zip'),'x',compression=ZIP_DEFLATED,compresslevel=6) as z:
  for file in allow:
   path=Z/file
   assert path.resolve()==path and path.is_relative_to(Z)
   b=path.read_bytes();check(json.loads(b))
   allowed[file]=sha256(b).hexdigest()
   z.writestr(file,b)
 put(stage+'.json',dict(sha256=digest(Z/(stage+'.zip')),files=allowed))
 print('reviewed',len(allowed),stage,digest(Z/(stage+'.zip')))
if __name__=='__main__':collect(*sys.argv[1:])
