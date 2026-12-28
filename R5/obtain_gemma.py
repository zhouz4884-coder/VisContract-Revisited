"""Download the public google/gemma-3-4b-it data files only. No authentication, no remote code."""
import hashlib,requests,json,time,sys
from pathlib import Path
root='https://www.modelscope.cn/api/v1/models/google/gemma-3-4b-it/repo'
dest=Path('gemma-3-4b-it');dest.mkdir(exist_ok=True)
def meta():
    r=requests.get(root+'/files',params=dict(Revision='master',Recursive='true'),timeout=30)
    r.raise_for_status()
    fs=r.json()['Data']['Files']
    return {x['Path']:{k:x[k] for k in ('Size','Sha256','Revision')} for x in fs if '/' not in x['Path'] and (x['Path'].endswith(('.safetensors','.json','.model')) or x['Path'].lower() in ['readme.md','license','license.txt','license.md','use_policy.md'])}
lock=dest/'source_manifest.txt'
if not lock.exists():lock.write_text(json.dumps(meta(),indent=1))
files=json.loads(lock.read_bytes())
t0=time.time()
def verify(p,info):
    if not p.exists() or p.stat().st_size!=info['Size']:return False
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()==info['Sha256'].lower()
for f,info in sorted(files.items(),key=lambda x:x[1]['Size']):
    p=dest/f
    if p.exists():
        assert verify(p,info),f
        continue
    tmp=dest/(f+'.partial')
    for i in range(5):
        offset=tmp.stat().st_size if tmp.exists() else 0
        if offset==info['Size'] and verify(tmp,info):break
        try:
            with requests.get(root,params={'Revision':'master','FilePath':f},stream=True,timeout=(20,60),headers=({'Range':f'bytes={offset}-'} if offset else {})) as r:
                print('start',f,i,r.status_code,offset,flush=True)
                if r.status_code in (401,403):sys.exit('restricted access')
                r.raise_for_status()
                if offset and r.status_code==206:
                    assert r.headers['Content-Range'].startswith(f'bytes {offset}-')
                else:offset=0
                count=offset
                with tmp.open('ab' if offset else 'wb') as out:
                    for block in r.iter_content(2**20):
                        count+=len(block);assert count<=info['Size']
                        out.write(block)
                        if count%(128*2**20)==0:print(f,count,round(time.time()-t0,1),flush=True)
                if verify(tmp,info):break
        except requests.RequestException as ex:
            print('retry',type(ex).__name__,flush=True)
            time.sleep(2+i)
    assert verify(tmp,info),f
    tmp.rename(p);print('verified',f,p.stat().st_size,flush=True)
print('completed',len(files))
