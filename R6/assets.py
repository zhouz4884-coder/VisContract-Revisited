"""Download only the upstream model data named in the frozen public manifest."""
import time,json,hashlib,requests,sys,os,concurrent.futures,random
from pathlib import Path
def getmodel(src):
    m=json.loads((Path('catalog')/(src+'.json')).read_bytes());base=Path('models')/src;base.mkdir(parents=True,exist_ok=True)
    root='https://www.modelscope.cn/api/v1/models/'+m['repo']+'/repo'
    def fetch(name):
        meta=m['files'][name];size=meta['Size'];dest=base/name;tmp=base/(name+'.part')
        def verify(f):
            if not f.exists()or f.stat().st_size!=size:return False
            with f.open('rb')as h:return hashlib.file_digest(h,'sha256').hexdigest()==meta['Sha256'].lower()
        if dest.exists():assert verify(dest);return
        for turn in range(8):
            start=tmp.stat().st_size if tmp.exists() else 0
            if start==size:
                assert verify(tmp),name
                tmp.rename(dest);print(src,name,'ok',size,flush=True);return
            try:
                with requests.get(root,params={'Revision':'master','FilePath':name},stream=True,timeout=(18,70),headers={'Range':f'bytes={start}-'} if start else {})as req:
                    if req.status_code in (401,403):raise PermissionError('access restricted')
                    req.raise_for_status()
                    if start and req.status_code==206:assert req.headers['Content-Range'].startswith('bytes '+str(start)+'-')
                    else:start=0
                    n=start
                    with tmp.open('ab' if start else 'wb') as f:
                        for b in req.iter_content(1024*1024):
                            n+=len(b);assert n<=size;f.write(b)
                            if (n-len(b))//(512*2**20)<n//(512*2**20):print(src,name,n,size,round(time.time()-t0),flush=True)
                    assert verify(tmp),name
                    tmp.rename(dest);print(src,name,'ok',size,flush=True);return
            except requests.RequestException as exc:
                print('retry',src,name,turn,type(exc).__name__,flush=True)
                time.sleep(3+2*turn)
        raise RuntimeError('failed to fetch '+name)
    files=sorted(m['files'],key=lambda k:m['files'][k]['Size'])
    with concurrent.futures.ThreadPoolExecutor(3)as ex:list(ex.map(fetch,files))
    (base/'verified.manifest').write_text(hashlib.sha256((Path('catalog')/(src+'.json')).read_bytes()).hexdigest())
    print('completed',src,round(time.time()-t0),flush=True)
if __name__=='__main__':
    t0=time.time()
    for code in sys.argv[1:]:
        try:getmodel(code)
        except Exception as exc:print('FAILED',code,type(exc).__name__,str(exc)[:80],flush=True)