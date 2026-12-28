"""Verified partial data transfer. Public ModelScope range requests, each byte is hashed against the model manifest."""
import requests,json,sys,os,hashlib,time,concurrent.futures as cf,threading,shutil
from pathlib import Path
thread=threading.local()
def client():
    if not hasattr(thread,'s'):thread.s=requests.Session()
    return thread.s
def digest(p):
    with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(entry,workers):
    lock=Path('catalog')/(entry+'.json')
    ref=json.loads(lock.read_bytes())
    d=Path('models')/entry;d.mkdir(exist_ok=True,parents=True)
    gate=threading.Lock();route='https://www.modelscope.cn/api/v1/models/'+ref['repo']+'/repo'
    ready=d/'verified.manifest';tasks=[];counter=[0];size=0;begin=time.time()
    def work(item):
        l,r,k=item;p=d/k;tmp=d/(k+'.part');fin=d/(k+'.segments')
        for i in range(10):
            try:
                with client().get(route,params={'Revision':'master','FilePath':k},headers={'Range':f'bytes={l}-{r-1}','Accept-Encoding':'identity'},stream=True,timeout=(15,30)) as resp:
                    if resp.status_code in (401,403):raise PermissionError(k)
                    resp.raise_for_status()
                    if resp.status_code==206:
                        if resp.headers.get('Content-Range')!=f'bytes {l}-{r-1}/'+str(ref['files'][k]['Size']):raise IOError('range mismatch')
                    elif not (l==0 and r==ref['files'][k]['Size']):raise IOError('partial required')
                    with tmp.open('r+b',buffering=0)as f:
                        f.seek(l);count=l
                        for buf in resp.iter_content(2**20):
                            count+=len(buf)
                            if count>r:raise IOError('long read')
                            assert f.write(buf)==len(buf)
                        if count!=r:raise IOError('short read')
                with gate:
                    with fin.open('a')as f:print(l,r,file=f)
                    counter[0]+=r-l
                    if (r-l)>2**23 and counter[0]//(128*2**20)!=(counter[0]-r+l)//(128*2**20):print(entry,'MB',counter[0]//10**6,'/',size//10**6,'seconds',round(time.time()-begin,2),'MB/s',round(counter[0]/1e6/(time.time()-begin),2),flush=True)
                return
            except PermissionError:raise
            except (requests.RequestException,IOError)as exc:
                print('retry',entry,k,l,i,type(exc).__name__,flush=True)
                time.sleep(2+3*i)
        raise RuntimeError(k)
    for k,rec in sorted(ref['files'].items(),key=lambda p:p[1]['Size']):
        s=rec['Size'];p=d/k;tmp=d/(k+'.part');fin=d/(k+'.segments')
        if p.exists():assert p.stat().st_size==s and digest(p)==rec['Sha256'].lower();continue
        if k.endswith('safetensors')and s==3077103824 and 'E4B' in entry:
            peer=Path('models/google__gemma-3n-E2B-it/model-00001-of-00003.safetensors')
            if peer.exists()and digest(peer)==rec['Sha256'].lower():os.link(peer,p);continue
        if fin.exists():done={tuple(map(int,line.split()))for line in fin.read_text().splitlines()}
        else:
            pos=tmp.stat().st_size if tmp.exists() else 0
            assert 0<=pos<=s
            fin.write_text('0 '+str(pos)+'\n');done={(0,pos)}
            with tmp.open('ab') as f:f.truncate(s)
        offset=next(t for a,t in sorted(done)if a==0)
        for start in range(offset,s,8*2**20):
            end=min(start+8*2**20,s)
            if not any(h<=start and j>=end for h,j in done):tasks.append((start,end,k));size+=end-start
    print(entry,'queued',len(tasks),size,flush=True)
    with cf.ThreadPoolExecutor(workers)as pool:list(pool.map(work,tasks))
    for k,v in ref['files'].items():
        p=d/k;tmp=d/(k+'.part')
        if not p.exists():
            if tmp.stat().st_size!=v['Size'] or digest(tmp)!=v['Sha256'].lower():raise RuntimeError('bad hash '+k)
            tmp.rename(p);print('ok',k,flush=True)
    ready.write_text(digest(lock))
    print('completed',entry,round(time.time()-begin,2),flush=True)
if __name__=='__main__':
    for name in sys.argv[2:]:
        try:load(name,int(sys.argv[1]))
        except Exception as e:print('FAILED',name,type(e).__name__,str(e)[:90],flush=True)