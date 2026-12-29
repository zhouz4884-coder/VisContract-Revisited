"""Package raw, immutable small records. Binary contents remain on the host and are rehashed separately."""
from pathlib import Path
import hashlib,json,zipfile,sys,re
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def bundle(tok,names):
    arc=Path('res_'+tok+'.zip');items={}
    with zipfile.ZipFile(arc,'x',zipfile.ZIP_DEFLATED,compresslevel=3)as z:
        for name in names:
            assert re.fullmatch('[A-Za-z0-9_-]+',name)
            log=Path(name+'.log');assert log.exists()
            assert log.read_text(errors='replace').strip().splitlines()[-1].startswith(('completed','finished','C done')),name
            ps=[p for p in Path(name).rglob('*')if p.is_file()and p.suffix in ('.json','.jsonl','.tsv','.csv','.txt')]+[log,Path(name+'Svc.log')]
            for p in ps:
                if not p.is_file():continue
                k=p.as_posix();items[k]=sha(p);z.write(p,k)
        z.writestr('_digest.json',json.dumps(items))
    print(len(items),arc.stat().st_size,sha(arc))
if __name__=='__main__':bundle(sys.argv[1],sys.argv[2:])