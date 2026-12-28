"""Verify the archived research files using just Python 3.9+. Read-only unless --restore is given."""
from pathlib import Path
import json,hashlib,gzip,sys,argparse,tempfile,shutil,os

A=Path(__file__).resolve().parent
ROOT=A.parent
def check(ok,msg):
    if not ok:raise ValueError(msg)
def path(name):
    p=(ROOT/name).resolve()
    check(ROOT in p.parents,'unsafe path')
    return p
def sha(f):
    h=hashlib.sha256()
    with f.open('rb') as stream:
        while True:
            b=stream.read(1<<20)
            if not b:break
            h.update(b)
    return h.hexdigest()
def verify_item(r):
    p=path(r['path'])
    check(p.stat().st_size==r['size']and sha(p)==r['sha256'],r['path'])
def verify_large(r,restore):
    original=path(r['path'])
    if original.exists():verify_item(r)
    need=restore and not original.exists()
    h=hashlib.sha256();size=0
    with tempfile.TemporaryFile() as buf:
        for part in r['parts']:
            verify_item(part)
            with path(part['path']).open('rb')as stream:shutil.copyfileobj(stream,buf)
        buf.seek(0)
        with gzip.GzipFile(fileobj=buf,mode='rb')as stream:
            while True:
                b=stream.read(1<<20)
                if not b:break
                h.update(b);size+=len(b)
        check(size==r['size'] and h.hexdigest()==r['sha256'],'inflated content mismatch')
        if need:
            buf.seek(0)
            original.parent.mkdir(parents=True,exist_ok=True)
            with gzip.GzipFile(fileobj=buf,mode='rb')as stream, original.open('xb')as f:
                shutil.copyfileobj(stream,f)
            verify_item(r)
            print('restored',r['path'])
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--restore',action='store_true',help='restore the missing large measurement, never replace existing bytes')
    parser.add_argument('--inputs',action='store_true',help='also require every excluded dataset and weight to be present locally')
    args=parser.parse_args()
    manifest=json.loads((A/'inventory.json').read_bytes())
    for r in manifest['records']+manifest['dependencies']+manifest['indices']:verify_item(r)
    for r in manifest['lossless']:verify_large(r,args.restore)
    if args.inputs:
        for r in manifest['omitted']:verify_item(r)
    links=json.loads((A/'source_map.json').read_bytes())
    for x in links:
        o=json.loads(path(x['manifest']).read_bytes())
        check(o.get('sources',o.get('source',{}))[x['source']]==x['sha256'],x['source'])
        check(bool(x['paths']) and all(sha(path(p))==x['sha256']for p in x['paths']),x['source'])
    print('verified',len(manifest['records'])+len(manifest['lossless']),'project files,',len(links),'source references,',len(manifest['omitted']),'excluded inputs')
if __name__=='__main__':main()