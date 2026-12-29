"""Verify immutable, completed job products while subsequent independent jobs are active."""
from base10 import *
def fingerprint(f):
    a=f.stat()
    return [a.st_dev,a.st_ino,a.st_size,a.st_mtime_ns,a.st_ctime_ns]
def main():
    d=P/'Preaudit';d.mkdir()
    active=rd('host10.json')
    events=[json.loads(x)for x in Path('workers.jsonl').read_text().splitlines()]
    result={};t=time.monotonic()
    for step in events:
        if step['type']!='end':continue
        name=step['label'];assert name.isalnum()
        root=P/name;assert not root.is_symlink()
        for f in root.rglob('*'):
            if f.suffix not in ['.bin','.pt']or not f.is_file():continue
            assert f.resolve()==f and f.is_relative_to(root)
            u=fingerprint(f);v=digest(f);assert u==fingerprint(f)
            result[str(f.relative_to(P))]=[u,v]
        print(name,len(result),round(time.monotonic()-t,1),flush=True)
    write(d/'verified.json',result)
    print('completed',len(result))
if __name__=='__main__':main()