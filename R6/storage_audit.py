"""Read *actual* bytes on the experiment host again, after the reader workers have exited."""
from pathlib import Path
import hashlib,json,sys,time
def read(path):
    return json.loads(path.read_bytes())
def sha(path):
    with path.open('rb') as fp:
        return hashlib.file_digest(fp,'sha256').hexdigest()
def run(p):
    result={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'banks':{},'data':{}}
    for name in ('IssueB','StoreG','StoreK','StoreN'):
        d=Path(name);entries={}
        rows=sorted(d.glob('i*.json'))
        assert len(rows)==(144 if name=='IssueB'else 192)
        for j,path in enumerate(rows):
            record=read(path)
            profiles=record['storage']if name=='IssueB'else {'image':record['file']}
            for key,z in profiles.items():
                b=d/f'p{j:04d}'/(key+'.bin')
                assert b.stat().st_size==z['bytes'] and sha(b)==z['sha'],str(b)
                entries[b.as_posix()]=[z['bytes'],z['sha']]
        assert len(entries)==(576 if name=='IssueB'else 192)
        result['banks'][name]=entries
        print(name,len(entries),sum(z[0] for z in entries.values()),flush=True)
    env=read(Path('IssueB/env.json'))
    for f,digest in dict(env['sources'],**{'源交换确认.md':env['protocol']}).items():
        assert sha(Path(f))==digest
        result['data'][f]=digest
    with Path(p).open('x',encoding='utf8') as fp:
        json.dump(result,fp,ensure_ascii=False,indent=1)
    print('completed',sha(Path(p)))
if __name__=='__main__':run(sys.argv[1])