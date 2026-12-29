import core9 as c,hashlib
from pathlib import Path
def verify():
    d=Path('QReceipts');d.mkdir()
    matched={}
    for tag in ['Qfixed','Qsmoke2']:
        for u in Path(tag).glob('i*.json'):
            a=c.read(u);record=a['codes']
            if not record['physical_sample']:continue
            src=u.parent/f"codes{a['index']:04d}";h=hashlib.sha256();s=0
            for i in range(28):
                for j in (0,1):
                    for b in (2,3):
                        raw=(src/f"{i}_{j}_{b}.bin").read_bytes();h.update(raw);s+=len(raw)
            assert h.hexdigest()==record['codes_sha']and s==record['code_bytes']
            matched[str(src)]={'sha':h.hexdigest(),'bytes':s}
    c.write(d/'checked.json',matched)
    print('completed',len(matched))
if __name__=='__main__':verify()