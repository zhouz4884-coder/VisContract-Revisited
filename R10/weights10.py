"""Streaming comparison with known R9 weight receipts. No directory search."""
from base10 import *
def run():
    d=Path('WeightCheck');d.mkdir()
    for tag in 'BENMQ':
        old=rd(safe('R9/Weights9/'+tag+'.json'))
        if tag=='Q':
            root=Path(os.environ['DISK'])/'VLAtest/baseline_matrix_v3/data/models/Qwen2.5-VL-7B-Instruct/cc594898137f460bfe9f0759e9844b3ce807cfb5'
        else:root=P.parent/'R6/models'/W['spec'][tag]['rule']['repo']
        assert root.resolve()==root
        records={}
        for k,u in old.items():
            assert k.endswith('.safetensors')and Path(k).name==k
            f=root/k
            assert f.resolve(strict=True)==f and f.stat().st_size==u['size']
            got=digest(f);assert got==u['hash']
            records[k]=dict(sha=got,bytes=f.stat().st_size)
        write(d/(tag+'.json'),records)
        print(tag,len(records),flush=True)
    print('completed',5)
if __name__=='__main__':run()