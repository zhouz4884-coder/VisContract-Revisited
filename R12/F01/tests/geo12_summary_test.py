"""Synthetic 48-parent matrix under a fresh isolated temporary root."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from geo12_test import fixture
import tempfile,json,numpy as np,csv
import geo12 as g
import geo12_summary as h

def run():
    old=h.ROOT
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent)as d:
        h.ROOT=Path(d).resolve()
        p,caps,plan,packets=fixture()
        h.GROUPS['B']=plan['groups']
        job='jobs/synthetic'
        names=['12','21','A22_K0','A22_K1','A22_V0','A22_V1']
        cells=['B_rot','B_rtn'];oldrec={}
        for cell in cells:
            for layout in names:
                pk=packets.copy()
                if cell=='B_rtn'or layout.startswith('A22_V'):pk.pop('G')
                tmp=h.ROOT/(cell+layout+'.npz')
                r=g.collect(p,caps,plan,layout,pk,(1.25,1.5),codec=cell.split('_')[1],j=0,dest=tmp,archive_sha='a'*64,
                     histories=['b'*64,'c'*64],C={str(i):[-.1,.3]for i in range(3)},chunk=3)
                oldrec[cell,layout]=r
                with np.load(tmp,allow_pickle=False)as z:
                    a=json.loads(str(z['meta']));x=z['data'];rs=z['row_stats']
                for j in range(48):
                    pref=h.ROOT/job/'geo'/cell/f'j{j:02d}'
                    pref.mkdir(parents=True,exist_ok=True)
                    a['j']=j;a['split']='DEV2'if j<24 else'DEV1'
                    np.savez(pref/(layout+'.npz'),meta=np.array(json.dumps(a)),data=x,row_stats=rs)
        out=h.summarize({c:job for c in cells},'results/geometry',cells=cells)
        assert not out['complete']
        for i,group in enumerate(('single','shared')):
            v=oldrec['B_rot',f'A22_K{i}']['iso']
            np.testing.assert_allclose(out['iso_delta'][group]['DEV'],v['G']-v['L'],atol=1e-10,rtol=1e-10)
        for r in csv.DictReader((h.ROOT/'results/geometry/geo12_groups.csv').open()):
            if r['mask']=='ISO_G'and r['layout'].startswith('A22_K'):
                np.testing.assert_allclose(float(r['E']),oldrec[r['cell'],r['layout']]['iso']['G'])
        print('PASS 576 synthetic geometry files, uniform/group/ISO identity')
        h.ROOT=old
if __name__=='__main__':run()

