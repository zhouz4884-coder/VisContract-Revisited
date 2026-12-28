"""Independent algebra and paired intervals for first-step fixed-competitor substitution.
Uses exported CSVs only. Does not call a model, parse untrusted Python, or use a network.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
def fingerprint(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--inputs',type=Path,default=HERE.parent/'结果')
    p.add_argument('--out',type=Path,default=HERE)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    one=a.out/'onebatch_items.csv'
    rows=pd.read_csv(one,dtype={'page':str,'sample':str})
    score=rows.set_index(['page','sample']).sort_index()
    result={'inputs':{one.name:fingerprint(one)},'resamples':10000,'seed':20261227,'order':'lexicographic by string image ID, matching the patch aggregation'}
    targets=[]
    for name in ['doc','text']:
        fp=a.inputs/f'patch_{name}.csv'
        result['inputs'][fp.name]=fingerprint(fp)
        x=pd.read_csv(fp,dtype={'image':str,'qid':str})
        assert not x.duplicated(['image','qid']).any()
        x=x.rename(columns={'image':'page','qid':'sample'}).set_index(['page','sample']).sort_index()
        reference=score[score.dataset.eq('Text') if name=='text' else score.dataset.ne('Text')]
        assert x.index.equals(reference.index)
        assert np.isfinite(x.to_numpy()).all()
        assert (x.margin_11==x.margin_self11).all() and (x.margin_01==x.margin_self01).all()
        E=x.margin_10+x.margin_01-x.margin_11-x.margin_00
        fd=x.margin_01-x.margin_C
        rev=x.margin_reverse-x.margin_11
        sym=(fd+rev)/2
        gain_same=((x.margin_C-x.margin_00)-(x.margin_11-x.margin_10)
                   +(x.margin_01-x.margin_00)-(x.margin_reverse-x.margin_10))/2
        shift_control=x.margin_C-x.margin_shift
        result_shift=x.margin_01-x.margin_shift
        tol=1e-7
        for u,v in [(x.effect,E),(x.adapt,fd),(x.reverse,rev),(x.remaining,E-fd),
                    (x['shift'],result_shift),(sym+gain_same,E),(x.KLdiff,x.swapKL-x.nativeKL)]:
            assert np.max(np.abs(u-v))<tol
        z=pd.DataFrame(dict(E=E,forward=fd,reverse=rev,symmetric_read=sym,
                            fixed_increment_state=gain_same,forward_minus_reverse=fd-rev,
                            C_minus_shift=shift_control,transfer_KL_difference=x.KLdiff))
        g=z.groupby(level='page').mean()
        rng=np.random.default_rng(20261227)
        choices=rng.integers(0,len(g),(10000,len(g)))
        details={}
        for k in z.columns:
            lo,hi=np.quantile(g[k].to_numpy()[choices].mean(1),[.025,.975])
            details[k]={'estimate':float(g[k].mean()),'lower':float(lo),'upper':float(hi),
                        'positive_items':int((z[k]>tol).sum()),'negative_items':int((z[k]<-tol).sum())}
        print(name,[(k,tuple(round(d[i],4) for i in ('estimate','lower','upper'))) for k,d in details.items()])
        result[name]={'n_items':len(x),'n_pages':len(g),'effects':details}
        z['dataset']=reference.dataset
        z['task_interaction']=reference.interaction
        z['task_strict_case']=reference.strict_case
        targets.append(z.reset_index())
    pd.concat(targets,ignore_index=True).to_csv(a.out/'patch_symmetry_items.csv',index=False)
    (a.out/'patch_symmetry_stats.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':main()

