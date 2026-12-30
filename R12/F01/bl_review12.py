"""Post-generation trace diagnostics. Do not mix a top-two margin change and a generated token change."""
from seal12r import *
def run():
 rows=[];paired=[];qm=[]
 for t,k in paths().items():
    for j,job in enumerate(k):
        folder=D/'jobs'/job;raw=rd(fileok(folder/f'i{j:02d}.json',rd(folder/f'i{j:02d}.done.json')['sha']))
        data=raw['cells'][t+'_rot']['records']
        lookup={(p['panel'],p['layout'],p['group'],p['decoder'],p['donor'],p['impl']):data[n]for n,p in expected(t,'P0').items()if p['cell']==t+'_rot'and p['panel']in ['C1','C2','A22']}
        for (panel,n,g,d,donor,method),item in lookup.items():
            if panel not in ('C1','C2'):continue
            q=item['record'];m=q['tracecheck']['max'];r0=dict(tag=t,j=j,panel=panel,layout=n,group=g,donor=donor,impl=method)
            qm.append(dict(**r0,**m))
            def compare_to(record):
                assert record['fixed_history']==q['fixed_history']
                positions=[]
                for i,(a,b)in enumerate(zip(q['sequence'],record['sequence'])):
                    if a['ids']==b['ids']:continue
                    ix=next(i0 for i0,(aa,bb)in enumerate(zip(a['ids'],b['ids']))if aa!=bb)
                    positions.append((i+1,ix,a['top'][ix][-1],b['top'][ix][-1]))
                cut=positions[0]if positions else (0,-1,None,None)
                return dict(**r0,any_ids_diff=int(bool(positions)),same_text=int(all(q[k]['text']==record[k]['text']for k in ('first','own'))),
                            same_history=int(q['hist']==record['hist']),same_trajectory_with_top2=int(all(q[z]==record[z]for z in ('first','own','hist','sequence'))),
                            same_fixed_logits=int(q['sha'][:2]==record['sha'][:2]),first_turn=cut[0],first_step=cut[1],gap=cut[2],ref_gap=cut[3],
                            kl_diff=max(abs(x-y)for x,y in zip(q['kl'],record['kl'])),bias_max=m['bias'],bias_cast=m['bias_round'],lse_max=m['literal_lse'],rounded_lse_diff=m['stable_lse'])
            if donor=='BL':
                ref=lookup['A22',n,g,'ORACLE','-','native']
                assert ref['charge']['sha']==item['charge']['sha'] and ref['charge']['effective_blocks']==item['charge']['effective_blocks']
                diff=compare_to(ref['record']);rows.append(diff)
                assert diff['same_trajectory_with_top2']==q['oracle_check']['same']
            if method=='res':paired.append(compare_to(lookup[panel,n,g,d,donor,'shift']['record']))
 for method in ['res','shift','raw']:
    sub=[r for r in rows if r['impl']==method];print(method,len(sub),sum(v['any_ids_diff']for v in sub),max(v['rounded_lse_diff']for v in sub))
 assert len(rows)==2448 and len(paired)==8256
 put_csv(D/'audit/BL_paths.csv',rows);put_csv(D/'audit/mixed_paths.csv',paired);put_csv(D/'audit/FP_paths.csv.gz',qm)
if __name__=='__main__':run()
