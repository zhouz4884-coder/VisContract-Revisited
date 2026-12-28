"""Same-file format, independent fresh-process answers. Full numeric audits including candidate aliases."""
from pathlib import Path
from probe_summary import R,P,j,sha,ci
from board import cij
from file_summary import expected
from outcomes import answer
from new_scores import doc,chart
import json,pandas as pd,numpy as np
def grade(k,t):
    if k.startswith('docfresh:'):return doc.score_id(k,t)
    if k.startswith('chart:fresh'):return chart.score_id(k,t)
    return answer(k,t)[0]
def main():
    v=j('FilesMini');w=v['writer'];env=v['env'];setting=w['layout']
    assert env['vision_removed'] and len(v['items'])==384 and sha(P/'focus_layout.py')==setting['script']
    assert w['script']==sha(P/'focus_file.py')==env['script'] and w['fmt']==env['fmt']==sha(P/'store_format.py')
    methods=w['argv'][6].split(',')
    ref={q['src']:q['qid']for q in j('RowG')['items']}
    old={q['src']:[x['qid']for x in q['rows']]for q in j('FilesG')['items'] if q['tag']=='txt'}
    blocked={q['src']for q in j('PhaseG')['items']}|set(setting['calibration'])
    assert len(ref)==288 and len(old)==96
    values=[];pages=[]
    for x in v['items']:
        im=x['src'];kind=x['tag'];N=x['N'];assert im not in blocked
        assert im in old if kind=='txt' else im in ref
        assert [y['qid']for y in x['rows']]==(old[im]if kind=='txt'else[ref[im]])
        H=x['original_H'];D=x['original_D'];L=w['L'];raw=x['cost']['all']['raw'];S=raw//(4*H*D*L)-N
        assert N==256 and H==4 and D==256 and L==34
        fixed=52+4*L+4*H*D*L*S
        page=dict(task=kind,image=im,ordinal=x['index'],N=N,bytes_bf=raw,bytes_fixed=fixed)
        for k,c in x['cost'].items():
            assert c['counts']==setting['rows'][k] and len(c['counts'])==L
            assert c['bytes']==fixed+sum(expected(m,H,D)for m in c['counts'])==fixed+setting['cost'][k]
            if k!='all':assert c['bytes']<=x['cost']['global5']['bytes']
            page['bytes_'+k]=c['bytes'];page['pct_'+k]=100*c['bytes']/raw
            page['vision_pct_'+k]=100*(c['bytes']-fixed)/(4*H*D*L*N)
        pages.append(page)
        for q in x['rows']:
            rec=dict(task=kind,image=im,qid=q['qid'],ordinal=x['index'])
            if q['native']is not None:rec['native_match']=int(q['native']['ids']==q['replay']['ids'] and q['native']['end']==q['replay']['eos'])
            for k,r in {**q['output'],'bf':q['replay']}.items():
                rec[k]=100*float(grade(q['qid'],r['text']));rec['trunc_'+k]=int(not r['eos'])
                if 'ttft' in r and 'alias' not in x['cost'][k]:rec['ttft_'+k]=r['ttft'];rec['peak_'+k]=r['peak_extra']
            values.append(rec)
    g=pd.DataFrame(pages);f=pd.DataFrame(values)
    assert g.image.is_unique and f.qid.is_unique and f.groupby('task').size().to_dict()=={'txt':192,'figure':192,'fresh':96}
    g.to_csv(R/'mini_bytes.csv',index=False);f.to_csv(R/'mini_scores.csv',index=False)
    print('layout',setting['chosen'],setting['global_set'],'bytes',int(g.bytes_global5.median()),round(g.pct_global5.mean(),4))
    sub=[]
    def get(label,b):
        row=dict(task=label,questions=len(b),images=b.image.nunique(),checks=int(b.native_match.count()),matched=int(b.native_match.sum()))
        for k in methods+['bf']:
            row[k]=float(b[k].mean());row['trunc_'+k]=int(b['trunc_'+k].sum())
            if k=='global5':continue
            if k!='bf':row['bytes_'+k]=int(g['bytes_'+k].median())
            diff=b.global5-b[k];v=diff.groupby(b.image).mean().values
            cij(row,'global5-'+k,ci(v))
            row['up_'+k]=int((diff>1.e-7).sum());row['down_'+k]=int((diff< -1.e-7).sum())
        row['bytes_global5']=int(g.bytes_global5.median())
        print(label,*[round(row[k],2)for k in methods+['bf']])
        sub.append(row)
    for label,b in f.groupby('task'):
        get(label,b)
        if label=='figure':get('human',b[b.ordinal%2==0]);get('generated',b[b.ordinal%2==1])
    pd.DataFrame(sub).to_csv(R/'mini.csv',index=False)
    (R/'FilesMini_summary.json').write_text(json.dumps(dict(raw=sha(R/'FilesMini.json'),layout=setting,rows=sub),indent=1)+'\n')
if __name__=='__main__':main()