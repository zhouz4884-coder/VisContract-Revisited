"""Aggregate file replay by independent source image; no use of sample labels by writer or reader."""
from outcomes import answer,by_source
from probe_summary import j,R,sha,ci
from board import fullnames
import pandas as pd,numpy as np,json,sys,math
def expected(n,h,d):return h*(n*d//2 + 4*(math.ceil(n/128)*d+math.ceil(d/128)*n))
def summarize(t):
    name='Files'+t;data=j(name);env=data['env'];b=data['writer'];L=env['L'];w=b['layout']
    tags=b['argv'][6].split(',')
    assert b['name']==env['name'] and b['script']==env['script'] and env['vision_removed']
    rows=[];pages=[]
    for p in data['items']:
        N=p['N'];cost=p['cost'];H=p['original_H'];D=p['original_D'];raw=cost['weighted']['raw']
        S=raw//(4*H*D*L)-N
        header=52+4*L;fixed=4*H*D*L*S+header
        assert S>=0 and p['s']<=S and N+p['s']==p['e']
        assert p['src'] not in {x['image'] for x in pages}
        assert set(cost)==set(tags)
        base=dict(image=p['src'],dataset=p['tag'],index=p['index'],N=N,BF16=raw,bf_visual=4*H*D*L*N,other=S,
            pre_ms=p['pre_ms'],rank_ms=p['rank_ms'],serial_ms=p['all_serialization_ms'],build_peak=p['peak_build'])
        for k,e in cost.items():
            size=e['bytes'];counts=e['counts']
            assert raw==e['raw'] and len(counts)==L and size==fixed+sum(expected(n,H,D) for n in counts)
            if k not in ('flat','all'):
                assert size==cost['weighted']['bytes']
                layers=w['policies'][k if k!='disjoint' else 'weighted']
                assert counts==[math.ceil(N/16) if i//env['block'] in layers else N for i in range(L)]
            elif k=='flat':
                n=counts[0]
                assert len(set(counts))==1 and size<=cost['weighted']['bytes']<fixed+L*expected(n+1,H,D)
            else:assert counts==[N]*L
            base['bytes_'+k]=size;base['ratio_'+k]=size/raw
            base['vision_ratio_'+k]=(size-fixed)/(4*H*D*L*N)
            base['alias_'+k]=e.get('alias','')
        pages.append(base)
        for item in p['rows']:
            s=item['native'];ctrl=item['replay']
            a=dict(image=p['src'],dataset=p['tag'],index=p['index'],qid=item['qid'],N=N,prompt=item['length'],
                     agree=int(s['ids']==ctrl['ids'] and s['end']==ctrl['eos']),
                     top=int((s['ids'] or [-1])[0]==(ctrl['ids'] or [-1])[0]))
            assert set(item['output'])==set(tags)
            for k,z in {**item['output'],'native':s,'replay':ctrl}.items():
                a[k]=100*float(answer(item['qid'],z['text'])[0]);a['length_'+k]=len(z['ids'])
                a['trunc_'+k]=int(not (z.get('end') if k=='native' else z['eos']))
                if k in tags and 'alias' not in cost[k]:
                    for field in ('ttft','ms','peak_extra'):a[field+'_'+k]=z[field]
            rows.append(a)
    f=pd.DataFrame(rows);g=pd.DataFrame(pages);assert f.qid.is_unique
    assert set(g.image).isdisjoint({r['image'] for r in j('Cal'+t[0])['items']})
    f.to_csv(R/(name+'_scores.csv'),index=False);g.to_csv(R/(name+'_bytes.csv'),index=False)
    summary=dict(input_hash=sha(R/(name+'.json')),model=env['name'],layout=w,subsets={})
    for task,v in f.groupby('dataset'):
        h=g[g.dataset==task];assert v.groupby('image').size().nunique()==1
        s=dict(images=len(h),questions=len(v),same=int(v.agree.sum()),same_first=int(v.top.sum()),
            bf_bytes=int(h.BF16.sum()),bf_visual=int(h.bf_visual.sum()),
            nmin=int(h.N.min()),nmax=int(h.N.max()),median_multi_build_mib=round(h.build_peak.median()/2**20,3))
        for k in tags+['native','replay']:
            s[k]=round(float(v[k].mean()),4);s['trunc_'+k]=int(v['trunc_'+k].sum())
            if k not in tags:continue
            s['file_'+k]=int(h['bytes_'+k].sum())
            s['pct_'+k]=round(100*s['file_'+k]/s['bf_bytes'],5)
            s['visual_pct_'+k]=round(100*(h['vision_ratio_'+k]*h.bf_visual).sum()/s['bf_visual'],5)
            s['median_bytes_'+k]=float(h['bytes_'+k].median())
            alias=h['alias_'+k].unique();assert len(alias)==1
            s['alias_'+k]=str(alias[0])
            if not alias[0]:
                for field in ('ttft','ms','peak_extra'):s['median_'+field+'_'+k]=float(v[field+'_'+k].median())
        for k,m in [('weighted','prefix'),('weighted','direct'),('weighted','restore'),('weighted','flat'),
                ('weighted','all'),('direct','prefix'),('direct','flat'),('disjoint','weighted'),
                ('native','replay'),('replay','weighted'),('replay','all'),('all','flat')]:
            if k not in v or m not in v:continue
            d=v[k]-v[m];a=ci(d.groupby(v.image).mean().values)
            z=k+'-'+m
            s[z],s[z+'_lo'],s[z+'_hi']=a
            s[z+'_up']=int((d>1e-7).sum());s[z+'_down']=int((d< -1e-7).sum())
        print(name,task,'matched',s['same'],'/',len(v),s['pct_weighted'],'%',{k:s[k] for k in ['native','replay']+tags},[s['weighted-prefix'+k] for k in ('','_lo','_hi')])
        summary['subsets'][task]=s
    (R/(name+'_summary.json')).write_text(json.dumps(summary,indent=1)+'\n')
if __name__=='__main__':
    for t in sys.argv[1:]:summarize(t)
    rows=[]
    for f in sorted(R.glob('Files*_summary.json')):
        label=f.stem[5:].split('_')[0]
        for task,s in json.loads(f.read_bytes())['subsets'].items():
            rows.append(dict(model=fullnames[label[0]],tag=label,task=task,**s))
    if rows:pd.DataFrame(rows).to_csv(R/'files.csv',index=False)