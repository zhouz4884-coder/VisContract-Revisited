"""Score the partition intervention as a factorial experiment, not as a cache policy."""
from summary7 import *
def access_check(tag):
    raw=read('Access'+tag);a=pd.read_csv(R/('Access'+tag+'_scores.csv'));rec=[]
    for task,g in a.groupby('task'):
        d=dict(task=task,tag=tag)
        tab(d,'interaction',(g.shared-g.peak-g.without_peak+g.thin).values,4)
        for k in ('shared','peak','without_peak'):tab(d,k,(g[k]-g.thin).values,4)
        rec.append(d)
    return rec
def score(tag):
    z=read('Split'+tag);e=z['env'];ref=read('Access'+tag)
    assert e['script']==digest(P/'partition.py')and e['protocol']==digest(P/'读者机制.md')
    assert e['helper']==digest(P/'reader.py') and e['design']==ref['env']['design'] and e['engine']==ref['env']['engine']
    assert len(z['items'])==96
    rows=[];check=[]
    for j,(q,old)in enumerate(zip(z['items'],ref['items'])):
        assert q['src']==old['src']and q['qid']==old['qid']and q['inputs']==old['inputs']and q['duplicate']and old['task']=='doc'
        assert q['answers']['peak_sf']==q['answers']['duplicate']
        assert len(q['checks'])==len(e['design']['consumers']);check.extend(q['checks'])
        d=dict(tag=tag,image=q['src'],index=j,qid=q['qid'])
        for k,p in q['answers'].items():
            d[k]=grade(q['qid'],p['text']);d['cut_'+k]=int(not p['eos'])
        for k,n in [('peak_ff','peak'),('group_ff','shared'),('thin','thin')]:
            d['same_'+k]=int(q['answers'][k]==old['answers'][n])
            d['delta_'+k]=d[k]-grade(q['qid'],old['answers'][n]['text'])
        rows.append(d)
    u=pd.DataFrame(rows);u.to_csv(R/('Split'+tag+'_scores.csv'),index=False)
    mx=float(np.amax(np.array(check)[:,:2]));assert mx<.002
    record=dict(tag=tag,checked=len(u),max_error=mx)
    for k in u:
        if k not in ('image','tag','index','qid'):record[k]=float(u[k].mean())
    for prefix in ('peak','group'):
        for x,y in [('sf','fs'),('sf','ss'),('fs','ss'),('ff','sf'),('ff','uniform'),('ff','roll'),('ff','ss')]:
            a=prefix+'_'+x;b=prefix+'_'+y if y!='ss'else 'thin'
            tab(record,a+'-'+b,(u[a]-u[b]).values,8)
        tab(record,prefix+'_interaction',(u[prefix+'_ff']-u[prefix+'_sf']-u[prefix+'_fs']+u.thin).values,8)
    for b in ['writer_sf','end_sf']:tab(record,'peak_sf-'+b,(u.peak_sf-u[b]).values,8)
    print(tag,{k:round(record[k],3)for k in ('max_error','thin','peak_ff','peak_fs','peak_sf','group_ff','group_fs','group_sf','group_uniform','group_roll','peak_sf-peak_fs_family_lo','group_sf-group_fs_family_lo')})
    put('Split'+tag+'_summary',dict(rows=[record]))
if __name__=='__main__':
    for tag in sys.argv[1:]:score(tag)
    pd.DataFrame([a for t in 'NMBE' for a in access_check(t)]).to_csv(R/'interaction.csv',index=False)
    pool('Split','partition')