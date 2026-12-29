"""Assemble public-schema, score-free ledgers only from approved R11 files."""
from evidence11 import *
import statistics as stat
def csvread(f):
    with plain(f).open(encoding='utf-8-sig',newline='')as q:return list(csv.DictReader(q))
def main(d):
    d=Path(d);d.mkdir(parents=True)
    locks=rd('layouts.lock.json')['cells']
    du=[];fee=[];trend=[];stability=[];geo=[];facts=[];replacements=[];rows=[];timings=[]
    for cell,x in LOCAL['cells'].items():
        tag=cell[0];p=plan(cell);f=rd('layouts/'+cell+'/calibration.json');root='Sum'+cell+'/'
        assert H('layouts/'+cell+'/plan.json')==locks[cell]['plan']and H('layouts/'+cell+'/calibration.json')==locks[cell]['table']
        assert len(f['loo'])==12 and f['table_bytes']==4*len(f['all']['rows'])
        assert all(v['kl_gain']>=-1.e-12 and abs(v['identity_err'])<1.e-9 for v in f['all']['rows'])
        rows.extend(dict(cell=cell,table_bytes=f['table_bytes'],**v)for v in f['all']['rows'])
        su=rd(root+'summary.json')
        for name,v in su['files'].items():assert H(root+name)==v['sha']
        assert su['checks']['risk_mean']<1.e-8
        for panel,arms in p['panels'].items():
            for k in arms['K']+arms['V']:
                q=p['cert'][k];du.append(dict(cell=cell,panel=panel,name=k,rate=q['net'],cap=q['cap'],g1=q['global_K1_count'],weighted=q['global_K1_weight'],S=q['S'],Sw=q['Sw'],layout_sha=q['sha'],R9_seen=bool(q['R9']),R10_seen=bool(q['R10'])))
            for method,y in {**x['ranking'][panel],**FULL['cells'][cell]['ranking'][panel]}.items():
                stability.append(dict(cell=cell,panel=panel,method=method,hiR=y['R']['hi'],loR=y['R']['lo'],hiP=y['P']['hi'],loP=y['P']['lo'],opposite=y['opposite'],**y['same_fraction']))
        facts.append(dict(cell=cell,unique_points=su['unique'],layout_points=su['expanded'],**su['checks'],CF_changes=p['sensitivity']['CF']['n_changed'],H_changes=p['sensitivity']['A150_H']['n_changed'],cal_reason=x['aux']['anticipated_boundary']))
        rr=csvread(root+'layout.csv')
        for u in rr:
            if u['subset']=='DEV'and u['layout']=='12':geo.append(u)
        by={(u['layout'],u['rule']):u for u in rr if u['subset']=='DEV'}
        z0=by['12','0'];zc=by['12','C']
        d0=float(z0['delta_vis']);dc=float(zc['delta_vis']);r=float(z0['p_read_kl'])-float(zc['p_read_kl'])
        u=x['aux']
        trend.append(dict(cell=cell,dev_vis0=d0,dev_visC=dc,CAL_vis=u['mean_signed_delta'],same_delta_sign=u['sign_delta']*d0>0,
         dev_dalpha0=float(z0['alpha_delta']),dev_dalphaC=float(zc['alpha_delta']),CAL_ber_gain=u['delta_ber_gain'],DEV_ber_gain=r,same_ber_sign=r*u['sign_ber']>0,
         CAL_floor_share=u['E_star_fraction'],DEV_floor_share=float(z0['E_star'])/float(z0['EC']),**{k:z0[k]for k in ['E0','EC','E_star','alpha_cost','space','saturated','KL_in','endpoints','degenerate','rec','m_minus_t']},table=f['table_bytes']))
        group=defaultdict(list)
        for u in csvread(root+'restore.csv'):
            if u['subset']!='CAL12':group[u['layout'],u['rule']].append(u)
        for (lay,g),group0 in group.items():
            for subset in ['DEV','DEV2','DEV1']:
                vs=[a for a in group0 if subset=='DEV'or a['subset']==subset]
                if not vs:continue
                assert len({a['j']for a in vs})==(48 if subset=='DEV'else 24)
                replacements.append(dict(cell=cell,layout=lay,rule=g,subset=subset,source=vs[0]['source_group'],n=len(vs),
                                  **{k:stat.mean(float(a[k])for a in vs)for k in ['E_original','E_BF_K','E_BF_V','E_BF_both','gain_K','gain_V','gain_both']}))
        fs=csvread('Price'+('B2'if tag=='B'else tag)+'/files.csv')
        for lay in list(p['layouts'])+['BF']:
            names=[t for t in fs if t['cell']==cell and t['rule']=='0'and t['layout']==lay]
            assert len(names)==48
            fees=[int(t['bytes'])for t in names]
            fee.append(dict(cell=cell,layout=lay,bytes=stat.mean(fees),min=min(fees),max=max(fees),table=f['table_bytes'],amortized=f['table_bytes']/48,
                       **{k:stat.mean(float(t[k])for t in names)for k in ('ratio','effective_bpe','effective_bpe_visual_part')}))
        secs=[rd('Full'+tag+'/'+cell+f'/i{i:02d}.json')for i in range(12)]
        timings.append(dict(cell=cell,cal_runs=sum(len(v['calls'])for v in secs),cal_n=12,batch=secs[0]['width'],total_sec=sum(v['sec']for v in secs),
                    archive_sec=sum(v['pack_s']for v in secs),forward_sec=sum(z['sec']for v in secs for z in v['calls'])))
    assert len(du)==108 and len({(v['cell'],v['layout_sha'])for v in du})==108
    for path,data in [('uniform12',geo),('chain',trend),('stability',stability),('coverage',facts),('fees',fee),('restore',replacements),('offsets',rows),('low_layouts',du),('whole_cal',timings)]:csvout(d/(path+'.csv'),data)
    print('verified low layouts',len(du),'seen',sum(s['R9_seen']or s['R10_seen']for s in du),'sum points',sum(x['unique_points']for x in facts),'tables',len(rows))
if __name__=='__main__':main(sys.argv[1])
