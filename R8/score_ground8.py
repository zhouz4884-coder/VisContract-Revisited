"""Paired external localization diagnostics. Ground-truth boxes remain out of every cache policy."""
from evaluate8 import *
def dataset(kind):
    if kind=='Scene':
        sys.path.insert(0,str(P/'OCRpair'))
        import score_ocr
        return P/'OCRpair','ocr',score_ocr.score_id
    if kind=='Object':
        sys.path.insert(0,str(P/'Grounded'))
        import score_gqa
        return P/'Grounded','gqa',score_gqa.score_id
    if kind=='Viz':
        sys.path.insert(0,str(P/'Viz'))
        import score_viz
        return P/'Viz','viz',score_viz.score_id
    raise AssertionError(kind)
def check(kind,tag):
    folder,prefix,score=dataset(kind)
    name=kind+tag;z=read(name);e=z['env']
    assert e['script']==digest(P/('viz8.py' if kind=='Viz'else 'ground8.py'))and e['engine']==digest(P/'engine4.py')
    assert e['dev']==read('Dev'+tag)['attestation']['env']and e['low']==read('Low'+tag)['attestation']['env']
    for f,h in e['inputs'].items():assert digest((folder if f.startswith(prefix)else P)/f)==h,f
    def load(x):return json.loads((folder/(x+'.json')).read_bytes())
    data=load(e['stem']);boxes=load(prefix+'_boxes') if kind!='Viz'else None
    assert len(data)==len(z['items'])
    out=[];diag=[]
    for j,(q,item) in enumerate(zip(data,z['items'])):
        ids=item['qids'];assert item['index']==j and ids==[u['id']for u in q['qs']] and item['src']==q['sha'] and item['duplicate']
        y=item['answers']
        for d in y.values():assert d['dup']==d['qcredit']
        def S(i,a):return 100*score(ids[i],a['text'])
        x=dict(tag=tag,index=j,image=item['src'],qid1=ids[0])
        if kind!='Viz':
            box=boxes[j];assert box['sha']==item['src']
            (x1,y1,x2,y2),(a1,b1,a2,b2)=box['boxes']
            center=np.hypot((x1+x2-a1-a2)/2,(y1+y2-b1-b2)/2)
            same=bool(np.allclose(box['boxes'][0],box['boxes'][1],atol=1e-7))
            intersection=max(0,min(x2,a2)-max(x1,a1))*max(0,min(y2,b2)-max(y1,b1))
            x.update(same=int(same),distance=float(center),separate=int(intersection==0),qid2=ids[1])
            f=y['first']['full'];r=y['reset']['full']
            A,B=item['hideA']['answers'],item['hideB']['answers']
            own=.5*(S(0,A[0])+S(1,B[1]));other=.5*(S(0,B[0])+S(1,A[1]))
            if same:assert A==B
            diag.append(dict(**x,base=.5*(S(0,f)+S(1,r)),own=own,other=other,effect=other-own))
        for k,s in y['first'].items():
            if k=='dup':continue
            row=dict(**x,arm=k,first=S(0,s),cut=int(not s['eos']))
            if k=='full' and item['native']:row['same_native']=int(s==item['native'])
            if kind!='Viz':
                u=y['own'][k];s2=y['reset'][k]
                row['own']=S(1,u);row['reset']=S(1,s2);row['u']=min(row['first'],row['own'])
                row['u_reset']=min(row['first'],row['reset']);row['both']=100*int(row['u']==100)
                row['avg']=(row['first']+row['reset'])/2
                row['cut']=int(row['cut']or not u['eos']or not s2['eos'])
            out.append(row)
    t=pd.DataFrame(out);assert t.image.nunique()==len(data)
    t.to_csv(R/(name+'_scores.csv'),index=False)
    if diag:
        diag=pd.DataFrame(diag);diag.to_csv(R/(name+'_boxes.csv'),index=False)
        print(name,diag.groupby('same')[['base','own','other','effect']].mean().round(2).to_string())
    print(name,'native',int(t.same_native.sum()),int(t.same_native.count()))
def combine(kind):
    f=pd.concat([pd.read_csv(R/(kind+t+'_scores.csv'))for t in 'BN'])
    assert f.groupby('image').size().eq(24).all()
    path=R/(kind+'_all.csv')
    f.to_csv(path,index=False)
    if kind=='Viz':
        assert f['index'].nunique()==64
        folder,_,_=dataset(kind);rows=json.loads((folder/'viz64.json').read_bytes())
        assert all(rows[2*i]['qs'][0]['q']==rows[2*i+1]['qs'][0]['q']for i in range(32))
        f['pair']=f['index']//2
        s=f.groupby(['pair','tag','arm']).agg(avg=('first','mean'),u=('first','min')).reset_index()
        s['both']=100*(s.u==100).astype(float)
        p=s.groupby(['pair','arm'])[['avg','u','both']].mean().reset_index()
        print(p.groupby('arm')[['avg','both']].mean().round(2).to_string())
        p.to_csv(R/'viz_paired.csv',index=False)
        p.groupby('arm')[['avg','both']].mean().to_csv(R/'viz_results.csv')
        return
    h=pd.concat([pd.read_csv(R/(kind+t+'_boxes.csv'))for t in 'BN'])
    b=h.groupby('index').mean(numeric_only=True)
    metric=['u','both','first','own','reset','u_reset','avg','cut']
    x=f.groupby(['index','arm'])[metric].mean().reset_index()
    assert h.groupby('index').image.nunique().eq(1).all()
    results=[];comparisons=[]
    extra={}
    if kind=='Scene':
        for name in ('clean58','strict45'):
            df=pd.read_csv(P/'OCRpair'/(name+'.csv'));extra[name]=df['index'].to_list()
    for key,ix in dict(**extra,all=b.index,different=b[b.same==0].index,nonoverlap=b[b.separate==1].index,same=b[b.same==1].index,
                       near=b[(b.same==0)&(b.distance<.30)].index,far=b[b.distance>=.30].index).items():
        if len(ix)<2:continue
        u=x[x['index'].isin(ix)]
        box=b.loc[ix]
        d=dict(group=key,n=len(ix),hide_own=box.own.mean(),hide_other=box.other.mean(),box_original=box.base.mean())
        tab(d,'effect',box.effect.values,2)
        assert abs(d['effect']-d['hide_other']+d['hide_own'])<1e-8
        for arm,g in u.groupby('arm'):
            results.append({**d,'arm':arm,**{k:float(g[k].mean())for k in metric}})
        for metric0 in ('u','avg','u_reset','both'):
            w=u.pivot(index='index',columns='arm',values=metric0)
            for left,right in [('full','blind'),('qcredit','cal'),('qcredit','qu33'),('qjoint_rate','cal'),('fisher','lowcal'),('joint_rate','lowcal'),('fisher','u22'),('joint_rate','u22'),('fisher','joint_rate')]:
                q=dict(group=key,n=len(ix),metric=metric0,a=left,b=right)
                tab(q,'delta',(w[left]-w[right]).values,9)
                comparisons.append(q)
    t=pd.DataFrame(results);t.to_csv(R/(kind+'_panel.csv'),index=False)
    pd.DataFrame(comparisons).to_csv(R/(kind+'_gaps.csv'),index=False)
    print(kind,t.query("group=='different'")[['arm','u','u_reset','avg','effect','effect_family_lo']].round(2).to_string(index=False))
if __name__=='__main__':
    for kindtag in sys.argv[1:]:
        kind,tag=kindtag[:-1],kindtag[-1];check(kind,tag)
        if all((R/(kind+k+'_scores.csv')).exists()for k in 'BN'):combine(kind)
