"""Question-specific evidence and uncertainty. Boxes never enter the policies."""
from score_ground8 import *
from PIL import Image
import io,zipfile
def classify(kind):
    folder,base,score=dataset(kind)
    gqa=kind=='Object'
    tabid=json.loads((folder/'gqa_refs.local.json').read_bytes())if gqa else {}
    boxes=json.loads((folder/(base+'_boxes.json')).read_bytes())
    records=[]
    with zipfile.ZipFile(folder/(base+'96.zip'))as inp:
        originals=json.loads(inp.read('index.json'))
        for tag in 'BN':
            x=read(kind+tag)
            for i,(r,b) in enumerate(zip(x['items'],boxes)):
                assert r['index']==b['index']==i
                w,h=Image.open(io.BytesIO(inp.read(str(originals[i]['id'])+'.jpg'))).size
                for i1,k in enumerate(('hideA','hideB')):
                    a,c,u,v=b['boxes'][i1];assert r[k]['box']==[int(a*w),int(c*h),math.ceil(u*w),math.ceil(v*h)]
                same=b['boxes'][0]==b['boxes'][1]
                for j,key in enumerate(r['qids']):
                    obs=r['answers']['first'if j==0 else'reset']
                    ans=lambda a:100*score(key,a['text'])
                    y={k:ans(v)for k,v in obs.items()}
                    a=ans(r['hideA']['answers'][j]);c=ans(r['hideB']['answers'][j])
                    own,other=(a,c)if j==0 else(c,a)
                    if gqa:assert (tabid[key]['group']=='same')==same
                    records.append(dict(tag=tag,index=i,source=r['src'],qid=key,position=j,task=tabid[key]['task']if gqa else 'ocr',
                                 group='same'if same else 'different',affected=own,control=other,effect=other-own,**y))
    q=pd.DataFrame(records)
    assert len(q)==384 and q.source.nunique()==96
    q.to_csv(R/(kind+'_per_target.csv'),index=False)
    cols=['affected','control','effect','full','blind','flat','cal','last','qcredit','qu33','qjoint_rate','fisher','lowcal','joint_rate','u22']
    s=q.groupby(['index','task','group'])[cols].mean().reset_index()
    out=[]
    for (t,g),v in s.groupby(['task','group']):
        a=dict(task=t,group=g,n=len(v),**v[cols].mean().to_dict())
        tab(a,'ablation',v.effect.values,2)
        for left,right in [('full','blind'),('qcredit','cal'),('qcredit','qu33'),('joint_rate','lowcal'),('fisher','joint_rate')]:
            tab(a,left+'-'+right,(v[left]-v[right]).values,5)
        out.append(a)
    f=pd.DataFrame(out);f.to_csv(R/(kind+'_localized.csv'),index=False)
    print(kind,f[['task','group','n','full','blind','affected','control','effect','ablation_family_lo','qcredit','cal','joint_rate']].round(2).to_string(index=False))
def viz():
    f=pd.read_csv(R/'viz_paired.csv');q=read('VizB');out=[]
    for key,g in f.groupby('arm'):
        x=dict(name=key)
        for field in ['avg','u','both']:tab(x,field,g[field].values,1)
        out.append(x)
    w=f.pivot(index='pair',columns='arm',values='u');cc=[]
    for a,b in [('full','blind'),('qcredit','cal'),('qcredit','qu33'),('joint_rate','lowcal'),('joint_rate','u22'),('fisher','joint_rate')]:
        t=dict(left=a,right=b)
        tab(t,'gap',(w[a]-w[b]).values,6);cc.append(t)
    pd.DataFrame(out).to_csv(R/'viz_by_pair.csv',index=False)
    pd.DataFrame(cc).to_csv(R/'viz_pair_effects.csv',index=False)
    for tag in 'BN':
        u=read('Viz'+tag)['items']
        for a in ['full','blind','cal','qcredit','joint_rate']:
            b=[o['answers']['first'][a]['text'].strip().casefold() for o in u]
            print(tag,a,'same in pair',sum(l==r for l,r in zip(b[::2],b[1::2])))
if __name__=='__main__':
    for k in sys.argv[1:]:
        if k=='Viz':viz()
        else:classify(k)