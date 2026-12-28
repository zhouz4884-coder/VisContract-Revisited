"""Independent verification against public annotations and the distributed panel schema."""
from pathlib import Path
import collections,json,io,hashlib,zipfile,re,math,statistics,zlib
from PIL import Image
from score_gqa import score_id,literal_id
ROOT=Path(__file__).resolve().parent
def sha(data):return hashlib.sha256(data).hexdigest()
def read(name):return json.loads((ROOT/name).read_bytes())
def run():
    data=read('gqa96.json'); boxes=read('gqa_boxes.json'); labels=read('gqa_refs.local.json')
    sg=read('public/val_sceneGraphs.json'); qs=read('public/val_balanced_questions.json')
    original=read('public/image_ranges.json')
    assert len(qs)==132062 and len(sg)==10696
    assert len(data)==len(boxes)==96 and len(labels)==192
    hashes=set(); pixels=set(); ids=set(); seen=set(); ctr=collections.Counter(); areas=collections.defaultdict(list)
    matches=collections.defaultdict(list);adjusted=0;lexical=collections.Counter()
    stop=set('a an the this that these those in on of from it is are do does have has what which picture photo image color side shown be you think to'.split())
    with zipfile.ZipFile(ROOT/'gqa96.zip') as z:
        assert z.testzip() is None and sorted(z.namelist())==sorted(['index.json']+[f'{i}.jpg' for i in range(96)])
        meta=json.loads(z.read('index.json'));assert len(meta)==96
        for i,(a,b,t) in enumerate(zip(data,boxes,meta)):
            assert set(t)=={'id','sha','qs'} and a==dict(index=i,**t) and t['id']==str(i)
            assert b['index']==i and set(b)=={'index','sha','boxes'} and len(b['boxes'])==len(a['qs'])==2
            raw=z.read(t['id']+'.jpg'); assert t['sha']==b['sha']==sha(raw)
            hashes.add(sha(raw))
            im=Image.open(io.BytesIO(raw));w,h=im.size
            assert im.format=='JPEG' and im.getexif().get(274,1)==1
            pixels.add(sha(im.convert('RGB').tobytes()))
            attrs={};objects=[]; images=set(); pair=set(); group=set(); texts=[]
            for item,box in zip(t['qs'],b['boxes']):
                k=item['id']; seen.add(k); ent=labels[k]
                assert k.startswith('r8gqa:') and set(item)=={'id','q'} and ent['index']==i
                q=qs[k.split(':')[1]];src=q['imageId']; images.add(src);pair.add(ent['pair']);group.add(ent['group'])
                assert ent['source_image']==src and item['q']==q['question'] and q['isBalanced']
                texts.append(q['question'].casefold())
                sel,ask=q['semantic'];assert sel['operation']=='select' and ask['operation']=='query' and ask['dependencies']==[0]
                oid=re.search(r'\((\d+)\)$',sel['argument'])[1];objects.append(oid)
                assert oid==ent['object_id'] and all(set(q['annotations'][f].values())=={oid} for f in ('question','fullAnswer'))
                assert (w,h)==(sg[src]['width'],sg[src]['height'])
                obj=sg[src]['objects'][oid]
                rect=[obj['x'],obj['y'],obj['x']+obj['w'],obj['y']+obj['h']]
                sizes=[w,h,w,h]
                raw_box=[v/n for v,n in zip(rect,sizes)]
                adjusted+=int(raw_box!=box)
                assert all(0<=u<=1 and abs(u-v)<2e-16 for u,v in zip(box,raw_box))
                assert [int(box[0]*w),int(box[1]*h),math.ceil(box[2]*w),math.ceil(box[3]*h)]==rect
                area=obj['w']*obj['h']/(w*h);assert .01<=area<=.3
                task=ask['argument'];ans=q['answer'];attrs[task]=ans
                assert ent['answer']==ans and task==ent['task'] and score_id(k,ans)==literal_id(k,ans)==1
                if task=='color':assert ans in obj['attributes']
                else:
                    cx=(box[0]+box[2])/2
                    assert (ans=='left' and cx<.35 and rect[2]<=w/2) or (ans=='right' and cx>.65 and rect[0]>=w/2)
                areas[ent['group']+'_'+task].append(area)
            assert len(images)==len(pair)==len(group)==1
            assert set(attrs)=={'color','hposition'} and all(ans not in q for q in texts for ans in attrs.values())
            iid=images.pop();ids.add(iid)
            assert len(raw)==original[iid][2] and zlib.crc32(raw)==original[iid][3] and raw==(ROOT/'public'/'images'/(iid+'.jpg')).read_bytes()
            g=group.pop();x,y=b['boxes']
            words=[set(re.findall('[a-z0-9]+',s))-stop for s in texts]
            guess='same' if words[0]&words[1] else 'apart'
            lexical[g+'_as_'+guess]+=1
            if g=='same':assert x==y and objects[0]==objects[1]
            else:assert g=='apart' and objects[0]!=objects[1] and (x[2]<=y[0] or y[2]<=x[0] or x[3]<=y[1] or y[3]<=x[1])
            ctr[g+'_'+next(iter(attrs))+'_'+attrs['hposition']]+=1
            matches[pair.pop()].append((g,list(attrs.items())))
    assert len(ids)==len(hashes)==len(pixels)==96 and len(seen)==192 and seen==set(labels)
    assert len(matches)==48 and all(len(x)==2 and x[0][0]!=x[1][0] and x[0][1]==x[1][1] for x in matches.values())
    assert len(ctr)==8 and set(ctr.values())=={12}
    old=ROOT.parents[2]/'benchmark_samples'/'gqa_images'
    if old.is_dir():
        oldpaths=list(old.glob('*.jpg'))
        assert not ids.intersection(p.stem for p in oldpaths)
        assert not pixels.intersection(sha(Image.open(p).convert('RGB').tobytes()) for p in oldpaths)
        print('no matching ids or RGB arrays against local GQA',len(oldpaths))
    result=dict(images=len(ids),unique_rgb=len(pixels),questions=len(seen),same_apart_pairs=len(matches),counts=dict(ctr),median_area={k:statistics.median(v) for k,v in areas.items()},corrected=adjusted,sha256={n:sha((ROOT/n).read_bytes()) for n in ['gqa96.zip','gqa96.json','gqa_boxes.json','gqa_refs.local.json','score_gqa.py','public/selection.json','public/val_balanced_questions.json','public/val_sceneGraphs.json','public/image_ranges.json']})
    result['posthoc_text_control']=dict(lexical)
    print(json.dumps(result,indent=2))
    (ROOT/'verified.local.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':run()
