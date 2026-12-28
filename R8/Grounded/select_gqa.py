from gqa_source import CACHE,ROOT,image_index,fetch_member,RangeZip,URL
import json,hashlib,itertools,collections,re,zlib,time
from pathlib import Path
def read(path):return json.loads(path.read_text(encoding='utf8'))
def write(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def tok(text):return re.findall(r'[a-z0-9]+',text.lower())
def hit(a,q):
 tokens=tok(q); answer=tok(a)
 return any(tokens[i:i+len(answer)]==answer for i in range(len(tokens)))
def subjects():
 qs=read(CACHE/'val_balanced_questions.json')
 graphs=read(CACHE/'val_sceneGraphs.json')
 byimg=collections.defaultdict(list)
 for sid,q in qs.items():
  iid=q['imageId']; steps=q['semantic']; step=steps[-1]
  if not q['isBalanced'] or step['operation']!='query' or steps[0]['operation']!='select':continue
  if not all(op['operation'].startswith('filter') or op['operation']=='relate' for op in steps[1:-1]):continue
  if any(st['dependencies']!=[j-1] for j,st in enumerate(steps) if j):continue
  names=[re.fullmatch(r'.*\((\d+)\)',st['argument']) for st in steps if st['operation'] in ('select','relate')]
  if not names or not all(names):continue
  ids=[x[1] for x in names]; oid=ids[-1]
  ann=q['annotations']
  if oid not in ann['fullAnswer'].values() or not set().union(*(set(x.values()) for x in ann.values())).issubset(ids):continue
  sg=graphs[iid]; objects=sg['objects']; w,h=sg['width'],sg['height']
  if not set(ids).issubset(objects):continue
  obj=objects[oid]; a=q['answer'];cat=step['argument'];question=q['question']
  if cat=='name':
   if obj['name']!=a or oid not in ann['answer'].values():continue
  elif cat=='hposition':
   mid=(obj['x']+obj['w']/2)/w
   if not ((mid<.35 and a=='left') or (mid>.65 and a=='right')):continue
  elif a not in obj['attributes']:continue
  if hit(a,question) or a in ('yes','no'):continue
  boxes=[]
  for rid in ids:
   ob=objects[rid];x,y,bw,bh=[ob[i] for i in ('x','y','w','h')];boxes.append([x/w,y/h,(x+bw)/w,(y+bh)/h])
  if any(not (0<=l<r<=1 and 0<=t<b<=1) for l,t,r,b in boxes):continue
  l,t,r,b=boxes[-1]
  byimg[iid].append(dict(iid=iid,sid=sid,answer=a,q=question,cat=cat,ids=ids,boxes=boxes,area=(r-l)*(b-t),wh=[w,h],oid=oid,att=oid in ann['question'].values(),direct=len(ids)==1,program=q['semanticStr']))
 print('GQA',len(qs),len(graphs),len(byimg),sum(map(len,byimg.values())),flush=True)
 return byimg
def disjoint(a,b):return max(a[0],b[0])>=min(a[2],b[2]) or max(a[1],b[1])>=min(a[3],b[3])
def pairs(byimg,amin=.005,amax=.6):
 for iid,rows in byimg.items():
  for p,r in itertools.combinations(rows,2):
   if min(p['area'],r['area'])<amin or max(p['area'],r['area'])>amax:continue
   if p['answer']==r['answer'] or p['q']==r['q'] or hit(p['answer'],r['q']) or hit(r['answer'],p['q']):continue
   if p['oid']==r['oid']:group='same'
   elif all(disjoint(a,b) for a in p['boxes'] for b in r['boxes']):group='apart'
   else:continue
   cat='|'.join(sorted([p['cat'],r['cat']]))
   yield (iid,group,cat,p,r)

