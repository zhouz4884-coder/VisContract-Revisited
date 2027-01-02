"""R17 prompt construction. Only context text, never task labels, is given to the model."""
from tables17 import *
from render16 import _font,_template,_visual_message,_image_batch,_boundary,_slot,INTRO
from types import SimpleNamespace as NS
import torch
from PIL import Image, ImageDraw
def page(lines,blank=False):
    font,_=_font()
    im=Image.new('RGB',(448,56*len(lines.splitlines())),'white')
    d=ImageDraw.Draw(im)
    for j,row in enumerate(lines.splitlines()):
        at=(26,38+56*j); box=d.textbbox(at,row,font=font,anchor='ls')
        assert box[2]<447 and box[1]>=j*56 and box[3]<(j+1)*56
        if not blank:d.text(at,row,font=font,fill='black',anchor='ls')
    return im
def material(x,order,role='r',direct=False):
    st=x['style'];links=x['links']
    if st=='person':
        names=[x['names'][i]for i in order]
        links=[x['links'][i]for i in x['fixed_order']]
        p=''.join(f'Box {l} belongs to {e}.\n'for l,e in zip(links,names))
        links=x['links']
    else:
        if st=='natural':
            # Stable labels and actual fields with no answer hint in the question.
            p=''.join(f"{x['link_field']}: {links[i]} | {x['entity_field']}: {x['names'][i]}\n"for i in order)
        else:
            person=x.get('name_only')
            assignment=x.get('link_only')
            p=''.join(f'Box {links[u]} belongs to {x["names"][i]}.\n'for u,i in zip(assignment or order,person or order))
    if st=='natural':
        parts=[f"{x['link_field']}: {links[i]} | {x['value_field']}: " for i in x['second']]
        vals=[str(x['values'][i]) for i in x['second']]
        intro='Use the two tables to look up the requested field. Return only its exact value.\n'
        qs=[f"What is the {x['value_field']} for {x['entity_field']} {e}?"for e in x['names'][:3]]
    else:
        parts=[f'Box {links[i]} has code ' for i in x['second']]
        vals=[str(x['values'][i]) for i in x['second']]
        qs=[f'What is the code of the box belonging to {e}?'for e in x['names'][:3]]
        if direct:qs=[f'What is the code of box {e}?'for e in links[:3]]
        intro=INTRO+'\n'
    if st=='xfer':
        # New entities, labels, language and a seventh unqueried record.
        p=''.join(f'Unit {links[i]} is assigned to {x["names"][i]}.\n'for i in order)+'Unit K is assigned to A.\n'
        parts=[f'Unit {links[i]} contains code 'for i in x['second']]
        qs=[f'Which code is assigned to {e}?'for e in x['names'][:3]]
        intro='Each person has one unit. Reply with just one digit.\n'
    if st in ('offset','offset_same'):
        # One neutral row of the same token width, alternatively before or after P.
        before=(role=='r')==(x['offset']==1)
        if st=='offset_same':before=x['offset']==1
        filler='The entry is on file.\n'
        p=filler+p if before else p+filler
    v='';spans=[]
    for part,number in zip(parts,vals):
        lo=len(v)+len(part)
        spans.append((lo,lo+len(number)))
        v+=part+number+('\n' if st=='natural'else '.\n')
    if st=='xfer':v+='Unit K contains code 7.\n'
    return intro,p,v,spans,qs
def render(m,x,orders,role='r',direct=False):
    tok=m.proc.tokenizer;st=x['style']
    mats=[material(x,o,role,direct)for o in orders]
    intro,_,v,spans,qs=mats[0]
    assert all(a[0]==intro and a[2:]==(v,spans,qs) for a in mats)
    B=len(orders)
    extra={};imhash=[]
    if st in ('image','blank'):
        pages=[page(p,st=='blank')for _,p,*rest in mats]
        imhash=[hashlib.sha256(im.tobytes()).hexdigest() for im in pages]
        rendered=[_template(m.proc,m.tag,_visual_message(intro,v+q))for q in qs]
        batch=_image_batch(m.proc,m.tag,[rendered[0]]*B,pages)
        spots=batch['input_ids'].eq(m.proc.image_token_id)
        assert torch.equal(spots,spots[:1].expand_as(spots))
        loc=spots[0].nonzero(as_tuple=True)[0].tolist()
        assert loc==list(range(loc[0],loc[-1]+1))
        marker=m.proc.image_token*len(loc)
        keys=['image_grid_thw','pixel_values']
        if m.tag=='E':
            assert torch.equal(batch['mm_token_type_ids'].eq(1),spots)
            marker=m.proc.boi_token+marker+m.proc.eoi_token
            keys=['image_position_ids','pixel_values','mm_token_type_ids']
        prompts=[t.replace(m.proc.image_token,marker)for t in rendered]
        ent=tok(prompts,add_special_tokens=False,return_offsets_mapping=True)
        assert ent['input_ids'][0]==batch['input_ids'][0].tolist()
        texts=[prompts[0]]*B+prompts
        start=loc[0]-1
    else:
        texts=[_template(m.proc,m.tag,intro+p+v+qs[0])for _,p,*r in mats]
        texts.extend(_template(m.proc,m.tag,intro+mats[0][1]+v+q) for q in qs)
    enc=tok(texts,add_special_tokens=False,return_offsets_mapping=True)
    pre=[];suffix=[];details=[]
    for ix,(text,ids,off)in enumerate(zip(texts,enc['input_ids'],enc['offset_mapping'])):
        assert text.count(v)==1
        m0=text.index(v)
        lo=_boundary(off,m0);hi=_boundary(off,m0+len(v))
        p0=start if imhash else _boundary(off,m0-len(mats[ix if ix<B else 0][1]))
        slot=[]
        for c0,c1 in spans:
            points=[k for k,(v0,v1) in enumerate(off) if v0<m0+c1 and v1>m0+c0]
            assert points and min(points)>=lo and max(points)<hi
            slot.append(points)
        details.append((p0,lo,hi,slot))
        if ix<B:pre.append(ids[:hi])
        else:
            assert ids[:hi]==pre[0]
            suffix.append(ids[hi:])
    assert len({str(x)for x in details})==1,'prefix length or V coordinates'
    p0,lo,hi,slots=details[0]
    assert all(z[lo:]==pre[0][lo:]for z in pre)
    if imhash:
        for k in keys:extra[k]=batch[k].to('cuda')
        if 'mm_token_type_ids'in extra:extra['mm_token_type_ids']=extra['mm_token_type_ids'][:,:hi]
    cand=None;pos=None
    if st!='natural':
        assert all(len(z)==1 for z in slots) and len(set(map(len,suffix)))==1
        pos=[slots[x['second'].index(i)][0] for i in range(6)]
        cand=[pre[0][j]for j in pos]
        assert len(set(cand))==6
        for j in range(6):
            assert tok.decode([cand[j]])==x['values'][j]
            assert tok.encode(texts[-1]+x['values'][j],add_special_tokens=False)==enc['input_ids'][-1]+[cand[j]]
        if st in ('offset','offset_same'):
            lens=[];q=0
            for part in mats[0][1].splitlines(keepends=True):
                a=texts[0].index(v)-len(mats[0][1])+q
                lens.append(_boundary(enc['offset_mapping'][0],a+len(part))-_boundary(enc['offset_mapping'][0],a))
                q+=len(part)
            assert len(set(lens))==1,lens
    return NS(x=x,pre=torch.tensor(pre,dtype=torch.long,device='cuda'),q=suffix,ext=extra,
        p0=p0,v0=lo,n=hi,slots=[slots[x['second'].index(i)] for i in range(6)],pos=pos,cand=cand,
        signature=hashlib.sha256(dump([pre,suffix,details,imhash]).encode()).hexdigest())
