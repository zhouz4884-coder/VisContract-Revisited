"""Continue the same file for a third real question. All assistant turns come from the matching arm."""
from pathlib import Path
import sys,json,torch,time
import archive as a,dialog_io as dc
from engine4 import Model,write,digest
def third(m,sep,q1,a1,q2,a2,q3):
    messages=dc.turns(q1,a1,q2)+[dict(role='assistant',content=a2),dict(role='user',content=[dict(type='text',text=q3+dc.NOTE)])]
    text=m.proc.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    u=m.tt(text,add_special_tokens=False).input_ids
    assert u.count(m.marker)==1
    return sep+u[u.index(m.marker)+1:]
@torch.inference_mode()
def run(job,key):
    m=Model(key);gone=a.strip(m)
    root=Path(job);root.mkdir(exist_ok=False);src=Path('Bank'+key);qa=Path('Talk'+key)
    methods=['full','cal','last','qu33','qcredit','qjoint_rate','qwriter']
    slots=methods+['qcredit'];docs=a.read_json('dialog96.json');extra=a.read_json('dialog96.third.json')
    write(root/'env.json',dict(**m.env,script=digest(__file__),bank=digest(src/'env.json'),talk=digest(qa/'env.json'),names=methods,
      extra=digest('dialog96.third.json'),main=digest('dialog96.json'),removed=gone,argv=sys.argv))
    st=time.time()
    for i,z in enumerate(extra):
        j=z['index'];row=docs[j];old=a.read_json(qa/f'i{j:04d}.json');info=a.read_json(src/f'i{j:04d}.json')
        assert z['sha']==row['sha']==old['src']==info['src']and z['id']==row['id']
        q1,q2=[u['q']for u in row['qs']];q3=z['qs'][0]['q'];sep=info['sep']
        states=[]
        for name in slots:
            ans=old['answers'][name]
            states.append(third(m,sep,q1,ans['first']['y']['text'],q2,ans['own']['y']['text'],q3))
        reset=dc.suffix(m,sep,q3)
        packets=[a.parse(m,(src/f'p{j:04d}'/(k+'.bin')).read_bytes())for k in slots]
        ctrl=a.replay(m,packets);count=len(slots)
        d=dict(index=i,page=j,src=z['sha'],qids=old['qids']+[z['qs'][0]['id']],max_length=packets[0][0]+max(map(len,states)))
        assert d['max_length']+24<m.rule['window']
        out={}
        def answer(label,sfx):
            a1,b1=ctrl.answer_rows(sfx);ix=methods.index('qcredit')
            assert torch.equal(a1[ix],a1[-1])and b1[ix]==b1[-1]
            out[label]=dict(zip(methods,b1[:-1]))
            return b1
        answer('third',states)
        # Reset and single-history conditions use a common independent file.
        first=answer('reset',[reset]*count)
        alt=[dc.suffix(m,sep,q3,x['text'],q2)for x in first]
        answer('change_first',alt)
        if not i%11:
            a1,b1=ctrl.answer_rows(states);assert all(b1[t]==out['third'][k]for t,k in enumerate(methods))
        write(root/f'i{i:04d}.json',dict(**d,answers=out,duplicate=True))
        print(i+1,round(time.time()-st,1),torch.cuda.max_memory_allocated()//2**20,flush=True)
    assert i==65;print('completed',66)
if __name__=='__main__':run(*sys.argv[1:])