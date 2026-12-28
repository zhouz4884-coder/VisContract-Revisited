"""Public model cards and data manifests only; no token, code execution or private resource."""
from pathlib import Path
import sys,json,requests,hashlib,concurrent.futures as cf
def resolve(name):
    try:
        url='https://www.modelscope.cn/api/v1/models/'+name+'/repo'
        r=requests.get(url+'/files',params={'Revision':'master','Recursive':'true'},timeout=15)
        if r.status_code!=200 or not r.json().get('Data'):return name,r.status_code
        meta=r.json()['Data']['Files']
        fs={x['Path']:{k:x.get(k) for k in ['Size','Sha256','Revision']}for x in meta if '/'not in x['Path'] and x['Path'].endswith(('.safetensors','.json','.model','.jinja','.txt','.md','LICENSE'))}
        assert 'config.json'in fs
        o=requests.get(url,params={'Revision':'master','FilePath':'config.json'},timeout=15)
        if o.status_code!=200:return name,'config',o.status_code
        assert hashlib.sha256(o.content).hexdigest()==fs['config.json']['Sha256'].lower()
        c=o.json();text=c.get('text_config',c)
        p=Path('catalog');p.mkdir(exist_ok=True)
        out=p/(name.replace('/','__')+'.json')
        data=dict(repo=name,config=c,files=fs)
        if not out.exists():out.write_text(json.dumps(data,indent=1))
        return name,round(sum(f['Size'] for f in fs.values())/1e9,2),c.get('model_type'),{k:v for k,v in text.items()if k in ['model_type','num_hidden_layers','sliding_window','sliding_window_pattern','num_kv_shared_layers','attention_chunk_size','num_key_value_heads','_sliding_window_pattern']},[i for i,t in enumerate(text.get('layer_types')or[]) if t=='full_attention']
    except Exception as e:return name,type(e).__name__,str(e)[:100]
if __name__=='__main__':
    with cf.ThreadPoolExecutor(6)as t:
        for r in t.map(resolve,sys.argv[1:]):print(r,flush=True)