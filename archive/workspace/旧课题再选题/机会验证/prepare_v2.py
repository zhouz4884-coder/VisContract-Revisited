"""Local development files, no answers in image bundle."""
from pathlib import Path
import zipfile,sys,json,hashlib
from PIL import Image
base=Path(__file__).resolve().parents[2]
src=base/'VisContract_P14_2/results/p166_docvqa_hash_grouped_inputs'
def entries(split):
    return [json.loads(x) for x in (src/split/'docvqa_samples.jsonl').read_text('utf8').splitlines()]
def chosen(offset=0):
    calib={x['image_sha256'] for x in entries('calibration')}
    rows=[]
    for x in sorted(entries('validation'),key=lambda x:x['sample_id']):
        if not x['sample_id'].endswith('_q2'):continue
        p=base/'benchmark_samples/docvqa_images'/Path(x['image_path'].replace('\\','/')).name
        w,h=Image.open(p).size
        if round(w/28)*round(h/28)<=1500: continue
        assert x['image_sha256'] not in calib
        assert hashlib.sha256(p.read_bytes()).hexdigest()==x['image_sha256']
        rows.append((p,x))
    assert len(rows)>=32
    return rows[offset:offset+32]
def build(out,offset=0):
    rows=chosen(offset)
    with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_STORED) as z:
        for p,x in rows:z.writestr(x['sample_id']+'.jpg',p.read_bytes())
        z.writestr('index.json',json.dumps([dict(id=x['sample_id'],sha=x['image_sha256'],q=x['question']) for p,x in rows]))
    print(len(rows),Path(out).stat().st_size)
if __name__=='__main__':build(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 0)
