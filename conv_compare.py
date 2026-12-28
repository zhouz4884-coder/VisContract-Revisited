"""Isolate Conv3d precision at full-patch stride, compare alternative kernels to the native BF16 operation."""
from pathlib import Path
import torch,io,zipfile,json,time
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open
from transformers import AutoProcessor
from transfer import mp
p=mp/'model-00002-of-00002.safetensors'
with safe_open(str(p),framework='pt',device='cpu') as f:
    w=f.get_tensor('model.visual.patch_embed.proj.weight').cuda().bfloat16()
    b=f.get_tensor('model.visual.patch_embed.proj.bias').cuda().bfloat16()
proc=AutoProcessor.from_pretrained(str(mp),local_files_only=True,max_pixels=3072*32*32)
def test(nm,k):
    with zipfile.ZipFile(nm) as z:
        row=json.loads(z.read('index.json'))[0]
        im=Image.open(io.BytesIO(z.read(row['id']+'.jpg'))).convert('RGB')
        data=proc.image_processor(images=[im],return_tensors='pt').pixel_values.cuda().bfloat16()
    u=data[:k].contiguous();B=u.shape[0];x=u.view(B,*w.shape[1:]);a=w.flatten(1);s=tuple(w.shape[-3:])
    raw=F.conv3d(x,w,b,stride=s).flatten(1)
    raw0=F.conv3d(x,w,None,stride=s).flatten(1)
    def show(name,y):
        print(name, int((raw!=y).sum()),float((raw.float()-y.float()).norm()/raw.float().norm()),int((raw0!=y).sum()))
    print('shape',B,x.shape,raw.shape)
    W=a.unsqueeze(0).expand(B,-1,-1)
    show('matmul',F.linear(u,a,b))
    show('matmul0',F.linear(u,a,None))
    show('mm bias',F.linear(u,a)+b)
    show('mm fp32',(F.linear(u.float(),a.float(),b.float())).bfloat16())
    show('chan_last',F.conv3d(x.contiguous(memory_format=torch.channels_last_3d),w,b,stride=s).flatten(1))
    show('mv',torch.stack([F.linear(z,a,b) for z in u]))
    show('av',torch.stack([torch.addmv(b,a,z) for z in u]))
    show('bmm0',torch.bmm(W,u[:,:,None]).squeeze(-1))
    show('bmm bias',torch.bmm(W,u[:,:,None]).squeeze(-1)+b)
    show('baddbmm',torch.baddbmm(b[:,None],W,u[:,:,None]).squeeze(-1))
    show('baddbmmT',torch.baddbmm(b,u[:,None,:],W.transpose(-1,-2)).squeeze(1))
    show('gemm packed',F.conv1d(u.T[None],a[:,:,None],b).squeeze(0).T)
    show('unfold',F.conv3d(x.permute(1,0,2,3,4).reshape(1,x.shape[1],-1,x.shape[3],x.shape[4]),w,b,stride=s).squeeze().T.contiguous())
    for r in (False,True):
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=r
        show('flat'+str(r),F.linear(data,a,b)[:B])
        show('split'+str(r),torch.stack([torch.addmm(b[None],z[None],a.T)[0] for z in u]))
        show('sum'+str(r),torch.stack([(z*a).float().sum(-1)+b.float() for z in u]).bfloat16())
if __name__=='__main__':
    test('one.zip',64)
    test('vo32.zip',64)
    print('completed',2)
