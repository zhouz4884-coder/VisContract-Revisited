import struct, torch, math
from pathlib import Path
import packed_read as pr
import alc
from bank import DT
Plain=pr.File
class Spaced(alc.Vault):
    def __init__(self,p):
        raw=bytearray(Path(p).read_bytes())
        tag,rev,self.n,self.S,self.pos,self.bit,self.g,self.B,self.lo,self.hi=struct.unpack('<10i',raw[:40])
        assert (tag,rev,self.bit,self.g)==(888125,2,2,64)
        self.length=len(raw)
        self.buf=torch.frombuffer(raw,dtype=torch.uint8).to('cuda')
        off=40
        def view(shape,tp):
            nonlocal off
            end=off+math.prod(shape)*tp.itemsize
            y=self.buf[off:end].view(tp).reshape(shape)
            off=end;return y
        self.pt=view((28,2,4,self.S,128),DT)
        self.order=view((self.B,),torch.int16)
        self.counts=[self.n if (self.lo>>i)&1 else self.B for i in range(28)]
        self.mask=self.lo;self.lo=self.hi=0;self.vals=[]
        for n in self.counts:
            self.vals.append([view((4,n,32),torch.uint8),view((4,math.ceil(self.n/64),128,2),torch.float16),
                      view((4,n,32),torch.uint8),view((4,n,2,2),torch.float16)])
        assert off==self.length==self.buf.untyped_storage().nbytes()
    def fetch(self,i,ids=None,ref=False):
        if (self.mask>>i)&1:return Plain.fetch(self,i,ids,ref)
        return alc.Vault.fetch(self,i,ids,ref)
if __name__=='__main__':
    pr.File=Spaced;pr.get_answer=alc.answer
    pr.main()
