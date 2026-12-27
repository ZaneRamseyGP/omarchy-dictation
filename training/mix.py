"""mix.py <Q4_K_M gguf> <Q6_K gguf> <out>: the Q4_K_M file with its Q5_K tensors taken from the Q6_K one (Voxtype reads Q4_K, Q6_K and Q8_0 only)"""
import sys,struct,io
from gguf import GGUFReader
from collections import Counter
a,b,o=sys.argv[1:4];A=GGUFReader(a);B={t.name:t for t in GGUFReader(b).tensors};raw=open(a,"rb").read()
al=A.alignment;T=[B[t.name] if t.tensor_type.name=="Q5_K" else t for t in A.tensors]
# header: copy everything up to the tensor list, then rewrite the list
first=min(t.field.offset for t in A.tensors);h=io.BytesIO();h.write(raw[:first]);off=0;pos=[]
for t in T:
    n=t.name.encode();h.write(struct.pack("<Q",len(n))+n+struct.pack("<I",len(t.shape)))
    for d in t.shape: h.write(struct.pack("<Q",int(d)))
    h.write(struct.pack("<IQ",int(t.tensor_type),off));pos.append(off);off+=(t.n_bytes+al-1)//al*al
s=h.getvalue();s+=b"\0"*(-len(s)%al)
with open(o,"wb") as f:
    f.write(s)
    for t in T: d=t.data.tobytes();f.write(d+b"\0"*(-len(d)%al))
C=GGUFReader(o);c=Counter(t.tensor_type.name for t in C.tensors);ok=all(x.name==y.name and x.data.tobytes()==y.data.tobytes() for x,y in zip(T,C.tensors));print(o,dict(c),"readback identical",ok)
