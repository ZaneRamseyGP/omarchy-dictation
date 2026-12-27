"""Nano's own transcript of clean training audio -> prep/audio.jsonl {p,row,src,spk,ref,h,ok}: ok when its words match the true text"""
import json,io,glob,sys,re,time,os,torch,soundfile as sf,pyarrow.parquet as pq
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,"training");from score import N,D
from transformers import AutoModelForSpeechSeq2Seq,AutoProcessor
m="CohereLabs/cohere-transcribe-2.0-nano";P=AutoProcessor.from_pretrained(m);M=AutoModelForSpeechSeq2Seq.from_pretrained(m,dtype=torch.bfloat16).to("cuda").eval()
F=[(f,"ds") for f in sorted(glob.glob("data/DisfluencySpeech/data/train-*"))]+[(f,"ls") for f in sorted(glob.glob("data/ls/other/train.500/*")+glob.glob("data/ls/clean/train.100/*"))]
O=open("prep/audio.jsonl","w");T=time.time();n=[0,0]
def prep(b): return b,P.apply_transcription_request([x["a"] for x in b],language="en",transcript_mode="verbatim")
def groups():
    for f,s in F:
        t=pq.read_table(f).to_pylist();R=[]
        for i,r in enumerate(t):
            a,sr=sf.read(io.BytesIO(r["audio"]["bytes"]),dtype="float32")
            if sr!=16000: import librosa;a=librosa.resample(a,orig_sr=sr,target_sr=16000)
            if 1<len(a)/16000<25: R.append(dict(p=f,row=i,src=s,spk=r.get("speaker_id",0),ref=r.get("text") or r.get("transcript_a"),a=a,n=len(a)))
        R.sort(key=lambda x:x["n"])
        for i in range(0,len(R),48): yield R[i:i+48]
with ThreadPoolExecutor(6) as ex:
    from collections import deque
    q=deque();g=groups()
    def fill():
        while len(q)<10:
            b=next(g,None)
            if b is None: return
            q.append(ex.submit(prep,b))
    fill()
    while q:
        b,i=q.popleft().result();fill();i=i.to("cuda",dtype=torch.bfloat16)
        with torch.inference_mode(): o=M.generate(**i,max_new_tokens=200)
        for x,h in zip(b,P.decode(o,skip_special_tokens=True,audio_chunk_index=i["audio_chunk_index"])):
            r=N(x["ref"]);e=D(r,N(h));ok=e==0 or x["src"]=="ds" and e<=.1*len(r);n[0]+=1;n[1]+=ok
            O.write(json.dumps({k:x[k] for k in("p","row","src","spk","ref","n")}|dict(h=h.strip(),ok=ok))+"\n")
        if n[0]%4800<48: print(n,f"{time.time()-T:.0f}s",flush=True)
print("LABELLED",n,f"{time.time()-T:.0f}s")
