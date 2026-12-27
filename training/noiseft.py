"""noiseft.py <seconds> <out>: teaches Nano to write, amid other voices, what it writes for the clean recording"""
import os;os.environ["TOKENIZERS_PARALLELISM"]="false"
import json,io,random,sys,time,math,torch,numpy as np,soundfile as sf,pyarrow.parquet as pq,collections
from concurrent.futures import ProcessPoolExecutor
from transformers import AutoModelForSpeechSeq2Seq,AutoProcessor
S,O=float(sys.argv[1]),sys.argv[2];random.seed(3);np.random.seed(3)
m="CohereLabs/cohere-transcribe-2.0-nano";P=AutoProcessor.from_pretrained(m)
import re;sys.path.insert(0,"training");from score import N,D
R=[json.loads(l) for f in("prep/audio.jsonl","prep/audio-tts.jsonl") for l in open(f)]
def fine(r):                                            # a digit where the book spells the number is no mistake
    if r["ok"]: return True
    if r["src"]!="ls" or not re.search(r"\d",r["h"]): return False
    a=N(r["ref"]);return D(a,N(r["h"]))<=max(3,.15*len(a))
R=[r for r in R if r["n"]<16000*20 and fine(r)];by=collections.defaultdict(list)
for i,r in enumerate(R): by[r["p"]].append(i)
A=[None]*len(R)                                         # 16-bit audio stays in memory
def rd(p):
    t=pq.read_table(p,columns=["audio"])["audio"].to_pylist();o=[]
    for i in by[p]:
        a,sr=sf.read(io.BytesIO(t[R[i]["row"]]["bytes"]),dtype="float32")
        if sr!=16000: import librosa;a=librosa.resample(a,orig_sr=sr,target_sr=16000)
        o.append((i,(np.clip(a,-1,1)*32767).astype("int16")))
    return o
def mix(i,g):
    x=A[i].astype("float32")/32767;n=len(x);k=g.random();rms=lambda z:np.sqrt((z**2).mean()+1e-9)
    if k<.62:                                           # 1 to 7 other people talking
        z=np.zeros(n,"float32")
        for _ in range(g.choice([1,2,3,4,5,6,7])):
            j=g.randrange(len(R))
            while R[j]["spk"]==R[i]["spk"] and R[j]["src"]==R[i]["src"]: j=g.randrange(len(R))
            y=A[j].astype("float32")/32767;y=np.roll(np.tile(y,n//len(y)+1),g.randrange(n))[:n];z+=y/rms(y)*g.uniform(.4,1)
    elif k<.78:                                         # hum, hiss, rumble
        f=np.fft.rfft(np.random.default_rng(g.randrange(2**31)).normal(size=n));f/=np.maximum(np.arange(len(f)),20)**g.uniform(0,1.2);z=np.fft.irfft(f,n).astype("float32")
    else: return x*g.uniform(.3,1)
    z=z/rms(z)*rms(x)*10**(-g.uniform(1 if k<.62 else 0,18)/20)
    if g.random()<.3:                                   # room echo
        e=np.exp(-np.arange(4000)/g.uniform(300,1200))*np.random.default_rng(g.randrange(2**31)).normal(size=4000)*.12;e[0]=1;x=np.convolve(x,e)[:n].astype("float32")
    y=x+z;return (y/max(1,np.abs(y).max())*g.uniform(.4,1)).astype("float32")
def make(ix_seed):
    torch.set_num_threads(1)
    ix,sd=ix_seed;g=random.Random(sd);a=[mix(i,g) for i in ix]
    c=[p+R[i]["h"]+P.tokenizer.eos_token for p,i in zip(P.apply_transcription_request(a,language="en",transcript_mode="verbatim",tokenize=False),ix)]
    return dict(P(audio=a,text=c,output_labels=True,padding=True,return_tensors="pt"))
if __name__=="__main__":
    t=time.time()
    with ProcessPoolExecutor(12) as e:
        for o in e.map(rd,list(by)):
            for i,a in o: A[i]=a
    print(len(R),"clips",f"{sum(r['n'] for r in R)/16000/3600:.0f} h, read in {time.time()-t:.0f}s",flush=True)
    B=16;LR=float(sys.argv[3])
    ok=[i for i in range(len(R)) if R[i]["h"]];ok+=[i for i in ok if R[i]["src"]=="tts"]*2;print("with digits",sum(bool(re.search(r"\d",R[i]["h"])) for i in ok),"of",len(ok),flush=True)
    def order():
        while True:
            q=random.sample(ok,len(ok));q=[j for k in range(0,len(q),B*50) for j in sorted(q[k:k+B*50],key=lambda i:R[i]["n"])];b=[q[k:k+B] for k in range(0,len(q),B)];random.shuffle(b)
            for x in b: yield x,random.randrange(2**31)
    G=order();st=0;L=[]
    import multiprocessing as mp
    with ProcessPoolExecutor(14,mp_context=mp.get_context("fork")) as e:
        Q=collections.deque(e.submit(make,next(G)) for _ in range(40))
        Q[0].result();M=AutoModelForSpeechSeq2Seq.from_pretrained(sys.argv[4] if len(sys.argv)>4 else m,dtype=torch.float32).to("cuda");M.train();opt=torch.optim.AdamW(M.parameters(),lr=LR,weight_decay=.01);
        BN=[x for x in M.modules() if isinstance(x,torch.nn.modules.batchnorm._BatchNorm)]
        for x in M.modules():
            if isinstance(x,torch.nn.Dropout): x.p=0.
        for x in BN: x.eval()
        V=[{k:v.to("cuda") for k,v in Q.popleft().result().items() if torch.is_tensor(v)} for _ in range(20)]
        def val():
            M.eval()
            with torch.no_grad(),torch.autocast("cuda",torch.bfloat16): r=sum(M(**b).loss.item() for b in V)/len(V)
            M.train();[x.eval() for x in BN];return r
        for _ in range(20): Q.append(e.submit(make,next(G)))
        print("model loaded, batch norms",len(BN),"start val",round(val(),4),flush=True);T=time.time()
        while (el:=time.time()-T)<S:
            b=Q.popleft().result();Q.append(e.submit(make,next(G)));f=el/S;lr=LR*min(1,st/400)*(.5+.5*math.cos(math.pi*f))
            for g in opt.param_groups: g["lr"]=lr
            b={k:v.to("cuda") for k,v in b.items() if torch.is_tensor(v)}
            with torch.autocast("cuda",torch.bfloat16): l=M(**b).loss
            l.backward();torch.nn.utils.clip_grad_norm_(M.parameters(),1.);opt.step();opt.zero_grad();L.append(l.item());st+=1
            if st%200==0: print(st,f"{el:.0f}s loss {sum(L[-200:])/200:.4f} val {val():.4f}",flush=True)
        for q in Q: q.cancel()
    M.to(torch.bfloat16).save_pretrained(O);P.save_pretrained(O);print("SAVED",st)
