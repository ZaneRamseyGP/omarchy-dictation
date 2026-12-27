"""speak.py <count>: spoken sentences full of numbers, dates, prices, names and tech words, in voices the exam never uses,
labelled with what the original Nano writes for them. -> prep/tts.parquet, prep/audio-tts.jsonl"""
import json,random,re,io,sys,time,os,torch,numpy as np,soundfile as sf,pyarrow as pa,pyarrow.parquet as pq
from scipy.signal import resample_poly
sys.path.insert(0,"training");from score import N,D
torch.cuda.set_per_process_memory_fraction(.19);random.seed(21);k=int(sys.argv[1]);R=[json.loads(l) for l in open("gen/raw.jsonl")]
T=[r.get(f) for r in R for f in("said","meant","text") if isinstance(r.get(f),str)];T=[t for t in set(T) if 3<len(t.split())<45]
held={" ".join(N(s)) for d in("exam","practice") for x in json.load(open(d+"/exam.json")) for s in x["refs"]+[x.get("said","")]};T=[t for t in T if " ".join(N(t)) not in held]
# plenty of numbers the writer rarely used
MO="January February March April May June July August September October November December".split();DA="Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split();WH="Ana Tomas Priya Kenji Lars Fatima Diego Mei Oskar Leila Sven Amara Joao Ingrid Ravi Chloe".split()
r=random;mon=lambda:r.choice([f"${r.randint(2,999)}",f"${r.randint(1,99)},{r.randint(0,9)}00",f"${r.randint(1,60)}.{r.choice(['50','99','25'])}",f"{r.randint(2,95)}%"]);tim=lambda:f"{r.randint(1,12)}:{r.choice(['15','30','45','10','20'])} {r.choice(['AM','PM'])}" if r.random()<.6 else f"{r.randint(1,12)} {r.choice(['AM','PM'])}";dat=lambda:f"{r.choice(MO)} {r.randint(1,31)}"
W=[lambda:f"Let's meet on {r.choice(DA)}, {dat()}, at {tim()}.",lambda:f"The invoice for {mon()} is due {dat()}.",lambda:f"{r.choice(WH)} paid {mon()} for the {r.choice(['hotel','flight','laptop','repairs','tickets'])} on {dat()}.",lambda:f"We have {r.randint(2,900)} {r.choice(['users','orders','open tickets','guests','units'])}, up from {r.randint(2,900)} last {r.choice(['week','month','year'])}.",lambda:f"Remind me at {tim()} to call {r.choice(WH)} about the {mon()} quote.",lambda:f"Version {r.randint(1,9)}.{r.randint(0,20)} uses {r.choice([4,8,16,32,64])} GB of RAM and ships on {dat()}.",lambda:f"Please book room {r.randint(100,999)} for {r.randint(2,40)} people from {tim()} to {tim()}.",lambda:f"Our {r.choice(['API','SQL query','CI job','PDF export','VPN','SSH key','JSON parser','GPU driver'])} failed {r.randint(2,60)} times since {r.choice(DA)}."]
num=[r.choice(W)() for _ in range(k//3)];T=num+r.sample(T,min(len(T),k-len(num)));r.shuffle(T);print("texts",len(T),"with digits",sum(bool(re.search(r"\d",t)) for t in T),flush=True)
if not hasattr(torch.jit,"script"): torch.jit.script=lambda f=None,*a,**k:f   # gone in torch 2.16; only a speed-up
from kokoro import KPipeline
V="af_alloy af_aoede af_jessica af_kore af_nova af_river af_sky am_echo am_eric am_liam am_onyx bf_alice bf_lily bm_daniel bm_fable".split()
P={c:KPipeline(lang_code=c,repo_id="hexgrad/Kokoro-82M") for c in "a"};P["b"]=KPipeline(lang_code="b",repo_id="hexgrad/Kokoro-82M",model=P["a"].model)
from transformers import AutoModelForSpeechSeq2Seq,AutoProcessor
m="CohereLabs/cohere-transcribe-2.0-nano";Q=AutoProcessor.from_pretrained(m);M=AutoModelForSpeechSeq2Seq.from_pretrained(m,dtype=torch.bfloat16).to("cuda").eval()
t0=time.time();A=[];O=[];buf=[]
def flush():
    global buf
    i=Q.apply_transcription_request([b[2] for b in buf],language="en",transcript_mode="verbatim").to("cuda",dtype=torch.bfloat16)
    with torch.inference_mode(): o=M.generate(**i,max_new_tokens=200)
    for (t,v,x),h in zip(buf,Q.decode(o,skip_special_tokens=True,audio_chunk_index=i["audio_chunk_index"])):
        a,b=N(t),N(h);ok=D(a,b)<=.25*len(a);f=io.BytesIO();sf.write(f,x,16000,format="FLAC")
        O.append(dict(p="prep/tts.parquet",row=len(A),src="tts",spk=v,ref=t,n=len(x),h=h.strip(),ok=ok));A.append({"bytes":f.getvalue()})
    buf=[]
for j,t in enumerate(T):
    v=r.choice(V)
    with torch.inference_mode(): x=np.concatenate([np.asarray(g.audio.cpu()) for g in P[v[0]](t,voice=v,speed=r.uniform(.9,1.25))])
    x=resample_poly(x,2,3).astype("float32")
    if len(x)>16000*20: continue
    buf.append((t,v,x/max(1,abs(x).max())))
    if len(buf)==12: flush()
    if j%600==599: print(j+1,f"{time.time()-t0:.0f}s",flush=True)
if buf: flush()
pq.write_table(pa.table({"audio":A}),"prep/tts.parquet");open("prep/audio-tts.jsonl","w").write("".join(json.dumps(o)+"\n" for o in O))
print("SPOKEN",len(O),"usable",sum(o["ok"] for o in O),"labels with digits",sum(o["ok"] and bool(re.search(r"\d",o["h"])) for o in O),f"{time.time()-t0:.0f}s")
