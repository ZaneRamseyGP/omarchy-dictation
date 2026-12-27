"""Training rows: words + keep/delete labels, from permissively licensed data only. -> prep/{train,dev}.jsonl"""
import json,re,random,glob,collections,difflib,os
import pandas as pd
random.seed(7);P="data/dictation-disfluency-english/data/"
n=lambda w:re.sub(r"[^a-z0-9$%]","",w.lower())
def words(t): return re.sub(r"[—–]|\s-+\s"," ",t).split()
def tag(raw,clean):
    """keep=1/delete=0 if clean is raw with words removed (matching from the end: a repeated word keeps its last copy)"""
    r,c=words(raw),[n(w) for w in words(clean) if n(w)];y=[0]*len(r);j=len(c)-1
    for i in range(len(r)-1,-1,-1):
        if not n(r[i]): y[i]=1;continue
        if j>=0 and n(r[i])==c[j]: y[i]=1;j-=1
    return (r,y) if j<0 and any(y) else None
rows=[];st=collections.Counter()
def add(src,raw,clean,split="train"):
    t=tag(raw,clean);st[(src,"ok" if t else "not a pure deletion")]+=1
    if t and 1<len(t[0])<150: rows.append(dict(w=t[0],y=t[1],src=src,split=split))
OK={"apache-2.0","public-domain","cc0-1.0","synthetic-local-gemma4"}
for l in open(P+"train/rung4_desktop_v1.jsonl"):
    x=json.loads(l)
    if x["license"] in OK and x["source"]!="ds_tier2_train": add("rung4",x["raw_text"],x["clean_text"])
for f in sorted(glob.glob("data/DisfluencySpeech/data/train-*")):
    for r in pd.read_parquet(f,columns=["transcript_a","transcript_c"]).itertuples(): add("ds",r.transcript_a,r.transcript_c)
START=set("i we you he she they it can could would should do does did is are was were let lets what when where who why how please there this that the my our your if".split())
def bad(r):
    """a cut-off phrase that is removed although the sentence reads on without it ("On Friday, [I want to,] review the code")"""
    w,y=r["w"],r["y"]
    for i in range(1,len(w)):
        if y[i] and not y[i-1] and n(w[i-1]) in("to","a","the") and n(w[i]) not in START:
            j=i-1
            while j>=0 and not y[j]: j-=1
            s=[n(q) for q in w[j+1:i]]
            if not set(s)&set("no sorry wait mean actually rather scratch mind over um uh".split()) and not set(s)&{n(q) for q in w[i:i+8]}: return True
    return False
b=len(rows);rows=[r for r in rows if r["src"]!="rung4" or not bad(r)];print("mislabelled cut-offs dropped:",b-len(rows))
CUE=re.compile(r"\b(um|uh|er|hmm)\b",re.I)
for l in open("gen/raw.jsonl"):
    x=json.loads(l);k=x["kind"]
    if len(x["said"].split())<2: continue
    if k in("keep","plain","late"):
        if x.get("v")==2 and not CUE.search(x["said"]): add("gen "+k,x["said"],x["said"])
    else:
        t=tag(x["said"],x["meant"])
        if t and 0 in t[1] and sum(t[1])>=2: add("gen "+k,x["said"],x["meant"])
if os.path.exists("prep/audio.jsonl"):
    C={};A=[json.loads(l) for l in open("prep/audio.jsonl")];cl=[]
    for f in sorted(glob.glob("data/DisfluencySpeech/data/train-*")):
        for i,r in enumerate(pd.read_parquet(f,columns=["transcript_a","transcript_c"]).itertuples()): C[f,i]=tag(r.transcript_a,r.transcript_c)
    for a in A:
        if a["src"]=="ls":
            if a["ok"] and len(a["h"].split())>3: cl.append(a["h"])
            continue
        t=C.get((a["p"],a["row"]));h=words(a["h"])
        if not t or not h: continue
        p=[n(w) for w in t[0]];q=[n(w) for w in h];y=[None]*len(h)
        for i,j,k in difflib.SequenceMatcher(None,p,q,autojunk=False).get_matching_blocks():
            for d in range(k): y[j+d]=t[1][i+d]
        if sum(v is None for v in y)>max(1,.12*len(y)): st["ds audio","unclear"]+=1;continue
        for i,v in enumerate(y):
            if v is None: y[i]=0 if q[i] in("um","uh") or (i and y[i-1]==0 and i+1<len(y) and y[i+1]==0) else 1
        if any(y): rows.append(dict(w=h,y=y,src="ds audio",split="train"));st["ds audio","ok"]+=1
    random.shuffle(cl)
    for h in cl[:9000]: rows.append(dict(w=words(h),y=[1]*len(words(h)),src="read",split="train"))
D="data/halo-dictation-cleanup-data/data/"
for f,s in(("llm/sft_train","train"),("synthetic/sft_train","train"),("llm/dev","dev"),("llm/dev_hard","dev")):
    for l in open(D+f+".jsonl"):
        x=json.loads(l)
        if x.get("raw") and x.get("target"): add("halo",x["raw"],x["target"],s)
# nothing in the exam may appear in training
ex=set()
for l in open(P+"gold/desktop_gold_v1.jsonl"): ex.add(" ".join(map(n,words(json.loads(l)["raw_text"]))))
for l in open(P+"gold/real_speech_holdout_v1.jsonl"): ex.add(" ".join(map(n,words(json.loads(l)["raw_text"]))))
for f in("llm/test","llm/test2"):
    for l in open(D+f+".jsonl"): ex.add(" ".join(map(n,words(json.loads(l)["raw"]))))
for f in glob.glob("data/DisfluencySpeech/data/test-*"):
    for r in pd.read_parquet(f,columns=["transcript_a"]).itertuples(): ex.add(" ".join(map(n,words(r.transcript_a))))
grams=lambda s:{tuple(s[i:i+5]) for i in range(len(s)-4)}
ex|={' '.join(map(n,words(x['said']))) for f in('exam/exam.json','practice/exam.json') for x in json.load(open(f))};EG=[grams(e.split()) for e in ex];idx=collections.defaultdict(set)
for i,g in enumerate(EG):
    for q in g: idx[q].add(i)
def leak(r):
    s=[n(w) for w in r["w"]]
    if " ".join(s) in ex: return True
    c=collections.Counter(i for q in grams(s) for i in idx.get(q,()));return any(v>=.5*len(EG[i]) for i,v in c.items())
k=[r for r in rows if not leak(r)];print("dropped as too close to the exam:",len(rows)-len(k));rows=k
seen=set();u=[]
for r in rows:
    q=" ".join(r["w"]).lower()
    if q not in seen: seen.add(q);u.append(r)
random.shuffle(u);ds=[r for r in u if r["src"]!="halo"]
for r in ds[:900]: r["split"]="dev"
import os;os.makedirs("prep",exist_ok=True)
for s in("train","dev"):
    q=[r for r in u if r["split"]==s];open(f"prep/{s}.jsonl","w").writelines(json.dumps(r)+"\n" for r in q);print(s,len(q),"with deletions",sum(0 in r["y"] for r in q),collections.Counter(r["src"] for r in q))
for a in sorted(st.items()): print(a)
for r in random.sample([r for r in u if 0 in r["y"]],14): print(" ".join(w if y else f"[{w}]" for w,y in zip(r["w"],r["y"]))[:230])
