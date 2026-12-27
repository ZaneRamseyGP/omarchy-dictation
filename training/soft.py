"""soft.py <teacher> <out>: varied copies of the training text (joined, unpunctuated, extra stutters) with the teacher's opinion, half gold"""
import sys,json,random
m,o=sys.argv[1:3];sys.argv=["x",m,"x","1","32","1"];exec(open("training/train.py").read().split('if __name__=="__main__"')[0])
random.seed(11);tr=[json.loads(l) for l in open("prep/train.jsonl")];POOL+=tr
R=[]
for r in random.choices(tr,k=70000): w,y=aug(r);R.append(dict(w=w,y=y,src="soft"))
n=Net(m).to(D).eval();n.out.load_state_dict(torch.load(m+"/head.pt"));f=open(o,"w");B=48;agree=0;tot=0
with torch.no_grad():
    for b in batches(R,False):
        i,k,q,_=batch(b,False);P=torch.sigmoid(n(i,k,q).float()).tolist()
        for r,p in zip(b,P):
            p=p[:len(r["w"])];s=[round(.5*a+.5*y,4) for a,y in zip(p,r["y"])];d=sum((a>=.5)!=(y>.5) for a,y in zip(p,r["y"]));tot+=1;agree+=d==0
            if d<=3: f.write(json.dumps(dict(w=r["w"],p=s,src="soft"))+"\n")   # strong disagreement means a bad label
print("SOFT",tot,"teacher agrees on",agree)
