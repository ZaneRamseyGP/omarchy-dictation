"""N: text as comparable words. D: how many words differ."""
import re
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
N0=EnglishTextNormalizer({})
def N(t):   # numbers, spelling and contractions compare equal; fillers still count as errors
    t=re.sub(r"\bum+\b","zzum",re.sub(r"\buh+\b","zzuh",t.lower()));t=re.sub(r"\bok\b","okay",t);t=re.sub(r"\b(mhm|mmhmm|hmm|mm)\b","zzhm",t)
    t=re.sub(r"(?m)^\s*(?:[-*•]|\d+[.)])\s+","",t);return re.sub(r"[^a-z0-9$%. ]","",N0(t).replace("-"," ")).replace(" . "," ").split()
def D(r,h):
    d=list(range(len(h)+1))
    for i,a in enumerate(r,1):
        p,d[0]=d[0],i
        for j,b in enumerate(h,1): p,d[j]=d[j],min(d[j]+1,d[j-1]+1,p+(a!=b))
    return d[-1]
