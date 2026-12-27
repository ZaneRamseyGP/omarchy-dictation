"""electra-base from the checked copy, without the projection it never uses"""
import json,os,shutil
from huggingface_hub import hf_hub_download as g
from safetensors.torch import load_file,save_file
m="google/electra-base-discriminator";S=load_file(g(m,"model.safetensors",revision="refs/pr/4"));c=json.load(open(g(m,"config.json")));assert c["embedding_size"]==c["hidden_size"]
o="runs/electra-base";os.makedirs(o,exist_ok=True);d=[k for k in S if "embeddings_project" in k or "position_ids" in k];print("dropped",d,"kept",len(S)-len(d))
save_file({k:v.contiguous() for k,v in S.items() if k not in d},o+"/model.safetensors",metadata={"format":"pt"})
for f in("config.json","vocab.txt","tokenizer.json","tokenizer_config.json"):
    try: shutil.copy(g(m,f),o)
    except Exception as e: print(f,type(e).__name__)
