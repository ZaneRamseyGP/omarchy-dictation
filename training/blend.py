"""blend.py <original safetensors> <tuned safetensors> <share of tuned> <out>: averages the two models' weights"""
import sys,torch
from safetensors.torch import load_file,save_file
a=load_file(sys.argv[1]);b=load_file(sys.argv[2]);s=float(sys.argv[3])
save_file({k:((1-s)*a[k].float()+s*b[k].float()).to(a[k].dtype) if a[k].is_floating_point() else a[k] for k in a},sys.argv[4],metadata={"format":"pt"})
