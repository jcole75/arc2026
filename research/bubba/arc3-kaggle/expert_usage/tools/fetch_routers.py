import json,struct,urllib.request
REV="7b719225242aacd3dbd3f9407468c2ee9a9d2594"
base=f"https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4/resolve/{REV}/"
def rng(fn,a,b):
    r=urllib.request.Request(base+fn,headers={"Range":f"bytes={a}-{b-1}"}); return urllib.request.urlopen(r).read()
blobs={}
for fn in ["model-bf16-00001.safetensors","model-bf16-00010.safetensors","model-bf16-00011.safetensors","model-bf16-00012.safetensors"]:
    n=struct.unpack("<Q",rng(fn,0,8))[0]; h=json.loads(rng(fn,8,8+n)); b0=8+n
    for k,v in h.items():
        if k.startswith("model.language_model.layers.") and k.endswith("mlp.gate.weight"):
            L=int(k.split(".")[3]); s,e=v["data_offsets"]; assert v["shape"]==[512,2560] and v["dtype"]=="BF16"
            blobs[L]=rng(fn,b0+s,b0+e)
assert sorted(blobs)==list(range(48))
with open("/tmp/eu_stage/orig_routers_bf16.bin","wb") as f:
    for L in range(48): f.write(blobs[L])
print("ok")
