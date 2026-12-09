"""Continue the project's own dense checkpoint on a single Colab TPU v5e."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
import torch
from safetensors import safe_open
from safetensors.torch import save_file

LAYERS = 26
D = 1792
HEAD = 128
NAMES = {
    "q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
    "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj",
    "attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def load_parent(path):
    # This file is the SHA-verified export of the random-initialized CPU run.
    expected = {line.split(None,1)[1]:line[:64] for line in (path/"SHA256SUMS").read_text().splitlines()}
    if any(digest(path/name) != value for name,value in expected.items()):
        raise ValueError("Parent export is incomplete")
    with safe_open(path/"model.safetensors", framework="pt", device="cpu") as store:
        def value(name):
            return store.get_tensor(name).float().numpy()
        params = {"embed":jnp.asarray(value("model.embed_tokens.weight")), "norm":jnp.asarray(value("model.norm.weight")), "layers":{}}
        for key,name in NAMES.items():
            a = np.stack([value(f"model.layers.{i}.{name}.weight") for i in range(LAYERS)])
            params["layers"][key] = jnp.asarray(a).block_until_ready()
    if sum(x.size for x in jax.tree.leaves(params)) != 1007514368:
        raise ValueError("Unexpected model size")
    return params


def normalize(x, scale):
    f = x.astype(jnp.float32)
    inv = jax.lax.rsqrt(jnp.mean(f*f, axis=-1, keepdims=True)+1e-5)
    return (f*inv).astype(jnp.bfloat16)*scale.astype(jnp.bfloat16)


def project(x, weight):
    return x @ weight.astype(jnp.bfloat16).T


def forward(params, input_ids):
    batch, length = input_ids.shape
    freq = 1./(10000.**(jnp.arange(0,HEAD,2,dtype=jnp.float32)/HEAD))
    phase = jnp.arange(length,dtype=jnp.float32)[:,None]*freq[None,:]
    cos = jnp.cos(phase).astype(jnp.bfloat16)[None,:,None,:]
    sin = jnp.sin(phase).astype(jnp.bfloat16)[None,:,None,:]

    def rotate(x):
        left,right = jnp.split(x,2,axis=-1)
        return jnp.concatenate((left*cos-right*sin, right*cos+left*sin),axis=-1)

    def layer(x,w):
        h = normalize(x,w["attn_norm"])
        q = rotate(project(h,w["q"]).reshape(batch,length,14,HEAD))
        k = rotate(project(h,w["k"]).reshape(batch,length,2,HEAD))
        v = project(h,w["v"]).reshape(batch,length,2,HEAD)
        attended = jax.nn.dot_product_attention(q,k,v,is_causal=True,implementation="xla")
        x = x + project(attended.reshape(batch,length,D),w["o"])
        h = normalize(x,w["ffn_norm"])
        x = x + project(jax.nn.silu(project(h,w["gate"]))*project(h,w["up"]),w["down"])
        return x,None

    x = params["embed"][input_ids].astype(jnp.bfloat16)
    x,_ = jax.lax.scan(jax.checkpoint(layer),x,params["layers"])
    return project(normalize(x,params["norm"]),params["embed"]).astype(jnp.float32)


def objective(params, tokens):
    logits = forward(params,tokens[:,:-1])
    return optax.softmax_cross_entropy_with_integer_labels(logits,tokens[:,1:]).mean()


def export(params, parent, out, step, tokens):
    final = out/f"hf-step-{step:06}"
    if final.exists():
        return
    tmp = out/(final.name+".partial")
    tmp.mkdir(exist_ok=True)
    def tensor(array):
        return torch.from_numpy(np.array(jax.device_get(array),copy=True)).to(torch.bfloat16)
    state = {"model.embed_tokens.weight":tensor(params["embed"]), "model.norm.weight":tensor(params["norm"])}
    for key,name in NAMES.items():
        host = np.asarray(jax.device_get(params["layers"][key]))
        for i in range(LAYERS):
            state[f"model.layers.{i}.{name}.weight"] = torch.tensor(host[i],dtype=torch.bfloat16)
    save_file(state,tmp/"model.safetensors",metadata={"format":"pt"})
    for name in ("tokenizer.json","special_tokens_map.json","generation_config.json"):
        shutil.copyfile(parent/name,tmp/name)
    tokenizer_config=json.loads((parent/"tokenizer_config.json").read_text())
    tokenizer_config["model_input_names"]=["input_ids","attention_mask"]
    (tmp/"tokenizer_config.json").write_text(json.dumps(tokenizer_config,indent=2))
    config = json.loads((parent/"config.json").read_text())
    config["dtype"] = "bfloat16"
    config["_name_or_path"] = "Vectaix-Chem-1B"
    (tmp/"config.json").write_text(json.dumps(config,indent=2))
    (tmp/"progress.json").write_text(json.dumps(dict(stage=out.name,device=jax.devices()[0].device_kind,step=step,tokens=tokens)))
    tmp.rename(final)


def sample(arrays, block_counts, indices, length):
    offsets = np.arange(length+1)
    out = np.empty((len(indices),length+1),dtype=np.int32)
    boundary = block_counts[0]
    which = np.asarray(indices)>=boundary
    for i,array in enumerate(arrays):
        mask = which == bool(i)
        if mask.any():
            local = (indices[mask] - (boundary if i else 0)) % block_counts[i]
            out[mask] = array[local[:,None]*length+offsets]
    return out


def main(a):
    torch.set_num_threads(2)
    a.out.mkdir(parents=True,exist_ok=True)
    writer=None
    if grants:=os.environ.get("VECTAIX_CLOUD_GRANTS"):
        from checkpoint_drive import CheckpointWriter
        writer=CheckpointWriter(grants)
    log_path = a.out/"metrics.jsonl"
    def log(event, **values):
        row=json.dumps(dict(time=time.time(),event=event,**values),allow_nan=False)
        with log_path.open("a") as stream:
            stream.write(row+"\n")
        print(row,flush=True)
    manifests = [json.loads((folder/"manifest.json").read_text()) for folder in (a.data,a.specialist)]
    for folder,m in zip((a.data,a.specialist),manifests):
        for name in ("train.bin","val.bin","tokenizer.json"):
            if digest(folder/name)!=m["sha256"][name]:
                raise ValueError(f"Snapshot mismatch: {folder/name}")
    if manifests[0]["sha256"]["tokenizer.json"] != manifests[1]["sha256"]["tokenizer.json"]:
        raise ValueError("Tokenizer revisions differ")
    arrays = [np.memmap(folder/"train.bin",mode="r",dtype="<u2") for folder in (a.data,a.specialist)]
    val = [np.memmap(folder/"val.bin",mode="r",dtype="<u2") for folder in (a.data,a.specialist)]
    counts = [(len(d)-1)//a.length for d in arrays]
    order = np.random.default_rng(a.seed).permutation(counts[0]+a.specialist_repeats*counts[1])
    steps = min(len(order)//a.batch,a.steps) if a.steps else len(order)//a.batch
    signature = dict(data=[m["sha256"] for m in manifests],seed=a.seed,batch=a.batch,length=a.length,steps=steps,lr=a.lr)
    if a.specialist_repeats != 1:
        signature["specialist_repeats"]=a.specialist_repeats
    warmup = min(150,max(1,steps//20))
    schedule = optax.warmup_cosine_decay_schedule(0.,a.lr,warmup,steps,end_value=a.lr*.1)
    optimizer = optax.adafactor(learning_rate=schedule,multiply_by_parameter_scale=False,clipping_threshold=1.,
                                momentum=None,weight_decay_rate=0.0,factored=True)
    if a.resume:
        with (a.out/"latest.pkl").open("rb") as stream:
            state = pickle.load(stream)
        if state["signature"] != signature:
            raise ValueError("Resume settings differ")
        params,opt = jax.device_put((state["params"],state["opt"]))
        step,parent_tokens = state["step"],state["parent_tokens"]
        del state
    elif a.parent_native:
        if log_path.exists():
            raise FileExistsError(log_path)
        with a.parent_native.open("rb") as stream:
            state=pickle.load(stream)
        parent=state["signature"]
        if parent["data"][0]["tokenizer.json"] != signature["data"][0]["tokenizer.json"]:
            raise ValueError("Native parent uses a different tokenizer")
        parent_tokens=state["parent_tokens"]+state["step"]*parent["batch"]*parent["length"]
        params=jax.device_put(state["params"])
        step=0
        del state
        opt=optimizer.init(params)
        log("native_parent",file=str(a.parent_native),parent_tokens=parent_tokens,optimizer="new Adafactor")
    else:
        if log_path.exists():
            raise FileExistsError(log_path)
        params=load_parent(a.parent)
        comparison=np.load(a.parity)
        ref=comparison["logits"]
        logits=np.asarray(jax.jit(lambda p,x:forward(p,x)[:,-1,:])(params,comparison["ids"]))
        rms=float(np.sqrt(np.mean((ref-logits)**2)))
        correlation=float(np.corrcoef(ref.ravel(),logits.ravel())[0,1])
        log("forward_parity",rms_logit_error=rms,correlation=correlation,reference="Transformers BF16",tokens=64)
        if rms>.12 or correlation<.995:
            raise ArithmeticError("TPU logits disagree with Transformers")
        step=0
        parent_tokens=json.loads((a.parent/"progress.json").read_text())["tokens"]
        opt=optimizer.init(params)
    log("resume" if a.resume else "initialize",step=step,steps=steps,device=str(jax.devices()[0]),device_kind=jax.devices()[0].device_kind,jax=jax.__version__,
        optax=optax.__version__,batch_tokens=a.batch*a.length,parent_tokens=parent_tokens,parameters=1007514368,
        validation_sources=[str(a.data),str(a.specialist)])

    def update(p,state,batch):
        loss,grads=jax.value_and_grad(objective)(p,batch)
        changes,state=optimizer.update(grads,state,p)
        return optax.apply_updates(p,changes),state,loss

    train_step=jax.jit(update,donate_argnums=(0,1))
    val_step=jax.jit(objective)
    def validate():
        scores=[]
        for d in val:
            idx=np.linspace(0,(len(d)-1)//a.length-1,8*a.batch,dtype=int)
            sub=[np.asarray(d[(j[:,None]*a.length)+np.arange(a.length+1)],dtype=np.int32) for j in np.split(idx,8)]
            scores.append(float(np.mean([float(val_step(params,x)) for x in sub])))
        log("validation",step=step,stage1_loss=scores[0],specialist_loss=scores[1])
    def save_probe():
        probe_ids=np.asarray(val[0][:64],dtype=np.int32).reshape(2,32)
        probe_logits=np.asarray(jax.jit(lambda p,x:forward(p,x)[:,-1,:])(params,probe_ids))
        np.savez(a.out/"export-parity.npz",ids=probe_ids,logits=probe_logits)
    if a.resume and step==steps:
        events=[json.loads(line) for line in log_path.read_bytes().splitlines()]
        if not any(e["event"]=="checkpoint" and e["step"]==steps for e in events):
            tokens=parent_tokens+steps*a.batch*a.length
            export(params,a.parent,a.out,steps,tokens)
            save_probe()
            if writer:
                writer.checkpoint(a.out,step,steps,log)
            log("checkpoint",step=steps,tokens=tokens)
        return
    if step==0:
        validate()
    start_time=time.perf_counter()
    last_time,last_step=start_time,step
    while step<steps:
        indices=order[step*a.batch:(step+1)*a.batch]
        params,opt,loss=train_step(params,opt,sample(arrays,counts,indices,a.length))
        step+=1
        tokens=parent_tokens+step*a.batch*a.length
        if step<=3 or step%20==0 or step==steps:
            value=float(loss)
            now=time.perf_counter()
            log("train",step=step,tokens=tokens,loss=value,lr=float(schedule(step-1)),
                tokens_per_s=round((step-last_step)*a.batch*a.length/(now-last_time),1))
            last_time,last_step=now,step
        if step==64 or step%a.save_every==0 or step==steps:
            validate()
            tmp=a.out/"latest.partial"
            with tmp.open("wb") as stream:
                pickle.dump(dict(params=jax.device_get(params),opt=jax.device_get(opt),signature=signature,
                                 step=step,parent_tokens=parent_tokens),stream,protocol=5)
            os.replace(tmp,a.out/"latest.pkl")
            if step==steps or (not a.export_final_only and step in (64,2048,8192)):
                export(params,a.parent,a.out,step,tokens)
            if step==steps:
                save_probe()
            if writer:
                writer.checkpoint(a.out,step,steps,log)
            log("checkpoint",step=step,tokens=tokens)
            last_time,last_step=time.perf_counter(),step
    export(params,a.parent,a.out,steps,parent_tokens+steps*a.batch*a.length)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--specialist",type=Path,default=Path("specialist"))
    p.add_argument("--specialist-repeats",type=int,default=1)
    p.add_argument("--parent",type=Path,default=Path("parent"))
    p.add_argument("--parity",type=Path,default=Path("parity.npz"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--length",type=int,default=512)
    p.add_argument("--seed",type=int,default=18713)
    p.add_argument("--lr",type=float,default=0.0007)
    p.add_argument("--save-every",type=int,default=1024)
    p.add_argument("--steps",type=int)
    p.add_argument("--export-final-only",action="store_true",help="Retain native restart points and export Hugging Face only at the end of this stage.")
    lineage=p.add_mutually_exclusive_group()
    lineage.add_argument("--resume",action="store_true")
    lineage.add_argument("--parent-native",type=Path,help="Start a new curriculum stage from the previous FP32 state.")
    main(p.parse_args())
