"""Run the predetermined continuation stages on the same Colab TPU as the initial pass."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


STAGES = (
    # output, general corpus, specialist corpus, specialist passes, context, batch, seed, peak LR
    ("tpu-extension","extension","papers",2,1024,4,48131,0.0004),
    ("tpu-domain","domain","curriculum",3,1024,4,78241,0.00025),
    ("tpu-final","specialist","curriculum",2,2048,2,23107,0.00012),
)


def completed(folder):
    metrics=[json.loads(s) for s in (folder/"metrics.jsonl").read_text().splitlines()]
    setup=next(r for r in metrics if r["event"]=="initialize")
    checkpoints=[r for r in metrics if r["event"]=="checkpoint"]
    if not checkpoints or checkpoints[-1]["step"]!=setup["steps"]:
        raise RuntimeError(f"{folder} ended before its final checkpoint")
    step=checkpoints[-1]["step"]
    tokens=checkpoints[-1]["tokens"]
    if tokens!=setup["parent_tokens"]+step*setup["batch_tokens"]:
        raise ValueError(f"{folder} token count mismatch")
    hf=folder/f"hf-step-{step:06}"
    if json.loads((hf/"progress.json").read_text())["tokens"]!=tokens or not (hf/"model.safetensors").is_file():
        raise ValueError(f"{folder} incomplete Transformers export")
    if not (folder/"latest.pkl").is_file():
        raise FileNotFoundError(folder/"latest.pkl")
    return tokens


def run(initial_pid,trainer,after="tpu-main"):
    previous=Path(after)
    names=["tpu-main",*(s[0] for s in STAGES)]
    stat=Path(f"/proc/{initial_pid}/stat")
    while stat.exists() and stat.read_text().rsplit(")",1)[1].split()[0]!="Z":
        time.sleep(15)
    for name,data,specialist,repeats,length,batch,seed,lr in STAGES[names.index(after):]:
        parent_tokens=completed(previous)
        print(f"{previous}: verified {parent_tokens} tokens. Preparing {name}.",flush=True)
        for folder in (data,specialist):
            while not Path(folder,"manifest.json").is_file():
                time.sleep(15)
        args=[sys.executable,"-u",trainer,"--parent-native",str(previous/"latest.pkl"),
              "--data",data,"--specialist",specialist,"--specialist-repeats",str(repeats),
              "--length",str(length),"--batch",str(batch),"--seed",str(seed),"--lr",str(lr),
              "--out",name,"--save-every","2048","--export-final-only"]
        out=Path(name)
        if out.exists():
            if (out/"latest.pkl").exists():
                args[3:5]=["--resume"]
            else:
                raise FileExistsError(out)
        with Path(name+".log").open("a") as log:
            subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=True)
        previous=out
    print(f"{previous}: verified {completed(previous)} tokens. Curriculum complete.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--initial-pid",type=int,required=True)
    parser.add_argument("--trainer",default="train_continue.py")
    parser.add_argument("--after",choices=["tpu-main",*(s[0] for s in STAGES)],default="tpu-main")
    a=parser.parse_args()
    run(a.initial_pid,a.trainer,a.after)
