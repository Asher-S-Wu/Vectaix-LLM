"""Run EleutherAI's MMLU and ARC task definitions against the pinned local Parquet files."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import yaml
import lm_eval
from lm_eval.tasks import TaskManager

from sources import CACHE, SCHOOL
from evaluate import evaluation_lock
from baselines import tokenizer_path


def definition(path):
    config=yaml.safe_load(path.read_text(encoding="utf-8"))
    included=config.pop("include",None)
    return {**(definition(path.parent/included) if included else {}), **config}


def local_tasks():
    root=Path(lm_eval.__file__).parent/"tasks"
    tasks=[]
    for subject in SCHOOL:
        config=definition(root/"mmlu"/"default"/f"mmlu_{subject}.yaml")
        paths={s:str((CACHE/"eval"/f"mmlu_{subject}_{s}.parquet").resolve()) for s in ("dev","validation","test")}
        tasks.append({**config,"dataset_path":"parquet","dataset_name":None,"dataset_kwargs":{"data_files":paths},"num_fewshot":5})
    config=definition(root/"arc"/"arc_challenge.yaml")
    paths={s:str((CACHE/"eval"/f"arc_{s}.parquet").resolve()) for s in ("train","validation","test")}
    tasks.append({**config,"dataset_path":"parquet","dataset_name":None,"dataset_kwargs":{"data_files":paths},"num_fewshot":0})
    return tasks


def run(model,out,*,task_definitions=None,prefix="harness"):
    result=lm_eval.simple_evaluate(model="hf",model_args=f"pretrained={model.resolve().as_posix()},tokenizer={tokenizer_path(model).resolve().as_posix()},dtype=bfloat16,max_length=2048",
                                   tasks=local_tasks() if task_definitions is None else task_definitions,task_manager=TaskManager(include_defaults=False),
                                   batch_size=4,device="cuda",log_samples=True)
    out.mkdir(parents=True,exist_ok=True)
    report={k:result[k] for k in ("results","versions","n-shot","n-samples")}
    report.update(model=model.name,harness=importlib.metadata.version("lm_eval"))
    (out/(prefix+"-scores.json")).write_text(json.dumps(report,indent=2,default=str),encoding="utf-8")
    with (out/(prefix+"-items.jsonl")).open("w",encoding="utf-8") as stream:
        for task,samples in result["samples"].items():
            for sample in samples:
                r={k:sample[k] for k in ("doc_id","doc_hash","acc","acc_norm") if k in sample}
                stream.write(json.dumps(dict(task=task,**r),default=str)+"\n")
    print(json.dumps(report["results"],indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    with evaluation_lock():
        run(a.model,a.out)
