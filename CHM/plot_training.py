"""Plot the observed budget curve and size–accuracy comparison from the scored artifacts."""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def plot():
    mpl.rcParams.update({"font.family":"Microsoft YaHei","axes.spines.top":False,"axes.spines.right":False,
                         "axes.unicode_minus":False,"font.size":10})
    fig,(budget,bench)=plt.subplots(1,2,figsize=(12,4.6),layout="constrained")
    curve=read("research/budget-curve.json")
    points=curve["points"]
    names=["早期","基础","扩展","领域","收尾"]
    xs=[p["tokens"]/1e6 for p in points]
    ys=[p["bits_per_byte"] for p in points]
    budget.plot(xs,ys,color="#15675e",marker="o",linewidth=2)
    offsets=[(0,10),(0,-17),(0,10),(-17,-10),(3,-18)]
    for i,(name,x,y) in enumerate(zip(names,xs,ys)):
        budget.annotate(name,(x,y),xytext=offsets[i],textcoords="offset points",ha="center")
        if points[i]["model"]==curve["stable_knee"]:
            budget.scatter(x,y,s=125,facecolors="none",edgecolors="#c16d13",linewidths=2,zorder=5)
    budget.set(title="训练预算与验证损失",xlabel="累计训练量（百万 token）",ylabel="每字节比特数（越低越好）")
    budget.margins(x=.09,y=.2)
    labels={"Vectaix-Chem-1B":("Vectaix-Chem-1B",(10,-18)),"pythia-1b":("Pythia-1B",(-8,12)),
            "Qwen2.5-0.5B":("Qwen2.5-0.5B",(-3,-16)),"Qwen3-0.6B-Base":("Qwen3-0.6B",(6,6)),"SmolLM2-135M":("SmolLM2-135M",(6,5)),
            "galactica-1.3b":("Galactica-1.3B",(7,5)),"CHEMLLM-2b-1_5":("ChemLLM-2B",(-6,7))}
    for model,(label,offset) in labels.items():
        score=read(Path("runs/eval")/model/"scores.json")
        x=score["parameters"]/1e9
        s=score["scores"]["ChemBench-SC/micro"]
        y=s["accuracy"]*100
        lo,hi=[v*100 for v in s["wilson95"]]
        main=model=="Vectaix-Chem-1B"
        color="#c16d13" if main else "#15675e"
        bench.errorbar(x,y,yerr=[[y-lo],[hi-y]],fmt="D" if model.startswith("CHEMLLM") else "o",color=color,
                       markerfacecolor="white" if model.startswith("CHEMLLM") else color,capsize=3,markersize=7)
        bench.annotate(label,(x,y),xytext=offset,textcoords="offset points",ha="right" if offset[0]<0 else "left",fontsize=9)
    bench.set(title="参数量与化学单选准确率",xlabel="参数量（十亿）",ylabel="ChemBench-SC 准确率（%，95% Wilson 区间）")
    bench.margins(x=.14,y=.28)
    for ax in (budget,bench):
        ax.grid(axis="y",alpha=.2)
        ax.set_axisbelow(True)
    fig.savefig("research/training-and-benchmarks.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    plot()
