"""Draw the paired first-text differences with the client delay included."""
import argparse
from pathlib import Path

from followup_report import read
from plot_prefill import base,export,plt,style,INK,DIM,MaxNLocator

EARLY="#08796a"
LATE="#ad4937"


def draw(pairs,out):
    fig,axes=plt.subplots(1,2,figsize=(13.6,7.2))
    fig.subplots_adjust(top=.69,bottom=.245,left=.085,right=.96,wspace=.23)
    fig.text(.047,.934,"TokenFlow    /    FOLLOW-UP REQUESTS",color=EARLY,weight="bold")
    fig.text(.047,.848,"等上一条回答收完，哪几次追问更快了？",fontsize=21,weight="bold",color=INK)
    fig.text(.047,.783,"每根柱子代表一对相同的追问。两组从同一计划时刻开始计时，包含发送前的等待。",color=DIM)
    for trial,ax in zip(sorted({r["trial"] for r in pairs}),axes,strict=True):
        group=[p for p in pairs if p["trial"]==trial and p["turns"]==5]
        delta=[p["saved_ms"] for p in group]
        early=sum(x>0 for x in delta)
        late=sum(x<0 for x in delta)
        base(ax)
        ax.bar(range(1,len(group)+1),delta,color=[EARLY if x>0 else LATE for x in delta],width=.72)
        ax.axhline(0,lw=1,color=INK)
        ax.set_title(f"第 {trial} 轮 · {early} 条提前，{late} 条推迟",fontsize=13,weight="bold",
                     loc="left",pad=12,color=INK)
        ax.set_xlim(.2,len(group)+.8)
        ax.set_xticks([1,4,8,12,16,20,24])
        ax.set_xlabel("追问序号（按计划发送顺序）",labelpad=9,fontsize=10)
        ax.set_ylabel("首字提前量 / ms",fontsize=10)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        span=max(abs(x) for x in delta) or 1
        ax.set_ylim(min(0,min(delta))-span*.15,max(0,max(delta))+span*.15)
        for value in (min(delta),max(delta)):
            ax.annotate(f"{value:+.0f}",(delta.index(value)+1,value),xytext=(0,5 if value>0 else -6),
                        textcoords="offset points",ha="center",va="bottom" if value>0 else "top",
                        color=EARLY if value>0 else LATE,weight="bold",fontsize=10)
    fig.text(.047,.095,"提前量 = 按时发送组的首字延迟 − 等待组的首字延迟。绿色表示等待组更早看到首字，红色表示更晚。两轮纵轴量程不同。",color=DIM,fontsize=10.5)
    fig.text(.047,.042,"OASST1 · Qwen2.5-3B-Instruct Q4_K_M · RTX 4070 Laptop · 每秒 6 条 · 8 个执行槽 · 8 个序列编号 · 空闲前缀上限 4096",color=DIM,fontsize=10)
    export(fig,out,"followup",False)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--font")
    cli.add_argument("--first-trial",type=int,default=1)
    args=cli.parse_args()
    style(args.font)
    args.output.mkdir(parents=True,exist_ok=True)
    draw(read(args.source,first_trial=args.first_trial)[2],args.output)
