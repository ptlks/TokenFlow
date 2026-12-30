"""Plot paired TTFT and output agreement in the fixed-chunk, serial replay."""
import argparse
from pathlib import Path
from statistics import median

from plot_prefill import style,base,export,plt,COLORS,INK,DIM,MaxNLocator
from prefix_report import read


def draw(pairs,out,pdf):
    fig,axes=plt.subplots(2,2,figsize=(13.6,7.0),gridspec_kw={"height_ratios":[2.6,1]})
    fig.subplots_adjust(top=.72,left=.125,right=.953,bottom=.225,hspace=.34,wspace=.30)
    fig.text(.046,.935,"TokenFlow    /    KV PREFIX     01",color=COLORS[2],weight="bold")
    fig.text(.046,.854,"多算一小段输入，能让重试的回答和原来一样吗？",fontsize=20,weight="bold")
    fig.text(.046,.795,"每行 24 段 OASST1 对话。圆点是单次首字时间，菱形是中位数。底部每格对应同一段对话的输出比对。",color=DIM)
    labels=["关闭复用","尽量复用","对齐到 64"]
    xmax=max(max(r["off_ms"],r["on_ms"]) for r in pairs)*1.23
    for col,stage in enumerate(["followup","repeat"]):
        ax=axes[0,col]
        base(ax)
        ax.grid(False)
        ax.grid(axis="x",color="#dce5e6",lw=.7)
        ax.set_title(["追加两条历史消息","原样重发五条消息"][col]+"  ·  首字时间（ms）",
                     loc="left",fontsize=13,weight="bold",pad=12,color=INK)
        ax.set_yticks(range(3),labels)
        ax.set_ylim(2.55,-.55)
        ax.set_xlim(0,xmax)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5,integer=True))
        heat=axes[1,col]
        base(heat)
        heat.grid(False)
        heat.set_ylim(1.6,-.6)
        heat.set_xlim(-.65,27.5)
        heat.set_xticks([])
        heat.set_yticks([0,1],labels[1:])
        for idx,(mode,field) in enumerate([("on","off_ms"),("on","on_ms"),("aligned","on_ms")]):
            rows=sorted([r for r in pairs if r["stage"]==stage and r["mode"]==mode],
                        key=lambda r:r["history"])
            vals=[r[field] for r in rows]
            color=[INK,COLORS[1],COLORS[2]][idx]
            m=median(vals)
            ax.scatter(vals,[idx+((j*7)%24-11.5)*.021 for j in range(len(rows))],
                       color=color,s=23,alpha=.45,lw=0)
            ax.scatter([m],[idx],color=color,edgecolor="white",s=78,marker="D",zorder=3)
            ax.text(xmax*.969,idx,f"{m:.1f}",color=color,ha="right",va="center",weight="bold")
            if not idx:
                continue
            for j,r in enumerate(rows):
                ok=r["same_output"]
                heat.add_patch(plt.Rectangle((j-.431,idx-1-.38),.862,.76,
                                             color="#c1e8df" if ok else COLORS[0],lw=0))
                if not ok:
                    heat.text(j,idx-1,"×",ha="center",va="center",color="white",fontsize=11,weight="bold")
            heat.text(27.25,idx-1,f"{sum(r['same_output'] for r in rows)}/24",
                      color=color,weight="bold",ha="right",va="center",fontsize=10.5)
    fig.text(.046,.127,"绿色表示与关闭复用时的文本和结束原因一致，红色 × 表示有差异。只比较本次生成的内容，每条最多生成 24 个 token。",color=DIM,fontsize=10.5)
    fig.text(.046,.061,"Qwen2.5-3B-Instruct Q4_K_M    /    RTX 4070 Laptop    /    单请求依次回放    /    每轮预填充上限 64 个 token",color=DIM,fontsize=10)
    export(fig,out,"agreement",pdf)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--font")
    cli.add_argument("--pdf",action="store_true")
    args=cli.parse_args()
    style(args.font)
    args.output.mkdir(exist_ok=True,parents=True)
    draw(read(args.source)[0],args.output,args.pdf)
