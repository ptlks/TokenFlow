"""Compare first text, decode pacing and SLO compliance by active slot limit."""
import argparse
from pathlib import Path

from history_load import TARGET_TPOT,TARGET_TTFT
from plot_prefill import base,export,plt,style,INK,DIM,MaxNLocator
from width_report import read,summarize

COLORS=("#08796a","#edbf69","#466cb0","#924754")
LABELS=("同时达标","仅首字超标","仅 TPOT 超标","两项都超标")


def draw(data,out,pdf):
    stats=list(summarize(data[0]))
    pooled=[r for r in stats if r["trial"]=="all"]
    fig=plt.figure(figsize=(14,8.6))
    fig.text(.049,.938,"TokenFlow    /    ACTIVE SLOTS     01",fontsize=11,weight="bold",color=COLORS[0])
    fig.text(.049,.87,"增加执行槽，首字和后续输出各有什么变化？",fontsize=21,weight="bold",color=INK)
    fig.text(.049,.817,"同一批对话、相同的计划发送时间。每组两轮共 96 条请求，含 48 条追问。",color=DIM)
    measures=(("ttft_p95_ms","客户端首字 P95（ms）",".0f"),
              ("tpot_p95_ms","服务端 TPOT P95（ms）",".1f"),
              ("hits","追问命中数（条）",".0f"),
              ("goodput","达标吞吐（条 / 秒）",".2f"))
    for i,(key,title,spec) in enumerate(measures):
        ax=fig.add_axes((.069+.237*i,.50,.19,.223))
        base(ax)
        ax.set_title(title,loc="left",color=INK,weight="bold",fontsize=12,pad=11)
        values=[r[key] for r in pooled]
        bars=ax.bar(range(len(pooled)),values,color=COLORS[0] if i==3 else DIM,width=.55)
        ax.bar_label(bars,labels=[format(x,spec) for x in values],padding=4,weight="bold",fontsize=11)
        ax.set_xticks(range(len(pooled)),[f"{r['slots']} 槽" for r in pooled],fontsize=10)
        ax.set_ylim(0,max(values)*1.24 or 1)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4,integer=i!=3))
    fig.text(.049,.392,"分轮查看达标条数",color=INK,weight="bold",fontsize=13)
    fig.legend([plt.Rectangle((0,0),1,1,color=c) for c in COLORS],LABELS,loc="center right",
               bbox_to_anchor=(.961,.404),ncol=4,frameon=False,fontsize=10)
    for col,trial in enumerate((1,2)):
        rows=[r for r in stats if r["trial"]==trial]
        ax=fig.add_axes((.088+col*.47,.148,.38,.176))
        base(ax)
        ax.grid(False)
        ax.set_title(f"第 {trial} 轮 · 每组 {rows[0]['n']} 条",loc="left",color=DIM,fontsize=11,pad=6)
        ax.set_xlim(0,rows[0]["n"])
        ax.set_xticks([])
        ax.set_yticks(range(len(rows)),[f"{r['slots']} 槽" for r in rows],fontsize=10)
        ax.invert_yaxis()
        for y,r in enumerate(rows):
            both=r["both_late"]
            counts=(r["met"],r["late_first"]-both,r["late_decode"]-both,both)
            left=0
            for i,n in enumerate(counts):
                if n:
                    ax.barh(y,n,left=left,height=.7,color=COLORS[i])
                    ax.text(left+n/2,y,str(n),ha="center",va="center",weight="bold",
                            fontsize=9 if n==1 else 11,color=INK if i==1 else "white")
                left+=n
    fig.text(.049,.084,f"达标条件为首字 ≤ {TARGET_TTFT} ms，且每条请求的平均输出间隔（TPOT）≤ {TARGET_TPOT} ms。两项都超标的请求只计一次。",color=DIM,fontsize=10.5)
    fig.text(.049,.04,"OASST1 · Qwen2.5-3B-Instruct Q4_K_M · RTX 4070 Laptop · 每秒 6 条 · 8 个序列编号 · 8192 个 KV 位置 · 空闲前缀上限 4096",color=DIM,fontsize=10)
    export(fig,out,"width",pdf)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--pdf",action="store_true")
    cli.add_argument("--font")
    args=cli.parse_args()
    style(args.font)
    args.output.mkdir(exist_ok=True,parents=True)
    draw(read(args.source),args.output,args.pdf)
