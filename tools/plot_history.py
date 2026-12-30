"""Plot measured performance per arrival rate for each KV policy."""
import argparse
from pathlib import Path

from history_report import read,summarize
from history_load import ARMS,RATES
from plot_prefill import style,base,export,plt,COLORS,INK,DIM,MaxNLocator


def draw(data,out,pdf):
    rows,_,_=data
    summary=[r for r in summarize(rows) if r["trial"]=="all"]
    fig,axes=plt.subplots(2,3,figsize=(14.6,8.6))
    fig.subplots_adjust(top=.75,left=.137,right=.974,bottom=.18,wspace=.24,hspace=.38)
    fig.text(.05,.94,"TokenFlow    /    KV PREFIX     02",color=COLORS[2],weight="bold")
    fig.text(.05,.874,"执行槽保持 4 个，给空闲前缀多留 4 个序列编号",fontsize=21,weight="bold")
    fig.text(.05,.82,"每组每档两轮共 96 条请求，其中 48 条追问。两组缓存上限均为 4096 个位置，三组使用相同的对话与计划到达时间。",color=DIM)
    names=["关闭缓存","4 个序列","8 个序列"]
    for i,rate in enumerate(RATES):
        group=[r for r in summary if r["rate"]==rate]
        assert [r["arm"] for r in group]==list(ARMS)
        y=.608 if not i else .279
        fig.text(.047,y,"计划到达率",color=DIM,fontsize=10.5)
        fig.text(.047,y-.046,f"{rate:g} 条 / 秒",fontsize=15,weight="bold",color=INK)
        for j,(key,title,fmt) in enumerate([("hits","命中追问（条）","%.0f"),
                         ("ttft_p95_ms","首字 P95（ms）","%.0f"),("goodput","达标吞吐（条 / 秒）","%.2f")]):
            ax=axes[i,j]
            base(ax)
            if i==0:
                ax.set_title(title,pad=11,loc="left",fontsize=13,weight="bold",color=INK)
            bars=ax.bar(range(3),[r[key] for r in group],width=.57,color=[DIM,COLORS[1],COLORS[2]])
            ax.bar_label(bars,fmt=fmt,padding=4,fontsize=11.5,weight="bold")
            ax.set_ylim(0,max(r[key] for r in summary)*1.24 or 1.)
            ax.set_xticks(range(3),names,fontsize=9.5)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4,integer=key!="goodput"))
    fig.text(.046,.088,"达标要求为请求完成、首字时间 ≤ 500 ms 且 TPOT ≤ 25 ms。吞吐按达标条数除以两轮各自测量时长之和。",fontsize=10.5,color=DIM)
    fig.text(.046,.042,"OASST1 多轮对话    /    Qwen2.5-3B-Instruct Q4_K_M    /    RTX 4070 Laptop    /    FCFS    /    上下两行共用同一量程",fontsize=10,color=DIM)
    export(fig,out,"history",pdf)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--pdf",action="store_true")
    cli.add_argument("--font")
    args=cli.parse_args()
    style(args.font)
    args.output.mkdir(parents=True,exist_ok=True)
    draw(read(args.source),args.output,args.pdf)
