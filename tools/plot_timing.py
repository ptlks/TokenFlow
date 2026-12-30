"""Plot means of observed request phases, selecting entire requests before averaging."""
import argparse
from pathlib import Path
from plot_prefill import plt,style,base,export,INK,DIM,MaxNLocator
from timing_report import read,summarize,PHASES

COLORS=["#778b96","#a38db4","#d09138","#0b776a"]
LABELS=["等待开始分词","分词","调度队列","执行到首段文本"]


def draw(data,out,pdf):
    rows=[r for r in summarize(data[0]) if r["trial"]=="all"]
    fig,axes=plt.subplots(2,2,figsize=(13.8,8.2),sharex="col")
    fig.subplots_adjust(top=.682,left=.177,right=.95,bottom=.194,wspace=.31,hspace=.22)
    fig.text(.045,.94,"TokenFlow    /    REQUEST TIMING     01",fontsize=11,weight="bold",color=COLORS[-1])
    fig.text(.045,.867,"第一段文本还没出来，时间花在哪里？",fontsize=22,weight="bold",color=INK)
    fig.text(.045,.811,"先选定请求，再对四段耗时取均值。四段相加，得到从 HTTP 校验通过到首段非空文本就绪的平均时间。",fontsize=11,color=DIM)
    legend=[plt.Rectangle((0,0),1,1,facecolor=c) for c in COLORS]
    fig.legend(legend,LABELS,frameon=False,ncol=4,loc="upper left",
               bbox_to_anchor=(.037,.797),fontsize=10)
    for col,selection in enumerate(("all","slowest_5pct")):
        title="全部请求" if col==0 else "各组首字最慢的 5%"
        maxx=max(sum(r[k] for k in PHASES) for r in rows if r["selection"]==selection)
        for i,rate in enumerate((2.5,6.)):
            ax=axes[i,col]
            base(ax);ax.grid(False);ax.grid(axis="x",color="#dce5e6",lw=.7)
            sub=[r for r in rows if r["rate"]==rate and r["selection"]==selection]
            if i==0:
                ax.set_title(title+f" · 每组 {sub[0]['n']} 条",loc="left",fontsize=12,weight="bold",pad=12,color=INK)
            ax.set_yticks([0,1],["关闭缓存","8 个序列缓存"],fontsize=10)
            ax.set_ylim(1.65,-.65)
            ax.set_xlim(0,maxx*1.24)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4,min_n_ticks=3))
            for y,r in enumerate(sub):
                left=0.
                for k,c in zip(PHASES,COLORS,strict=True):
                    ax.barh(y,r[k],left=left,height=.47,color=c)
                    if r[k]>maxx*.14:
                        ax.text(left+r[k]/2,y,f"{r[k]:.0f}",ha="center",va="center",color="white",fontsize=10,weight="bold")
                    left+=r[k]
                ax.text(left+maxx*.025,y,f"{left:.0f}",va="center",ha="left",fontsize=11,weight="bold",color=INK)
            if not col:
                ax.text(-.24,.5,f"{rate:g} 条 / 秒",transform=ax.transAxes,ha="right",va="center",
                        fontsize=12,weight="bold",color=INK)
            if i==1:
                ax.set_xlabel("服务端首段文本时间 / ms",fontsize=10,labelpad=8)
    fig.text(.045,.08,"右侧两组分别按客户端首字选最慢 5 条，入选的请求可能不同。每列上下两行共用量程，左右两列量程不同。",color=DIM,fontsize=10.5)
    fig.text(.045,.039,"OASST1 · Qwen2.5-3B-Instruct Q4_K_M · RTX 4070 Laptop · 4 个执行槽 · 定时发送 · 开启诊断计时",color=DIM,fontsize=10)
    export(fig,out,"timing",pdf)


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
