"""Plot all paired burst differences with the fixed 31-token control."""
import argparse
from pathlib import Path
from statistics import median

from allocation_report import read,paired
from plot_prefill import style,base,export,plt,COLORS,INK,DIM,MaxNLocator


def draw(records,out,pdf):
    points=list(paired(records))
    fig,axes=plt.subplots(1,2,figsize=(13.6,7.4))
    fig.subplots_adjust(top=.704,left=.157,right=.948,bottom=.209,wspace=.205)
    fig.text(.048,.935,"TokenFlow    /    PREFILL     03",color=COLORS[2],weight="bold")
    fig.text(.048,.862,"每条固定 31 个，和全批共享 64 个，有什么区别？",fontsize=21,weight="bold")
    fig.text(.048,.802,"横轴为共享预算减去固定 31，向左表示缩短。小点为同一组输入和时序的实测差值，菱形及右侧数字为中位数。",color=DIM)
    labels=[("pair","两条长输入"),("solo","一条长输入"),("mixed","一长一短")]
    sources=[("synthetic","合成"),("oasst","多轮对话")]
    names=[f"{shape}   /   {source}" for _,shape in labels for _,source in sources]
    for col,(ax,field,title) in enumerate(zip(axes,("until_all_ms_delta","max_itl_ms_delta"),
                ("所有新问题都收到首字的时间","背景回答最长停顿"),strict=True)):
        base(ax)
        ax.grid(False)
        ax.grid(axis="x",color="#dce5e6",lw=.7)
        ax.set_title(title+"（ms）",loc="left",weight="bold",color=INK,fontsize=14,pad=13)
        ax.set_ylim(5.57,-.57)
        ax.set_yticks(range(6),names if not col else [""]*6)
        ax.tick_params(axis="y",labelsize=10,pad=11)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5,min_n_ticks=3))
        ax.axhspan(1.5,3.5,color="#f2f8f8",zorder=0)
        ax.axvline(0,color="#637c85",lw=1,linestyle=(0,(4,3)))
        for i,(shape,_) in enumerate(labels):
            for j,(kind,_) in enumerate(sources):
                vals=[r[field] for r in points if r["family"]==kind and r["shape"]==shape]
                y=i*2+j
                m=median(vals)
                c=COLORS[1+j]
                ax.plot([min(vals),max(vals)],[y,y],lw=1,color=c,alpha=.34,zorder=1)
                ax.scatter(vals,[y+.036*(k-(len(vals)-1)/2) for k in range(len(vals))],
                           s=21,color=c,alpha=.48,lw=0,zorder=2)
                ax.scatter([m],[y],marker="D",s=66,color=c,edgecolors="white",lw=1.1,zorder=3)
                ax.text(1.014,y,f"{m:+.1f}",color=c,weight="bold",transform=ax.get_yaxis_transform(),
                        ha="left",va="center",fontsize=10)
        ax.margins(x=.09)
        ax.set_xlabel("← 缩短                                  延长 →",fontsize=10,labelpad=8)
    fig.text(.048,.084,"每行 12 次配对突发，同一回放内的三次突发共用背景流。实测两条持续生成的回答，输入上限按每次模型调用计算。",color=DIM,fontsize=10)
    fig.text(.048,.034,"Qwen2.5-3B-Instruct Q4_K_M    /    RTX 4070 Laptop    /    FCFS    /    4 个执行槽    /    真实输入取自 OASST1 多轮对话集",color=DIM,fontsize=10)
    export(fig,out,"allocation",pdf)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--pdf",action="store_true")
    parser.add_argument("--font")
    args=parser.parse_args()
    style(args.font)
    args.output.mkdir(parents=True,exist_ok=True)
    draw(read(args.source)[0],args.output,args.pdf)
