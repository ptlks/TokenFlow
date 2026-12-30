"""Draw the audited prefill results. Requires matplotlib and a Chinese font."""
import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from prefill import MODES
from prefill_report import read,table

INK="#142f3b"
DIM="#48616d"
GRID="#dce5e6"
BG="#f7f9f9"
COLORS=["#ad452e","#2d5baf","#007864"]
LABELS=["整段预填充","每条分块 64","每轮共享 64"]


def style(font):
    available=font_manager.get_font_names()
    choices=[font] if font else ["Microsoft YaHei","Noto Sans CJK SC","Source Han Sans SC","PingFang SC","WenQuanYi Zen Hei","SimHei"]
    family=next((name for name in choices if name in available),None)
    if not family:
        raise SystemExit("Install a CJK font such as Noto Sans CJK SC, then pass --font if needed.")
    mpl.rcParams.update({"font.family":[family,"DejaVu Sans"],"axes.unicode_minus":False,
                         "font.size":11,"text.color":INK,"axes.labelcolor":DIM,
                         "xtick.color":DIM,"ytick.color":DIM,"axes.edgecolor":GRID,
                         "figure.facecolor":BG,"axes.facecolor":"white","pdf.fonttype":42})


def base(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y",color=GRID,lw=.7)
    ax.tick_params(axis="both",length=0,pad=7)
    for spine in ax.spines.values():
        spine.set_visible(False)


def export(fig,out,name,pdf):
    fig.savefig(out/(name+".png"),dpi=175)
    if pdf:
        fig.savefig(out/(name+".pdf"),metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


def waveform(data,out,trial,rep,pdf):
    gaps,streams,_=data
    def shown(rows):
        return [r for r in rows if (r["trial"],r["rep"])==(trial,rep)]
    g,s=shown(gaps),shown(streams)
    if not g:
        raise ValueError("no such episode")
    ymax=max(r["gap_ms"] for r in g)*1.16
    xmax=max(r["end_ms"] for r in g)/1000+.06
    fig,axes=plt.subplots(3,1,figsize=(13.6,8.6),sharex=True,sharey=True)
    fig.subplots_adjust(left=.082,right=.855,top=.797,bottom=.13,hspace=.27)
    fig.text(.053,.946,"TokenFlow    /    PREFILL     01",color=COLORS[2],weight="bold",fontsize=11)
    fig.text(.053,.889,"长输入到达时，正在输出的两条回答停了多久？",fontsize=21,weight="bold")
    fig.text(.053,.842,f"第 {trial} 轮 · 第 {rep+1} 次回放    /    每隔 1.5 秒同时发来两条长输入    /    纵轴为客户端相邻 token 的间隔",color=DIM)
    fig.legend(handles=[Line2D([],[],lw=2,color=INK,label="背景流 1"),
                        Line2D([],[],lw=2,color="#658d9e",label="背景流 2"),
                        Patch(facecolor="#f7e2ac",label="长输入等首字")],
               loc="upper right",bbox_to_anchor=(.977,.98),frameon=False,ncol=3,fontsize=10)
    for i,(mode,ax) in enumerate(zip(MODES,axes)):
        base(ax)
        group=[r for r in s if r["mode"]==mode]
        for start in (3,5,7):
            pair=[r for r in group if start<=r["stream"]<=start+1]
            at=min(r["sent_ms"] for r in pair)/1000
            end=max(r["sent_ms"]+r["ttft_ms"] for r in pair)/1000
            ax.axvspan(at,end,color="#f7e2ac",alpha=.6,lw=0)
            ax.axvline(at,color="#ae7520",linestyle=(0,(3,3)),lw=1)
        subset=[r for r in g if r["mode"]==mode]
        for stream,color in ((2,"#658d9e"),(1,INK)):
            row=[r for r in subset if r["stream"]==stream]
            ax.plot([r["end_ms"]/1000 for r in row],[r["gap_ms"] for r in row],
                    lw=1.05,alpha=.85,color=color)
        high=max(subset,key=lambda r:r["gap_ms"])
        ax.scatter([high["end_ms"]/1000],[high["gap_ms"]],s=40,color=COLORS[i],edgecolors="white",zorder=6)
        ax.set_ylim(0,ymax)
        ax.set_xlim(0,xmax)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.set_ylabel("间隔 / ms")
        ax.text(1.025,.79,LABELS[i],transform=ax.transAxes,color=COLORS[i],weight="bold",fontsize=12)
        ax.text(1.025,.45,f'{high["gap_ms"]:.1f} ms',transform=ax.transAxes,fontsize=16,weight="bold")
        ax.text(1.025,.23,"本次最大间隔",transform=ax.transAxes,fontsize=10,color=DIM)
    axes[-1].set_xlabel("距背景请求计划发出时间 / 秒",labelpad=7)
    fig.text(.053,.024,"三组使用同一纵轴，未平滑。每个点在后一个 token 抵达时记录。浅黄色延伸到这一对长输入都收到首字。",color=DIM,fontsize=10)
    # Keep the first episode linked from index.html when inspecting other runs.
    name="waveform" if (trial,rep)==(1,0) else f"waveform-{trial}-{rep+1}"
    export(fig,out,name,pdf)


def tradeoff(data,out,pdf):
    rows=[r for r in table(*data[:2]) if r["trial"]=="all"]
    fig,axes=plt.subplots(1,3,figsize=(14.2,6.2))
    fig.subplots_adjust(top=.72,left=.059,right=.975,bottom=.24,wspace=.25)
    fig.text(.045,.93,"TokenFlow    /    PREFILL     02",color=COLORS[2],weight="bold")
    fig.text(.045,.85,"减少生成停顿，要多等多久才能读到长输入的回答？",weight="bold",fontsize=20)
    titles=["背景流 · 最大 ITL","背景流 · P99 ITL","长输入 · 首字 P95"]
    for ax,key,title in zip(axes,("itl_max_ms","itl_p99_ms","ttft_p95_ms"),titles):
        base(ax)
        vals=[r[key] for r in rows]
        bars=ax.bar(range(3),vals,color=COLORS,width=.58)
        ax.set_title(title+"（ms）",fontsize=12.5,loc="left",color=INK,pad=11)
        ax.bar_label(bars,fmt="%.1f",padding=5,fontsize=12,weight="bold")
        ax.set_ylim(0,max(vals)*1.25)
        ax.set_xticks(range(3),["整段","分块 64","共享 64"])
        ax.yaxis.set_major_locator(MaxNLocator(4))
    n=rows[0]
    fig.text(.045,.115,f'每组 {n["background"]} 条背景流，{n["long_inputs"]} 条长输入。每个图单独标刻度。ITL 逐个相邻 token 计算，首字从长输入发出开始计时。',fontsize=10,color=DIM)
    fig.text(.045,.052,"Qwen2.5-3B-Instruct Q4_K_M    /    RTX 4070 Laptop    /    4 个执行槽    /    同一时序的合成请求",fontsize=10,color=DIM)
    export(fig,out,"tradeoff",pdf)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--trial",type=int,choices=(1,2),default=1)
    cli.add_argument("--episode",type=int,choices=(1,2,3),default=1)
    cli.add_argument("--font")
    cli.add_argument("--pdf",action="store_true")
    args=cli.parse_args()
    style(args.font)
    data=read(args.source)
    args.output.mkdir(parents=True,exist_ok=True)
    waveform(data,args.output,args.trial,args.episode-1,args.pdf)
    tradeoff(data,args.output,args.pdf)
