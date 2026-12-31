"""Draw the three-arm follow-up first-text comparison and paired deferral differences.

SOURCE can be either a report directory containing summary.csv and paired.csv,
or a raw input directory with <trial>-<arm>-6.jsonl files (the plot_followup.py
layout). Output is prefix_defer.png, plus prefix_defer.pdf with --pdf.
"""
import argparse
import csv
from pathlib import Path

import prefix_defer_report as report
from plot_prefill import base,export,plt,style,INK,DIM,GRID,MaxNLocator

OPEN="#c9861a"
SERIAL="#08796a"
DEFER="#2d5baf"
LOSS="#ad4937"
POS_BG="#edf6f2"
NEG_BG="#fbefec"
SUMMARY_FLOAT=("planned_ttft_p95_ms",)
PAIRED_INT=("trial","index","session","turns","group","prompt","parent_hit")
PAIRED_FLOAT=("planned_ms","open_planned_ttft_ms","serial_planned_ttft_ms",
              "defer_planned_ttft_ms","saved_defer_vs_open_ms",
              "saved_defer_vs_serial_ms","defer_ms","overrun_ms")


def csv_rows(path):
    with path.open(encoding="utf8",newline="") as source:
        return list(csv.DictReader(source))


def load(source,defer_ms):
    report_dir=(source/"summary.csv").exists() and (source/"paired.csv").exists()
    if report_dir:
        summary,paired=csv_rows(source/"summary.csv"),csv_rows(source/"paired.csv")
        arms=sorted({row["arm"] for row in summary})
        defer_arm=f"defer{defer_ms}"
        if defer_arm not in arms:
            deferred=[arm for arm in arms if arm.startswith("defer")]
            if len(deferred)!=1:
                raise SystemExit(f"cannot infer defer arm from {source}")
            defer_arm=deferred[0]
        for row in summary:
            row["trial"]="all" if row["trial"]=="all" else int(row["trial"])
            for key in SUMMARY_FLOAT:
                row[key]=float(row[key])
        for row in paired:
            for key in PAIRED_INT:
                row[key]=int(row[key])
            for key in PAIRED_FLOAT:
                row[key]=float(row[key])
        return summary,paired,defer_arm
    rows,_,paired=report.read(source,defer_ms=defer_ms)
    defer_arm=f"defer{defer_ms}"
    return report.summarize(rows,defer_arm),paired,defer_arm


def jitter(pair):
    # Deterministic small horizontal offset so points in each round do not overlap.
    return (((pair["index"]*37+pair["session"]*17)%13)-6)*.011


def draw(summary,paired,defer_arm,out,defer_ms,pdf):
    arms=("open","serial",defer_arm)
    colors={"open":OPEN,"serial":SERIAL,defer_arm:DEFER}
    names={"open":"open","serial":"serial",defer_arm:"defer"}
    trials=sorted({row["trial"] for row in summary if row["trial"]!="all"})
    categories=[*trials,"all"]
    follow=[pair for pair in paired if pair["turns"]==5]
    if not trials or not follow:
        raise ValueError("empty follow-up data")
    by_stat={(row["trial"],row["scope"],row["arm"]):row for row in summary}

    fig,axes=plt.subplots(1,2,figsize=(14.4,7.6))
    fig.subplots_adjust(top=.69,bottom=.23,left=.062,right=.975,wspace=.22)
    fig.text(.045,.948,"TokenFlow    /    PREFIX DEFER",color=DEFER,weight="bold",fontsize=11)
    fig.text(.045,.866,"有界前缀等待：三组追问谁先出首字？",fontsize=21,weight="bold",color=INK)
    fig.text(.045,.806,
             f"{len(trials)} 轮配对 · {len(follow)} 条追问 · "
             f"defer 对应 TOKENFLOW_PREFIX_DEFER_MS={defer_ms} · 从同一计划时刻计时，含发送偏移",
             color=DIM,fontsize=11)

    # Left: follow-up first-text P95 for each round and the total.
    ax=axes[0]
    base(ax)
    width=.25
    xs=list(range(len(categories)))
    bars_by_arm={}
    all_values=[]
    for i,arm in enumerate(arms):
        values=[by_stat[(trial,"followup",arm)]["planned_ttft_p95_ms"] for trial in categories]
        all_values.extend(values)
        offset=[x+(i-1)*width for x in xs]
        bars=ax.bar(offset,values,width=width*.9,color=colors[arm],label=names[arm],zorder=3)
        bars_by_arm[arm]=bars
        ax.bar_label(bars,labels=[f"{value:.1f}" for value in values],padding=4,
                     fontsize=9.2,color=INK,weight="bold")
    for j,trial in enumerate(categories):
        values=[by_stat[(trial,"followup",arm)]["planned_ttft_p95_ms"] for arm in arms]
        best=min(range(len(arms)),key=lambda i:values[i])
        for i,arm in enumerate(arms):
            bars_by_arm[arm][j].set_edgecolor(INK if i==best else "white")
            bars_by_arm[arm][j].set_linewidth(1.5 if i==best else .6)
    peak=max(all_values) if all_values else 1.
    ax.set_ylim(0,peak*1.25)
    ax.axvline(len(trials)-.5,color=GRID,lw=1,linestyle=(0,(3,3)),zorder=1)
    ax.set_xticks(xs,["第 %d 轮"%trial for trial in trials]+["全部"])
    ax.set_ylabel("追问首字 P95 / ms",fontsize=10)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.set_title("追问首字 P95（从计划时刻计，ms）",fontsize=13,weight="bold",
                 loc="left",pad=12,color=INK)
    ax.legend(loc="upper right",frameon=False,ncol=3,fontsize=9.5,
              handlelength=1.0,columnspacing=1.1)

    # Right: every follow-up request, relative to open and to serial.
    ax=axes[1]
    base(ax)
    deltas=[pair["saved_defer_vs_open_ms"] for pair in follow]
    deltas+=[pair["saved_defer_vs_serial_ms"] for pair in follow]
    low,high=min([0.,*deltas]),max([0.,*deltas])
    span=max(high-low,1.)
    ylo,yhi=low-span*.14,high+span*.30
    ax.axhspan(0,yhi,color=POS_BG,zorder=0)
    ax.axhspan(ylo,0,color=NEG_BG,zorder=0)
    ax.axhline(0,color=INK,lw=1,zorder=2)
    for trial in trials[:-1]:
        ax.axvline(trial+.5,color=GRID,lw=.6,zorder=1)
    for baseline,offset,color,marker,label in (
            ("open",-.17,OPEN,"o","相对 open"),
            ("serial",.17,SERIAL,"s","相对 serial")):
        for k,trial in enumerate(trials):
            points=[pair for pair in follow if pair["trial"]==trial]
            if not points:
                continue
            ax.scatter([trial+offset+jitter(pair) for pair in points],
                       [pair[f"saved_defer_vs_{baseline}_ms"] for pair in points],
                       s=28,color=color,marker=marker,alpha=.72,
                       edgecolors="white",linewidths=.55,zorder=4,
                       label=label if k==0 else None)
    ax.set_ylim(ylo,yhi)
    ax.set_xlim(trials[0]-.55,trials[-1]+.55)
    ax.set_xticks(trials,["第 %d 轮"%trial for trial in trials])
    ax.set_ylabel("defer 提前量 / ms（正 = 更早，负 = 更慢）",fontsize=10)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.set_title(f"全部 {len(follow)} 条追问逐条差值（基线 − defer）",fontsize=13,
                 weight="bold",loc="left",pad=12,color=INK)
    ax.legend(loc="upper right",frameon=False,ncol=2,fontsize=9.5,
              scatterpoints=1,columnspacing=1.2)

    # Highlight the trial-4 gains at index 35/34/21.
    highlights=[pair for pair in follow if pair["trial"]==4 and pair["index"] in (35,34,21)]
    highlights.sort(key=lambda pair:pair["saved_defer_vs_serial_ms"])
    label_offsets=(-13,0,13)
    if len(highlights)==3:
        offsets=label_offsets
    else:
        offsets=[0]*len(highlights)
    for pair,yoff in zip(highlights,offsets):
        for baseline,offset,size in (("open",-.17,78),("serial",.17,106)):
            ax.scatter([4+offset+jitter(pair)],[pair[f"saved_defer_vs_{baseline}_ms"]],
                       s=size,facecolors="none",edgecolors=INK,linewidths=1.3,zorder=6)
        ax.annotate(f"#{pair['index']}",
                    (4+.17+jitter(pair),pair["saved_defer_vs_serial_ms"]),
                    xytext=(8,yoff),textcoords="offset points",
                    fontsize=8.5,weight="bold",color=INK,zorder=7)

    # Highlight the worst counterexample where defer is slower than either baseline.
    worst=min(follow,key=lambda pair:min(pair["saved_defer_vs_open_ms"],
                                         pair["saved_defer_vs_serial_ms"]))
    slow_open=max(0.,-worst["saved_defer_vs_open_ms"])
    slow_serial=max(0.,-worst["saved_defer_vs_serial_ms"])
    if slow_open>0 or slow_serial>0:
        for baseline,offset,size in (("open",-.17,84),("serial",.17,112)):
            ax.scatter([worst["trial"]+offset+jitter(worst)],
                       [worst[f"saved_defer_vs_{baseline}_ms"]],
                       s=size,facecolors="none",edgecolors=LOSS,linewidths=1.6,zorder=6)
        ax.annotate(
            f"第 {worst['trial']} 轮 index={worst['index']} 最差反例\n"
            f"慢于 open {slow_open:.1f} ms · 慢于 serial {slow_serial:.1f} ms",
            xy=(worst["trial"]+.17+jitter(worst),worst["saved_defer_vs_serial_ms"]),
            xytext=(.48,.045),textcoords="axes fraction",
            fontsize=8.6,color=INK,weight="bold",zorder=8,
            bbox=dict(boxstyle="round,pad=.38",facecolor="white",
                      edgecolor="#dfc2ba",linewidth=.8,alpha=.95),
            arrowprops=dict(arrowstyle="-",color=LOSS,lw=.9,alpha=.75))

    fig.text(.045,.108,
             "左图：从计划时刻计的追问首字 P95（ms），深色描边为该轮最低组。"
             "右图：基线首字 − defer 首字；正值（上方）表示 defer 更早，负值（下方）表示更慢。",
             color=DIM,fontsize=9.8)
    highlight_by_index={pair["index"]:pair for pair in highlights}
    if len(highlight_by_index)==3:
        order=(35,34,21)
        open_text="/".join(f"{highlight_by_index[i]['saved_defer_vs_open_ms']:.1f}" for i in order)
        serial_text="/".join(f"{highlight_by_index[i]['saved_defer_vs_serial_ms']:.1f}" for i in order)
        fig.text(.045,.068,
                 f"高亮：第 4 轮 index=35/34/21 相对 open 分别提前 {open_text} ms，"
                 f"相对 serial 分别提前 {serial_text} ms。",
                 color=DIM,fontsize=9.4)
        worst_y=.032
    else:
        worst_y=.068
    fig.text(.045,worst_y,
             f"最差反例：第 {worst['trial']} 轮 index={worst['index']}，"
             f"慢于 open {slow_open:.1f} ms、慢于 serial {slow_serial:.1f} ms。"
             "planned_ttft_ms = lag_ms + ttft_ms（含发送偏移）。",
             color=DIM,fontsize=9.4)
    export(fig,out,"prefix_defer",pdf)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path,
                     help="report directory with CSV files, or raw input JSONL directory")
    cli.add_argument("output",type=Path)
    cli.add_argument("--defer-ms",type=int,default=300)
    cli.add_argument("--pdf",action="store_true")
    cli.add_argument("--font")
    args=cli.parse_args()
    style(args.font)
    summary,paired,defer_arm=load(args.source,args.defer_ms)
    args.output.mkdir(parents=True,exist_ok=True)
    draw(summary,paired,defer_arm,args.output,args.defer_ms,args.pdf)
