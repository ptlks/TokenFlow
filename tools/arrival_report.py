"""Verify open-loop traces and draw a portable queue-depth plot."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

from arrival import ORDER, N, RATES
from mixed import CONFIG
from mixed_report import MODEL_SHA, load as load_mixed, quantile, write_csv

ROOT = Path(__file__).resolve().parents[1]


def reference(offset=0, count=N):
    data = load_mixed(ROOT/"results/mixed/mixed.jsonl")
    return [(r["id"], r["lang"], r["limit"], r["prompt"]) for b in data
            if b["trial"]==1 and b["policy"]=="fcfs" and b["batch"]
            for r in b["samples"]][offset:offset+count]


def validate(records, prompts, order=ORDER, *, budget=CONFIG["budget"]):
    if [(r["rate"],r["policy"]) for r in records] != order:
        raise ValueError("missing, duplicate or reordered rate trial")
    cfg = records[0]["config"]
    if (cfg["qwen.gguf"] != MODEL_SHA or len(cfg["tokenflow"]) != 64
            or cfg.get("budget")!=budget or
            any(cfg.get(k) != v for k,v in CONFIG.items() if k not in ("gap_ms","budget"))):
        raise ValueError("model or test settings changed")
    devices = set()
    for b in records:
        if b["gpu"]:
            devices.add((b["gpu"]["name"], b["gpu"]["driver_version"]))
        if cfg != b["config"] or len(b["samples"]) != len(prompts) or len(devices)>1:
            raise ValueError("configuration, device or request count changed")
        ok = []
        for i, (s, (uid, lang, limit, prompt)) in enumerate(zip(b["samples"],prompts,strict=True)):
            if (s["index"],s["id"],s["lang"],s["limit"]) != (i,uid,lang,limit):
                raise ValueError("unexpected workload")
            if not all(math.isfinite(s[k]) and s[k]>=0 for k in ("e2e_ms","lag_ms")):
                raise ValueError("invalid client clock")
            if s.get("status")==429 and not s.get("ok"):
                continue
            if (s.get("status") != 200 or not s.get("ok") or s["prompt"]!=prompt
                    or not 0 <= s["wait_ms"] <= s["e2e_ms"]
                    or not 0 < s["ttft_ms"] <= s["e2e_ms"]
                or not 0 <= s["skips"] <= {"adaptive":4,"adaptive-turn":4,"adaptive-peak":4,
                                               "adaptive-one":1}.get(b["policy"],0)):
                raise ValueError("invalid stream or scheduling result")
            if (s["finish"]=="length" and s["tokens"]==limit or
                    s["finish"]=="stop" and 0<s["tokens"]<limit):
                ok.append(s)
            else:
                raise ValueError("invalid output length")
        c = b["counts"]
        if (not ok or c["completed"]!=len(ok) or c["rejected"]!=len(prompts)-len(ok) or c["cancelled"]
                or sum(r["tokens"] for r in ok)!=c["tokens"]):
            raise ValueError("server counts do not match client")
        prev = {"at_ms":-1, "tokens":0, "completed":0, "rejected":0}
        for v in b["series"]:
            if (not math.isfinite(v["at_ms"]) or not prev["at_ms"]<v["at_ms"]
                    or not 0<=v["active"]<=4 or not 0<=v["queued"]<=32-v["active"]
                    or not 0<=v["positions"]<=v["reserved"]<=cfg["budget"]
                    or any(not prev[k]<=v[k]<=c[k] for k in ("tokens","completed","rejected"))):
                raise ValueError("invalid monitor sample")
            prev = v
        if (not b["series"] or prev["queued"] or prev["active"] or prev["reserved"]
                or any(prev[k]!=c[k] for k in ("tokens","completed","rejected"))):
            raise ValueError("queue did not drain")


def load(file):
    records = [json.loads(s) for s in file.read_text(encoding="utf8").splitlines()]
    validate(records,reference())
    return records


def stats(b):
    rate, samples, series = b["rate"], b["samples"], b["series"]
    accepted = [s for s in samples if s["status"]==200]
    times = [i*1000/rate+s["lag_ms"] for i,s in enumerate(samples)]
    end = max(t+s["e2e_ms"] for t,s in zip(times,samples))
    duration = (end-min(times))/1000
    return dict(target_rps=rate, policy=b["policy"], sent=len(samples), ok=len(accepted),
                rejected=b["counts"]["rejected"], actual_rps=(len(times)-1)*1000/(max(times)-min(times)),
                max_lag_ms=max(s["lag_ms"] for s in samples), elapsed_s=duration,
                drain_s=(end-max(times))/1000, completed_per_s=len(accepted)/duration,
                queue_peak=max(v["queued"] for v in series), active_peak=max(v["active"] for v in series),
                peak_reserved=max(v["reserved"] for v in series),
                mean_wait_ms=mean(s["wait_ms"] for s in accepted),
                mean_ms=mean(s["e2e_ms"] for s in accepted),
                ttft_p95_ms=quantile([s["ttft_ms"] for s in accepted],.95),
                e2e_p95_ms=quantile([s["e2e_ms"] for s in accepted],.95),
                max_skips=max(s["skips"] for s in accepted), reorders=b["counts"]["reorders"])


def plot(records):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="764" viewBox="0 0 1000 764">',
           '<title>TokenFlow · 按发送速率比较排队数</title>',
           '<rect width="1000" height="764" fill="#fafbf9" rx="16"/>',
           '<g font-family="system-ui, Microsoft YaHei, sans-serif" font-size="15" fill="#243240">']
    def label(x,y,text,size=15,color="#314255",bold=400):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{bold}">{text}</text>')
    def line(x1,y1,x2,y2,color="#dfe4e7",dash="none",width=1):
        svg.append(f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>')
    colors = {"fcfs":"#2c53b5", "adaptive":"#078365"}
    label(30,40,"等待执行的请求数",25,bold=650)
    label(30,70,"每组发送 72 条请求，约每 200 毫秒采样一次。灰色竖线为最后一条请求的计划发送时间。",15)
    for i,(key,color) in enumerate(colors.items()):
        x=710+130*i
        line(x,32,x+26,32,color,"none" if i==0 else "6 3",3)
        label(x+33,38,key,16,color,600)
    for i,rate in enumerate(RATES):
        pair = {b["policy"]:b for b in records if b["rate"]==rate}
        bottom = 258 + 220*i
        xmax = 5*math.ceil(max(b["series"][-1]["at_ms"] for b in pair.values())/5000)
        ymax = max(4,4*math.ceil(max(v["queued"] for b in pair.values() for v in b["series"])/4))
        x = lambda ms: 70+888*ms/(xmax*1000)
        y = lambda depth: bottom-128*depth/ymax
        label(30,bottom-146,f"{rate:g} 条 / 秒",18,bold=600)
        for j,(key,b) in enumerate(pair.items()):
            label(480+j*246,bottom-146,f'{key}    峰值 {stats(b)["queue_peak"]}    拒绝 {b["counts"]["rejected"]}',15,colors[key])
        for level in (0,ymax//2,ymax):
            line(70,y(level),958,y(level))
            label(36,y(level)+5,level,14)
        for tick in range(0,xmax+1,5):
            label(x(1000*tick)-5,bottom+22,f"{tick}s",13)
        marker = round(x((N-1)*1000/rate),2)
        line(marker,bottom-128,marker,bottom,"#78818d","4 4",1.5)
        for key,b in pair.items():
            path = " ".join(f'{x(s["at_ms"]):.1f},{y(s["queued"]):.1f}' for s in b["series"])
            dash = "none" if key=="fcfs" else "6 3"
            svg.append(f'<polyline points="{path}" stroke="{colors[key]}" stroke-width="2.5" '
                       f'stroke-dasharray="{dash}" stroke-linejoin="round" fill="none"/>')
    label(30,751,"各图纵轴范围随排队数变化。峰值只反映采样时刻，瞬时尖峰可能未被采到。",14)
    return "\n".join(svg+["</g></svg>"])


def report(records, out):
    out.mkdir(exist_ok=True,parents=True)
    rows = list(map(stats,records))
    write_csv(out/"summary.csv",rows)
    (out/"queue.svg").write_text(plot(records),encoding="utf8",newline="\n")
    for r in rows:
        print("{target_rps:g}/s {policy}: {ok} completed, {rejected} rejected, "
              "P95 TTFT {ttft_p95_ms:.1f} ms".format(**r))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    report(load(args.source),args.output)
