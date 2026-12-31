"""Offline checks for the paired prefix-defer plan, report validation, README and HTML."""
from copy import deepcopy
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import history_load
import prefix_defer_report as report
import width_load

DEFER_MS=300
ARMS=("open","serial",f"defer{DEFER_MS}")
ARCHIVE=ROOT/"results/defer"
MODEL_SHA="626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d"
DIGEST="286a6e9a5a413b3272ae9c0b5a20d327983dea1c24342ae28cb244a6da65185c"


def history(session):
    uid=f"hist-{session}"
    lang="en" if session%2==0 else "zh"
    first=400+8*session
    second=700+8*session
    return uid,lang,first,second


def aligned_prefix(prompt):
    return ((prompt-1)//64)*64


def defer_state(trial,f_idx,turns):
    if turns==3:
        return dict(reason="none",defer=0.,overrun=0.,parent_hit=False,
                    remaining=None,saving=None)
    if trial==1 and f_idx==0:
        return dict(reason="completed",defer=6.,overrun=1.,parent_hit=False,
                    remaining=20.,saving=80.)
    if trial==1 and f_idx==23:
        return dict(reason="batch",defer=0.,overrun=0.,parent_hit=False,
                    remaining=None,saving=None)
    if trial==2:
        if f_idx==0:
            return dict(reason="timeout",defer=300.,overrun=7.5,parent_hit=False,
                        remaining=310.,saving=400.)
        if f_idx==1:
            return dict(reason="over_cap",defer=0.,overrun=0.,parent_hit=False,
                        remaining=500.,saving=100.)
        if f_idx==2:
            return dict(reason="low_gain",defer=0.,overrun=0.,parent_hit=False,
                        remaining=50.,saving=50.)
        if f_idx==3:
            return dict(reason="revised",defer=8.,overrun=0.,parent_hit=False,
                        remaining=20.,saving=80.)
        if f_idx==4:
            return dict(reason="cancelled",defer=4.,overrun=0.,parent_hit=False,
                        remaining=None,saving=None)
    if trial==3:
        if f_idx==1:
            return dict(reason="timeout",defer=25.,overrun=2.5,parent_hit=False,
                        remaining=30.,saving=60.)
        if f_idx==2:
            return dict(reason="revised",defer=10.,overrun=0.,parent_hit=False,
                        remaining=20.,saving=80.)
        if f_idx==3:
            return dict(reason="over_cap",defer=0.,overrun=0.,parent_hit=False,
                        remaining=500.,saving=100.)
        if f_idx==4:
            return dict(reason="low_gain",defer=0.,overrun=0.,parent_hit=False,
                        remaining=50.,saving=50.)
    if trial==4:
        if f_idx==2:
            return dict(reason="over_cap",defer=0.,overrun=0.,parent_hit=False,
                        remaining=500.,saving=100.)
        if f_idx==5:
            return dict(reason="low_gain",defer=0.,overrun=0.,parent_hit=False,
                        remaining=50.,saving=50.)
        if f_idx==10:
            return dict(reason="timeout",defer=18.5,overrun=2.5,parent_hit=False,
                        remaining=25.,saving=70.)
        if f_idx==17:
            return dict(reason="completed",defer=15.,overrun=1.25,parent_hit=False,
                        remaining=20.,saving=80.)
    return dict(reason="completed",defer=4.+(f_idx%5)*4.,overrun=0.,parent_hit=True,
                remaining=30.,saving=80.)


def build_records(defer_ms=DEFER_MS):
    defer_arm=f"defer{defer_ms}"
    records={}
    for trial in (1,2,3,4):
        plan=list(history_load.schedule(trial,6.0))
        for arm in ("open","serial",defer_arm):
            starts={}
            samples=[]
            f_idx=0
            for i,(session,turns,n,at) in enumerate(plan):
                uid,lang,first,second=history(session)
                prompt=first if turns==3 else second
                planned_ms=at*1000
                base=45.+10.*trial
                if turns==3:
                    lag=0.1
                    queue=2.
                    ttft=base
                    e2e=queue+2.+120.+10.
                    reused=0
                    state=defer_state(trial,0,3)
                else:
                    state=defer_state(trial,f_idx,5)
                    f_idx+=1
                    prior_end=starts[session]
                    held=max(0.,prior_end-planned_ms) if arm=="serial" else 0.
                    lag=held+0.2 if arm=="serial" else 0.2
                    if arm=="open":
                        reused=aligned_prefix(first) if session%2==0 else 0
                    elif arm=="serial":
                        reused=aligned_prefix(first)
                    else:
                        reused=aligned_prefix(first) if state["parent_hit"] else 0
                    queue=(state["defer"]+2.) if arm==defer_arm else 2.
                    ttft=(state["defer"] if arm==defer_arm else 0.)+base
                    e2e=queue+2.+120.+10.
                sent_ms=planned_ms+lag
                if turns==3:
                    starts[session]=sent_ms+e2e
                prefill=prompt-reused
                prefill_rounds=(prefill+63)//64
                timing=dict(inbox_ms=1.,tokenize_ms=1.,queue_ms=queue,
                            first_text_service_ms=40.,first_text_server_ms=queue+42.,
                            model_batch_ms=100.,first_text_model_batch_ms=30.,
                            prefill_tokens=prefill,decode_tokens=23,
                            prefill_rounds=prefill_rounds,decode_rounds=23,
                            first_text_rounds=prefill_rounds)
                tpot=30. if trial==2 and arm==defer_arm and turns==5 and state["reason"]=="timeout" else 10.
                sample=dict(id=uid,lang=lang,index=i,lag_ms=lag,status=200,ok=True,
                            ttft_ms=ttft,prompt=prompt,tokens=24,wait_ms=queue+2.,
                            service_ms=120.,e2e_ms=e2e,tpot_ms=tpot,finish="length",
                            timing_v1=timing,reused_prompt_tokens=reused,
                            output_sha256=hashlib.sha256(f"{trial}-{session}-{turns}".encode()).hexdigest(),
                            session=session,turns=turns,group=n,at_ms=planned_ms)
                if arm==defer_arm:
                    event=dict(reason=state["reason"],defer_ms=state["defer"],
                               overrun_ms=state["overrun"],parent_hit=state["parent_hit"])
                    if state["remaining"] is not None:
                        event["remaining_ms"]=state["remaining"]
                        event["saving_ms"]=state["saving"]
                    sample["prefix_defer_v1"]=event
                samples.append(sample)
            prefill_total=sum(s["timing_v1"]["prefill_tokens"] for s in samples)
            decode_total=sum(s["timing_v1"]["decode_tokens"] for s in samples)
            reused_total=sum(s["reused_prompt_tokens"] for s in samples)
            rounds=sum(s["timing_v1"]["prefill_rounds"]+s["timing_v1"]["decode_rounds"]
                       for s in samples)
            steps=math.ceil(rounds/4)
            counters=dict(prefill_tokens=prefill_total,decode_tokens=decode_total,
                          completed=48,cancelled=0,rejected=0,write_overflows=0,
                          prefix_hits=sum(s["reused_prompt_tokens"]>0 for s in samples),
                          prefix_lookups=48,reused_prompt_tokens=reused_total,
                          prefix_evictions=6+trial*2+(0 if arm=="open" else 1),
                          prefix_fallbacks=0,tokens=sum(s["tokens"] for s in samples),
                          queue_full=0,steps=steps)
            dc={k:0 for k in report.DEFER_COUNTERS}
            if arm==defer_arm:
                exits=("completed","timeout","cancelled","revised")
                dc["prefix_deferred"]=sum(s["prefix_defer_v1"]["reason"] in exits for s in samples)
                for reason in exits:
                    dc["prefix_defer_"+reason]=sum(
                        s["prefix_defer_v1"]["reason"]==reason for s in samples)
                dc["prefix_defer_hits"]=sum(s["prefix_defer_v1"]["parent_hit"] for s in samples)
                dc["prefix_defer_over_cap"]=sum(
                    s["prefix_defer_v1"]["reason"]=="over_cap" for s in samples)
                dc["prefix_defer_low_gain"]=sum(
                    s["prefix_defer_v1"]["reason"]=="low_gain" for s in samples)
            config=report.expected_config(defer_ms)
            config.update({"qwen.gguf":MODEL_SHA,"tokenflow":"a"*64})
            records[(trial,arm)]=dict(
                config=config,trial=trial,arm=arm,slots=8,rate=6.0,
                gpu={"name":"Test GPU","driver_version":"1.2.3",
                     "memory.used":"1024","temperature.gpu":"42"},
                samples=samples,counters=counters,final_idle=1024,
                peak_reserved=7000+trial*100,defer_counters=dc)
    return records


def write_dataset(folder,records):
    folder=Path(folder)
    for (trial,arm),row in records.items():
        (folder/f"{trial}-{arm}-6.jsonl").write_text(
            json.dumps(row,separators=(",",":"),allow_nan=False)+"\n",encoding="utf8")


def read_csv(path):
    with Path(path).open(encoding="utf8",newline="") as source:
        return list(csv.DictReader(source))


def p95(values):
    values=sorted(values)
    return values[math.ceil(len(values)*95/100)-1]


def strip_js_literals_and_comments(text):
    out=[]
    i=0
    while i<len(text):
        c=text[i]
        if c in "\"'`":
            quote=c
            i+=1
            out.append(" ")
            while i<len(text):
                if text[i]=="\\":
                    i+=2
                    continue
                if text[i]==quote:
                    i+=1
                    break
                i+=1
            continue
        if c=="/" and text[i:i+2]=="//":
            i+=2
            while i<len(text) and text[i] not in "\r\n":
                i+=1
            continue
        if c=="/" and text[i:i+2]=="/*":
            end=text.find("*/",i+2)
            i=len(text) if end<0 else end+2
            continue
        out.append(c)
        i+=1
    return "".join(out)


def js_delimiters_balanced(text):
    pairs={")":"(","]":"[","}":"{"}
    stack=[]
    for c in strip_js_literals_and_comments(text):
        if c in "([{":
            stack.append(c)
        elif c in ")]}":
            if not stack or stack.pop()!=pairs[c]:
                return False
    return not stack


def html_tags_balanced(html):
    cleaned=re.sub(r"(<script\b[^>]*>).*?(</script>)",r"\1\2",html,flags=re.I|re.S)
    cleaned=re.sub(r"(<style\b[^>]*>).*?(</style>)",r"\1\2",cleaned,flags=re.I|re.S)
    void={"area","base","br","col","embed","hr","img","input","link","meta",
          "param","source","track","wbr"}
    stack=[]
    for match in re.finditer(r"<\s*(/?)\s*([a-zA-Z][a-zA-Z0-9]*)\b([^>]*)>",cleaned):
        closing=match.group(1)=="/"
        tag=match.group(2).lower()
        if tag in void or match.group(3).rstrip().endswith("/"):
            continue
        if closing:
            if not stack or stack.pop()!=tag:
                return False
        else:
            stack.append(tag)
    return not stack


class PrefixDefer(unittest.TestCase):
    def test_original_width_plans_unchanged(self):
        self.assertEqual(width_load.experiment_plan(False,1),
                         [(1,"slots4",4),(1,"slots6",6),(1,"slots8",8),
                          (2,"slots8",8),(2,"slots6",6),(2,"slots4",4)])
        self.assertEqual(width_load.experiment_plan(True,1),
                         [(1,"open",8),(1,"serial",8),(2,"serial",8),(2,"open",8)])
        self.assertEqual(width_load.experiment_plan(True,3),
                         [(3,"open",8),(3,"serial",8),(4,"serial",8),(4,"open",8)])
        with self.assertRaises(ValueError):
            width_load.experiment_plan(True,0)
        with self.assertRaises(ValueError):
            width_load.experiment_plan(False,3)

    def test_defer_plan_balanced_and_validated(self):
        self.assertEqual(width_load.defer_plan(300),[
            (1,"open",8),(1,"serial",8),(1,"defer300",8),
            (2,"defer300",8),(2,"serial",8),(2,"open",8),
            (3,"serial",8),(3,"defer300",8),(3,"open",8),
            (4,"open",8),(4,"defer300",8),(4,"serial",8)])
        self.assertEqual(width_load.defer_plan(1)[2],(1,"defer1",8))
        self.assertEqual(width_load.defer_plan(1000)[-1],(4,"serial",8))
        for bad in (0,-1,1001):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                width_load.defer_plan(bad)
        with TemporaryDirectory() as tmp,self.assertRaises(ValueError):
            width_load.run(Path(tmp)/"out",prefix_defer_ms=300,followups=True)
        with TemporaryDirectory() as tmp,self.assertRaises(ValueError):
            width_load.run(Path(tmp)/"out",prefix_defer_ms=300,first_trial=2)
        with self.assertRaises(ValueError):
            width_load.run(Path("unused"),prefix_defer_ms=0)

    def test_report_values_and_readme(self):
        records=build_records()
        with TemporaryDirectory() as tmp:
            src,out=Path(tmp)/"in",Path(tmp)/"out"
            src.mkdir()
            write_dataset(src,records)
            data=report.read(src,defer_ms=DEFER_MS)
            stats=report.render(data,out,defer_ms=DEFER_MS)
            self.assertEqual(len(stats),45)
            summary=read_csv(out/"summary.csv")
            paired=read_csv(out/"paired.csv")
            conditions=read_csv(out/"conditions.csv")
            self.assertEqual((len(summary),len(paired),len(conditions)),(45,192,12))
            expected_summary=["trial","scope","arm","n","hits","parent_hits","deferred",
                "timeout","completed","cancelled","over_cap","low_gain","revised",
                "planned_ttft_p50_ms","planned_ttft_p95_ms","sent_ttft_p95_ms",
                "tpot_p95_ms","planned_e2e_p95_ms","planned_met","planned_goodput_rps",
                "mean_defer_ms","max_overrun_ms","mean_queue_ms",
                "mean_first_text_service_ms","prefill_tokens","reused_tokens"]
            self.assertEqual(list(summary[0]),expected_summary)
            for field in ("trial","index","session","turns","group","planned_ms",
                          "open_planned_ttft_ms","serial_planned_ttft_ms",
                          "defer_planned_ttft_ms","open_reused","serial_reused",
                          "defer_reused","open_met","serial_met","defer_met",
                          "held_ms","saved_defer_vs_open_ms","saved_defer_vs_serial_ms",
                          "defer_reason","defer_ms","overrun_ms","parent_hit",
                          "remaining_ms","saving_ms"):
                self.assertIn(field,paired[0])

            # Independent P95 check for follow-up and all-scope rows.
            for trial in (1,2,3,4,"all"):
                trials=(1,2,3,4) if trial=="all" else (trial,)
                for arm in ARMS:
                    followup=[s for t in trials for s in records[(t,arm)]["samples"]
                              if s["turns"]==5]
                    expected=p95([s["lag_ms"]+s["ttft_ms"] for s in followup])
                    row=next(r for r in summary if r["trial"]==str(trial)
                             and r["scope"]=="followup" and r["arm"]==arm)
                    self.assertAlmostEqual(float(row["planned_ttft_p95_ms"]),
                                           round(expected,3))
                    self.assertEqual(int(row["n"]),24*len(trials))

            def row_for(trial,scope,arm):
                return next(r for r in summary if r["trial"]==str(trial)
                            and r["scope"]==scope and r["arm"]==arm)

            # Overall planned_met counts include one trial-2 defer outlier.
            self.assertEqual((row_for("all","all","open")["planned_met"],
                              row_for("all","all","open")["n"]),("192","192"))
            self.assertEqual((row_for("all","all","serial")["planned_met"],
                              row_for("all","all","serial")["n"]),("192","192"))
            self.assertEqual((row_for("all","all","defer300")["planned_met"],
                              row_for("all","all","defer300")["n"]),("191","192"))
            self.assertEqual(row_for(2,"all","defer300")["planned_met"],"47")
            self.assertEqual(row_for(2,"followup","defer300")["planned_met"],"23")

            # Parent hits are per completed request and agree with the run counter.
            for trial in (1,2,3,4):
                row=row_for(trial,"followup","defer300")
                samples=records[(trial,"defer300")]["samples"]
                expected=sum(s["prefix_defer_v1"]["parent_hit"] for s in samples
                             if s["turns"]==5)
                self.assertEqual(int(row["parent_hits"]),expected)
                self.assertEqual(int(row["parent_hits"]),
                                 records[(trial,"defer300")]["defer_counters"]["prefix_defer_hits"])
                self.assertEqual(int(row["deferred"]),
                                 records[(trial,"defer300")]["defer_counters"]["prefix_deferred"]
                                 - sum(s["prefix_defer_v1"]["reason"] in
                                       report.EXIT_REASONS for s in samples if s["turns"]==3))
            self.assertEqual(row_for(2,"followup","defer300")["timeout"],"1")
            self.assertEqual(row_for(2,"followup","defer300")["completed"],"19")
            self.assertEqual(row_for(2,"followup","defer300")["cancelled"],"1")
            self.assertEqual(row_for(2,"followup","defer300")["revised"],"1")
            self.assertEqual(row_for(2,"followup","defer300")["over_cap"],"1")
            self.assertEqual(row_for(2,"followup","defer300")["low_gain"],"1")
            self.assertEqual(float(row_for(2,"followup","defer300")["max_overrun_ms"]),7.5)
            self.assertEqual(row_for(1,"followup","open")["hits"],"12")
            self.assertEqual(row_for(1,"followup","serial")["hits"],"24")
            self.assertEqual(row_for(1,"followup","defer300")["hits"],"22")
            self.assertEqual(row_for(1,"initial","defer300")["deferred"],"0")
            for arm in ARMS:
                self.assertEqual(row_for(3,"followup",arm)["n"],"24")

            # Exact values for the trial-4 breakdown indices.
            for index in (35,34,21):
                pair=next(p for p in paired if p["trial"]=="4" and p["index"]==str(index))
                sample=records[(4,"defer300")]["samples"][index]
                event=sample["prefix_defer_v1"]
                self.assertEqual(pair["turns"],"5")
                self.assertEqual(pair["defer_reason"],event["reason"])
                self.assertAlmostEqual(float(pair["defer_ms"]),event["defer_ms"])
                self.assertAlmostEqual(float(pair["overrun_ms"]),event["overrun_ms"])
                self.assertEqual(int(pair["parent_hit"]),int(event["parent_hit"]))
                self.assertEqual(int(pair["defer_reused"]),sample["reused_prompt_tokens"])
                expected_defer=sample["lag_ms"]+sample["ttft_ms"]
                self.assertAlmostEqual(float(pair["defer_planned_ttft_ms"]),
                                       round(expected_defer,3))
            pair35=next(p for p in paired if p["trial"]=="4" and p["index"]=="35")
            self.assertEqual((pair35["defer_reason"],pair35["parent_hit"],
                              float(pair35["defer_ms"]),float(pair35["overrun_ms"])),
                             ("completed","0",15.0,1.25))
            pair21=next(p for p in paired if p["trial"]=="4" and p["index"]=="21")
            self.assertEqual((pair21["defer_reason"],pair21["parent_hit"],
                              float(pair21["defer_ms"]),float(pair21["overrun_ms"])),
                             ("timeout","0",18.5,2.5))
            for pair in paired:
                open_ms=float(pair["open_planned_ttft_ms"])
                serial_ms=float(pair["serial_planned_ttft_ms"])
                defer_ms=float(pair["defer_planned_ttft_ms"])
                self.assertAlmostEqual(float(pair["saved_defer_vs_open_ms"]),
                                       round(open_ms-defer_ms,3))
                self.assertAlmostEqual(float(pair["saved_defer_vs_serial_ms"]),
                                       round(serial_ms-defer_ms,3))

            # Conditions carry GPU, batch width and exact defer counters.
            for condition in conditions:
                for field in ("name","driver_version","steps","mean_active",
                              "peak_reserved","evictions","max_lag_ms",
                              *report.DEFER_COUNTERS):
                    self.assertIn(field,condition)
            c2=next(c for c in conditions if c["trial"]=="2" and c["arm"]=="defer300")
            dc2=records[(2,"defer300")]["defer_counters"]
            for key in report.DEFER_COUNTERS:
                self.assertEqual(int(c2[key]),dc2[key])
            participants=sum(s["timing_v1"]["prefill_rounds"]+
                             s["timing_v1"]["decode_rounds"]
                             for s in records[(2,"defer300")]["samples"])
            self.assertAlmostEqual(float(c2["mean_active"]),
                                   round(participants/records[(2,"defer300")]["counters"]["steps"],3))

            # README tables, breakdown and explicit counterexample.
            text=(out/"README.md").read_text(encoding="utf8")
            for link in ("[逐条交互对照](index.html)","[配对数据](paired.csv)",
                         "[统计汇总](summary.csv)","[运行条件](conditions.csv)"):
                self.assertIn(link,text)
            for trial in (1,2,3,4,"all"):
                trials=(1,2,3,4) if trial=="all" else (trial,)
                values=[]
                for arm in ARMS:
                    followup=[s for t in trials for s in records[(t,arm)]["samples"]
                              if s["turns"]==5]
                    values.append(p95([s["lag_ms"]+s["ttft_ms"] for s in followup]))
                label="全部" if trial=="all" else f"第 {trial} 轮"
                line=f"|{label}|"+"|".join(f"{v:.1f} ms" for v in values)+"|"
                self.assertIn(line,text)
            self.assertIn("|全部|192/192|192/192|191/192|",text)
            self.assertIn("index=35/34/21",text)
            for index in (35,34,21):
                self.assertIn(f"\n|{index}|",text)
            # Worst follow-up where defer is slower than open/serial.
            worst={}
            for name in ("open","serial"):
                best=None
                for p in paired:
                    if p["turns"]!="5":
                        continue
                    delta=float(p["defer_planned_ttft_ms"])-float(p[f"{name}_planned_ttft_ms"])
                    if best is None or delta>best[0]:
                        best=(delta,int(p["trial"]),int(p["index"]))
                worst[name]=best
            self.assertGreater(worst["open"][0],0)
            self.assertGreater(worst["serial"][0],0)
            self.assertIn(f"- defer 慢于 open：第 {worst['open'][1]} 轮 index={worst['open'][2]}",
                          text)
            self.assertIn(f"- defer 慢于 serial：第 {worst['serial'][1]} 轮 index={worst['serial'][2]}",
                          text)
            self.assertIn(f"慢 {worst['open'][0]:.1f} ms",text)
            self.assertIn(f"慢 {worst['serial'][0]:.1f} ms",text)
            self.assertIn("planned_ttft_ms = lag_ms + ttft_ms",text)

            # Interactive HTML dashboard embeds valid JSON for all three arms.
            page=(out/"index.html").read_text(encoding="utf8")
            self.assertNotIn("/*DATA*/",page)
            self.assertIn("const data=",page)
            raw=page.split("const data=",1)[1].split(";\n",1)[0]
            payload=json.loads(raw)
            self.assertEqual(payload["defer_ms"],DEFER_MS)
            self.assertEqual(payload["defer_arm"],f"defer{DEFER_MS}")
            self.assertEqual(payload["arms"],list(ARMS))
            self.assertEqual(payload["targets"],{"ttft_ms":500,"tpot_ms":25})
            self.assertEqual(len(payload["requests"]),192)
            for arm in ARMS:
                self.assertIn(arm,page)
                self.assertIn(f'"{arm}"',raw)
            self.assertNotIn("http://",page)
            self.assertNotIn("https://",page)
            by_key={(int(r["trial"]),int(r["index"])):r for r in payload["requests"]}
            self.assertEqual(set(by_key),{(int(p["trial"]),int(p["index"])) for p in paired})
            for pair in paired:
                record=by_key[(int(pair["trial"]),int(pair["index"]))]
                for arm in ARMS:
                    prefix="defer" if arm==f"defer{DEFER_MS}" else arm
                    values=record[arm]
                    for field in ("planned_ttft_ms","tpot_ms","reused","held_ms",
                                  "defer_reason","defer_ms","overrun_ms","parent_hit"):
                        self.assertIn(field,values)
                    self.assertAlmostEqual(values["planned_ttft_ms"],
                                           float(pair[f"{prefix}_planned_ttft_ms"]))
                    self.assertEqual(values["reused"],int(pair[f"{prefix}_reused"]))
                    self.assertTrue(math.isfinite(values["tpot_ms"]))
                self.assertAlmostEqual(record["serial"]["held_ms"],float(pair["held_ms"]))
                self.assertEqual(record["defer300"]["defer_reason"],pair["defer_reason"])
                self.assertAlmostEqual(record["defer300"]["defer_ms"],float(pair["defer_ms"]))
                self.assertAlmostEqual(record["defer300"]["overrun_ms"],
                                       float(pair["overrun_ms"]))
                self.assertEqual(record["defer300"]["parent_hit"],int(pair["parent_hit"]))
            self.assertIn('type="range"',page)
            self.assertIn("CSV index=",page)

            # Optional output-hash agreement section is additive only.
            out_diff=Path(tmp)/"out-diff"
            report.render(data,out_diff,defer_ms=DEFER_MS,include_output_diff=True)
            diff_text=(out_diff/"README.md").read_text(encoding="utf8")
            self.assertIn("## 输出摘要一致率",diff_text)
            self.assertIn("|`defer300` vs `open`|192/192|0/192|96/96|0/96|",diff_text)

    def check_rejected(self,records,pattern):
        with TemporaryDirectory() as tmp:
            src=Path(tmp)/"in"
            src.mkdir()
            write_dataset(src,records)
            with self.assertRaisesRegex(ValueError,pattern):
                report.read(src,defer_ms=DEFER_MS)

    def test_corrupted_defer_and_counters_rejected(self):
        records=build_records()

        bad=deepcopy(records)
        sample=next(s for s in bad[(1,"defer300")]["samples"]
                    if s["turns"]==5 and s["prefix_defer_v1"]["reason"]=="completed")
        sample["prefix_defer_v1"]["defer_ms"]=sample["timing_v1"]["queue_ms"]+1.0
        self.check_rejected(bad,r"defer_ms exceeds queue_ms")

        bad=deepcopy(records)
        bad[(1,"open")]["samples"][0]["prefix_defer_v1"]=dict(
            reason="none",defer_ms=0.,overrun_ms=0.,parent_hit=False)
        self.check_rejected(bad,r"prefix_defer_v1")

        bad=deepcopy(records)
        bad[(1,"defer300")]["defer_counters"]["prefix_defer_hits"]+=1
        self.check_rejected(bad,r"prefix_defer_hits")

        bad=deepcopy(records)
        bad[(2,"serial")]["gpu"]["driver_version"]="9.9.9"
        self.check_rejected(bad,r"device or driver changed")

    def test_archive(self):
        data=report.read(ARCHIVE,defer_ms=DEFER_MS)
        rows,conditions,paired=data
        self.assertEqual((len(rows),len(conditions),len(paired)),(576,12,192))
        self.assertTrue(all(r.get("prefix_defer_v2") for r in rows))
        with TemporaryDirectory() as tmp:
            out=Path(tmp)
            report.render(data,out,defer_ms=DEFER_MS)
            for file in ("summary.csv","paired.csv","conditions.csv","index.html","README.md"):
                self.assertEqual((ARCHIVE/file).read_bytes(),(out/file).read_bytes(),file)
        for file in ("prefix_defer.png","prefix_defer.pdf"):
            self.assertTrue((ARCHIVE/file).is_file(),file)
        text=(ARCHIVE/"README.md").read_text(encoding="utf8")
        self.assertIn("TOKENFLOW_PREFIX_DEFER_V2=1",text)
        self.assertIn("![三组追问首字 P95 与逐条 defer 提前量](prefix_defer.png)",text)
        self.assertIn("`defer300-v2` 的 114/192",text)
        self.assertIn("慢于 `open` 124.3 ms、慢于 `serial` 600.4 ms",text)

    def test_dynamic_readme_wording(self):
        rows,_,paired=report.read(ARCHIVE,defer_ms=DEFER_MS)
        base_stats=report.summarize(rows,f"defer{DEFER_MS}")

        def scenario(open_offset,serial_offset,defer_offset,serial_met,defer_met):
            stats=deepcopy(base_stats)
            ps=deepcopy(paired)
            for pair in ps:
                if pair["turns"]==5:
                    base=500.0+pair["trial"]*100+pair["index"]
                    pair["open_planned_ttft_ms"]=base+open_offset
                    pair["serial_planned_ttft_ms"]=base+serial_offset
                    pair["defer_planned_ttft_ms"]=base+defer_offset
            serial_row=next(s for s in stats if s["trial"]=="all"
                            and s["scope"]=="all" and s["arm"]=="serial")
            defer_row=next(s for s in stats if s["trial"]=="all"
                           and s["scope"]=="all" and s["arm"]==f"defer{DEFER_MS}")
            serial_row["planned_met"]=serial_met
            defer_row["planned_met"]=defer_met
            return report.readme(stats,ps,DEFER_MS,True)

        def no_negative_slow(text):
            self.assertNotRegex(text,r"慢[^。\n]*-\d+(?:\.\d+)?")

        # defer wins everywhere and beats serial on the SLO count.
        win=scenario(0,100,-10,120,140)
        no_negative_slow(win)
        self.assertNotIn("慢于",win)
        self.assertIn("- defer 快于 open：",win)
        self.assertIn("- defer 快于 serial：",win)
        self.assertIn("快于 `open` 10.0 ms、快于 `serial` 110.0 ms",win)
        self.assertIn("`defer300-v2` 为 140/192，高于 `serial` 的 120/192",win)

        # defer degrades against both controls and trails serial on SLO count.
        lose=scenario(0,100,200,130,100)
        no_negative_slow(lose)
        self.assertIn("- defer 慢于 open：",lose)
        self.assertIn("- defer 慢于 serial：",lose)
        self.assertIn("慢于 `open` 200.0 ms、慢于 `serial` 100.0 ms",lose)
        self.assertIn("`serial` 为 130/192，仍略高于 `defer300-v2` 的 100/192",lose)

        # Equal SLO counts must not claim serial is higher.
        tie=scenario(0,100,200,114,114)
        no_negative_slow(tie)
        self.assertIn("`serial` 与 `defer300-v2` 持平，均为 114/192",tie)
        self.assertNotIn("仍略高于",tie)
        self.assertNotIn("高于 `serial`",tie)

        # Only one control degrades; the other must be reported as faster.
        open_only=scenario(0,200,10,130,100)
        no_negative_slow(open_only)
        self.assertIn("慢于 `open` 10.0 ms、快于 `serial` 190.0 ms",open_only)
        self.assertIn("- defer 快于 serial：",open_only)
        self.assertNotIn("慢于 `serial`",open_only)

        serial_only=scenario(200,0,10,130,100)
        no_negative_slow(serial_only)
        self.assertIn("快于 `open` 190.0 ms、慢于 `serial` 10.0 ms",serial_only)
        self.assertIn("- defer 快于 open：",serial_only)
        self.assertNotIn("慢于 `open`",serial_only)

    def test_output_agreement_archive_and_synthetic(self):
        rows,_,_=report.read(ARCHIVE,defer_ms=DEFER_MS)
        agreement=report.output_agreement(rows,f"defer{DEFER_MS}")
        expected={
            "defer_vs_open":(134,58,63,33),
            "defer_vs_serial":(139,53,72,24),
            "open_vs_serial":(142,50,69,27),
        }
        for key,(same,different,follow_same,follow_diff) in expected.items():
            every=agreement[key]["all"]
            follow=agreement[key]["followup"]
            self.assertEqual((every["total"],every["same"],every["different"]),
                             (192,same,different))
            self.assertEqual((follow["total"],follow["same"],follow["different"]),
                             (96,follow_same,follow_diff))
        progress={
            "defer_vs_open":("58/192","33/96"),
            "defer_vs_serial":("53/192","24/96"),
            "open_vs_serial":("50/192","27/96"),
        }
        for key,(every,follow) in progress.items():
            row=agreement[key]
            self.assertEqual(f"{row['all']['different']}/{row['all']['total']}",every)
            self.assertEqual(f"{row['followup']['different']}/{row['followup']['total']}",follow)

        # Synthetic single-hash change is detected as exactly one new difference.
        edited=deepcopy(rows)
        for row in edited:
            row["output_sha256"]="a"*64
        clean=report.output_agreement(edited,f"defer{DEFER_MS}")
        target=next(r for r in edited if r["trial"]==1 and r["arm"]=="serial"
                    and r["turns"]==5)
        target["output_sha256"]="b"*64
        changed=report.output_agreement(edited,f"defer{DEFER_MS}")
        for pair in ("defer_vs_serial","open_vs_serial"):
            for scope in ("all","followup"):
                self.assertEqual(changed[pair][scope]["different"]
                                 -clean[pair][scope]["different"],1)
                self.assertEqual(changed[pair][scope]["same"]
                                 -clean[pair][scope]["same"],-1)
        for scope in ("all","followup"):
            self.assertEqual(changed["defer_vs_open"][scope]["different"],0)
        self.assertEqual(changed["defer_vs_serial"]["all"]["total"],192)
        self.assertEqual(changed["defer_vs_serial"]["followup"]["total"],96)

    def test_non_hex_output_sha256_rejected(self):
        records=build_records()
        for bad_hash in ("g"*64,"0123456789abcdeZ"+"0"*48):
            self.assertEqual(len(bad_hash),64)
            bad=deepcopy(records)
            bad[(1,"open")]["samples"][0]["output_sha256"]=bad_hash
            self.check_rejected(bad,r"invalid output hash")

    def test_monitor_html_static_integrity(self):
        html=(ROOT/"web/monitor.html").read_text(encoding="utf8")
        http=(ROOT/"src/http.cpp").read_text(encoding="utf8")
        fields=(
            "prefix_generated","step_token_budget","peak_step_tokens",
            "peak_positions","outstanding",
            "prefix_defer_ms","prefix_defer_v2","prefix_deferred",
            "prefix_defer_active","prefix_defer_completed","prefix_defer_hits",
            "prefix_defer_timeout","prefix_defer_revised","prefix_defer_cancelled",
            "prefix_defer_over_cap","prefix_defer_low_gain",
            "pending_frames","pending_bytes","write_overflows",
        )
        for field in fields:
            self.assertIn(f'{{"{field}",',http,f"{field} missing from src/http.cpp")
            self.assertIn(f"x.{field}",html,f"{field} is not read from /metrics")
            self.assertIn(f'id="{field}"',html,f"{field} has no display element")
        self.assertNotIn("http://",html)
        self.assertNotIn("https://",html)
        self.assertTrue(html_tags_balanced(html),"unbalanced HTML tags")
        match=re.search(r"<script>(.*?)</script>",html,flags=re.S)
        self.assertIsNotNone(match,"missing inline script")
        script=match.group(1)
        self.assertIn('"use strict";',script)
        self.assertTrue(js_delimiters_balanced(script),"unbalanced JS delimiters")


if __name__=="__main__":
    unittest.main()
