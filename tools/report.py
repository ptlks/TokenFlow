"""Check experiment completeness before comparing scheduler policies."""
import argparse
import json
from pathlib import Path
from statistics import mean

PHASES = ["warmup"]*12 + ["match"] + ["shift"]*4 + ["recovery"]


def read_trial(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    if [row["phase"] for row in rows] != PHASES:
        raise ValueError(f"{path}: incomplete or out-of-order trial")
    for index, row in enumerate(rows):
        group = row["samples"]
        if row["number"] != index or [sample["index"] for sample in group] != list(range(4)):
            raise ValueError(f"{path}: invalid burst {index}")
        if row["tokens"] != sum(sample["tokens"] for sample in group):
            raise ValueError(f"{path}: token mismatch")
        if index and row["margin_before"] != rows[index-1]["margin_after"]:
            raise ValueError(f"{path}: discontinuous feedback")
        if index >= 12 and row["calibrated"] != 4:
            raise ValueError(f"{path}: prediction not calibrated for all requests")
    return rows[12:]


def report(directory):
    print("# 预热后 HTTP 调度对照实验\n")
    print("每组先用 48 条请求校准，再对 6 批共 24 条请求计分。每条请求最大输出 128 个 Token。"
          "等待从服务端收齐请求到获得槽位，包含分词。首字延迟由客户端计时。时间单位为毫秒。\n")
    for prefix, title in [("warm","基础场景"), ("tight","压力场景")]:
        print(f"## {title}\n")
        policies = ["fcfs","fixed","guarded","cooldown"]
        trials = {policy:read_trial(directory / f"{prefix}-{policy}.jsonl") for policy in policies}
        signature = lambda trial: [(item["prompt"],item["tokens"]) for row in trial for item in row["samples"]]
        if any(signature(trial) != signature(trials["fcfs"]) for trial in trials.values()):
            print("注意，不同策略的实际输入或输出长度不完全一致。\n")
        print("|策略|平均完成|第 3 条平均等待|第 4 条平均首字|平均服务估时绝对误差|回填次数|额外阻塞轮|")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for policy, trial in trials.items():
            items = [item for row in trial for item in row["samples"]]
            avg = mean(item["e2e_ms"] for item in items)
            wait = mean(row["samples"][2]["wait_ms"] for row in trial)
            first = mean(row["samples"][3]["ttft_ms"] for row in trial)
            error = mean(abs(item["estimate_ms"]-item["service_ms"]) for item in items)
            passes = sum(row["bypasses"] for row in trial)
            blocked = sum(row["blocked"] for row in trial)
            print(f"|{policy}|{avg:.1f}|{wait:.1f}|{first:.1f}|{error:.1f}|{passes}|{blocked}|")
        print("\n|批次|第四条输出长度|固定余量回填|自适应回填|自适应阻塞轮|自适应余量变化|冷却回填|冷却阻塞轮|")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for index, (fixed, adaptive) in enumerate(zip(trials["fixed"],trials["guarded"]),1):
            cooldown = trials["cooldown"][index-1]
            length = adaptive["samples"][3]["tokens"]
            print(f"|{index} {adaptive['phase']}|{length}|{fixed['bypasses']}|{adaptive['bypasses']}|"
                  f"{adaptive['blocked']}|{adaptive['margin_before']:.3f} → {adaptive['margin_after']:.3f}|"
                  f"{cooldown['bypasses']}|{cooldown['blocked']}|")
        print()
    print("cooldown 是观察到压力场景误判后增加的探索性策略。若上次队首记录中至少 25% 的观测轮受回填阻塞，"
          "下一个遇到回填机会的队首只接受满足保守容量检查的回填，直到其准入或取消。\n")
    print("每个策略每个场景只跑一次。额外阻塞轮由同一实际执行轨迹下的两份容量账本计算，"
          "不计混批引起的算力干扰。各批次共享历史，不能视为独立样本。结果仅用于验证机制。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path, nargs="?", default=Path("build"))
    report(parser.parse_args().directory)
