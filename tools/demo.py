"""Start a temporary local server and send repeatable bursts for the live monitor."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import cycle
from pathlib import Path
from statistics import mean

from compare import instance, metrics, PORT
from arrival import N, schedule
from dialogue import burst, select
from mixed import GAP, POLICIES, SEED, WIDTH, budgets


def examples(oasst, size):
    if oasst:
        _, prompts = select(Path(".local/oasst.gz"), holdout_seed=SEED)
        return prompts
    return [(str(i), "en", f"List the integers from {i+1} to 500 in order. Separate them with commas.")
            for i in range(size)]


def one_batch(pool, items, caps, rate=None):
    result = schedule(pool,items,caps,rate) if rate else burst(pool, items, 0, caps, GAP)
    c = result["counts"]
    samples = result["samples"]
    ok = [s for s in samples if s.get("ok")]
    rejected = [s for s in samples if s.get("status")==429]
    if (c["completed"] != len(ok) or c["rejected"] != len(rejected)
            or c["cancelled"] or len(ok)+len(rejected)!=len(items)):
        raise RuntimeError(f"本批请求未全部完成，统计为 {c}")
    timely = sum(s["ttft_ms"]<=2000 for s in ok)
    print(f'共 {len(items)} 条，完成 {len(ok)} 条，其中 {timely} 条在两秒内收到首字。')
    sampled = [s for s in samples if "expired_draws" in s]
    if sampled:
        limit = metrics()["max_queue_ms"]
        flagged = [s for s in sampled if s["predicted_wait_ms"]>=limit]
        agreed = sum(4*s["expired_draws"]>=3*s["draws"] for s in flagged)
        print(f'做过多次试排的 {len(sampled)} 条中，原预测有 {len(flagged)} 条超时，'
              f'其中 {agreed} 条也达到 24/32 门槛。')
    if ok:
        print(f'完成请求平均排队 {mean(s["wait_ms"] for s in ok)/1000:.2f} 秒，'
              f'最多被超过 {max(s["skips"] for s in ok)} 次。')
    if rejected:
        for reason, label in [("queue_full","队列已满"), ("queue_expired","排队超时"),
                              ("queue_predicted","预测超时")]:
            group = [s for s in rejected if s.get("reason")==reason]
            if group:
                print(f'{label}拒绝 {len(group)} 条，平均 {mean(s["e2e_ms"] for s in group):.0f} ms 返回。')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=(*POLICIES,"adaptive-one","adaptive-turn","adaptive-peak"), default="adaptive")
    parser.add_argument("--oasst", action="store_true", help="use the local OASST1 snapshot")
    parser.add_argument("--once", action="store_true", help="one burst without waiting for input")
    parser.add_argument("--budget", type=int, default=8192, help="logical KV positions for demo requests (640..8192)")
    parser.add_argument("--max-queue-ms", type=int, default=0, help="queue wait budget, 0 disables it")
    parser.add_argument("--admission", choices=["expire","predict","shadow","risk-shadow","consensus"], help="default with budget: predict")
    parser.add_argument("--rate", type=float, choices=[1.5,2.75,6.0], help="send 72 requests at this many per second")
    args = parser.parse_args()
    if not 640<=args.budget<=8192:
        parser.error("演示题需要预留输入和输出位置，请将 --budget 设在 640 到 8192 之间")
    if args.admission in ("risk-shadow","consensus") and args.policy!="adaptive":
        parser.error("risk-shadow 和 consensus 需要 --policy adaptive")
    if not 0<=args.max_queue_ms<120000 or (args.admission and not args.max_queue_ms):
        parser.error("使用限时策略时 --max-queue-ms 须为 1 到 119999 之间的整数")
    size = N if args.rate else WIDTH
    items = examples(args.oasst,size)
    caps = [cap for group in list(budgets())[1:] for cap in group]
    groups = cycle((items[i:i+size],caps[i:i+size]) for i in range(0,len(items)-size+1,size))
    print(f"正在加载 Qwen，使用 {args.policy}，共 {args.budget} 个 KV 位置。", flush=True)
    with instance(args.policy, args.budget, max_queue_ms=args.max_queue_ms,
                  admission=args.admission or ""), ThreadPoolExecutor(size) as pool:
        status = metrics()
        if (status.get("policy")!=args.policy or status.get("max_queue_ms")!=args.max_queue_ms
                or status.get("kv_budget")!=args.budget):
            raise RuntimeError("请先重新编译服务，运行 cmake --build build -j 3")
        print(f"浏览器打开 http://127.0.0.1:{PORT}/monitor", flush=True)
        print("本次发送 OASST1 中英文问题。" if args.oasst else "本次使用自动生成的数数题，供观察队列变化。")
        while True:
            if not args.once:
                command = input(f"回车发 {size} 条，输入 q 退出并关闭临时服务 > ").strip().lower()
                if command in ("q", "quit", "exit"):
                    break
                if command:
                    continue
            one_batch(pool, *next(groups),rate=args.rate)
            if args.once:
                break


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print()
    except (RuntimeError, OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
