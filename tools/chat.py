"""Start or reuse a local TokenFlow server and print clean streaming text."""
import argparse
from contextlib import contextmanager
import http.client
import json
from pathlib import Path
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]


def running(port):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        conn.request("GET", "/metrics")
        response = conn.getresponse()
        info = json.load(response) if response.status == 200 else {}
        if "bypasses" not in info:
            raise RuntimeError(f"端口 {port} 已被其他服务使用")
        return info
    except ConnectionRefusedError:
        return False
    finally:
        conn.close()


@contextmanager
def local_server(port):
    info = running(port)
    if info:
        print(f"已连接现有 TokenFlow 服务，端口 {port}。退出聊天时保留该服务。")
        yield info
        return
    if not (ROOT / "build/tokenflow").is_file() or not (ROOT / ".local/qwen.gguf").is_file():
        raise RuntimeError("找不到推理程序或模型，请先按 README 编译并准备 .local/qwen.gguf。")
    print("正在加载 Qwen2.5-3B，首次加载可能需要一分钟。", flush=True)
    log = ROOT / "build" / f"chat-{port}.log"
    with log.open("w") as out:
        proc = subprocess.Popen(["bash", "tools/serve.sh", str(port), "fcfs"], cwd=ROOT,
                                stdout=out, stderr=out, start_new_session=True)
        try:
            deadline = time.monotonic()+180
            while proc.poll() is None and time.monotonic() < deadline:
                info = running(port)
                if info:
                    break
                time.sleep(.3)
            else:
                raise RuntimeError(f"模型启动失败或超时，详情见 {log}")
            yield info
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


class TooLong(RuntimeError):
    pass


def ask(port, messages, limit, cache_key=None):
    payload = {"messages": messages, "stream": True, "max_tokens": limit}
    if cache_key:
        payload["prompt_cache_key"]=cache_key
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=130)
    try:
        start = time.monotonic()
        conn.request("POST", "/v1/chat/completions", json.dumps(payload, ensure_ascii=False).encode(),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status == 413:
            raise TooLong("输入超过上下文预算，请缩短问题或调低 --limit。")
        if response.status == 429:
            info = json.load(response)
            reason = info.get("reason")
            if reason=="queue_predicted":
                raise RuntimeError(f'预计排队 {info["predicted_wait_ms"]:.0f} ms，'
                                   f'超过 {info["max_queue_ms"]} ms 限制。请稍后重试。')
            if reason=="queue_expired":
                raise RuntimeError(f'已排队 {info["wait_ms"]:.0f} ms，本次请求超时，请稍后重试。')
            raise RuntimeError("服务队列已满，请稍后重试。")
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}，{response.read().decode(errors='replace')}")
        first = stats = reason = None
        parts = []
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                if stats is None or reason not in ("stop", "length"):
                    break
                ttft = f"{(first-start)*1000:.0f} ms" if first else "无输出"
                reused=stats.get("reused_prompt_tokens",0)
                print(f"\n[首字 {ttft} | 排队 {stats['wait_ms']:.0f} ms | 输出 {stats['tokens']} Token"
                      + (f" | 复用输入 {reused} Token" if reused else "")
                      + (" | 已达输出上限" if reason == "length" else "") + "]")
                return "".join(parts)
            chunk = json.loads(data)
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            for choice in chunk["choices"]:
                text = choice["delta"].get("content")
                if text:
                    first = first or time.monotonic()
                    parts.append(text)
                    print(text, end="", flush=True)
                if "tokenflow" in chunk:
                    stats = chunk["tokenflow"]
                    reason = choice["finish_reason"]
        raise RuntimeError("响应提前结束，请检查服务日志。")
    finally:
        conn.close()


def messages_for(history, prompt, multi_turn):
    messages = [*history, {"role": "user", "content": prompt}]
    if multi_turn or not history:
        return messages
    # Compatibility for a single-turn server that was started before the upgrade.
    context = "\n".join(("用户" if m["role"]=="user" else "助手")+"："+m["content"] for m in history)
    return [{"role":"user","content":f"以下是之前的对话：\n{context}\n请回答最新问题：{prompt}"}]


def chat_turn(port, history, prompt, limit, multi_turn,cache_key=None):
    kept = history[-62:]
    while True:
        messages = messages_for(kept, prompt, multi_turn)
        try:
            if sum(len(m["content"].encode()) for m in messages) > 12000:
                raise TooLong("单次输入超过 12000 字节，请缩短问题。")
            reply = ask(port, messages, limit,cache_key) if cache_key else ask(port, messages, limit)
            break
        except TooLong:
            if not kept:
                raise
            kept = kept[2:]
    if not reply:
        return
    if len(kept) != len(history):
        print(f"已移除最早的 {(len(history)-len(kept))//2} 轮对话以适应上下文长度。")
    history[:] = [*kept, {"role":"user", "content":prompt}, {"role":"assistant", "content":reply}]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8097)
    parser.add_argument("--limit", type=int, default=256)
    args = parser.parse_args()
    if not 1 <= args.limit <= 512 or not 1 <= args.port <= 65535:
        parser.error("端口范围 1-65535，输出上限范围 1-512")
    history = []
    with local_server(args.port) as info:
        multi_turn = info.get("multi_turn", False)
        cache_key=uuid.uuid4().hex if info.get("prefix_limit") else None
        if not multi_turn:
            print("检测到旧版服务，历史会话将作为文本随问题发送。")
        print("Qwen2.5-3B  |  /clear 清空上下文  |  /exit 退出  |  回答时 Ctrl+C 停止生成")
        while True:
            prompt = input("\n你 > ").strip()
            if prompt == "/exit":
                break
            if prompt == "/clear":
                history.clear()
                if cache_key:
                    cache_key=uuid.uuid4().hex
                print("已清空本次会话。")
                continue
            if prompt:
                print("Qwen > ", end="", flush=True)
                try:
                    chat_turn(args.port, history, prompt, args.limit, multi_turn,cache_key)
                except KeyboardInterrupt:
                    print("\n已停止生成，本轮未保存。")
                except (RuntimeError, OSError, ValueError, http.client.HTTPException) as e:
                    print(e, file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print()
    except (OSError, RuntimeError, ValueError, http.client.HTTPException) as error:
        sys.exit(str(error))
