"""Select intact, distinct OASST1 conversations with the service's actual tokenizer."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess

from dialogue import DIGEST

LABELS=("pii","spam","not_appropriate","hate_speech","sexual_content","violence")
DATA=Path(".local/oasst.gz")
MODEL=Path(".local/qwen.gguf")
TOKENIZER=Path("build/count_tokens")
BANDS={"long": (720,848), "short": (80,144)}


def clean(r):
    return (r["lang"] in ("en","zh") and r.get("review_result") is True
            and not r["synthetic"] and not r["deleted"]
            and all(r.get("labels",{}).get(label,{}).get("value")==0 for label in LABELS)
            and r["text"].strip() and "\0" not in r["text"])


def conversations(rows):
    """A rejected, missing or inconsistent parent invalidates the entire branch."""
    valid={r["message_id"]:r for r in rows if clean(r)}
    for leaf in sorted(valid.values(),key=lambda r:r["message_id"]):
        if leaf["role"]!="prompter" or not leaf.get("parent_id"):
            continue
        seq=[]
        node=leaf
        while node and len(seq)<63:
            role="assistant" if len(seq)%2 else "prompter"
            if (node["lang"]!=leaf["lang"] or node["role"]!=role
                    or node["message_tree_id"]!=leaf["message_tree_id"]):
                break
            seq.append(node["text"])
            if not node.get("parent_id"):
                if len(seq)%2 and sum(len(t.encode()) for t in seq)<=12000:
                    yield leaf["message_tree_id"], (leaf["message_id"],leaf["lang"],seq[::-1])
                break
            node=valid.get(node["parent_id"])


def count(turns):
    env=dict(os.environ)
    env["LD_LIBRARY_PATH"]=":".join([".local/llama-b13689",
        ".local/cudart-llama-b13689-bin-ubuntu-cuda-12.8-x64",env.get("LD_LIBRARY_PATH","/usr/lib/wsl/lib")])
    lines="".join(json.dumps(t,ensure_ascii=False)+"\n" for t in turns)
    p=subprocess.run([TOKENIZER,MODEL],input=lines.encode(),stdout=subprocess.PIPE,
                     stderr=subprocess.PIPE,env=env)
    if p.returncode:
        raise RuntimeError(f"count_tokens returned {p.returncode}; check build and model")
    sizes=list(map(int,p.stdout.splitlines()))
    if len(sizes)!=len(turns) or any(s<=0 for s in sizes):
        raise ValueError("tokenizer output mismatch")
    return sizes


def candidates():
    with DATA.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=DIGEST:
            raise ValueError("OASST1 checksum mismatch")
    with gzip.open(DATA) as f:
        rows=list(conversations(map(json.loads,f)))
    lengths=count([item[2] for _,item in rows])
    return [(tree,item,length) for (tree,item),length in zip(rows,lengths,strict=True)]


def select(n,pool=None):
    """Each block needs four long and one short input, with no shared trees."""
    if pool is None:
        pool=candidates()
    used=set()
    out={}
    for name,needed in (("long",4*n),("short",n)):
        low,high=BANDS[name]
        chosen=[]
        for tree,item,length in pool:
            if tree not in used and low<=length<=high:
                chosen.append((item,length))
                used.add(tree)
                if len(chosen)==needed:
                    break
        if len(chosen)!=needed:
            raise ValueError(f"need {needed} distinct {name} conversations, found {len(chosen)}")
        out[name]=chosen
    return [[*out["long"][4*i:4*i+4],out["short"][i]] for i in range(n)]


if __name__=="__main__":
    rows=candidates()
    print(len(rows),"eligible conversations")
    for name,(lo,hi) in BANDS.items():
        print(name,len({t for t,_,s in rows if lo<=s<=hi}),"distinct trees")
