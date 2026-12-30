"""Independent round-by-round capacity checks for fixed and peak reservations."""
from collections import Counter
from itertools import zip_longest


def trajectory(row):
    # Feed chunks until the prompt ends. Charge one extra position for each
    # pending sample, including the very last one, then release the sequence.
    size = row["prompt"]
    return (*range(64,size,64), *range(size+1,size+row["limit"]+1))


def peak(paths):
    return max((sum(step) for step in zip_longest(*paths,fillvalue=0)),default=0)


def audit(log, rows, budget, warm=24):
    """Use every future round here, independently of the C++ endpoint shortcut."""
    elastic = log.startswith("TF3 ")
    paths = {uid:trajectory(r) for uid,r in rows.items()}
    progress,starts,extra = Counter(),{},{}
    totals = Counter()
    for line in log.splitlines():
        if not line.startswith("T "):
            continue
        fields=line.split()
        run=list(map(int,fields[3::2]))
        if not run:
            continue
        measured=min(run)>warm
        if not measured and max(run)>warm:
            raise ValueError("warm-up overlaps measurement")
        current=[]
        for uid in run:
            path=paths[uid][progress[uid]:]
            if not path:
                raise ValueError("sequence survived its cap")
            if not progress[uid]:
                starts[uid]=tuple(current)
                extra[uid]=int(sum(p[-1] for p in current)+path[-1]>budget)
            current.append(path)
            progress[uid]+=1
        full=sum(p[-1] for p in current)
        bound=peak(current) if elastic else full
        written=sum(p[0]-(p[0]>rows[k]["prompt"]) for p,k in zip(current,run,strict=True))
        if not 0<written<=bound<=budget:
            raise ValueError("impossible KV occupancy")
        if measured:
            totals.update(rounds=1,slot_rounds=len(run),over_rounds=int(full>budget),
                          reserved_rounds=bound,written_rounds=written)
            for name,value in (("max_full",full),("max_reserved",bound),("max_positions",written)):
                totals[name]=max(totals[name],value)

    def displaced(old,new):
        prefix=starts[new]
        if len(prefix)>=4:
            raise ValueError("no slot for new sequence")
        before=(*prefix,paths[old])
        if peak(before)>budget:
            return False
        return len(prefix)==3 or peak((*before,paths[new]))>budget
    totals["extra_starts"]=sum(v for uid,v in extra.items() if uid>warm)
    return displaced,extra,totals
