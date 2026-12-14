"""Build a four-to-one review batch from complete ask-me queues without duplicating a probe."""
import argparse
from collections import defaultdict,deque
import hashlib
import json
from pathlib import Path

from replay_analyze import atomic_text


def spread(rows):
    buckets=defaultdict(list)
    seen=set()
    for r in rows:
        group=(r["clip"],r["field_type"])
        fingerprint=hashlib.sha256(json.dumps(r,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        buckets[group].append((fingerprint,r))
    queues=deque(deque(r for _,r in sorted(group,key=lambda t:t[0])) for _,group in sorted(buckets.items()))
    while queues:
        q=queues.popleft()
        yield q.popleft()
        if q:queues.append(q)


def build(runs,destination):
    rows=[]
    for run in runs:
        report=json.loads((run/"decisions.json").read_bytes())
        for line in (run/"ask-me.jsonl").read_text("utf8").splitlines():
            question=json.loads(line)
            rows.append({**question,"clip":run.name,"video_sha256":report["sha256"],"allow_unknown":True})
    lows=list(spread([q for q in rows if not q["calibration_probe"]]))
    probes=list(spread([q for q in rows if q["calibration_probe"]]))
    n=min(len(probes),len(lows)//4)
    batch=[]
    for i in range(n):
        packet=lows[i*4:(i+1)*4]
        packet.insert(i%5,probes[i])
        batch.extend(packet)
    atomic_text(destination,"".join(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n" for r in batch))
    return {"batch_low":4*n,"batch_high":n,"remaining_low_in_source_queues":len(lows)-4*n,"available_probes":len(probes)}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("runs",type=Path,nargs="+")
    a=p.parse_args()
    print(json.dumps(build(a.runs,a.output),ensure_ascii=False))
