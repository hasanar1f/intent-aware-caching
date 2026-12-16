import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Optional

import pandas as pd
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from iac.policy import DEFAULT_HORIZON_S
from iac.sim import POLICIES, make_workload, run
from iac.stats import ReuseStats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKLOAD = None


def lpc_scores(df: pd.DataFrame, checkpoint: str, device: Optional[str] = None):
    from iac.lpc import LPCModel

    return LPCModel(checkpoint, device).score(df["text"].astype(str).tolist(), (df["turn"] - 1).tolist())


def load(path: str, tokenizer: str, lpc_checkpoint: Optional[str] = None, device: Optional[str] = None):
    df = pd.read_parquet(path)
    tok = Tokenizer.from_file(hf_hub_download(tokenizer, "tokenizer.json"))
    tokens = [e.ids for e in tok.encode_batch(df["text"].tolist(), add_special_tokens=False)]
    lpc = lpc_scores(df, lpc_checkpoint, device) if lpc_checkpoint else None
    return make_workload(
        tokens, df["timestamp"].to_numpy(), df["turn"].to_numpy(), df["conv_id"].tolist(), df["intent"].tolist(), lpc
    )


def init(workload):
    global WORKLOAD
    WORKLOAD = workload


def job(args):
    policy, capacity, stats, horizon = args
    prior = ReuseStats.load(stats) if policy.startswith("iac") and stats else None
    return policy, capacity, run(WORKLOAD, policy, capacity, prior, horizon=horizon)


def main():
    global WORKLOAD
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", default="sharechat")
    ap.add_argument("--stats")
    ap.add_argument("--capacity", default="80000,110000,140000,170000")
    ap.add_argument("--policy", default=",".join(POLICIES))
    ap.add_argument("--horizon", type=float, default=DEFAULT_HORIZON_S)
    ap.add_argument("--tokenizer", default="meta-llama/Meta-Llama-3-8B-Instruct")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--lpc-checkpoint")
    ap.add_argument("--device")
    args = ap.parse_args()

    path, stats = args.workload, args.stats
    if not path.endswith(".parquet"):
        path = os.path.join(ROOT, "data", "workloads", f"{args.workload}.parquet")
        stats = stats or os.path.join(ROOT, "data", "workloads", f"{args.workload}_stats.json")
    policies = args.policy.split(",")
    lpc_checkpoint = None
    if "lpc" in policies:
        name = os.path.basename(path).split(".")[0]
        lpc_checkpoint = args.lpc_checkpoint or os.path.join(ROOT, "checkpoints", f"lpc_{name}.pt")
    WORKLOAD = load(path, args.tokenizer, lpc_checkpoint, args.device)
    capacities = [int(c) for c in args.capacity.split(",")]
    jobs = [(p, c, stats, args.horizon) for c in capacities for p in policies]
    with ProcessPoolExecutor(max(1, min(args.workers, len(jobs))), initializer=init, initargs=(WORKLOAD,)) as ex:
        results = {(p, c): h for p, c, h in ex.map(job, jobs)}

    print(
        json.dumps({"workload": path, "requests": len(WORKLOAD), "tokens": int(sum(len(t) for t in WORKLOAD.tokens))})
    )
    print("capacity  " + "  ".join(f"{p:>11}" for p in policies))
    for c in capacities:
        print(f"{c:>8}  " + "  ".join(f"{100 * results[(p, c)]:11.2f}" for p in policies))


if __name__ == "__main__":
    main()
