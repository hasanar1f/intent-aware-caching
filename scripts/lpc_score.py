import argparse
import os

import pandas as pd

from iac.lpc import LPCModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--checkpoint", default=os.path.join(ROOT, "checkpoints", "lpc_sharechat.pt"))
    ap.add_argument("--device")
    args = ap.parse_args()

    df = pd.read_json(args.input, lines=True) if args.input.endswith(".jsonl") else pd.read_parquet(args.input)
    turns = (df["turn"] - 1).tolist() if "turn" in df.columns else None
    df["lpc_score"] = LPCModel(args.checkpoint, args.device).score(df["text"].astype(str).tolist(), turns)
    df.to_json(args.output, orient="records", lines=True) if args.output.endswith(".jsonl") else df.to_parquet(
        args.output
    )


if __name__ == "__main__":
    main()
