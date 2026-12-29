"""Step 1. Aggregate the raw Azure LLM inference traces (2024) to per-minute totals and draw a
full-week sample of request sizes.

Usage:
    python 01_aggregate_traces.py RAW_DIR

RAW_DIR must contain AzureLLMInferenceTrace_code_1week.csv and
AzureLLMInferenceTrace_conv_1week.csv, downloaded from
https://github.com/Azure/AzurePublicDataset/releases/tag/dataset-llm-2024
(about 1.8 GB in total; SHA-256 hashes in the README). Writes
data/derived/{code,conv}_per_minute.csv and data/derived/{code,conv}_size_sample.csv
(200,000 requests drawn uniformly at random, without replacement, from the whole week; seed 1).
The derived files are already included in the replication package, so this
step is needed only to rebuild them from the raw data.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # make common.py importable
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import DERIVED

SAMPLE_N = 200_000
SEED = 1


def aggregate(path):
    parts, ctx_all, gen_all = [], [], []
    for chunk in pd.read_csv(path, chunksize=4_000_000,
                             dtype={"ContextTokens": "int32", "GeneratedTokens": "int32"}):
        ts = pd.to_datetime(chunk["TIMESTAMP"].str.slice(0, 19), format="%Y-%m-%d %H:%M:%S")
        g = pd.DataFrame({"minute": ts.dt.floor("min"), "n": 1,
                          "ctx": chunk["ContextTokens"].astype("int64"),
                          "gen": chunk["GeneratedTokens"].astype("int64")}).groupby("minute").sum()
        parts.append(g)
        ctx_all.append(chunk["ContextTokens"].to_numpy()); gen_all.append(chunk["GeneratedTokens"].to_numpy())
    agg = pd.concat(parts).groupby(level=0).sum().sort_index()
    # reindex onto the full minute grid so that empty minutes appear as zeros
    full = pd.date_range(agg.index.min(), agg.index.max(), freq="min")
    agg = agg.reindex(full, fill_value=0); agg.index.name = "minute"
    return agg, np.concatenate(ctx_all), np.concatenate(gen_all)


def main(raw_dir):
    raw_dir = Path(raw_dir)
    rng = np.random.default_rng(SEED)
    for name in ("code", "conv"):
        agg, ctx, gen = aggregate(raw_dir / f"AzureLLMInferenceTrace_{name}_1week.csv")
        agg.to_csv(DERIVED / f"{name}_per_minute.csv")
        idx = np.sort(rng.choice(len(ctx), size=SAMPLE_N, replace=False))
        pd.DataFrame({"ctx": ctx[idx], "gen": gen[idx]}).to_csv(DERIVED / f"{name}_size_sample.csv", index=False)
        w_all = ctx.astype("int64") + 4 * gen.astype("int64")
        print(name, "minutes:", len(agg), "requests:", int(agg.n.sum()), "span:", agg.index.min(), "to",
              agg.index.max(), "| mean work: full week", round(w_all.mean(), 1), "sample",
              round(w_all[idx].mean(), 1), "first 2M rows", round(w_all[:2_000_000].mean(), 1))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
