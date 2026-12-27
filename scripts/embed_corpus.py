#!/usr/bin/env python3
"""Embed every chunk with a small sentence-transformer (fastembed, ONNX, CPU).

Writes one shard per batch into data/shards/, so a restart never loses more
than one batch. Run again until it prints done, then it concatenates.
"""
import os, sqlite3, sys, time
import numpy as np
from fastembed import TextEmbedding

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB = os.path.join(ROOT, "data", "index.sqlite")
SHARD = os.path.join(ROOT, "data", "shards")
OUT = os.path.join(ROOT, "data", "emb.npy")
IDS = os.path.join(ROOT, "data", "emb_ids.npy")
BATCH = 512
MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def main():
    os.makedirs(SHARD, exist_ok=True)
    con = sqlite3.connect(DB)
    ids = [r[0] for r in con.execute("SELECT id FROM chunks ORDER BY id")]
    n = len(ids)
    model = TextEmbedding(model_name=MODEL, threads=1)
    t0 = time.time()
    done_shards = sorted(f for f in os.listdir(SHARD) if f.endswith(".npy"))
    start = len(done_shards) * BATCH
    print(f"resuming at {start}/{n}", flush=True)
    while start < n:
        batch = ids[start:start + BATCH]
        q = ",".join("?" * len(batch))
        texts = [r[0] for r in con.execute(f"SELECT text FROM chunks WHERE id IN ({q}) ORDER BY id", batch)]
        vecs = np.array(list(model.embed(texts, batch_size=32)), dtype=np.float32)
        idx = start // BATCH
        tmp = os.path.join(SHARD, f"{idx:05d}.tmp.npy")
        np.save(tmp, vecs)
        os.replace(tmp, os.path.join(SHARD, f"{idx:05d}.npy"))
        start += len(vecs)
        print(f"{start}/{n}  {time.time()-t0:.0f}s", flush=True)
    shards = sorted(f for f in os.listdir(SHARD) if f.endswith(".npy"))
    mat = np.vstack([np.load(os.path.join(SHARD, f)) for f in shards])[:n]
    np.save(OUT, mat)
    np.save(IDS, np.array(ids, dtype=np.int64))
    print("done", mat.shape)


if __name__ == "__main__":
    main()
