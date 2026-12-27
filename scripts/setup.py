#!/usr/bin/env python3
"""One command setup: fetch the corpus, build the index, verify the golden set,
score every configuration this machine can run.

    python3 scripts/setup.py                 # everything available offline
    python3 scripts/setup.py --with-dense    # also embed the corpus (~30 min on 1 core)
"""
import argparse, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PYBIN = sys.executable


def run(args):
    print(f"\n$ {' '.join(args)}", flush=True)
    subprocess.run(args, cwd=ROOT, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-dense", action="store_true")
    a = ap.parse_args()
    if not os.path.exists(os.path.join(ROOT, "data", "manifest.json")):
        run([PYBIN, "scripts/fetch_corpus.py"])
    run([PYBIN, "scripts/fetch_pages.py"])
    run([PYBIN, "scripts/build_index.py"])
    run([PYBIN, "scripts/verify_questions.py"])
    configs = ["bm25", "bm25_and", "bm25_expanded"]
    have_emb = os.path.exists(os.path.join(ROOT, "data", "emb.npy")) and os.path.exists(
        os.path.join(ROOT, "data", "emb_ids.npy"))
    if a.with_dense and not have_emb:
        run([PYBIN, "scripts/embed_corpus.py"])
        have_emb = True
    if have_emb:
        configs += ["dense", "hybrid", "hybrid_rerank"]
    else:
        print("\nskipping dense, hybrid and rerank: no embeddings yet "
              "(run scripts/embed_corpus.py, or pass --with-dense)")
    for c in configs:
        run([PYBIN, "harness/run_eval.py", "--config", f"configs/{c}.json"])
    run([PYBIN, "scripts/eval_report.py"])


if __name__ == "__main__":
    main()
