#!/usr/bin/env python3
"""Verify every golden question against its source document.

A question survives only if its answer span appears verbatim in the cited
document. Prints a table of pass/fail and writes data/questions.json.
"""
import json, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from questions_seed import SEED

TEXT = os.path.join(ROOT, "data", "text")


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def main():
    man = {d["md_id"]: d for d in json.load(open(os.path.join(ROOT, "data", "manifest.json")))["documents"]}
    good, bad = [], []
    for i, (doc_id, q, a) in enumerate(SEED, 1):
        p = os.path.join(TEXT, f"{doc_id}.txt")
        text = norm(open(p, encoding="utf-8").read()) if os.path.exists(p) else ""
        ok = norm(a) in text
        rec = {"id": f"q{i:03d}", "doc_id": doc_id, "question": q, "answer": a,
               "doc_title": man.get(doc_id, {}).get("title", ""), "verified": ok}
        (good if ok else bad).append(rec)
        if not ok:
            print(f"FAIL {rec['id']} [{doc_id}] {q[:70]} -> {a!r}")
    out = os.path.join(ROOT, "data", "questions.json")
    json.dump({"verified_at": __import__("time").strftime("%Y-%m-%dT%H:%M:%S%z"),
               "count": len(good), "questions": good}, open(out, "w"), indent=1)
    print(f"\nverified {len(good)}/{len(SEED)}  dropped {len(bad)}  -> {out}")


if __name__ == "__main__":
    main()
