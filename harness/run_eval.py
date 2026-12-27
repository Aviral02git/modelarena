#!/usr/bin/env python3
"""Run one retrieval configuration over the golden set and score it.

    python3 harness/run_eval.py --config configs/bm25.json

A hit means the passage carrying the answer was surfaced, not merely the right
document. Metrics are reported overall and per split (lexical / paraphrase).
"""
import argparse, json, math, os, re, sqlite3, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "harness"))
import retrievers  # noqa: E402

DB = os.environ.get("MODELARENA_DB") or os.path.join(ROOT, "data", "index.sqlite")


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def gold_chunks(con, doc_id, answer):
    a = norm(answer)
    return {cid for cid, t in con.execute("SELECT id, text FROM chunks WHERE doc_id=?", (doc_id,))
            if a in norm(t)}


def rate(rows, pred):
    return round(sum(1 for r in rows if pred(r)) / len(rows), 4) if rows else 0.0


def run(cfg):
    con = sqlite3.connect(DB)
    data = json.load(open(os.path.join(ROOT, "data", "questions.json")))
    qs = data["questions"]
    ret = retrievers.build(cfg)
    rows, lat = [], []
    part = os.path.join(ROOT, "results", f"{cfg['name']}.partial.jsonl")
    done = {}
    if os.path.exists(part):
        for line in open(part):
            try:
                r = json.loads(line)
                done[r["id"]] = r
            except Exception:
                pass
    for q in qs:
        if q["id"] in done:
            rows.append(done[q["id"]])
            continue
        gold = gold_chunks(con, q["doc_id"], q["answer"])
        t0 = time.perf_counter()
        hits = ret.search(q["question"], cfg.get("topk", 10))
        lat.append((time.perf_counter() - t0) * 1000)
        ids = [h[0] for h in hits]
        docs = [h[1] for h in hits]
        rank = next((i + 1 for i, cid in enumerate(ids) if cid in gold), None)
        rec = {"id": q["id"], "split": q["split"], "question": q["question"], "doc_id": q["doc_id"],
               "answer": q["answer"], "gold_chunks": sorted(gold), "retrieved": ids,
               "retrieved_docs": docs, "rank": rank,
               "doc_hit_at_5": q["doc_id"] in docs[:5], "zero_result": not hits}
        rows.append(rec)
        with open(part, "a") as fh:
            fh.write(json.dumps(rec) + "\n")

    def block(rs):
        lat_s = sorted(lat) or [0.0]
        p50 = lat_s[int(0.5 * (len(lat_s) - 1))]
        p95 = lat_s[int(math.ceil(0.95 * len(lat_s)) - 1)]
        return {"n": len(rs),
                "recall@5": rate(rs, lambda r: r["rank"] and r["rank"] <= 5),
                "recall@10": rate(rs, lambda r: r["rank"] and r["rank"] <= 10),
                "doc_recall@5": rate(rs, lambda r: r["doc_hit_at_5"]),
                "mrr@10": round(sum(1 / r["rank"] for r in rs if r["rank"]) / len(rs), 4),
                "p50_ms": round(p50, 2), "p95_ms": round(p95, 2),
                "zero_result_rate": rate(rs, lambda r: r["zero_result"])}

    out = {"config": cfg["name"], "params": {k: v for k, v in cfg.items() if k != "name"},
           "overall": block(rows),
           "splits": {s: block([r for r in rows if r["split"] == s]) for s in sorted({r["split"] for r in rows})},
           "misses": [{"id": r["id"], "split": r["split"], "question": r["question"], "doc_id": r["doc_id"],
                       "rank": r["rank"]} for r in rows if not (r["rank"] and r["rank"] <= 5)],
           "per_question": rows}
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "results", f"{cfg['name']}.json"), "w"), indent=1)
    if os.path.exists(part):
        os.remove(part)
    o, s = out["overall"], out["splits"]
    print(f"{cfg['name']:18s} R@5={o['recall@5']:.3f} R@10={o['recall@10']:.3f} docR@5={o['doc_recall@5']:.3f} "
          f"MRR={o['mrr@10']:.3f} p50={o['p50_ms']:.1f}ms p95={o['p95_ms']:.1f}ms zero={o['zero_result_rate']:.3f} "
          f"| lexical R@5={s['lexical']['recall@5']:.3f} paraphrase R@5={s['paraphrase']['recall@5']:.3f}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True)
    run(json.load(open(ap.parse_args().config)))
