#!/usr/bin/env python3
"""Build a static leaderboard page from results/*.json.

    python3 scripts/build_site.py      # writes site/index.html

The page replays committed results: it never calls a model, so it cannot fail
on a rate limit or a cold start during a demo.
"""
import glob, html, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORDER = ["bm25", "bm25_and", "bm25_expanded", "dense_minilm", "hybrid_rrf", "hybrid_rerank"]
NOTES = {
    "bm25": "FTS5 keyword search, OR over question terms, stopwords removed. The baseline.",
    "bm25_and": "Strict AND over every term. Kept as evidence: it returns nothing for 97% of questions.",
    "bm25_expanded": "OR plus a hand-written synonym table (ARC, NOFHC, MTA, CCF, ...).",
    "dense_minilm": "all-MiniLM-L6-v2 embeddings, cosine similarity, no keyword overlap needed.",
    "hybrid_rrf": "Reciprocal rank fusion of BM25 and dense candidates.",
    "hybrid_rerank": "Hybrid candidates reordered by a cross-encoder that reads question and passage together.",
}


def load():
    runs = {}
    for p in glob.glob(os.path.join(ROOT, "results", "*.json")):
        try:
            d = json.load(open(p))
        except Exception:
            continue
        if "overall" in d:
            runs[d["config"]] = d
    return runs


def esc(s):
    return html.escape(str(s))


def main():
    runs = load()
    names = [n for n in ORDER if n in runs] + [n for n in runs if n not in ORDER]
    best = max(names, key=lambda n: runs[n]["overall"]["recall@5"]) if names else None
    qcount = runs[names[0]]["overall"]["n"] if names else 0
    stats_path = os.path.join(ROOT, "data", "index_stats.json")
    stats = json.load(open(stats_path)) if os.path.exists(stats_path) else {"docs": 371, "chunks": 0, "chars": 21055371}
    corpus = stats["docs"]
    rows = []
    for n in names:
        o = runs[n]["overall"]
        s = runs[n]["splits"]
        cls = ' class="best"' if n == best else ""
        rows.append(f"""<tr{cls}>
      <td><strong>{esc(n)}</strong><span class="note">{esc(NOTES.get(n, ''))}</span></td>
      <td class="num">{o['recall@5']:.3f}</td><td class="num">{o['recall@10']:.3f}</td>
      <td class="num">{o['doc_recall@5']:.3f}</td><td class="num">{o['mrr@10']:.3f}</td>
      <td class="num">{o['p50_ms']:.1f}</td><td class="num">{o['p95_ms']:.1f}</td>
      <td class="num">{o['zero_result_rate']:.3f}</td>
      <td class="num">{s.get('lexical', {}).get('recall@5', 0):.3f}</td>
      <td class="num">{s.get('paraphrase', {}).get('recall@5', 0):.3f}</td></tr>""")
    miss_blocks = []
    for n in names:
        miss = [m for m in runs[n]["misses"] if m["split"] == "paraphrase"][:6]
        if not miss:
            continue
        items = "".join(f"<li><code>{esc(m['id'])}</code> {esc(m['question'])} "
                        f"<span class=\"rank\">rank {esc(m['rank'])}</span></li>" for m in miss)
        miss_blocks.append(f"<div class=\"miss\"><h3>{esc(n)}</h3><ul>{items}</ul></div>")
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ModelArena - retrieval on RBI Master Directions</title>
<style>
  :root {{ --ink:#14171a; --mute:#5d6670; --line:#e3e6ea; --accent:#0b6b53; --bg:#fbfbfa; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--ink);
         font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif; }}
  main {{ max-width:1080px; margin:0 auto; padding:48px 20px 80px; }}
  h1 {{ font-size:30px; line-height:1.2; margin:0 0 10px; letter-spacing:-.02em; }}
  .lede {{ color:var(--mute); max-width:70ch; margin:0 0 8px; }}
  .meta {{ color:var(--mute); font-size:13px; margin:18px 0 34px; }}
  table {{ width:100%; border-collapse:collapse; font-size:14px; background:#fff;
           border:1px solid var(--line); border-radius:10px; overflow:hidden; }}
  th, td {{ padding:11px 12px; text-align:left; border-bottom:1px solid var(--line); vertical-align:top; }}
  th {{ font-size:12px; text-transform:uppercase; letter-spacing:.06em; color:var(--mute);
        background:#f6f7f6; font-weight:600; }}
  td.num, th.num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  tr:last-child td {{ border-bottom:none; }}
  tr.best td {{ background:#f2f8f5; }}
  .note {{ display:block; color:var(--mute); font-size:12.5px; margin-top:3px; max-width:46ch; }}
  h2 {{ font-size:18px; margin:44px 0 12px; }}
  .miss {{ border:1px solid var(--line); background:#fff; border-radius:10px; padding:14px 16px; margin:0 0 12px; }}
  .miss h3 {{ margin:0 0 8px; font-size:14px; }}
  .miss ul {{ margin:0; padding-left:18px; }}
  .miss li {{ margin:4px 0; }}
  code {{ background:#f1f2f1; padding:1px 5px; border-radius:4px; font-size:12.5px; }}
  .rank {{ color:var(--mute); font-size:12.5px; }}
  footer {{ margin-top:52px; color:var(--mute); font-size:13px; border-top:1px solid var(--line); padding-top:16px; }}
  @media (max-width:760px) {{
    main {{ padding:28px 14px 60px; }} h1 {{ font-size:24px; }}
    table {{ font-size:12.5px; }} th, td {{ padding:8px 7px; }} .note {{ display:none; }}
  }}
</style></head>
<body><main>
  <h1>Which retrieval actually finds the rule?</h1>
  <p class="lede">Six configurations, one golden set of {qcount} questions over {corpus} RBI Master
  Directions. A hit means the passage carrying the answer was surfaced, not just the right document.</p>
  <p class="meta">Corpus fetched 27 Dec 2026 &middot; {stats['chars']/1e6:.1f}M characters &middot; {stats['chunks']:,} chunks &middot;
  results replayed from committed runs, no live model calls</p>
  <table>
    <thead><tr>
      <th>Configuration</th><th class="num">R@5</th><th class="num">R@10</th><th class="num">Doc R@5</th>
      <th class="num">MRR</th><th class="num">p50 ms</th><th class="num">p95 ms</th>
      <th class="num">Empty</th><th class="num">Lex R@5</th><th class="num">Para R@5</th>
    </tr></thead>
    <tbody>{''.join(rows)}</tbody>
  </table>
  <h2>Where they fail</h2>
  <p class="lede">Paraphrase questions that missed the top five. The lexical split reuses the
  document's own words; these do not.</p>
  {''.join(miss_blocks)}
  <footer>Built from <code>results/*.json</code>. Regenerate with <code>python3 scripts/build_site.py</code>.
  Corpus and golden set are fetched and verified by <code>scripts/setup.py</code>.</footer>
</main></body></html>"""
    os.makedirs(os.path.join(ROOT, "site"), exist_ok=True)
    open(os.path.join(ROOT, "site", "index.html"), "w").write(page)
    print("wrote site/index.html", f"({len(names)} configs, best={best})")


if __name__ == "__main__":
    main()
