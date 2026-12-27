#!/usr/bin/env python3
"""Chunk the corpus and build a SQLite FTS5 index (BM25).

    python3 scripts/build_index.py            # uses data/text/*.txt + data/manifest.json
    python3 scripts/build_index.py --stats    # print index stats only

Chunks are ~900 characters with 150 characters of overlap, split on paragraph
boundaries where possible, so a retrieved unit is a passage a person can read.
"""
import argparse, json, os, re, sqlite3, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEXT = os.path.join(ROOT, "data", "text")
DB = os.path.join(ROOT, "data", "index.sqlite")
TARGET = 1600
OVERLAP = 200


def clean(text):
    text = re.sub(r"^\s*Master Directions\s*\(\s*\d+\s*kb\s*\)\s*", "", text)
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    return text.strip()


def split_sentences(text):
    """Sentence-ish units. RBI prose is dense; clause numbers and abbreviations
    are left inside the unit on purpose, a chunk is a reading unit not a parse."""
    text = re.sub(r"\n+", " ", text)
    parts = re.split(r"(?<=[.;:])\s+(?=[A-Z(0-9\u2018\"\u201c])", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_doc(text, target=TARGET, overlap=OVERLAP):
    units = split_sentences(text)
    chunks, buf = [], ""
    for u in units:
        if not buf:
            buf = u
        elif len(buf) + len(u) + 1 <= target:
            buf = buf + " " + u
        else:
            chunks.append(buf)
            tail = buf[-overlap:]
            cut = tail.find(" ")
            tail = tail[cut + 1:] if 0 <= cut < 60 else tail
            buf = (tail + " " + u).strip()
    if buf:
        chunks.append(buf)
    # second pass: any chunk still far over target gets hard-split
    out = []
    for c in chunks:
        while len(c) > target * 2:
            out.append(c[: target * 2])
            c = c[target * 2 - overlap:]
        out.append(c)
    return out


def build(target=TARGET, overlap=OVERLAP, db=DB):
    global TARGET, OVERLAP
    TARGET, OVERLAP = target, overlap
    man = json.load(open(os.path.join(ROOT, "data", "manifest.json")))
    if os.path.exists(db):
        os.remove(db)
    con = sqlite3.connect(db)
    con.executescript("""
        CREATE TABLE docs(doc_id TEXT PRIMARY KEY, title TEXT, updated TEXT, listed_date TEXT,
                          page_url TEXT, pdf_url TEXT, chars INT, chunks INT);
        CREATE TABLE chunks(id INTEGER PRIMARY KEY, doc_id TEXT, idx INT, start INT, text TEXT);
        CREATE VIRTUAL TABLE chunks_fts USING fts5(text, content='chunks', content_rowid='id', tokenize='unicode61');
    """)
    t0 = time.time()
    total = 0
    for d in man["documents"]:
        p = os.path.join(TEXT, f"{d['md_id']}.txt")
        if not os.path.exists(p):
            continue
        text = clean(open(p, encoding="utf-8").read())
        if len(text) < 500:
            continue
        cs = chunk_doc(text)
        con.execute("INSERT INTO docs VALUES(?,?,?,?,?,?,?,?)",
                    (d["md_id"], d["title"], d.get("updated"), d.get("listed_date"),
                     d.get("page_url"), d.get("pdf_url"), len(text), len(cs)))
        off = 0
        for i, ctext in enumerate(cs):
            con.execute("INSERT INTO chunks(doc_id,idx,start,text) VALUES(?,?,?,?)",
                        (d["md_id"], i, off, ctext))
            off += max(1, len(ctext) - OVERLAP)
            total += 1
    con.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")
    con.commit()
    import json as _json
    _json.dump({"docs": con.execute("select count(*) from docs").fetchone()[0], "chunks": total,
                "chars": con.execute("select sum(chars) from docs").fetchone()[0],
                "target_chars": TARGET, "overlap": OVERLAP},
               open(os.path.join(ROOT, "data", "index_stats.json"), "w"), indent=1)
    print(f"docs={con.execute('select count(*) from docs').fetchone()[0]} chunks={total} "
          f"chars={con.execute('select sum(chars) from docs').fetchone()[0]} "
          f"build={time.time()-t0:.1f}s db={os.path.getsize(db)/1e6:.1f}MB")
    con.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stats", action="store_true")
    ap.add_argument("--target", type=int, default=TARGET)
    ap.add_argument("--overlap", type=int, default=OVERLAP)
    ap.add_argument("--db", default=DB)
    a = ap.parse_args()
    if a.stats:
        con = sqlite3.connect(DB)
        print(con.execute("select count(*), sum(chunks) from docs").fetchone())
        print(con.execute("select count(*), avg(length(text)) from chunks").fetchone())
    else:
        build(a.target, a.overlap, a.db)
