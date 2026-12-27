#!/usr/bin/env python3
"""Retrievers for the ModelArena harness.

Every retriever exposes search(question, k) -> [(chunk_id, doc_id, score)].
Scores are comparable only inside one retriever; fusion happens in RRF.
"""
import os, re, sqlite3

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB = os.environ.get("MODELARENA_DB") or os.path.join(ROOT, "data", "index.sqlite")
EMB = os.path.join(ROOT, "data", "emb.npy")

STOP = set("""a an the of to in for on by and or is are was were be been shall must may
with from that this these those it its as at into if any all such other than which who
what when where how does do did not no under over within during after before per""".split())

# Domain vocabulary expansion. Regulatory text says "asset reconstruction company"
# where a reader asks "ARC", and the reverse. Deterministic on purpose: no model
# call, no rate limit, and the whole table fits on one screen.
SYNONYMS = {
    "arc": ["asset reconstruction company"], "arcs": ["asset reconstruction company"],
    "nofhc": ["non operative financial holding company", "promoter"],
    "nbfc": ["non banking financial company"], "nbfcs": ["non banking financial company"],
    "mfi": ["micro finance institution", "microfinance"], "mfis": ["micro finance institution"],
    "p2p": ["peer to peer lending platform"], "mgc": ["mortgage guarantee company"],
    "hfc": ["housing finance company", "housing finance"], "cic": ["core investment company"],
    "spd": ["standalone primary dealer"], "pd": ["primary dealer"],
    "sfb": ["small finance bank"], "sfbs": ["small finance bank"],
    "ucb": ["urban co-operative bank"], "rcb": ["rural co-operative bank"],
    "rrb": ["regional rural bank"], "psl": ["priority sector lending"],
    "anbc": ["adjusted net bank credit"], "npa": ["non performing asset"],
    "crar": ["capital to risk weighted assets ratio", "capital adequacy"],
    "car": ["capital adequacy ratio"], "ccf": ["credit conversion factor"],
    "mta": ["minimum transfer amount"], "mrr": ["minimum retention requirement"],
    "scn": ["show cause notice"], "fmr": ["fraud monitoring return"],
    "io": ["internal ombudsman"], "kyc": ["know your customer"],
    "smf": ["small and marginal farmer"], "ncf": ["non corporate farmer"],
    "cp": ["commercial paper"], "ncd": ["non convertible debenture", "debenture"],
    "gsec": ["government securities"], "retail": ["individual"],
    "savings": ["savings bank account"], "fraud": ["fraudulent"],
}


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def terms_of(question, keep_stop=False):
    toks = re.findall(r"[a-z0-9][a-z0-9.\-/%]*", question.lower())
    toks = [t.strip(".-/") for t in toks if t.strip(".-/")]
    return [t for t in toks if keep_stop or t not in STOP]


class BM25:
    def __init__(self, mode="or", keep_stopwords=False, expand=False):
        self.con = sqlite3.connect(DB, check_same_thread=False)
        self.mode = mode
        self.keep_stop = keep_stopwords
        self.expand = expand

    def query_string(self, question):
        toks = terms_of(question, self.keep_stop)
        if self.expand:
            extra = []
            for t in list(toks):
                for syn in SYNONYMS.get(t, []):
                    extra.extend(syn.split())
            toks = toks + [t for t in extra if t not in toks]
        if not toks:
            return None
        joiner = " OR " if self.mode == "or" else " AND "
        return joiner.join(f'"{t}"' for t in toks)

    def search(self, question, k=10):
        q = self.query_string(question)
        if not q:
            return []
        sql = ("SELECT c.id, c.doc_id, bm25(chunks_fts) AS s FROM chunks_fts "
               "JOIN chunks c ON c.id = chunks_fts.rowid WHERE chunks_fts MATCH ? "
               "ORDER BY s LIMIT ?")
        try:
            return [(r[0], r[1], -r[2]) for r in self.con.execute(sql, (q, k))]
        except sqlite3.OperationalError:
            return []


class Dense:
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        from fastembed import TextEmbedding
        self.model = TextEmbedding(model_name=model_name, threads=1)
        self.mat = np.load(EMB, mmap_mode="r")
        self.ids = np.load(os.path.join(ROOT, "data", "emb_ids.npy"))
        self.docids = dict(sqlite3.connect(DB).execute("SELECT id, doc_id FROM chunks"))

    def search(self, question, k=10):
        q = np.array(list(self.model.embed([question]))[0], dtype=np.float32)
        q /= (np.linalg.norm(q) + 1e-9)
        scores = np.asarray(self.mat @ q, dtype=np.float32)
        k = min(k, len(scores) - 1)
        top = np.argpartition(-scores, k)[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(self.ids[i]), self.docids[int(self.ids[i])], float(scores[i])) for i in top]


class RRF:
    """Reciprocal rank fusion of several retrievers."""

    def __init__(self, retrievers, k_const=60, depth=50):
        self.retrievers = retrievers
        self.k_const = k_const
        self.depth = depth

    def search(self, question, k=10):
        agg, docs = {}, {}
        for r in self.retrievers:
            for rank, (cid, doc, _s) in enumerate(r.search(question, self.depth), 1):
                agg[cid] = agg.get(cid, 0.0) + 1.0 / (self.k_const + rank)
                docs[cid] = doc
        ranked = sorted(agg.items(), key=lambda x: -x[1])[:k]
        return [(cid, docs[cid], s) for cid, s in ranked]


class Rerank:
    """Cross-encoder rerank of a first-stage candidate list."""

    def __init__(self, base, model_name="Xenova/ms-marco-MiniLM-L-6-v2", depth=50):
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        self.base = base
        self.model = TextCrossEncoder(model_name=model_name)
        self.depth = depth
        self.con = sqlite3.connect(DB, check_same_thread=False)

    def search(self, question, k=10):
        cands = self.base.search(question, self.depth)
        if not cands:
            return []
        texts = []
        for cid, _doc, _s in cands:
            row = self.con.execute("SELECT text FROM chunks WHERE id=?", (cid,)).fetchone()
            texts.append((row[0][:1200] if row else "") or " ")
        scores = list(self.model.rerank(question, texts))
        order = sorted(range(len(cands)), key=lambda i: -scores[i])[:k]
        return [(cands[i][0], cands[i][1], float(scores[i])) for i in order]


def build(cfg):
    t = cfg["type"]
    base_kw = dict(mode=cfg.get("query_mode", "or"), keep_stopwords=cfg.get("keep_stopwords", False),
                   expand=cfg.get("expand", False))
    model = cfg.get("model", "sentence-transformers/all-MiniLM-L6-v2")
    if t == "bm25":
        return BM25(**base_kw)
    if t == "dense":
        return Dense(model)
    if t == "hybrid":
        return RRF([BM25(**base_kw), Dense(model)], depth=cfg.get("depth", 50))
    if t == "hybrid_rerank":
        base = RRF([BM25(**base_kw), Dense(model)], depth=cfg.get("depth", 50))
        return Rerank(base, cfg.get("reranker", "Xenova/ms-marco-MiniLM-L-6-v2"),
                      depth=cfg.get("rerank_depth", 50))
    raise SystemExit(f"unknown config type {t}")
