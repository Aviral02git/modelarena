#!/usr/bin/env python3
"""Fetch each RBI Master Direction page and extract its body text.

Page HTML -> data/html/<md_id>.html, body text -> data/text/<md_id>.txt.
Pages that only carry a PDF link come out thin; fetch_pdf_text.py fills those.
"""
import html, json, os, re, sys
from concurrent.futures import ThreadPoolExecutor
import urllib.request

UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122 Safari/537.36"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HTML = os.path.join(ROOT, "data", "html")
TEXT = os.path.join(ROOT, "data", "text")
PAGE = "https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx?id={}"


def get(url, timeout=45):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "text/html,*/*"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def body_text(page):
    i = page.find('<div id="annual"')
    if i < 0:
        i = page.find('<div role="main"')
    if i < 0:
        return ""
    chunk = page[i:]
    for marker in ('<div id="footer"', 'class="footer', '<footer', 'id="divFooter"'):
        j = chunk.find(marker)
        if j > 0:
            chunk = chunk[:j]
    chunk = re.sub(r"<script.*?</script>", " ", chunk, flags=re.S | re.I)
    chunk = re.sub(r"<style.*?</style>", " ", chunk, flags=re.S | re.I)
    chunk = re.sub(r"<(br|/p|/div|/tr|/h[1-6]|/li)[^>]*>", "\n", chunk, flags=re.I)
    chunk = re.sub(r"<[^>]+>", " ", chunk)
    chunk = html.unescape(chunk)
    chunk = re.sub(r"[ \t\u00a0]+", " ", chunk)
    chunk = re.sub(r"\n\s*\n\s*\n+", "\n\n", chunk)
    return chunk.strip()


def one(md_id):
    hp = os.path.join(HTML, f"{md_id}.html")
    tp = os.path.join(TEXT, f"{md_id}.txt")
    if os.path.exists(tp) and os.path.getsize(tp) > 200:
        return md_id, os.path.getsize(tp), "cached"
    try:
        page = get(PAGE.format(md_id))
    except Exception as e:
        return md_id, 0, f"error:{str(e)[:80]}"
    open(hp, "w", encoding="utf-8").write(page)
    text = body_text(page)
    open(tp, "w", encoding="utf-8").write(text)
    return md_id, len(text), "ok"


def main():
    os.makedirs(HTML, exist_ok=True); os.makedirs(TEXT, exist_ok=True)
    man = json.load(open(os.path.join(ROOT, "data", "manifest.json")))
    ids = [d["md_id"] for d in man["documents"]]
    stats = {}
    with ThreadPoolExecutor(max_workers=12) as ex:
        for md_id, n, st in ex.map(one, ids):
            stats[st.split(":")[0]] = stats.get(st.split(":")[0], 0) + 1
            if st.startswith("error"):
                print("ERR", md_id, st, flush=True)
    sizes = [os.path.getsize(os.path.join(TEXT, f"{i}.txt")) for i in ids if os.path.exists(os.path.join(TEXT, f"{i}.txt"))]
    print("status:", stats)
    print("text files:", len(sizes), "total MB:", round(sum(sizes) / 1e6, 1))
    print("thin (<4000 chars):", sum(1 for s in sizes if s < 4000))
    print("substantial (>=4000):", sum(1 for s in sizes if s >= 4000))


if __name__ == "__main__":
    main()
