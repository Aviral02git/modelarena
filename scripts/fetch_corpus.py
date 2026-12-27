#!/usr/bin/env python3
"""Fetch the RBI Master Directions listing and download every master direction PDF.

Writes data/manifest.json (committed) and data/raw_pdfs/<md_id>.pdf (gitignored).
"""
import hashlib, html, json, os, re, sys, time, urllib.request

BASE = "https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx"
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122 Safari/537.36"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw_pdfs")


def get(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def clean(s):
    s = re.sub(r"<[^>]+>", " ", s)
    s = html.unescape(s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def parse_listing(page):
    """Return list of dicts: md_id, title, updated, date, pdf_url."""
    out = []
    date = None
    for row in re.split(r"<tr[^>]*>", page):
        head = re.search(r'<b>([A-Z][^<]{2,80})</b>', row)
        if head and not re.search(r"ViewMasDirections", row):
            txt = clean(head.group(1))
            if re.match(r"^[A-Z][a-z]{2} \d{2}, \d{4}$", txt):
                date = txt
            continue
        m = re.search(r'<a class="link2" href=BS_ViewMasDirections\.aspx\?id=(\d+)>(.*?)</a>', row, re.S)
        if not m:
            continue
        md_id, raw_title = m.group(1), m.group(2)
        title = clean(raw_title)
        updated = None
        um = re.search(r"Updated as on ([A-Za-z]+ \d{2}, \d{4})", title)
        if um:
            updated = um.group(1)
        title = re.sub(r"\(?\s*Updated as on [A-Za-z]+ \d{2}, \d{4}\s*\)?", "", title).strip(" ()")
        pm = re.search(r"href='(https://rbidocs\.rbi\.org\.in/rdocs/notification/PDFs/[^']+)'", row)
        out.append({
            "md_id": md_id,
            "title": title,
            "updated": updated,
            "listed_date": date,
            "pdf_url": pm.group(1) if pm else None,
            "page_url": f"https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx?id={md_id}",
        })
    return out


def main(listing_only=True):
    os.makedirs(RAW, exist_ok=True)
    page = get(BASE).decode("utf-8", "replace")
    rows = parse_listing(page)
    # dedupe on md_id, keep the entry that carries a pdf url
    by_id = {}
    for r in rows:
        cur = by_id.get(r["md_id"])
        if cur is None or (not cur["pdf_url"] and r["pdf_url"]):
            by_id[r["md_id"]] = r
    items = sorted(by_id.values(), key=lambda r: int(r["md_id"]))
    print(f"listing entries: {len(rows)}  unique md ids: {len(items)}")
    ok = fail = skip = 0
    if listing_only:
        for it in items:
            it["status"] = "listed"
        manifest = {
            "source": "RBI Master Directions",
            "listing_url": BASE,
            "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "counts": {"listed": len(items)},
            "note": "Text is fetched from each master direction page by fetch_pages.py. "
                    "PDF URLs are recorded for provenance; --pdfs downloads them where reachable.",
            "documents": items,
        }
        json.dump(manifest, open(os.path.join(ROOT, "data", "manifest.json"), "w"), indent=1)
        print("listed", len(items), "documents -> data/manifest.json")
        return
    for i, it in enumerate(items, 1):
        path = os.path.join(RAW, f"{it['md_id']}.pdf")
        it["pdf_path"] = os.path.relpath(path, ROOT)
        if not it["pdf_url"]:
            it["status"] = "no_pdf_link"; skip += 1
            continue
        if os.path.exists(path) and os.path.getsize(path) > 1000:
            it["status"] = "cached"; ok += 1
        else:
            try:
                blob = get(it["pdf_url"], timeout=90)
                if blob[:4] != b"%PDF":
                    raise ValueError(f"not a pdf ({blob[:40]!r})")
                open(path, "wb").write(blob)
                it["status"] = "ok"; ok += 1
                time.sleep(0.15)
            except Exception as e:
                it["status"] = "error"; it["error"] = str(e)[:200]; fail += 1
        if os.path.exists(path):
            it["bytes"] = os.path.getsize(path)
            it["sha256"] = hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]
        if i % 50 == 0:
            print(f"  {i}/{len(items)} ok={ok} fail={fail}", flush=True)
    manifest = {
        "source": "RBI Master Directions",
        "listing_url": BASE,
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "counts": {"listed": len(items), "downloaded": ok, "failed": fail, "skipped": skip},
        "documents": items,
    }
    json.dump(manifest, open(os.path.join(ROOT, "data", "manifest.json"), "w"), indent=1)
    print("counts:", manifest["counts"])


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdfs", action="store_true", help="also download every PDF (needs rbidocs reachable)")
    main(listing_only=not ap.parse_args().pdfs)
