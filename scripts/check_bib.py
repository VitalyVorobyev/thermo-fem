#!/usr/bin/env python3
"""Check that every entry in book/src/references.bib exists and matches its record.

DOIs are resolved through Crossref (DataCite as fallback), arXiv IDs through arXiv.
Verified entries are remembered in book/references.lock, so only new or changed ones
use the network. ISBN and URL-only entries must carry a `note` saying how they were checked.

Usage: check_bib.py [--offline]    --offline fails if an entry is not yet verified
"""
import concurrent.futures
import hashlib
import json
import pathlib
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
BIB, LOCK, SRC = ROOT / "book/src/references.bib", ROOT / "book/references.lock", ROOT / "book/src"


def parse(text):
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,(.*?)\n\}", text, re.S):
        fields = dict(
            (k.lower(), re.sub(r"\s+", " ", v).strip())
            for k, v in re.findall(r"(\w+)\s*=\s*[{\"](.*?)[}\"]\s*,?\s*(?=\n|$)", m[3], re.S)
        )
        yield m[2], fields


def words(s):
    s = re.sub(r"\\[a-zA-Z]+|\\.|<[^>]+>|\$", "", s)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return set(re.findall(r"[a-z0-9]{3,}", s))


def fetch(url, accept="application/json"):
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "bib-check/1.0", "Accept": accept})
            return urllib.request.urlopen(req, timeout=20).read()
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500:
                raise
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(3 * 2**attempt)
    raise RuntimeError("no answer after 5 attempts")


def record(fields):
    """Return (title, years) registered for the entry."""
    if doi := fields.get("doi"):
        quoted = urllib.parse.quote(urllib.parse.unquote(doi))
        try:
            m = json.loads(fetch(f"https://api.crossref.org/works/{quoted}"))["message"]
            # Not "published-online": for old papers that is the year of digitization.
            years = {p[0][0] for k in ("issued", "published-print") if (p := m.get(k, {}).get("date-parts")) and p[0][0]}
            return " ".join(m.get("title", []) + m.get("subtitle", [])), years
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
        a = json.loads(fetch(f"https://api.datacite.org/dois/{quoted}"))["data"]["attributes"]
        return a["titles"][0]["title"], {a["publicationYear"]}
    feed = fetch(f"https://export.arxiv.org/api/query?id_list={fields['eprint']}").decode()
    entry = feed.split("<entry>")[1]
    return re.search(r"<title>(.*?)</title>", entry, re.S)[1], {int(y) for y in re.findall(r"<(?:published|updated)>(\d{4})", entry)}


def verify(key, fields):
    missing = [f for f in ("title", "year") if f not in fields]
    if missing or not ({"author", "editor", "organization"} & fields.keys()):
        return f"{key}: missing {missing or 'author'}"
    if "doi" not in fields and "eprint" not in fields:
        return None if "note" in fields else f"{key}: no doi/eprint and no note on how it was checked"
    try:
        title, years = record(fields)
    except Exception as e:
        return f"{key}: cannot resolve ({e})"
    a, b = words(fields["title"]), words(title)
    if len(a & b) < 0.6 * min(len(a), len(b)) or not a & b:
        return f"{key}: title mismatch, registered as '{title}'"
    if years and min(abs(int(fields["year"]) - y) for y in years) > 1:
        return f"{key}: year {fields['year']}, registered as {sorted(years)}"
    return None


def main():
    entries = list(parse(BIB.read_text()))
    keys = [k for k, _ in entries]
    errors = [f"{k}: duplicate key" for k in {k for k in keys if keys.count(k) > 1}]
    declared = len(re.findall(r"^@\w+\s*\{", BIB.read_text(), re.M))
    if declared != len(entries):
        errors.append(f"parsed {len(entries)} of {declared} entries; check formatting")
    cited = set()
    for page in SRC.rglob("*.md"):
        cited |= set(re.findall(r"@@([\w:-]+)", page.read_text()))
        for group in re.findall(r"\{\{\s*#cite\s+([^}]+)\}\}", page.read_text()):
            cited |= set(group.split())
    errors += [f"{k}: cited but not in references.bib" for k in sorted(cited - set(keys))]
    errors += [f"{k}: never cited" for k in sorted(set(keys) - cited)]

    lock = json.loads(LOCK.read_text()) if LOCK.exists() else {}
    digest = {k: hashlib.sha256(json.dumps(f, sort_keys=True).encode()).hexdigest()[:16] for k, f in entries}
    todo = [(k, f) for k, f in entries if lock.get(k) != digest[k]]
    if "--offline" in sys.argv:
        errors += [f"{k}: not verified yet, run scripts/check_bib.py" for k, _ in todo]
    else:
        # Two at a time: Crossref rejects larger bursts.
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            for (k, _), problem in zip(todo, pool.map(lambda e: verify(*e), todo)):
                if problem:
                    errors.append(problem)
                else:
                    lock[k] = digest[k]
        LOCK.write_text(json.dumps({k: lock[k] for k in sorted(digest) if k in lock}, indent=1) + "\n")
    print("\n".join(errors) if errors else f"{len(entries)} references verified")
    sys.exit(bool(errors))


if __name__ == "__main__":
    main()
