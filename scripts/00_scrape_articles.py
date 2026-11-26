"""Step 0: collect headline + article pairs from news RSS feeds.

For every feed in feeds.yaml the script reads the list of recent items (headline,
link, date), downloads each article page, extracts the main text with trafilatura
and appends one JSON line per article to data/raw/articles.jsonl.

Run it repeatedly (e.g. every few hours): RSS feeds only show the latest items,
and URLs that were already collected (or failed) are skipped.

    python scripts/00_scrape_articles.py
    python scripts/00_scrape_articles.py --limit-per-feed 5 --only bbc guardian

Politeness: robots.txt is respected, requests to one domain are spaced out,
the User-Agent identifies a student research script. The output stays in data/raw/
(git-ignored). Only the script, feeds.yaml and a small sample go to the public repo.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import feedparser
import requests
import trafilatura
import yaml

GUARDIAN_API = "https://content.guardianapis.com"
ROOT = Path(__file__).resolve().parent.parent  # project root, independent of the working directory
DEFAULT_UA = "Mozilla/5.0 (compatible; headline-consistency-student-research/0.1)"


# --------------------------------------------------------------------------- helpers
def url_id(url: str) -> str:
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def clean_url(url: str) -> str:
    """Drop the fragment and common tracking parameters so one article has one URL."""
    parsed = urlparse(url.strip())
    query = "&".join(
        part for part in parsed.query.split("&")
        if part and not part.lower().startswith(("utm_", "at_", "ocid", "cmp", "ito", "xrs", "taid"))
    )
    return parsed._replace(query=query, fragment="").geturl()


class Politeness:
    """robots.txt cache plus a minimum delay between requests to the same domain."""

    def __init__(self, session: requests.Session, delay: float, timeout: float):
        self.session = session
        self.delay = delay
        self.timeout = timeout
        self._robots: dict[str, RobotFileParser | None] = {}
        self._last: dict[str, float] = {}
        self._lock = threading.Lock()
        self._domain_locks: dict[str, threading.Lock] = {}

    def _domain_lock(self, domain: str) -> threading.Lock:
        with self._lock:
            return self._domain_locks.setdefault(domain, threading.Lock())

    def allowed(self, url: str) -> bool:
        parsed = urlparse(url)
        base = f"{parsed.scheme}://{parsed.netloc}"
        with self._domain_lock(parsed.netloc):
            if base not in self._robots:
                self._robots[base] = self._load_robots(base)
            parser = self._robots[base]
        if parser is None:  # robots.txt could not be read reliably -> stay away
            return False
        return parser.can_fetch(self.session.headers["User-Agent"], url)

    def _load_robots(self, base: str) -> RobotFileParser | None:
        try:
            resp = self.session.get(base + "/robots.txt", timeout=self.timeout)
        except requests.RequestException:
            return None
        if resp.status_code >= 500:
            return None
        parser = RobotFileParser()
        if resp.status_code >= 400:  # no robots.txt -> everything allowed
            parser.parse([])
        else:
            parser.parse(resp.text.splitlines())
        return parser

    def get(self, url: str) -> requests.Response:
        domain = urlparse(url).netloc
        with self._domain_lock(domain):
            wait = self.delay - (time.monotonic() - self._last.get(domain, 0.0))
            if wait > 0:
                time.sleep(wait)
            try:
                return self.session.get(url, timeout=self.timeout)
            finally:
                self._last[domain] = time.monotonic()


# --------------------------------------------------------------------------- scraping
def feed_items(feed: dict, polite: Politeness, limit: int) -> list[dict]:
    """Return [{'title', 'link', 'published', 'summary'}, ...] for one feed."""
    resp = polite.get(feed["url"])
    resp.raise_for_status()
    parsed = feedparser.parse(resp.content)
    items = []
    for entry in parsed.entries[:limit]:
        link = entry.get("link")
        title = (entry.get("title") or "").strip()
        if not link or not title:
            continue
        items.append({
            "title": title,
            "link": clean_url(link),
            "published": entry.get("published") or entry.get("updated") or "",
            "summary": html.unescape(re.sub(r"<[^>]+>", " ", entry.get("summary") or "")).strip(),
        })
    return items


def fetch_article(item: dict, feed: dict, polite: Politeness, min_chars: int) -> tuple[dict | None, str]:
    """Download and extract one article. Returns (record, "") or (None, reason)."""
    url = item["link"]
    if not polite.allowed(url):
        return None, "blocked_by_robots_txt"
    try:
        resp = polite.get(url)
    except requests.RequestException as exc:
        return None, f"request_error: {type(exc).__name__}"
    if resp.status_code != 200:
        return None, f"http_{resp.status_code}"
    text = trafilatura.extract(
        resp.text, url=url, include_comments=False, include_tables=False, favor_precision=True
    )
    if not text:
        return None, "no_text_extracted"
    if len(text) < min_chars:
        return None, f"too_short({len(text)})"
    meta = trafilatura.extract_metadata(resp.text, default_url=url)
    return {
        "id": url_id(url),
        "source": feed["name"],
        "feed_url": feed["url"],
        "url": url,
        "published": item["published"],
        "fetched_at": now_iso(),
        "headline": item["title"],            # headline as shown in the feed
        "page_title": (meta.title if meta else "") or "",  # title found on the page itself
        "feed_summary": item["summary"],       # teaser from the RSS feed (if any)
        "text": text,                          # extracted article body
        "n_chars": len(text),
    }, ""


def read_known_ids(*paths: Path) -> set[str]:
    known: set[str] = set()
    for path in paths:
        if path.exists():
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    try:
                        known.add(json.loads(line)["id"])
                    except (json.JSONDecodeError, KeyError):
                        continue
    return known


def append_jsonl(path: Path, record: dict, lock: threading.Lock) -> None:
    with lock, path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def scrape_feed(feed, polite, known, known_lock, out_ok, out_fail, write_lock, limit, min_chars):
    stats = {"feed": feed["name"], "items": 0, "new": 0, "failed": 0, "skipped_known": 0, "error": ""}
    try:
        items = feed_items(feed, polite, limit)
    except Exception as exc:  # dead feed, blocked, bad XML ...
        stats["error"] = f"{type(exc).__name__}: {exc}"[:150]
        return stats
    stats["items"] = len(items)
    for item in items:
        uid = url_id(item["link"])
        with known_lock:
            if uid in known:
                stats["skipped_known"] += 1
                continue
            known.add(uid)
        record, reason = fetch_article(item, feed, polite, min_chars)
        if record:
            append_jsonl(out_ok, record, write_lock)
            stats["new"] += 1
        else:
            append_jsonl(out_fail, {
                "id": uid, "source": feed["name"], "url": item["link"],
                "headline": item["title"], "reason": reason, "fetched_at": now_iso(),
            }, write_lock)
            stats["failed"] += 1
    return stats


def strip_html(value: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", " ", value or "")).strip()


def scrape_guardian(cfg, key, session, timeout, known, known_lock, out_ok, out_fail, write_lock, min_chars):
    """The Guardian blocks RSS scraping, but offers an official API (free developer key).

    Per section it asks for the newest articles page by page until `per_section` new ones are
    collected (or `max_pages` pages were read). The API returns headline and full body text, so
    no HTML parsing is needed. The key is never written to the output files.
    """
    stats = {"feed": "guardian_api", "items": 0, "new": 0, "failed": 0, "skipped_known": 0, "error": ""}
    base = cfg.get("api_base", GUARDIAN_API).rstrip("/")
    per_section = int(cfg.get("per_section", 60))
    max_pages = int(cfg.get("max_pages", 10))
    for section in cfg.get("sections", []):
        new_in_section, page = 0, 1
        while new_in_section < per_section and page <= max_pages:
            params = {
                "api-key": key, "section": section, "tag": "type/article", "order-by": "newest",
                "show-fields": "headline,trailText,bodyText", "page-size": 50, "page": page,
            }
            if cfg.get("from_date"):
                params["from-date"] = cfg["from_date"]
            try:
                resp = session.get(base + "/search", params=params, timeout=timeout)
            except requests.RequestException as exc:
                stats["error"] = f"{type(exc).__name__} in section {section}"
                return stats
            time.sleep(1.1)  # stay far below the per-minute limit of the developer key
            if resp.status_code in (401, 403):
                stats["error"] = f"HTTP {resp.status_code}: the API key was rejected"
                return stats
            if resp.status_code == 429:
                stats["error"] = "HTTP 429: daily quota of the key is used up, try again tomorrow"
                return stats
            if resp.status_code != 200:
                stats["error"] = f"HTTP {resp.status_code} in section {section}"
                return stats
            data = resp.json().get("response", {})
            for res in data.get("results", []):
                if res.get("type") != "article":
                    continue
                stats["items"] += 1
                url = clean_url(res["webUrl"])
                uid = url_id(url)
                with known_lock:
                    if uid in known:
                        stats["skipped_known"] += 1
                        continue
                    known.add(uid)
                fields = res.get("fields", {})
                headline = (fields.get("headline") or res.get("webTitle") or "").strip()
                text = (fields.get("bodyText") or "").strip()
                if len(text) < min_chars or not headline:
                    append_jsonl(out_fail, {
                        "id": uid, "source": f"guardian_{section}", "url": url, "headline": headline,
                        "reason": f"too_short({len(text)})", "fetched_at": now_iso(),
                    }, write_lock)
                    stats["failed"] += 1
                    continue
                append_jsonl(out_ok, {
                    "id": uid, "source": f"guardian_{section}", "feed_url": f"{base}/search?section={section}",
                    "url": url, "published": res.get("webPublicationDate", ""), "fetched_at": now_iso(),
                    "headline": headline, "page_title": res.get("webTitle", ""),
                    "feed_summary": strip_html(fields.get("trailText", "")), "text": text,
                    "n_chars": len(text),
                }, write_lock)
                stats["new"] += 1
                new_in_section += 1
            if page >= int(data.get("pages", page)):
                break
            page += 1
    return stats


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--feeds", default=str(ROOT / "feeds.yaml"), help="YAML file with the feed list")
    ap.add_argument("--out", default=str(ROOT / "data" / "raw"), help="output directory (git-ignored)")
    ap.add_argument("--limit-per-feed", type=int, default=50, help="max items taken from one feed")
    ap.add_argument("--only", nargs="*", default=None, help="only feeds whose name starts with these")
    ap.add_argument("--delay", type=float, default=2.0, help="seconds between requests to one domain")
    ap.add_argument("--timeout", type=float, default=20.0)
    ap.add_argument("--min-chars", type=int, default=500, help="drop extracted texts shorter than this")
    ap.add_argument("--guardian-key", default=None, help="Guardian API key (or env GUARDIAN_API_KEY)")
    ap.add_argument("--workers", type=int, default=8, help="feeds processed in parallel")
    args = ap.parse_args()

    config = yaml.safe_load(Path(args.feeds).read_text(encoding="utf-8"))
    feeds = config["feeds"]
    if args.only:
        feeds = [f for f in feeds if f["name"].startswith(tuple(args.only))]
    if not feeds and not (config.get("guardian") and args.only):
        raise SystemExit("No feeds selected.")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_ok, out_fail = out_dir / "articles.jsonl", out_dir / "scrape_failures.jsonl"
    known = read_known_ids(out_ok, out_fail)
    print(f"{len(feeds)} feeds, {len(known)} URLs already known")

    session = requests.Session()
    session.headers["User-Agent"] = config.get("user_agent", DEFAULT_UA)
    polite = Politeness(session, args.delay, args.timeout)
    known_lock, write_lock = threading.Lock(), threading.Lock()

    guardian_cfg = config.get("guardian")
    guardian_key = args.guardian_key or os.environ.get("GUARDIAN_API_KEY")
    use_guardian = bool(guardian_cfg) and (not args.only or any("guardian_api".startswith(p) for p in args.only))
    if use_guardian and not guardian_key:
        print("Guardian skipped: no API key (set the environment variable GUARDIAN_API_KEY).")
        use_guardian = False

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(scrape_feed, f, polite, known, known_lock, out_ok, out_fail,
                        write_lock, args.limit_per_feed, args.min_chars)
            for f in feeds
        ]
        if use_guardian:
            futures.append(pool.submit(
                scrape_guardian, guardian_cfg, guardian_key, requests.Session(), args.timeout,
                known, known_lock, out_ok, out_fail, write_lock, args.min_chars))
        results = [fut.result() for fut in futures]

    total_new = sum(r["new"] for r in results)
    print(f"\n{'feed':28} {'items':>5} {'new':>5} {'fail':>5} {'known':>5}")
    for r in results:
        note = f"  FEED ERROR: {r['error']}" if r["error"] else ""
        print(f"{r['feed']:28} {r['items']:>5} {r['new']:>5} {r['failed']:>5} {r['skipped_known']:>5}{note}")
    print(f"\nNew articles this run: {total_new}. Total in {out_ok}: {len(read_known_ids(out_ok))}")
    print(f"Failures (for the failure journal) are logged in {out_fail}")


if __name__ == "__main__":
    main()
