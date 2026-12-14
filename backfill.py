"""
추가 수집 (2026-11-29 승인분). 결정 기록 D-001 "추가 수집" 항목.

원칙
- data/posts.jsonl 은 건드리지 않는다(진행 중인 청크 격자·리랭커 실험이 쓰는 데이터). 새 글은
  data/posts_addon_2026-11-29.jsonl 에 같은 형식으로 쓴다. 합치기·청킹·임베딩은 따로 승인받는다.
- 정당한 경로만 쓴다: 사이트맵, RSS, 공개 페이지. robots.txt 를 지키고 사이트당 약 1초 간격.
  봇 차단(WAF 챌린지, 403)을 우회하지 않는다. 글 페이지가 막히면 그 사이트는 멈추고 기록한다.
- 본문 추출과 인코딩 처리는 collect.py 와 같다(charset 없으면 UTF-8, trafilatura).
- 중복 제거: posts.jsonl 과 addon 파일에 이미 있는 URL, 그리고 "회사 + 제목 + 본문 앞 300자(공백 제거)"가 같은 글.

사이트별 방법
- planetscale: 블로그 사이트맵(https://planetscale.com/blog/sitemap.xml). robots.txt 전체 허용.
- uber: 미국 영어 사이트맵(www_uber_com-us_en-c*-sitemap.xml)의 /us/en/blog/ 글. 각 글 페이지에 들어 있는
  자기 categoryIds 를 사이트 공통 카테고리 표(ID, slug)로 바꿔서, slug 가 "engineering" 이거나
  "engineering/..." 인 글만 남긴다(엔지니어링 하위 분류: backend, data, mobile, web, security, uber-ai,
  culture, pubs, aarhus). 하위 분류는 tags 에 남겨 나중에 culture 등을 따로 거를 수 있게 한다.
  Uber 는 requests 기본 헤더(Accept: */*)에 406 을 돌려주므로 표준 헤더 Accept: text/html 를 붙인다
  (User-Agent 는 그대로, 우회 아님).
- dropbox: 사이트맵. 이전에 AWS WAF 챌린지(HTTP 202, 빈 응답)를 받았으므로 3초 간격으로 천천히 하고,
  202/403 이 한 번이라도 나오면 즉시 멈춘다.
- netflix: Medium 커스텀 도메인이라 글 페이지가 403. 우회하지 않으므로 이번에도 수집하지 않는다
  (RSS 최근 글은 이미 posts.jsonl 에 있다).
사용법: python backfill.py [--only planetscale uber dropbox] [--limit N]
"""

import argparse
import html as htmllib
import json
import re
import threading
import time
import urllib.parse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import requests
import trafilatura

from collect import HEADERS, MIN_TEXT_CHARS, dup_key, norm, post_id

ROOT = Path(__file__).parent
BASE = ROOT / "data" / "posts.jsonl"
OUT = ROOT / "data" / "posts_addon_2026-11-29.jsonl"          # --out 으로 바꾼다 (2차: posts_addon_2026-11-29b.jsonl)
DEDUP_FILES = [ROOT / "data" / "posts_addon_2026-11-29.jsonl", ROOT / "data" / "posts_addon_2026-11-29b.jsonl"]
LOG = ROOT / "data" / "backfill_2026-11-29.log"
MAX_RETRIES, BACKOFF_BASE, BACKOFF_MAX = 5, 2.0, 120.0       # 429·5xx·네트워크 시간 초과: 2s, 4s, 8s ... 최대 120s, Retry-After 우선
HTML_HEADERS = {**HEADERS, "Accept": "text/html,application/xhtml+xml", "Accept-Language": "en-US,en;q=0.9"}
lock = threading.Lock()


class Blocked(Exception):
    pass


def log(msg):
    line = f"{datetime.now(timezone.utc).strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with lock, LOG.open("a") as f:
        f.write(line + "\n")


def get_with_backoff(url, headers):
    """429·5xx·시간 초과·연결 오류는 지수 백오프(+지터)로 최대 5번 다시 시도한다. Retry-After 가 있으면 따른다.
    봇 차단(202/403/챌린지)은 여기서 재시도하지 않는다(fetch 가 바로 Blocked 로 멈춘다)."""
    import random
    for attempt in range(MAX_RETRIES + 1):
        try:
            r = requests.get(url, headers=headers, timeout=30)
        except (requests.Timeout, requests.ConnectionError) as e:
            if attempt == MAX_RETRIES:
                raise
            wait = min(BACKOFF_MAX, BACKOFF_BASE * 2 ** attempt) * random.uniform(0.8, 1.2)
            log(f"  재시도 {attempt + 1}/{MAX_RETRIES} ({type(e).__name__}) {wait:.0f}s 대기: {url}")
            time.sleep(wait)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            if attempt == MAX_RETRIES:
                return r
            ra = r.headers.get("Retry-After", "")
            wait = float(ra) if ra.isdigit() else min(BACKOFF_MAX, BACKOFF_BASE * 2 ** attempt) * random.uniform(0.8, 1.2)
            wait = min(wait, BACKOFF_MAX)
            log(f"  재시도 {attempt + 1}/{MAX_RETRIES} (HTTP {r.status_code}) {wait:.0f}s 대기: {url}")
            time.sleep(wait)
            continue
        return r
    return r


def fetch(url, headers=HTML_HEADERS, block_codes=(403, 202, 429)):
    r = get_with_backoff(url, headers)
    if r.status_code in block_codes or (r.status_code == 200 and not r.content):
        raise Blocked(f"HTTP {r.status_code} {url}")
    # 봇 차단 챌린지로 리다이렉트되면 차단으로 본다 (예: Uber 는 def.uber.com/.../challenge 로 307, 2026-11-29 확인)
    #   주의: 글 주소 자체에 "challenge" 가 들어가는 경우가 있다(예: toss.tech/article/2022-product-designer-challenge).
    #   그래서 "다른 주소로 리다이렉트됐고 그 주소에 challenge 가 있을 때"만 차단으로 본다.
    redirected = bool(r.history) and r.url.rstrip("/") != url.rstrip("/")
    if (redirected and "challenge" in r.url) or any("challenge" in h.headers.get("location", "") and
                                                     h.headers.get("location", "").rstrip("/") != url.rstrip("/")
                                                     for h in r.history) or "botdefense" in r.text[:3000]:
        raise Blocked(f"bot challenge redirect {url} -> {r.url[:80]}")
    r.raise_for_status()
    if "charset" not in r.headers.get("content-type", "").lower():
        r.encoding = "utf-8"   # collect.py 와 같은 인코딩 처리
    return r


def sitemap_locs(url):
    return re.findall(r"<loc>\s*(?:<!\[CDATA\[)?\s*([^<\]\s]+)", fetch(url, headers=HEADERS).text)


class Store:
    def __init__(self):
        self.urls, self.keys = set(), set()
        for path in [BASE, OUT] + [p for p in DEDUP_FILES if p != OUT]:
            if path.exists():
                for line in path.open():
                    if line.strip():
                        r = json.loads(line)
                        self.urls.add(norm(r["url"]))
                        self.keys.add(dup_key(r))
        self.f = OUT.open("a")

    def has(self, url):
        with lock:
            return norm(url) in self.urls

    def save(self, rec):
        with lock:
            self.urls.add(norm(rec["url"]))
            k = dup_key(rec)
            if k in self.keys:
                return False
            self.keys.add(k)
            self.f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self.f.flush()
            return True


def extract_page(html_text, url):
    text = trafilatura.extract(html_text, include_comments=False, include_tables=True, favor_precision=True)
    meta = trafilatura.extract_metadata(html_text)
    return text, (meta.title if meta and meta.title else ""), (meta.date if meta and meta.date else None)


def record(company, url, title, published, text, tags):
    return {"id": post_id(url), "company": company, "lang": "en", "url": url, "domain": urllib.parse.urlparse(url).netloc,
            "tags": tags, "collected_at": datetime.now(timezone.utc).isoformat(), "title": title,
            "published": published, "text": text}


def run_simple(company, urls, store, delay, limit, stats):
    """사이트맵 URL 목록을 차례로 받아 저장. 차단 응답이 나오면 그 사이트를 멈춘다."""
    todo = [u for u in urls if not store.has(u)][: limit or None]
    log(f"[{company}] 후보 {len(urls)}개 중 새 URL {len(todo)}개")
    for n, u in enumerate(todo, 1):
        try:
            r = fetch(u)
            text, title, date = extract_page(r.text, u)
            if not text or len(text) < MIN_TEXT_CHARS:
                stats[company]["short_or_empty"] += 1
            elif store.save(record(company, u, title, date, text, [])):
                stats[company]["saved"] += 1
            else:
                stats[company]["duplicate"] += 1
        except Blocked as e:
            stats[company]["blocked"] += 1
            log(f"[{company}] 차단 응답, 이 사이트 중단: {e}")
            return
        except Exception as e:
            stats[company]["error"] += 1
            log(f"[{company}] 실패 {u}: {type(e).__name__} {str(e)[:120]}")
        if n % 50 == 0:
            log(f"[{company}] 진행 {n}/{len(todo)} {dict(stats[company])}")
        time.sleep(delay)


def uber_categories(page):
    dec = urllib.parse.unquote(htmllib.unescape(page))
    return {m[1]: m[4] for m in re.finditer(
        r'\{"ID":"([0-9a-f-]{36})","name":"([^"]*)","originalName":"[^"]*","parentID":"([0-9a-f-]{36})","slug":"([^"]*)"', dec)}


def uber_post_categories(page, url):
    t = htmllib.unescape(page)
    path = "/" + urllib.parse.urlparse(url).path.rstrip("/").split("/")[-1] + "/"
    for m in re.finditer(r'"categoryIds":\[([^\]]*)\].{0,600}?"pattern":"([^"]*)"', t, re.S):
        if m[2] == path:
            return re.findall(r'"([0-9a-f-]{36})"', m[1])
    return None


def run_uber(store, limit, stats):
    urls = []
    for s in ("us_en-c", "us_en-c2", "us_en-c3"):
        urls += [u for u in sitemap_locs(f"https://www.uber.com/www_uber_com-{s}-sitemap.xml")
                 if re.match(r"^https://www\.uber\.com/us/en/blog/[^/]+/$", u)]   # 글만 (색인·분류 페이지 제외)
        time.sleep(1.0)
    urls = sorted(set(urls))
    todo = [u for u in urls if not store.has(u)][: limit or None]
    log(f"[uber] 블로그 URL {len(urls)}개 중 새 URL {len(todo)}개 (엔지니어링 분류만 저장)")
    cats = {}
    for n, u in enumerate(todo, 1):
        try:
            page = fetch(u).text
            if not cats or True:
                cats.update(uber_categories(page))
            ids = uber_post_categories(page, u)
            if ids is None:
                stats["uber"]["no_category_data"] += 1
            else:
                slugs = [cats.get(i, "?") for i in ids]
                eng = [s for s in slugs if s == "engineering" or s.startswith("engineering/")]
                if not eng:
                    stats["uber"]["skipped_non_engineering"] += 1
                    for s in slugs:
                        stats["uber_skip_category"][s.split("/")[0]] += 1
                else:
                    text, title, date = extract_page(page, u)
                    m = re.search(r'"publishedAt":"([^"]+)"', htmllib.unescape(page))
                    date = date or (m[1] if m else None)
                    for s in eng:
                        stats["uber_engineering_subcategory"][s] += 1
                    if not text or len(text) < MIN_TEXT_CHARS:
                        stats["uber"]["short_or_empty"] += 1
                    elif store.save(record("uber", u, title, date, text, eng)):
                        stats["uber"]["saved"] += 1
                    else:
                        stats["uber"]["duplicate"] += 1
        except Blocked as e:
            stats["uber"]["blocked"] += 1
            log(f"[uber] 차단 응답, 중단: {e}")
            return
        except Exception as e:
            stats["uber"]["error"] += 1
            log(f"[uber] 실패 {u}: {type(e).__name__} {str(e)[:120]}")
        if n % 100 == 0:
            log(f"[uber] 진행 {n}/{len(todo)} {dict(stats['uber'])}")
        time.sleep(1.0)


# ---------- 2차 추가 수집 (2026-11-29b) ----------

def run_list_pages(company, list_url_fmt, link_re, base, store, delay, limit, stats, tags_fn=lambda u: [], max_pages=400):
    """목록 페이지 ?page=N 을 새 링크가 없을 때까지 돌며 글 URL 을 모은 뒤 받는다."""
    urls, pg = [], 1
    while pg <= max_pages:
        try:
            html_text = fetch(list_url_fmt.format(page=pg)).text
        except Blocked as e:
            log(f"[{company}] 목록 차단, 중단: {e}")
            return
        new = [base + m for m in re.findall(link_re, html_text)]
        new = [u for u in dict.fromkeys(new) if u not in urls]
        if not new:
            break
        urls += new
        pg += 1
        time.sleep(delay)
    log(f"[{company}] 목록 {pg - 1}쪽에서 글 URL {len(urls)}개")
    run_urls(company, urls, store, delay, limit, stats, tags_fn)


def run_urls(company, urls, store, delay, limit, stats, tags_fn=lambda u: [], lang="en"):
    todo = [u for u in urls if not store.has(u)][: limit or None]
    log(f"[{company}] 후보 {len(urls)}개 중 새 URL {len(todo)}개")
    for n, u in enumerate(todo, 1):
        try:
            r = fetch(u)
            text, title, date = extract_page(r.text, u)
            if not text or len(text) < MIN_TEXT_CHARS:
                stats[company]["short_or_empty"] += 1
            else:
                rec = record(company, u, title, date, text, tags_fn(u))
                rec["lang"] = lang
                stats[company]["saved" if store.save(rec) else "duplicate"] += 1
        except Blocked as e:
            stats[company]["blocked"] += 1
            log(f"[{company}] 차단 응답, 이 사이트 중단: {e}")
            return
        except Exception as e:
            stats[company]["error"] += 1
            log(f"[{company}] 실패 {u}: {type(e).__name__} {str(e)[:120]}")
        if n % 50 == 0:
            log(f"[{company}] 진행 {n}/{len(todo)} {dict(stats[company])}")
        time.sleep(delay)


def run_toss(store, limit, stats):
    """toss.tech: 사이트맵·robots.txt 없음(404). 분류별 목록 페이지(?page=N)로 전체 글을 모은다. 분류는 tags 에 남긴다."""
    cat_of = {}
    for cat in ("engineering", "design", "product"):
        pg, seen = 1, set()
        while pg <= 400:
            try:
                html_text = fetch(f"https://toss.tech/category/{cat}?page={pg}").text
            except Blocked as e:
                log(f"[toss] 목록 차단, 중단: {e}")
                return
            links = [m for m in dict.fromkeys(re.findall(r'href="(/article/[^"#?]+)"', html_text)) if m not in seen]
            if not links:
                break
            for m in links:
                seen.add(m)
                cat_of.setdefault("https://toss.tech" + m, cat)
            pg += 1
            time.sleep(1.0)
        log(f"[toss] 분류 {cat}: 목록 {pg - 1}쪽, 글 {len(seen)}개")
    urls = sorted(cat_of)
    log(f"[toss] 전체 글 URL {len(urls)}개 (분류별: {dict(Counter(cat_of.values()))})")
    run_urls("toss", urls, store, 1.0, limit, stats, lambda u: [f"category/{cat_of[u]}"], lang="ko")


def run_kakaobank(store, limit, stats):
    """tech.kakaobank.com: Hugo 사이트. sitemap.xml 의 /posts/<slug>/ 글 (상대 경로). robots.txt 없음(S3 AccessDenied)."""
    locs = sitemap_locs("https://tech.kakaobank.com/sitemap.xml")
    urls = sorted({("https://tech.kakaobank.com" + l if l.startswith("/") else l) for l in locs
                   if re.match(r"^(https://tech\.kakaobank\.com)?/posts/[^/]+/$", l)})
    run_urls("kakaobank", urls, store, 1.0, limit, stats, lang="ko")


def run_airbnb(store, limit, stats):
    """airbnb.tech: Airbnb 공식 기술 블로그(WordPress). 공개 WordPress REST API 로 글 목록·본문을 받는다.
    medium.com/airbnb-engineering 은 403 이라 쓰지 않는다."""
    import html as h
    posts, page = [], 1
    while True:
        r = get_with_backoff(f"https://airbnb.tech/wp-json/wp/v2/posts?per_page=50&page={page}"
                             "&_fields=link,title,date,content,categories", {**HEADERS, "Accept": "application/json"})
        if r.status_code == 400:   # 마지막 쪽 다음
            break
        if r.status_code in (202, 403):
            log(f"[airbnb] API 차단 HTTP {r.status_code}, 중단")
            return
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        posts += batch
        if page >= int(r.headers.get("X-WP-TotalPages", page)):
            break
        page += 1
        time.sleep(1.0)
    log(f"[airbnb] API 글 {len(posts)}개")
    for p in posts[: limit or None]:
        u = p["link"]
        if store.has(u):
            continue
        text = trafilatura.extract(f"<html><body>{p['content']['rendered']}</body></html>", include_tables=True)
        title = h.unescape(re.sub(r"<[^>]+>", "", p["title"]["rendered"]))
        if not text or len(text) < MIN_TEXT_CHARS:
            stats["airbnb"]["short_or_empty"] += 1
            continue
        path = re.match(r"https://airbnb\.tech/([^/]+)/", u)
        rec = record("airbnb", u, title, p["date"], text, [f"category/{path[1]}"] if path else [])
        stats["airbnb"]["saved" if store.save(rec) else "duplicate"] += 1


def run_daangn(store, limit, stats):
    """careers.daangn.com/blog: 당근 공식 채용·문화 블로그(Medium 이 아닌 공식 사이트). 사이트 안에 있는 글만 받는다
    (목록의 외부 카드는 medium.com 으로 가므로 403, 받지 않는다). 채용·문화 글이 많아 tags 에 careers_blog 를 붙인다."""
    html_text = fetch("https://careers.daangn.com/blog/").text
    urls = sorted({"https://careers.daangn.com" + m for m in re.findall(r'href="(/blog/post/[^"#?]+)"', html_text)})
    run_urls("daangn", urls, store, 1.0, limit, stats, lambda u: ["careers_blog"], lang="ko")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["planetscale", "uber", "dropbox"])
    ap.add_argument("--out", help="출력 파일 (기본 data/posts_addon_2026-11-29.jsonl)")
    ap.add_argument("--limit", type=int, default=0, help="사이트당 최대 글 수 (시험용)")
    a = ap.parse_args()
    global OUT
    if a.out:
        OUT = ROOT / a.out
    store = Store()
    stats = {k: Counter() for k in ("planetscale", "uber", "dropbox", "uber_skip_category", "uber_engineering_subcategory",
                                    "toss", "kakaobank", "airbnb", "daangn")}
    jobs = []
    if "planetscale" in a.only:
        jobs.append(lambda: run_simple("planetscale", [u for u in sitemap_locs("https://planetscale.com/blog/sitemap.xml")
                                                       if re.match(r"^https://planetscale\.com/blog/[^/]+/?$", u)],
                                       store, 1.0, a.limit, stats))
    if "dropbox" in a.only:
        jobs.append(lambda: run_simple("dropbox", [u for u in sitemap_locs("https://dropbox.tech/sitemap.xml")
                                                   if re.match(r"^https://dropbox\.tech/(?!authors/|configurations/)[a-z-]+/[^/]+$", u)],
                                       store, 3.0, a.limit, stats))
    if "uber" in a.only:
        jobs.append(lambda: run_uber(store, a.limit, stats))
    for name, fn in (("toss", run_toss), ("kakaobank", run_kakaobank), ("airbnb", run_airbnb), ("daangn", run_daangn)):
        if name in a.only:
            jobs.append(lambda fn=fn: fn(store, a.limit, stats))
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        for f in [pool.submit(j) for j in jobs]:
            f.result()
    store.f.close()
    summary = {k: dict(v) for k, v in stats.items()}
    log("요약 " + json.dumps(summary, ensure_ascii=False))
    (ROOT / "data" / (OUT.stem.replace("posts_addon_", "backfill_") + "_run_summary.json")).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
