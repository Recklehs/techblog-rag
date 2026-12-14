"""
1단계: 기술 블로그 글 수집기

흐름
  1. sources.json 의 각 블로그에서 글 URL 목록을 모은다.
     - feed      : RSS/Atom 피드 (최근 글 10~50개 정도)
     - sitemap   : (선택) 사이트맵 XML. 과거 글까지 모을 때 사용.
                   include 정규식에 맞는 URL만 글로 취급한다.
     - pages     : (선택) 사이트맵이 없는 블로그의 목록 페이지들.
                   template 의 {n} 에 range 범위 숫자를 넣어 페이지를 받고,
                   link_regex 에 맞는 링크만 글로 취급한다.
     - wp_api    : (선택) 워드프레스 REST API. 100개씩 페이지를 넘기며 글 링크를 받는다.
     - disabled  : true 면 이 블로그는 건너뛴다.
  2. 각 글 페이지를 내려받아 trafilatura 로 본문만 추출한다.
     (메뉴, 광고, 댓글 같은 잡음을 제거)
     - api       : (선택) 페이지가 자바스크립트로 그려져서 HTML 에 본문이 없는 블로그는
                   JSON API 로 본문을 직접 받는다. {id} 자리에 URL 끝 숫자가 들어간다.
  3. data/posts.jsonl 에 한 줄에 글 하나씩 저장한다.
     이미 저장된 URL은 건너뛰므로, 중간에 끊겨도 다시 실행하면 이어서 한다.

블로그(사이트)마다 스레드를 하나씩 써서 동시에 수집한다.
한 사이트 안에서는 여전히 순서대로, DELAY_SEC 씩 쉬면서 요청하므로 상대 서버에 부담이 적다.

사용법
  pip install -r requirements.txt
  python collect.py                    # 전체
  python collect.py --only toss kakao  # 일부 블로그만
  python collect.py --limit 5          # 블로그당 5개만 (테스트용)
"""

import argparse
import gzip
import hashlib
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse

import feedparser
import requests
import trafilatura
from bs4 import BeautifulSoup

ROOT = Path(__file__).parent
OUT = ROOT / "data" / "posts.jsonl"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; techblog-rag/0.1; personal research)"}
DELAY_SEC = 1.0          # 같은 사이트에 연속 요청할 때 쉬는 시간 (예의상)
MIN_TEXT_CHARS = 500     # 이보다 짧은 본문은 글이 아니라고 보고 버린다
WORKERS = 8              # 동시에 수집할 블로그 수
PROGRESS_EVERY = 50      # 블로그마다 이 개수만큼 처리할 때마다 진행 상황 출력


def post_id(url: str) -> str:
    return hashlib.sha1(url.encode()).hexdigest()[:16]


def norm(url: str) -> str:
    """같은 글인지 비교할 때 쓰는 URL. 끝의 / 차이는 무시한다."""
    return url.split("?")[0].rstrip("/")


def new_item(url: str) -> dict:
    """제목/날짜를 모르는 상태의 글 후보 (본문을 받을 때 채운다)."""
    return {"url": url.split("?")[0], "title": "", "published": None, "feed_html": "", "tags": []}


def get(url: str) -> requests.Response:
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    # 헤더에 charset 이 없으면 requests 가 ISO-8859-1 로 읽어 한글·따옴표가 깨진다(line, kurly, cloudflare 일부). D-001 참고.
    if "charset" not in r.headers.get("content-type", "").lower():
        r.encoding = "utf-8"
    return r


# ---------- 1. URL 목록 모으기 ----------

def from_feed(src: dict) -> list[dict]:
    feed = feedparser.parse(get(src["feed"]).content)
    items = []
    for e in feed.entries:
        url = e.get("link")
        if not url:
            continue
        # 피드에 본문 전체가 들어있으면 페이지를 다시 받지 않아도 된다
        html = (e.get("content") or [{}])[0].get("value") or e.get("summary", "")
        published = None
        t = e.get("published_parsed") or e.get("updated_parsed")
        if t:
            published = datetime(*t[:6], tzinfo=timezone.utc).isoformat()
        items.append({
            "url": url.split("?")[0],
            "title": e.get("title", "").strip(),
            "published": published,
            "feed_html": html,
            "tags": [t.get("term") for t in e.get("tags", []) if t.get("term")],
        })
    return items


def from_sitemap(src: dict, seen_maps: set | None = None) -> list[dict]:
    """사이트맵(인덱스 포함)을 재귀로 따라가며 include 패턴에 맞는 URL을 모은다."""
    seen_maps = seen_maps or set()
    pattern = re.compile(src.get("include", ".*"))
    todo, urls = [src["sitemap"]], []
    while todo:
        sm = todo.pop()
        if sm in seen_maps:
            continue
        seen_maps.add(sm)
        body = get(sm).content
        if sm.endswith(".gz"):
            body = gzip.decompress(body)
        # <loc><![CDATA[https://...]]></loc> 처럼 CDATA 로 감싼 사이트맵도 있다 (예: 우아한형제들)
        locs = re.findall(rb"<loc>\s*(?:<!\[CDATA\[)?\s*(.*?)\s*(?:\]\]>)?\s*</loc>", body)
        for loc in (l.decode().strip() for l in locs):
            if loc.endswith(".xml") or loc.endswith(".xml.gz"):
                todo.append(loc)
            elif pattern.search(loc):
                urls.append(new_item(loc))
        time.sleep(DELAY_SEC)
    return urls


def from_pages(src: dict) -> list[dict]:
    """목록 페이지들의 <a href> 중 link_regex 에 맞는 링크를 모은다."""
    pattern = re.compile(src["link_regex"])
    tmpl, (start, end) = src["pages"]["template"], src["pages"]["range"]
    urls = {}
    for n in range(start, end + 1):
        page = tmpl.format(n=n)
        html = get(page).text
        for href in re.findall(r'href=["\']([^"\']+)["\']', html):
            url = urljoin(page, href).split("?")[0].split("#")[0]   # 상대경로 -> 절대경로
            if pattern.search(url):
                urls.setdefault(url, new_item(url))                 # 중복 제거
        time.sleep(DELAY_SEC)
    return list(urls.values())


def from_wp_api(src: dict) -> list[dict]:
    """워드프레스 REST API 로 전체 글 링크를 받는다 (100개씩)."""
    urls, page, total_pages = [], 1, 1
    while page <= total_pages:
        r = get(f"{src['wp_api']}?per_page=100&page={page}&_fields=link")
        total_pages = int(r.headers.get("X-WP-TotalPages", 1))   # 전체 페이지 수를 응답 헤더로 알려준다
        urls += [new_item(p["link"]) for p in r.json()]
        page += 1
        time.sleep(DELAY_SEC)
    return urls


def list_items(src: dict) -> list[dict]:
    """설정된 모든 방법으로 URL 을 모으고, 같은 글은 하나만 남긴다.
    피드를 먼저 넣으므로, 겹치면 제목/날짜/본문이 있는 피드 쪽이 남는다."""
    items = from_feed(src) if src.get("feed") else []
    for key, fn in (("sitemap", from_sitemap), ("pages", from_pages), ("wp_api", from_wp_api)):
        if src.get(key):
            items += fn(src)
    unique = {}
    for i in items:
        unique.setdefault(norm(i["url"]), i)
    return list(unique.values())


# ---------- 2. 본문 추출 ----------

def html_to_text(html: str) -> str:
    """HTML 조각을 글자로. trafilatura 가 실패하면 BeautifulSoup 으로 태그만 걷어낸다."""
    text = trafilatura.extract(f"<html><body>{html}</body></html>", include_tables=True)
    if not text or len(text) < MIN_TEXT_CHARS:
        text = BeautifulSoup(html, "html.parser").get_text("\n").strip()
    return text


def extract_api(src: dict, item: dict) -> dict | None:
    """JSON API 로 본문 받기 (예: 카카오. 페이지가 자바스크립트로 그려져 HTML 에 본문이 없다)."""
    m = re.search(r"(\d+)/?$", item["url"])
    if not m:
        return None
    data = get(src["api"].format(id=m.group(1))).json()
    data = data.get("data", data)            # {"data": {...}} 로 한 번 감싼 API 도 있다
    time.sleep(DELAY_SEC)
    text = html_to_text(data.get("content") or "")
    if len(text) < MIN_TEXT_CHARS:
        return None
    tags = [t.get("name") if isinstance(t, dict) else t for t in data.get("tags") or []]
    return {
        "title": data.get("title") or item["title"],
        "published": data.get("releaseDate") or item["published"],
        "tags": [t for t in tags if t] or item["tags"],
        "text": text,
    }


def extract(src: dict, item: dict) -> dict | None:
    if src.get("api"):
        return extract_api(src, item)
    text, meta = None, None
    # 피드 본문이 충분히 길면 그걸 쓰고, 아니면 원문 페이지를 받는다
    if len(item["feed_html"]) > 3000:
        text = trafilatura.extract(item["feed_html"], include_comments=False)
    if not text or len(text) < MIN_TEXT_CHARS:
        html = get(item["url"]).text
        text = trafilatura.extract(html, include_comments=False, include_tables=True,
                                   favor_precision=True)
        meta = trafilatura.extract_metadata(html)
        time.sleep(DELAY_SEC)
    if not text or len(text) < MIN_TEXT_CHARS:
        return None
    return {
        "title": item["title"] or (meta.title if meta and meta.title else ""),
        "published": item["published"] or (meta.date if meta and meta.date else None),
        "text": text,
    }


# ---------- 3. 저장 ----------

def dup_key(rec: dict) -> tuple:
    """같은 글 판별용 키: 회사 + 제목 + 본문 앞 300자(공백 제거).
    제목만 보면 '올해의 오픈소스 정리' 같은 매년 같은 제목의 다른 글까지 지워지므로 본문도 본다."""
    return (rec["company"], rec["title"], re.sub(r"\s+", "", rec["text"])[:300])


def load_seen() -> tuple[set[str], set[tuple]]:
    """이미 저장된 글의 URL (norm 적용) 과 dup_key. 다시 실행하면 이 글들은 건너뛴다."""
    urls, titles = set(), set()
    if OUT.exists():
        with OUT.open() as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    urls.add(norm(r["url"]))
                    titles.add(dup_key(r))
    return urls, titles


class Store:
    """여러 스레드가 같은 파일에 쓰므로, 한 번에 한 스레드만 쓰도록 잠금(lock)을 건다."""

    def __init__(self):
        OUT.parent.mkdir(parents=True, exist_ok=True)
        self.seen, self.titles = load_seen()
        self.lock = threading.Lock()
        self.f = OUT.open("a")

    def has(self, url: str) -> bool:
        with self.lock:
            return norm(url) in self.seen

    def save(self, rec: dict) -> bool:
        """저장하면 True. 같은 블로그에 제목·본문이 같은 글이 이미 있으면 저장하지 않고 False.
        (예: 뱅크샐러드는 피드는 corp.banksalad.com, 사이트맵은 blog.banksalad.com 이라
        URL 은 달라도 같은 글이다)"""
        key = dup_key(rec)
        with self.lock:
            self.seen.add(norm(rec["url"]))
            if key in self.titles:
                return False
            self.titles.add(key)
            self.f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self.f.flush()
            return True


def collect_source(src: dict, store: Store, limit: int) -> tuple:
    """블로그 하나를 처음부터 끝까지 수집한다. (스레드 하나가 이 함수를 맡는다)"""
    name = src["company"]
    try:
        items = list_items(src)
    except Exception as ex:
        print(f"[{name}] 목록 수집 실패: {ex}", flush=True)
        return (name, 0, 0, 0, f"목록 실패: {type(ex).__name__}")

    if limit:
        items = items[:limit]
    todo = [i for i in items if not store.has(i["url"])]
    print(f"[{name}] 후보 {len(items)}개 중 새 글 {len(todo)}개 수집 시작", flush=True)

    saved = skipped = 0
    for n, item in enumerate(todo, 1):
        try:
            body = extract(src, item)
        except Exception as ex:
            print(f"  [{name}] 실패 {item['url']}: {ex}", flush=True)
            body = None
        if body:
            is_new = store.save({
                "id": post_id(item["url"]),
                "company": name,
                "lang": src["lang"],
                "url": item["url"],
                "domain": urlparse(item["url"]).netloc,
                "tags": body.pop("tags", None) or item["tags"],
                "collected_at": datetime.now(timezone.utc).isoformat(),
                **body,
            })
        if body and is_new:
            saved += 1
        else:
            skipped += 1
        if n % PROGRESS_EVERY == 0:
            print(f"  [{name}] 진행 {n}/{len(todo)} (저장 {saved}, 제외 {skipped})", flush=True)

    print(f"[{name}] 완료: 후보 {len(items)}개, 저장 {saved}개, 제외 {skipped}개", flush=True)
    return (name, len(items), saved, skipped, "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="이 company 들만 수집")
    ap.add_argument("--limit", type=int, default=0, help="블로그당 최대 글 수 (0=무제한)")
    args = ap.parse_args()

    sources = json.loads((ROOT / "sources.json").read_text())
    sources = [s for s in sources if not s.get("disabled")]
    if args.only:
        sources = [s for s in sources if s["company"] in args.only]

    store = Store()
    # 블로그마다 스레드 하나. 결과는 sources 순서대로 돌아온다.
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        report = list(pool.map(lambda s: collect_source(s, store, args.limit), sources))
    store.f.close()

    print("\n=== 요약 ===")
    for name, n, s, k, err in report:
        print(f"{name:12s} 후보 {n:5d}  저장 {s:5d}  제외 {k:5d}  {err}")
    print(f"총 저장된 글: {sum(1 for _ in OUT.open())}개 -> {OUT}")


if __name__ == "__main__":
    main()
