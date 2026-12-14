"""추가 수집 글 합치기 (D-012). posts.jsonl 은 건드리지 않는다.
입력: data/posts_addon_2026-11-29.jsonl, data/posts_addon_2026-11-29b.jsonl, data/addon_tech_filter.csv (D-001 기술 글 필터)
규칙: 필터 대상 글(CSV 에 있는 219개)은 include=True 만 남기고, 대상이 아닌 글은 모두 남긴다.
출력: data/posts_addon_merged.jsonl, data/posts_addon_merged.manifest.json (출처·필터·회사별 개수·sha256)
실행: python merge_addon.py
"""
import collections
import csv
import hashlib
import json
from pathlib import Path

D = Path(__file__).parent / "data"
SRC = ["posts_addon_2026-11-29.jsonl", "posts_addon_2026-11-29b.jsonl"]
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    filt = {r["post_id"]: r for r in csv.DictReader((D / "addon_tech_filter.csv").open(encoding="utf-8-sig"))}
    base_ids = {json.loads(l)["id"] for l in (D / "posts.jsonl").open() if l.strip()}
    out, seen, stat = [], set(), collections.Counter()
    per_src = {}
    for name in SRC:
        rows = [json.loads(l) for l in (D / name).open() if l.strip()]
        kept = 0
        for p in rows:
            assert p["id"] not in base_ids and p["id"] not in seen, f"중복 id {p['id']}"
            assert all(p.get(k) for k in ("id", "company", "text", "title")), p["id"]
            f = filt.get(p["id"])
            if f is not None:
                assert f["source_file"].endswith(name), p["id"]
                stat[f"filtered_{'include' if f['include'] == 'True' else 'exclude_' + f['status']}"] += 1
                if f["include"] != "True":
                    continue
            else:
                stat["not_filtered"] += 1
            seen.add(p["id"])
            out.append(p)
            kept += 1
        per_src[name] = {"posts": len(rows), "kept": kept, "sha256": sha(D / name)}
    assert len([i for i in filt if i in seen]) == sum(1 for r in filt.values() if r["include"] == "True")
    dst = D / "posts_addon_merged.jsonl"
    with dst.open("w") as f:
        for p in out:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    by_co = collections.Counter(p["company"] for p in out)
    manifest = {"output": str(dst.relative_to(D.parent)), "n_posts": len(out), "sha256": sha(dst),
                "sources": per_src, "filter": {"file": "data/addon_tech_filter.csv", "sha256": sha(D / "addon_tech_filter.csv"), **stat},
                "base_corpus": {"file": "data/posts.jsonl", "n_posts": len(base_ids), "sha256": sha(D / "posts.jsonl")},
                "corpus_v2_posts": len(base_ids) + len(out),
                "by_company": dict(sorted(by_co.items(), key=lambda x: -x[1]))}
    (D / "posts_addon_merged.manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in manifest.items() if k != "by_company"}, indent=2, ensure_ascii=False))
    print(manifest["by_company"])


if __name__ == "__main__":
    main()
