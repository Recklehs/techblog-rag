#!/bin/bash
# 매일 백업: pg_dump -Fc -> /srv/data/backups/techblog_<UTC 시각>.dump, 최근 KEEP 개(기본 7)만 남긴다.
# cron (hs): 30 4 * * * $HOME/techblog-rag/deploy/db/backup.sh >> /srv/data/backups/backup.log 2>&1
set -euo pipefail
KEEP=${KEEP:-7}
DIR=/srv/data/backups
mkdir -p "$DIR"
cd "$(dirname "$0")"
set -a; . ./.env; set +a
f="$DIR/techblog_$(date -u +%Y%m%dT%H%M%SZ).dump"
docker exec techblog-pg pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Fc > "$f.part"
mv "$f.part" "$f"
echo "$(date -u +%FT%TZ) $f $(stat -c %s "$f") bytes"
# 회전: 이름이 techblog_*.dump 인 파일만, 최신 KEEP 개를 뺀 나머지를 지운다
find "$DIR" -maxdepth 1 -name 'techblog_*.dump' -type f -printf '%T@ %p\n' | sort -rn | tail -n +$((KEEP + 1)) | cut -d' ' -f2- |
  while read -r old; do echo "rotate: $old"; rm -f -- "$old"; done
