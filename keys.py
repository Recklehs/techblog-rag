"""API 키 읽기. 환경변수에 없으면 프로젝트 루트의 .env 에서 읽는다.
- .env 는 KEY=VALUE 줄 형식, 권한 600, .gitignore 에 들어 있다. 예시는 .env.example.
- 키 값은 절대 출력하지 않는다. 오류 메시지에는 변수 이름만 쓴다.
"""
import os
from pathlib import Path

ENV_FILE = Path(__file__).parent / ".env"


def get_key(name: str) -> str | None:
    if os.environ.get(name):
        return os.environ[name]
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text().splitlines():
            k, sep, v = line.strip().partition("=")
            if sep and k.strip() == name and not k.strip().startswith("#"):
                return v.strip().strip('"').strip("'") or None
    return None
