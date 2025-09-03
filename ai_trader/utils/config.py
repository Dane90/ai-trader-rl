from dataclasses import dataclass
from typing import Optional
import yaml, os


@dataclass
class Config:
    raw: dict

    @staticmethod
    def load(path: str) -> "Config":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}  # 빈 파일/문서 방어
        return Config(raw=data)

    def get(self, *keys, default=None, fallback=None):
        # fallback 별칭 지원 (default가 없고 fallback만 주면 default로 사용)
        if default is None and fallback is not None:
            default = fallback

        cur = self.raw
        for k in keys:
            if isinstance(cur, dict) and k in cur:
                cur = cur[k]
            else:
                return default
        return cur
