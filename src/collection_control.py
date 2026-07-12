from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class CollectionPolicy:
    default_pause_seconds: int
    cooldown_after_error_seconds: int
    round_limit: int
    retry_backoff_seconds: list[int]
    resume_state_path: Path


class ResumeState:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data = self._load()

    def _load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"datasets": {}, "last_round_finished_at": None}
        return json.loads(self.path.read_text(encoding='utf-8'))

    def save(self) -> None:
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding='utf-8')

    def dataset_state(self, name: str) -> dict[str, Any]:
        return self.data.setdefault('datasets', {}).setdefault(name, {
            'status': 'pending',
            'attempt_count': 0,
            'last_attempt_at': None,
            'last_success_at': None,
            'cooldown_until': None,
            'last_error': None,
        })

    def mark_attempt(self, name: str) -> None:
        state = self.dataset_state(name)
        state['attempt_count'] += 1
        state['last_attempt_at'] = int(time.time())
        self.save()

    def mark_success(self, name: str) -> None:
        state = self.dataset_state(name)
        now = int(time.time())
        state['status'] = 'success'
        state['last_success_at'] = now
        state['cooldown_until'] = None
        state['last_error'] = None
        self.save()

    def mark_error(self, name: str, error: str, cooldown_seconds: int) -> None:
        state = self.dataset_state(name)
        now = int(time.time())
        state['status'] = 'cooldown'
        state['last_error'] = error
        state['cooldown_until'] = now + cooldown_seconds
        self.save()

    def is_available(self, name: str) -> bool:
        state = self.dataset_state(name)
        cooldown_until = state.get('cooldown_until')
        if not cooldown_until:
            return True
        return int(time.time()) >= int(cooldown_until)


def load_policy(path: Path) -> CollectionPolicy:
    payload = json.loads(path.read_text(encoding='utf-8'))
    return CollectionPolicy(
        default_pause_seconds=int(payload['default_pause_seconds']),
        cooldown_after_error_seconds=int(payload['cooldown_after_error_seconds']),
        round_limit=int(payload['round_limit']),
        retry_backoff_seconds=[int(x) for x in payload['retry_backoff_seconds']],
        resume_state_path=Path(payload['resume_state_path']),
    )
