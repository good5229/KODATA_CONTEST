from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from src.collection_control import ResumeState, load_policy


CATALOG_PATH = Path('config/localdata_dataset_catalog.csv')
POLICY_PATH = Path('config/collection_policy.json')


def main() -> None:
    catalog = pd.read_csv(CATALOG_PATH)
    policy = load_policy(POLICY_PATH)
    state = ResumeState(policy.resume_state_path)

    candidates = catalog[
        (catalog['collection_status'] == 'ready') &
        (catalog['collection_priority'].isin(['high', 'medium']))
    ].copy()

    processed = 0
    for _, row in candidates.iterrows():
        if processed >= policy.round_limit:
            break
        name = row['source_dataset']
        if not state.is_available(name):
            continue

        state.mark_attempt(name)
        try:
            raw_path = Path(str(row['raw_path']))
            if raw_path.exists():
                state.mark_success(name)
            else:
                raise FileNotFoundError(f'missing raw file: {raw_path}')
            processed += 1
            time.sleep(policy.default_pause_seconds)
        except Exception as exc:
            state.mark_error(name, str(exc), policy.cooldown_after_error_seconds)
            break

    state.data['last_round_finished_at'] = int(time.time())
    state.save()


if __name__ == '__main__':
    main()
