#!/usr/bin/env python3
"""Extract logged visual docking decisions for one bridge log (no ROS required)."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def summarize(path):
    digest = hashlib.sha256()
    states = Counter()
    versions = set()
    terminals = []
    malformed = []
    with path.open('rb') as stream:
        for number, raw in enumerate(stream, 1):
            digest.update(raw)
            marker = b'NAV107 {'
            if marker not in raw:
                continue
            payload = raw[raw.index(marker) + len(b'NAV107 '):]
            try:
                row = json.loads(payload)
                state = row.get('state')
                if not isinstance(state, str) or not state:
                    raise ValueError('missing state')
            except (ValueError, UnicodeError):
                malformed.append(number)
                continue
            states[state] += 1
            versions.add(str(row.get('version') or 'unknown'))
            if state in ('DOCKED', 'ABORT'):
                terminals.append(dict(line=number, task=row.get('task_id'), state=state,
                                      label=row.get('label'), map_instance_uid=row.get('map_instance_uid'),
                                      visual_track_id=row.get('visual_track_id', row.get('target')),
                                      current_distance_m=row.get('current_distance'), reason=row.get('reason')))
    return dict(file=path.name, sha256=digest.hexdigest(), versions=sorted(versions),
                diagnostic_rows_by_state=dict(states), malformed_lines=malformed,
                terminal_diagnostic_rows=terminals)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.log), ensure_ascii=False, indent=2))
