#!/usr/bin/env python3
"""Read a copied ROS map_saver P5 map and re-evaluate logged observation poses."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from object_approach import approach_goals


def load_grid(yaml_path):
    cfg = yaml.safe_load(yaml_path.read_text(encoding='utf8'))
    if not isinstance(cfg, dict):
        raise ValueError('invalid map metadata')
    image = yaml_path.with_name(Path(cfg['image']).name)
    res = float(cfg['resolution'])
    ox, oy, yaw = cfg['origin']
    low, high = cfg['free_thresh'], cfg['occupied_thresh']
    if (not all(math.isfinite(v) for v in (ox, oy, yaw)) or abs(yaw) > 1e-6
            or not .01 <= res <= 1 or not 0 <= low < high <= 1
            or cfg['negate'] not in (0, 1) or cfg.get('mode', 'trinary') != 'trinary'):
        raise ValueError('expected an axis-aligned trinary ROS occupancy map')
    with image.open('rb') as f:
        if f.readline().strip() != b'P5':
            raise ValueError('expected a binary map_saver P5 image')
        shape = f.readline()
        while shape.lstrip().startswith(b'#'):
            shape = f.readline()
        w, h = map(int, shape.split())
        if w < 1 or h < 1 or w*h > 2000000 or f.readline().strip() != b'255':
            raise ValueError('unsupported PGM dimensions or sample depth')
        data = f.read(w*h+1)
        if len(data) != w*h:
            raise ValueError('PGM raster length mismatch')
    pixels = np.frombuffer(data, dtype=np.uint8).reshape(h, w)[::-1]
    occupancy = (pixels if cfg['negate'] else 255 - pixels) / 255.
    values = np.where(occupancy > high, 100, np.where(occupancy < low, 0, -1))
    return (w, h, res, ox, oy, values.astype(np.int8).ravel()), image


def replay(yaml_path, log, standoff=1.):
    grid, image = load_grid(yaml_path)
    digest = hashlib.sha256()
    rows = []
    marker = '[观察点10821]'.encode('utf8')
    with log.open('rb') as stream:
        for number, line in enumerate(stream, 1):
            digest.update(line)
            if marker not in line:
                continue
            item = json.loads(line.split(marker, 1)[1])
            if not isinstance(item, dict):
                raise ValueError('invalid observation record at line %d' % number)
            row = {'log_line': number, 'logged_reason': item.get('reason'),
                   'logged_goals': item.get('accepted')}
            if 'pose' in item and 'target' in item:
                diag = {}
                goals = approach_goals(grid, item['pose'], item['target'], standoff,
                                       diagnostics=diag)
                row.update(reason=diag['reason'], candidate_count=len(goals),
                           reachable_cells=diag['reachable'], pose=item['pose'],
                           target=item['target'])
            else:
                row.update(reason='no_logged_pose_or_target')
            rows.append(row)
    if not rows:
        raise ValueError('log contains no observation-point records')
    return {'map_sha256': hashlib.sha256(image.read_bytes()).hexdigest(),
            'yaml_sha256': hashlib.sha256(yaml_path.read_bytes()).hexdigest(),
            'log_sha256': digest.hexdigest(), 'standoff_m': standoff,
            'observer_prior': 'omitted', 'observations': rows}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('map_yaml', type=Path)
    parser.add_argument('bridge_log', type=Path)
    parser.add_argument('--standoff', type=float, default=1.)
    args = parser.parse_args()
    try:
        if not math.isfinite(args.standoff) or args.standoff <= 0:
            raise ValueError('standoff must be finite and positive')
        print(json.dumps(replay(args.map_yaml, args.bridge_log, args.standoff),
                         ensure_ascii=False, indent=2))
    except (KeyError, ValueError, TypeError, OSError, yaml.YAMLError) as exc:
        parser.exit(2, str(exc) + '\n')
