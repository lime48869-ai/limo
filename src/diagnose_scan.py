#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only scan capture. Never publishes velocity, goals or motion permits."""
import argparse
import datetime
import json
import math
import os
import threading
import time

import rospy
from sensor_msgs.msg import LaserScan
from laser_safety_stop import scan_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=8.)
    parser.add_argument('--topic', default='/scan')
    parser.add_argument('--output', default=os.path.expanduser('~/scan_diagnostic_%s.json' %
        datetime.datetime.now().strftime('%Y%m%d_%H%M%S')))
    args = parser.parse_args(rospy.myargv()[1:])
    if not math.isfinite(args.seconds) or not 1 <= args.seconds <= 60:
        parser.error('--seconds must be in [1,60]')
    rospy.init_node('scan_diagnostic_v108', anonymous=True)
    frames, lock = [], threading.Lock()
    def callback(msg):
        metrics = scan_metrics(msg.ranges, msg.angle_min, msg.angle_increment,
            math.pi/6, msg.range_min, msg.range_max,
            min_valid_ratio=.35, min_sector_valid_ratio=.40,
            allow_zero_placeholders=True, max_missing_angle=math.radians(2.))
        row = dict(metrics, stamp=msg.header.stamp.to_sec(), frame_id=msg.header.frame_id,
            received_ros=rospy.Time.now().to_sec(), angle_min=msg.angle_min,
            angle_max=msg.angle_max, angle_increment=msg.angle_increment,
            range_min=msg.range_min, range_max=msg.range_max, count=len(msg.ranges),
            missing_angle_deg=math.degrees(metrics['missing_run']*abs(msg.angle_increment)))
        # Preserve raw non-finite encodings as strings, never non-standard JSON.
        row['ranges'] = [v if math.isfinite(v) else str(v) for v in msg.ranges]
        with lock:
            if len(frames) < 600:
                frames.append(row)
    sub = rospy.Subscriber(args.topic, LaserScan, callback, queue_size=1)
    deadline = time.monotonic() + args.seconds
    while not rospy.is_shutdown() and time.monotonic() < deadline:
        time.sleep(.05)
    sub.unregister()
    with lock:
        result = {'version': 'v10.8.10', 'topic': args.topic, 'frames': list(frames)}
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False, indent=2)
    valid = sum(f['valid'] for f in frames)
    print('采集 %d 帧；仅按稀疏几何规则有效 %d 帧；报告 %s' % (len(frames), valid, args.output))
    print('这不代表方向、TF、驱动或整车安全通过；没有扫描或有大片缺口时应先排查驱动。')
    return 0 if frames else 2

if __name__ == '__main__':
    raise SystemExit(main())
