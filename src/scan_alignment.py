#!/usr/bin/env python3
"""Stationary localization cross-check using occupied-cell endpoint distances.

Inspired by ROS AMCL's likelihood field. This is an eligibility check, NOT a
pose estimator. AMCL estimates pose; live costmaps still enforce clearance.
Unknown/out-of-map returns count as disagreement; max-range returns carry no
endpoint evidence. A minority of moving objects may disagree with the map.
"""
import math
import numpy as np
from scipy.ndimage import distance_transform_edt
from cruise_planner import CruisePlanner


class ScanAlignment(object):
    def __init__(self):
        self.grid = None
        self.field = None
        self.last_metrics = None

    def check_detailed(self, grid, scan, pose, laser_pose, tolerance=.30, min_fraction=.60,
                       scan_max_age_sec=None, scan_ros_now=None, scan_mono_now=None,
                       scan_received_mono=None):
        """Return (ok, detail, metrics) with exact integer matched/checked counts (v10.13.0/v10.14.0)."""
        base_metrics = {
            'matched': 0,
            'checked': 0,
            'fraction': None,
            'tolerance': float(tolerance) if isinstance(tolerance, (int, float)) and not isinstance(tolerance, bool) and math.isfinite(tolerance) else None,
            'min_fraction': float(min_fraction) if isinstance(min_fraction, (int, float)) and not isinstance(min_fraction, bool) and math.isfinite(min_fraction) else None,
            'max_beams': 180,
            'valid_metrics': False,
        }
        # v10.14.0 (M3 / R2-M1): Consumer-side dual-clock scan freshness guard right at matcher entry.
        if scan_max_age_sec is not None and scan is not None:
            max_age = float(scan_max_age_sec)
            if scan_ros_now is not None:
                try:
                    st_obj = getattr(getattr(scan, 'header', None), 'stamp', None)
                    sc_st = float(st_obj.to_sec()) if st_obj is not None else None
                    now_r = float(scan_ros_now() if callable(scan_ros_now) else scan_ros_now)
                except (TypeError, ValueError, AttributeError, OverflowError):
                    sc_st, now_r = None, float('nan')
                if sc_st is not None:
                    ros_age = now_r - sc_st
                    if not math.isfinite(ros_age) or ros_age < 0.0 or ros_age > max_age:
                        self.last_metrics = dict(base_metrics)
                        return False, 'scan expired or rewound at alignment entry (ros_age=%s)' % str(ros_age), dict(base_metrics)
            if scan_mono_now is not None and scan_received_mono is not None:
                try:
                    now_m = float(scan_mono_now() if callable(scan_mono_now) else scan_mono_now)
                    mono_age = now_m - float(scan_received_mono)
                except (TypeError, ValueError, OverflowError):
                    mono_age = float('nan')
                if not math.isfinite(mono_age) or mono_age < 0.0 or mono_age > max_age:
                    self.last_metrics = dict(base_metrics)
                    return False, 'scan monotonic age expired at alignment entry (mono_age=%s)' % str(mono_age), dict(base_metrics)
        w, h, res, ox, oy, data = grid
        if (w <= 0 or h <= 0 or w*h > 2000000 or len(data) != w*h
                or not all(math.isfinite(v) for v in (res, ox, oy, tolerance, min_fraction))
                or not .01 <= res <= 1. or not 0 < tolerance <= .5
                or not .5 <= min_fraction <= 1.):
            self.last_metrics = dict(base_metrics)
            return False, 'invalid map or alignment parameters', dict(base_metrics)
        if grid is not self.grid:
            cells = np.asarray(data).reshape(h, w)
            if (not np.all(np.isfinite(cells)) or np.any((cells < -1) | (cells > 100))
                    or not np.any(cells >= 65)):
                self.last_metrics = dict(base_metrics)
                return False, 'map has no occupied-cell evidence', dict(base_metrics)
            self.field = distance_transform_edt(cells < 65) * res
            self.grid = grid
        values = tuple(float(pose[k]) for k in ('x', 'y', 'yaw')) + tuple(laser_pose)
        if not all(math.isfinite(v) for v in values):
            self.last_metrics = dict(base_metrics)
            return False, 'invalid pose', dict(base_metrics)
        rx, ry, yaw, lx, ly, la = values
        bx, by = math.floor((rx-ox)/res), math.floor((ry-oy)/res)
        if not (0 <= bx < w and 0 <= by < h and 0 <= data[by*w+bx] <= 25):
            self.last_metrics = dict(base_metrics)
            return False, 'estimated robot centre outside known free space', dict(base_metrics)
        # A free centre and matching endpoints can still place the chassis
        # inside a wall/unknown cell. Reject that hypothesis before accepting
        # localization; use the same body model as object approach planning.
        cells = np.asarray(data).reshape(h, w)
        if not CruisePlanner.footprint_clear((cells >= 0) & (cells <= 25),
                                            res, ox, oy, rx, ry, yaw):
            self.last_metrics = dict(base_metrics)
            return False, ('estimated robot footprint overlaps occupied/unknown map cells '
                           'at (%.3f,%.3f,%.3f); retry localization' % (rx, ry, yaw)), dict(base_metrics)
        if (not all(math.isfinite(v) for v in (scan.angle_min, scan.angle_increment,
                                                scan.range_min, scan.range_max))
                or scan.angle_increment <= 0 or scan.range_max <= scan.range_min):
            self.last_metrics = dict(base_metrics)
            return False, 'invalid scan geometry', dict(base_metrics)
        sx = rx + math.cos(yaw)*lx - math.sin(yaw)*ly
        sy = ry + math.sin(yaw)*lx + math.cos(yaw)*ly
        checked = matched = 0
        angles = []
        # Select valid returns first: uniform subsampling of an X2L scan full of
        # invalid bins can otherwise accidentally discard nearly every return.
        indices = [i for i, r in enumerate(scan.ranges)
                   if r is not None and math.isfinite(r)
                   and scan.range_min < r < min(scan.range_max, 8.)-.001]
        if len(indices) > 180:
            indices = [indices[int(i)] for i in np.linspace(0, len(indices)-1, 180)]
        for i in indices:
            a = scan.angle_min + i*scan.angle_increment
            r = scan.ranges[i]
            gx = math.floor((sx+r*math.cos(yaw+la+a)-ox)/res)
            gy = math.floor((sy+r*math.sin(yaw+la+a)-oy)/res)
            checked += 1
            angles.append(a)
            if (0 <= gx < w and 0 <= gy < h and data[gy*w+gx] >= 0
                    and self.field[gy, gx] <= tolerance):
                matched += 1
        if checked < 20 or max(angles, default=0)-min(angles, default=0) < math.radians(45):
            m = dict(base_metrics, matched=int(matched), checked=int(checked))
            self.last_metrics = m
            return False, 'insufficient angular/endpoint evidence (%d returns)' % checked, dict(m)
        fraction = matched/float(checked)
        m = {
            'matched': int(matched),
            'checked': int(checked),
            'fraction': float(fraction),
            'tolerance': float(tolerance),
            'min_fraction': float(min_fraction),
            'max_beams': 180,
            'valid_metrics': True,
        }
        self.last_metrics = m
        return fraction >= min_fraction, (
            'endpoint match %.0f%% (%d/%d, distance <= %.2fm, required %.0f%%)'
            % (fraction*100, matched, checked, tolerance, min_fraction*100)), dict(m)

    def check(self, grid, scan, pose, laser_pose, tolerance=.30, min_fraction=.60):
        ok, detail, _ = self.check_detailed(
            grid, scan, pose, laser_pose, tolerance=tolerance, min_fraction=min_fraction)
        return ok, detail


ScanAlignment.check_detailed._accepts_scan_age_guard = True
