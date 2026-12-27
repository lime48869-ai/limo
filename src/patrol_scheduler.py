#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Persistent robot-side scheduled patrol manager (pure Python, ROS-free).

Supports both periodic interval schedules (interval_sec / interval_hours) and
daily wall-clock schedules (times=["09:00", "21:00"]), persisted atomically
to JSON so scheduled home-guard inspections continue running even when the
companion phone App is locked or disconnected.
"""
import json
import math
import os
import re
import time


_HHMM_RE = re.compile(r'^([01]\d|2[0-3]):([0-5]\d)$')
_ALLOWED_MODES = ('risk_patrol', 'cruise', 'semantic', 'auto')


class PatrolScheduler(object):
    def __init__(self, persist_path=None):
        self.persist_path = persist_path
        self.enabled = False
        self.interval_sec = 0.0
        self.times = []
        self.mode = 'risk_patrol'
        self._last_trigger_mono = None
        self._last_trigger_day_hhmm = None
        self._armed_mono = None
        self.runs_triggered = 0
        self.runs_skipped_busy = 0
        self.last_reason = ''
        if self.persist_path:
            self.load()

    def configure(self, enabled=True, interval_sec=0.0, interval_hours=0.0,
                  times=None, mode='risk_patrol', now_mono=None):
        now_m = time.monotonic() if now_mono is None else float(now_mono)
        mode_s = str(mode or 'risk_patrol').strip().lower()
        if mode_s not in _ALLOWED_MODES:
            raise ValueError('未知定时巡检模式: %s' % mode_s)
        sec = float(interval_sec or 0.0)
        if not sec and interval_hours:
            sec = float(interval_hours) * 3600.0
        if not math.isfinite(sec) or sec < 0.0 or sec > 7 * 86400.0:
            raise ValueError('interval_sec 超出有效范围 [0, 604800]')
        clean_times = []
        if times:
            if not isinstance(times, (list, tuple)):
                raise ValueError('times 必须为 HH:MM 字符串列表')
            for t in times:
                ts = str(t).strip()
                if not _HHMM_RE.match(ts):
                    raise ValueError('非法定时时间格式(需 HH:MM): %s' % ts)
                if ts not in clean_times:
                    clean_times.append(ts)
            clean_times.sort()

        if enabled and sec <= 0.0 and not clean_times:
            raise ValueError('启用定时巡检时必须指定 interval_sec 或 times')

        self.enabled = bool(enabled)
        self.interval_sec = sec
        self.times = clean_times
        self.mode = mode_s
        self._armed_mono = now_m
        self._last_trigger_mono = now_m
        self._last_trigger_day_hhmm = None
        self.save()
        return self.snapshot(now_mono=now_m)

    def disable(self):
        self.enabled = False
        self.interval_sec = 0.0
        self.times = []
        self._armed_mono = None
        self.save()
        return self.snapshot()

    def check_due(self, now_mono=None, now_day_hhmm=None):
        """Return (due: bool, reason: str). Does not trigger twice in same minute."""
        if not self.enabled:
            return False, ''
        now_m = time.monotonic() if now_mono is None else float(now_mono)
        if self.interval_sec > 0.0:
            ref = self._last_trigger_mono if self._last_trigger_mono is not None else self._armed_mono
            if ref is None:
                self._armed_mono = now_m
                self._last_trigger_mono = now_m
                return False, ''
            if now_m - ref >= self.interval_sec:
                return True, 'interval_elapsed(%.0fs)' % self.interval_sec
        if self.times:
            if now_day_hhmm is None:
                now_day_hhmm = time.strftime('%Y-%m-%d %H:%M')
            hhmm = now_day_hhmm.split()[-1]
            if hhmm in self.times and now_day_hhmm != self._last_trigger_day_hhmm:
                return True, 'clock_match(%s)' % hhmm
        return False, ''

    def mark_triggered(self, reason='', now_mono=None, now_day_hhmm=None, skipped_busy=False):
        now_m = time.monotonic() if now_mono is None else float(now_mono)
        if now_day_hhmm is None:
            now_day_hhmm = time.strftime('%Y-%m-%d %H:%M')
        self._last_trigger_mono = now_m
        self._last_trigger_day_hhmm = now_day_hhmm
        self.last_reason = str(reason)
        if skipped_busy:
            self.runs_skipped_busy += 1
        else:
            self.runs_triggered += 1

    def next_run_in_sec(self, now_mono=None):
        if not self.enabled or self.interval_sec <= 0.0:
            return None
        now_m = time.monotonic() if now_mono is None else float(now_mono)
        ref = self._last_trigger_mono if self._last_trigger_mono is not None else self._armed_mono
        if ref is None:
            return round(self.interval_sec, 1)
        return round(max(0.0, self.interval_sec - (now_m - ref)), 1)

    def snapshot(self, now_mono=None):
        return {
            'enabled': self.enabled,
            'state': 'active' if self.enabled else 'disabled',
            'mode': self.mode,
            'interval_sec': self.interval_sec,
            'times': list(self.times),
            'next_run_in_sec': self.next_run_in_sec(now_mono=now_mono),
            'runs_triggered': self.runs_triggered,
            'runs_skipped_busy': self.runs_skipped_busy,
            'last_reason': self.last_reason,
        }

    def save(self):
        if not self.persist_path:
            return
        try:
            parent = os.path.dirname(self.persist_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            tmp = self.persist_path + '.tmp'
            data = {
                'enabled': self.enabled,
                'interval_sec': self.interval_sec,
                'times': list(self.times),
                'mode': self.mode,
            }
            with open(tmp, 'w', encoding='utf-8') as fh:
                json.dump(data, fh, ensure_ascii=False, indent=2)
            os.replace(tmp, self.persist_path)
        except Exception:
            pass

    def load(self):
        if not self.persist_path or not os.path.isfile(self.persist_path):
            return False
        try:
            with open(self.persist_path, 'r', encoding='utf-8') as fh:
                data = json.load(fh)
            if not isinstance(data, dict):
                return False
            self.enabled = bool(data.get('enabled', False))
            sec = float(data.get('interval_sec', 0.0) or 0.0)
            self.interval_sec = sec if (math.isfinite(sec) and 0.0 <= sec <= 7 * 86400.0) else 0.0
            times = data.get('times', [])
            self.times = [t for t in times if isinstance(t, str) and _HHMM_RE.match(t)]
            mode = str(data.get('mode', 'risk_patrol')).lower()
            self.mode = mode if mode in _ALLOWED_MODES else 'risk_patrol'
            if self.enabled and self.interval_sec <= 0.0 and not self.times:
                self.enabled = False
            now_m = time.monotonic()
            self._armed_mono = now_m if self.enabled else None
            self._last_trigger_mono = now_m if self.enabled else None
            return True
        except Exception:
            return False
