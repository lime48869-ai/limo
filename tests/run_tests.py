#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""无 ROS 离线测试入口：不启动 roscore、不连接硬件、不执行部署/安装脚本。

各用例自行模拟 ROS 或静态检查源码。需要现有的 numpy/scipy 等测试依赖；
本入口不安装依赖。每个子进程禁用字节码并隔离临时目录。
"""
import glob
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def check_counts(output):
    """只承认有效的数字检查汇总或 unittest 的实际测试数。"""
    matches = re.findall(r"^\s*=+\s*(\d+)\s*/\s*(\d+)\s+通过\s*=+\s*$",
                         output, re.MULTILINE)
    if matches:
        passed, total = map(int, matches[-1])
        if total > 0 and 0 <= passed <= total:
            return passed, total
        return 0, 0
    counts = re.findall(r"^Ran (\d+) tests? in .+$", output, re.MULTILINE)
    if counts:
        total = int(counts[-1])
        ok_lines = re.findall(r"^OK(?: \(skipped=(\d+)\))?\s*$", output, re.MULTILINE)
        skipped = int(ok_lines[-1] or 0) if ok_lines else 0
        effective = total - skipped
        if effective > 0:
            return effective if ok_lines else 0, effective
    return 0, 0


def run_file(path):
    name = os.path.basename(path)
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = os.path.join(HERE,"..","src") + os.pathsep + env.get("PYTHONPATH", "")
    # 即使父环境加载过 ROS，也不能让离线测试连接真实 master。
    for key in ("ROS_MASTER_URI", "ROS_IP", "ROS_HOSTNAME"):
        env.pop(key, None)
    env["ROS_MASTER_URI"] = "http://127.0.0.1:1"
    with tempfile.TemporaryDirectory(prefix="home_guard_test_") as tmp:
        env['LIMO_EVIDENCE_DIR'] = os.path.join(tmp, 'recognition_evidence')
        for key in ("TMPDIR", "TEMP", "TMP"):
            env[key] = tmp
        try:
            proc = subprocess.run(
                [sys.executable, "-B", path],
                cwd=HERE,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
            )
        except subprocess.TimeoutExpired:
            return name, False, 0, 0, "超时（>120s）", ""
        except OSError as exc:
            return name, False, 0, 0, "子进程启动失败", str(exc)
        out = (proc.stdout or "") + (proc.stderr or "")
        passed, total = check_counts(out)
        ok = proc.returncode == 0 and total > 0 and passed == total
        if total == 0:
            summary = "无有效检查汇总（即使正常退出也不能 PASS）"
        else:
            summary = "%d/%d 检查通过" % (passed, total)
        if proc.returncode != 0:
            summary += "；退出码 %d" % proc.returncode
        return name, ok, passed, total, summary, out


def main():
    args = sys.argv[1:]
    files = ([f if os.path.isabs(f) else os.path.join(HERE, f) for f in args]
             if args else sorted(glob.glob(os.path.join(HERE, "test_*.py"))))
    files = [os.path.abspath(f) for f in files
             if os.path.basename(f) != os.path.basename(__file__)]
    if not files:
        print("未找到任何 test_*.py")
        return 1
    print("=" * 60)
    print("无 ROS 离线测试：mock/静态检查，不代表实机验收；共 %d 个文件" % len(files))
    print("子进程 -B + PYTHONDONTWRITEBYTECODE=1；TMPDIR/TEMP/TMP 独立临时目录")
    print("=" * 60)
    results = []
    for path in files:
        result = run_file(path)
        results.append(result)
        name, ok, _, _, summary, out = result
        print("[%s] %s  %s" % ("PASS" if ok else "FAIL", name, summary), flush=True)
        if not ok and out:
            failed_checks = [line for line in out.splitlines() if line.startswith("[FAIL]")]
            details = failed_checks[:30] if failed_checks else out.splitlines()[-15:]
            print("        " + "\n".join(details).replace("\n", "\n        "))
    passed_files = sum(1 for result in results if result[1])
    passed_checks = sum(result[2] for result in results)
    total_checks = sum(result[3] for result in results)
    print("-" * 60)
    print("结果：%d/%d 个测试文件通过；有效检查 %d/%d" %
          (passed_files, len(results), passed_checks, total_checks))
    print("=" * 60)
    return 0 if passed_files == len(results) and total_checks > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
