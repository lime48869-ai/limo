#!/usr/bin/env python3
"""Read-only diagnostics; never publishes motion or blocks startup."""
import subprocess
import json
import sys
from pathlib import Path

def run(args, timeout=5):
    try:
        p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout, universal_newlines=True)
        return {'ok': p.returncode == 0, 'detail': p.stdout[-3000:]}
    except (OSError, subprocess.TimeoutExpired) as e:
        return {'ok': False, 'detail': str(e)}

def main():
    result = {'scope': 'read-only; absent AMCL/move_base can be normal in idle/mapping mode'}
    result['nodes'] = run(['rosnode','list'])
    topics = run(['rostopic','list']); result['topics'] = topics
    for topic in ('/scan','/odom','/tf','/amcl_pose','/safety/health','/move_base/local_costmap/costmap'):
        result[topic] = run(['rostopic','echo','-n','1',topic+'/header' if topic not in ('/tf','/safety/health') else topic]) if topic in topics['detail'].splitlines() else {'ok':False,'detail':'not published in this mode'}
    cameras = [t for t in topics['detail'].splitlines() if t.endswith('/image_raw')]
    for topic in cameras[:2]:result[topic] = run(['rostopic','echo','-n','1',topic+'/header'])
    result['ports'] = run(['ss','-ltn'])
    result['dependencies'] = run([sys.executable,'-c','import numpy,scipy,yaml; print(numpy.__version__,scipy.__version__,yaml.__version__)'])
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__ == '__main__':main()
