#!/usr/bin/env python3
"""
Kill any running PocketStudio instance and relaunch cleanly.
Run this instead of run.py:  python launch.py
"""
import os, sys, signal, time, subprocess

HERE   = os.path.dirname(os.path.abspath(__file__))
PYTHON = os.path.join(HERE, '.venv', 'bin', 'python')
if not os.path.exists(PYTHON):
    PYTHON = sys.executable

# Kill any existing instances
result = subprocess.run(['pgrep', '-f', 'run\\.py'], capture_output=True, text=True)
pids = [int(p) for p in result.stdout.split() if p.strip() and int(p) != os.getpid()]
for pid in pids:
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
if pids:
    time.sleep(0.4)   # let stream close cleanly

env = os.environ.copy()
if 'DISPLAY' not in env:
    env['DISPLAY'] = ':0'

os.execve(PYTHON, [PYTHON, os.path.join(HERE, 'run.py')], env)
