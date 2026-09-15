"""Atomic provenance helpers and initial snapshot for the MASQ paper run."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone

REPO = Path('/data/xiuze_xia/jingwen/unitree_rl_gym/new/mappo_zero')

def now():
    return datetime.now(timezone.utc).isoformat()

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=path.name + '.', dir=path.parent)
    with os.fdopen(fd, 'w') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)

def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def snapshot(root, label):
    root = Path(root)
    target = root / 'source_snapshot' / label
    target.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for base in ('legged_gym', 'rsl_rl_marl', 'scripts', 'doc', 'resources/robots/go2'):
        for source in sorted((REPO / base).rglob('*')):
            if not source.is_file() or '__pycache__' in source.parts:
                continue
            if source.suffix not in ('.py', '.sh', '.md', '.urdf', '.dae', '.json'):
                continue
            relative = source.relative_to(REPO)
            dest = target / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)
            hashes[str(relative)] = sha256(source)
    atomic_json(target / 'SHA256.json', hashes)
    for name, command in {
        'git_status.txt': ['git', 'status', '--short', '--untracked-files=all'],
        'workspace.diff': ['git', 'diff', '--binary'],
        'git_commit.txt': ['git', 'rev-parse', 'HEAD'],
    }.items():
        with open(target / name, 'wb') as stream:
            subprocess.run(command, cwd=REPO, stdout=stream, check=True)
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()

def initialize(root):
    root = Path(root)
    root.mkdir(parents=False, exist_ok=False)
    for name in ('configs', 'source_snapshot', 'logs', 'checkpoints', 'eval',
                 'tables', 'figures', 'paper', 'scripts'):
        (root / name).mkdir()
    code_hash = snapshot(root, 'before')
    shutil.copy2('/home/xiuze_xia/.codex/attachments/24a3d52f-25fc-4862-be0b-965d99fb8543/pasted-text.txt', root / 'user_request.txt')
    manifest = {'created_at': now(), 'run_root': str(root), 'repository': str(REPO),
                'baseline': 'MASQ-style four-leg cooperative MARL baseline',
                'initial_source_hash': code_hash, 'tasks': [],
                'constraints': {'training_seeds': [1, 2, 3], 'iterations': 3000,
                                'num_envs': 4096, 'steps_per_env': 24, 'smoke_allowed': False}}
    atomic_json(root / 'experiment_manifest.json', manifest)
    atomic_json(root / 'STATUS.json', {'updated_at': now(), 'status': 'AUDITING', 'tasks': []})
    commands = {
        'disk.txt': ['df', '-h', '/data', '/data1/tmp'],
        'gpu.txt': ['nvidia-smi'],
        'processes.txt': ['ps', '-eo', 'pid,etimes,args'],
        'python_packages.txt': ['/data/xiuze_xia/jingwen/anaconda3/envs/unitree_rl/bin/python', '-m', 'pip', 'freeze'],
    }
    for name, command in commands.items():
        with open(root / 'configs' / name, 'wb') as stream:
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    print(root, code_hash)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root')
    args = parser.parse_args()
    initialize(args.root)
