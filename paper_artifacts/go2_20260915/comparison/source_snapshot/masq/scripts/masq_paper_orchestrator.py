"""Persistent strict-budget scheduler; all task state is written atomically."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from scripts.masq_paper_provenance import REPO, atomic_json, now, sha256, snapshot

PYTHON = '/data/xiuze_xia/jingwen/anaconda3/envs/unitree_rl/bin/python'
ISAAC = '/data/xiuze_xia/jingwen/isaacgym/isaacgym/python'

def environment(root, gpu):
    env = os.environ.copy()
    env.update({'PYTHONPATH': str(REPO) + ':' + ISAAC, 'CUDA_VISIBLE_DEVICES': str(gpu),
                'MASQ_PAPER_ROOT': str(root), 'PYTHONUNBUFFERED': '1', 'OMP_NUM_THREADS': '4',
                'MKL_NUM_THREADS': '4', 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID',
                'TORCH_EXTENSIONS_DIR': str(root / 'torch_extensions'),
                'LD_LIBRARY_PATH': str(Path(PYTHON).parent.parent / 'lib') + ':' + env.get('LD_LIBRARY_PATH', '')})
    return env

def main(root, retry_failed=False):
    root = Path(root)
    manifest_path = root / 'experiment_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if 'formal_source_hash' not in manifest:
        manifest['formal_source_hash'] = snapshot(root, 'formal_training')
    manifest['orchestrator_pid'] = os.getpid()
    manifest['tmux_session'] = 'masq_paper_20260907'
    tasks = manifest['tasks']
    if retry_failed:
        label = 'repair_' + str(int(time.time()))
        code_hash = snapshot(root, label)
        manifest.setdefault('repair_snapshots', []).append({'label': label, 'source_hash': code_hash, 'timestamp': now()})
        for task in tasks:
            if task['status'] == 'FAIL' and len(task['attempts']) < 3:
                task['status'] = 'PENDING'
                task['source_hash'] = code_hash
    if not tasks:
        for seed in (1, 2, 3):
            run = root / 'checkpoints' / f'masq_style_s{seed}_3000'
            tasks.append({'task_id': f'train_s{seed}', 'stage': 'training', 'seed': seed,
                          'run_name': run.name, 'run_path': str(run), 'status': 'PENDING',
                          'command': [PYTHON, 'legged_gym/scripts/train_mappo.py', '--task', 'go2_masq',
                                      '--headless', '--seed', str(seed), '--num_envs', '4096',
                                      '--max_iterations', '3000', '--sim_device', 'cuda:0', '--rl_device', 'cuda:0'],
                          'source_hash': manifest['formal_source_hash'], 'attempts': []})
    active = {}

    def persist():
        manifest['updated_at'] = now()
        atomic_json(manifest_path, manifest)
        atomic_json(root / 'STATUS.json', {'updated_at': now(), 'status': 'RUNNING',
                    'tasks': tasks, 'disk_free_bytes': shutil.disk_usage(root).free})

    def queue_downstream():
        for seed in (1, 2, 3):
            training = next(t for t in tasks if t['task_id'] == f'train_s{seed}')
            if training['status'] != 'PASS':
                continue
            if not any(t['task_id'] == f'verify_s{seed}' for t in tasks):
                checkpoint = Path(training['run_path']) / 'model_3000.pt'
                tasks.append({'task_id': f'verify_s{seed}', 'stage': 'verification', 'seed': seed,
                              'status': 'PENDING', 'attempts': [], 'checkpoint_path': str(checkpoint),
                              'command': [PYTHON, 'scripts/masq_verify_checkpoint.py', str(checkpoint)]})
            verification = next(t for t in tasks if t['task_id'] == f'verify_s{seed}')
            if verification['status'] == 'PASS':
                for scenario in ('nominal', 'low_friction', 'push_disturbance', 'command_change'):
                    task_id = f'eval_s{seed}_{scenario}'
                    if not any(t['task_id'] == task_id for t in tasks):
                        tasks.append({'task_id': task_id, 'stage': 'evaluation', 'seed': seed,
                                      'scenario': scenario, 'status': 'PENDING', 'attempts': [],
                                      'command': [PYTHON, 'scripts/masq_formal_eval.py', '--root', str(root),
                                                  '--training-seed', str(seed), '--scenario', scenario]})

    while True:
        for task_id, (process, stream, gpu) in list(active.items()):
            task = next(t for t in tasks if t['task_id'] == task_id)
            code = process.poll()
            if code is None:
                progress = Path(task.get('run_path', str(root))) / 'progress.json'
                if progress.is_file():
                    task['progress'] = json.loads(progress.read_text())
                continue
            stream.close()
            task['attempts'][-1].update({'ended_at': now(), 'exit_code': code})
            task['status'] = 'PASS' if code == 0 else 'FAIL'
            task['completed_at'] = now()
            if code != 0:
                task['failure_reason'] = 'See exact stderr in attempt log; no configuration changes or silent budget reduction'
            if code == 0 and task['stage'] == 'training':
                run = Path(task['run_path'])
                task['checkpoint_sha256'] = sha256(run / 'model_3000.pt')
                task['config_sha256'] = sha256(run / 'resolved_config.json')
            del active[task_id]
        queue_downstream()
        gpu_rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used', '--format=csv,noheader,nounits'], text=True).splitlines()
        reserved = {gpu for _, _, gpu in active.values()}
        free = [(int(row.split(',')[0]), row.split(',')[1].strip()) for row in gpu_rows
                if int(row.split(',')[2]) < 1000 and int(row.split(',')[0]) not in reserved]
        for task in tasks:
            if task['status'] != 'PENDING' or len(active) >= 3 or not free:
                continue
            if shutil.disk_usage(root).free < 2 * 1024 ** 3:
                task['status'] = 'BLOCKED'
                task['failure_reason'] = 'Less than 2 GiB disk free; preserved all existing data'
                continue
            if not (REPO / task['command'][1]).is_file():
                continue
            gpu, uuid = free.pop(0)
            log = root / 'logs' / f"{task['task_id']}_attempt{len(task['attempts']) + 1}.log"
            stream = open(log, 'w')
            process = subprocess.Popen(task['command'], cwd=REPO, env=environment(root, gpu),
                                       stdout=stream, stderr=subprocess.STDOUT)
            attempt = {'started_at': now(), 'pid': process.pid, 'physical_gpu': gpu, 'gpu_uuid': uuid,
                       'cuda_visible_devices': str(gpu), 'log_path': str(log), 'exit_code': None,
                       'source_hash': task.get('source_hash', manifest['formal_source_hash'])}
            task['attempts'].append(attempt)
            task['status'] = 'RUNNING'
            active[task['task_id']] = (process, stream, gpu)
        persist()
        if len(tasks) == 18 and all(t['status'] == 'PASS' for t in tasks):
            report = subprocess.run([PYTHON, 'scripts/masq_paper_report.py', str(root)], cwd=REPO,
                                    env=environment(root, ''), stdout=open(root / 'logs' / 'report.log', 'a'), stderr=subprocess.STDOUT)
            if report.returncode == 0:
                break
        if not active and all(t['status'] not in ('PENDING', 'RUNNING') for t in tasks):
            atomic_json(root / 'STATUS.json', {'updated_at': now(), 'status': 'NEEDS_REPAIR', 'tasks': tasks})
            break
        time.sleep(15)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root')
    parser.add_argument('--retry-failed', action='store_true')
    args = parser.parse_args()
    main(args.root, args.retry_failed)
