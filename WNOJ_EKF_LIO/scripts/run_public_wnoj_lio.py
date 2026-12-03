#!/usr/bin/env python3
"""Run WNOJ-LIO on the converted LiDAR and IMU files."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


PACKAGE = Path(__file__).resolve().parents[1]
BINARY = PACKAGE.parents[1] / 'devel/lib/wnoj_ekf_lio/wnoj_ekf_lio'
DATA = Path('/mnt/j/wsl_share/wnoj-ekf-experiments/data')
SEQUENCES = {
    'eee_01': ('viral/eee_01', 'os1_points', 'viral_eee.json'),
    'spms_02': ('viral/spms_02', 'os1_points', 'viral_eee.json'),
    'outdoor': ('avia/outdoor_run_100Hz_2020-12-27-17-12-19', 'livox_points', 'avia.json'),
    'quickshack': ('avia/2020-09-16-quick-shack', 'livox_points', 'avia.json'),
}


def run(sequence, output, max_scans):
    relative_dir, lidar_name, profile = SEQUENCES[sequence]
    lidar = DATA / relative_dir / 'lidar' / lidar_name
    imu = DATA / relative_dir / 'imu.bin'
    if not lidar.is_dir() or not imu.is_file():
        raise ValueError(f'Missing converted LiDAR or IMU data in {DATA / relative_dir}')
    settings = json.loads((PACKAGE / 'config' / profile).read_text(encoding='utf-8'))
    settings.update(lidar_dir=str(lidar), imu_path=str(imu), output_dir=str(output),
                    skip_scans=0, max_scans=max_scans, pcd_save_en=False)
    output.mkdir(parents=True)
    config = output / 'config.json'
    config.write_text(json.dumps(settings, indent=2) + '\n', encoding='utf-8')
    log = output / 'run.log'
    with log.open('w') as stream:
        subprocess.run([str(BINARY), '--config', str(config)], stdout=stream,
                       stderr=subprocess.STDOUT, check=True)
    with (output / 'odometry.csv').open() as trajectory:
        if not next(trajectory, '') or not next(trajectory, ''):
            raise ValueError(f'No poses produced. See {log}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sequences', nargs='*', help=', '.join(SEQUENCES) + ' (default: all)')
    parser.add_argument('--max-scans', type=int, default=0, help='0 runs the full sequence')
    parser.add_argument('--output-root', type=Path, default=DATA / 'output/_revision/wnoj_lio')
    args = parser.parse_args()
    sequences = args.sequences or SEQUENCES
    if len(set(sequences)) != len(sequences) or any(s not in SEQUENCES for s in sequences):
        parser.error('provide distinct sequence names from: ' + ', '.join(SEQUENCES))
    if not 0 <= args.max_scans <= 2**31 - 1:
        parser.error('--max-scans must be a nonnegative int32')
    if not os.access(BINARY, os.X_OK):
        parser.exit(1, 'Missing WNOJ-LIO binary. Run: bash scripts/build_algorithms.sh wnoj-lio\n')
    suffix = f'_smoke_{args.max_scans}' if args.max_scans else ''
    failed = []
    for sequence in sequences:
        output = args.output_root.resolve() / (sequence + suffix)
        print(f'{sequence} → {output}', flush=True)
        try:
            run(sequence, output, args.max_scans)
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            print(f'{sequence}: {error}. Output directory: {output}', file=sys.stderr)
            failed.append(sequence)
        else:
            print(f'Completed {sequence}', flush=True)
    if failed:
        parser.exit(1, 'Failed sequences: ' + ', '.join(failed) + '\n')


if __name__ == '__main__':
    main()
