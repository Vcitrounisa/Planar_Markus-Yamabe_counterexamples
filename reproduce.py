"""Recompute the certificates in a temporary directory, preserving the archive."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def check_files():
    entries = (ROOT / 'SHA256SUMS').read_text(encoding='utf-8').splitlines()
    for entry in entries:
        digest, name = entry.split('  ', 1)
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise SystemExit(f'Checksum mismatch: {name}')
    print(f'Checksums OK: {len(entries)} files', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true',
                        help='also recompute all 6600 uniform relations')
    parser.add_argument('--jobs', type=int, default=4,
                        help='workers for the uniform rerun (default: 4)')
    parser.add_argument('--integrity-only', action='store_true',
                        help='verify the file manifest and exit')
    args = parser.parse_args()
    if args.jobs < 1 or (args.integrity_only and args.full):
        parser.error('Use a positive job count and select only one mode.')
    check_files()
    if args.integrity_only:
        return
    if not __debug__:
        raise SystemExit('Python assertions must be enabled.')
    with tempfile.TemporaryDirectory() as tmp:
        code = Path(tmp) / 'code'
        shutil.copytree(ROOT / 'code', code, ignore=shutil.ignore_patterns('__pycache__'))
        def run(*cmd):
            print('Running', *cmd, flush=True)
            subprocess.run([sys.executable, *cmd], cwd=code, check=True)
        for stem in ('twist_0', 'twist_0.01', 'gauss_0.0'):
            run('verify_certificate.py', stem + '.json', '--out', stem + '_verified.json')
        run('verify_periodic.py')
        run('robustness_bounds.py')
        run('analytic_bounds.py')
        run('check_uniform_archive.py')
        if args.full:
            run('check_uniform_archive.py', '--rerun', '--jobs', str(args.jobs))
        audit = json.loads((code / 'uniform' / 'audit_summary.json').read_text())
        if (audit['intervals'], audit['relations'], audit['rerun']) != (200, 6600, args.full):
            raise SystemExit('Unexpected uniform verification summary')
        print('PASS: full verification' if args.full else
              'PASS: standard checks and stored uniform logs. Use --full for recomputation.')


if __name__ == '__main__':
    main()
