"""Prepare matrix-lite sample.json exports for the existing infer.py entry point."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Dataset.input import inspect_input
from Dataset.matrix_lite import normalize_sample, validate_profile


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def prepare_file(source, destination, profile, profile_sha256, navigation=None, max_lines=32, max_points=32):
    """Write a report even on rejection; failed validation produces no model input."""
    destination.mkdir(parents=True, exist_ok=True)
    if any((destination/name).exists() for name in ('report.json', 'input.json', 'model_input.npz')):
        raise FileExistsError(f'Prepared output already exists: {destination}')
    report = dict(status='rejected', source=str(source.resolve()), profile_sha256=profile_sha256,
                  profile=profile['id'])
    try:
        data = source.read_bytes()
        report['source_sha256'] = sha256(data)
        row, audit = normalize_sample(json.loads(data), profile, navigation=navigation)
        report['normalization'] = audit
        encoding, tensors = inspect_input(row, max_lines, max_points)
        report['encoding'] = encoding
        if encoding['dropped']:
            audit['warnings'].append(f"Token capacity exceeded: {len(encoding['dropped'])} objects discarded by training rule")
        input_text = json.dumps(row, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
        report['input_sha256'] = sha256(input_text.encode())
        # Validate/serialize everything before publishing accepted model inputs.
        report['status'] = 'ready_for_inference'
        report['model_input_keys'] = list(tensors)
        (destination / 'input.json').write_text(input_text)
        np.savez_compressed(destination / 'model_input.npz', **{k:v.numpy() for k,v in tensors.items()})
    except (ValueError, TypeError, KeyError, OverflowError) as error:
        report['error'] = str(error)
    write_json(destination / 'report.json', report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='One sample.json, or directory recursively containing sample.json files')
    parser.add_argument('--output-dir', type=Path, required=True, help='A new directory; existing outputs are never overwritten')
    parser.add_argument('--profile', type=Path, default=ROOT/'configs/matrix_lite_input_v1.json')
    parser.add_argument('--navigation', choices=('straight','left','right'), help='Confirmed override, single-file mode only')
    parser.add_argument('--max-lines', type=int, default=32, help='Audit/NPZ capacity; match checkpoint config')
    parser.add_argument('--max-points', type=int, default=32, help='Audit/NPZ capacity; match checkpoint config')
    args = parser.parse_args(argv)
    if args.max_lines < 1 or args.max_points < 4:
        parser.error('--max-lines >= 1 and --max-points >= 4 required')
    batch = args.input.is_dir()
    if batch and args.navigation is not None:
        parser.error('--navigation is only allowed for one confirmed input file')
    sources = sorted(args.input.rglob('sample.json')) if batch else [args.input]
    if not sources or any(not path.is_file() for path in sources):
        parser.error('No source sample.json files found')
    if args.output_dir.exists():
        parser.error('Output directory already exists; choose a new directory')
    profile_data = args.profile.read_bytes()
    profile = json.loads(profile_data)
    validate_profile(profile)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    # Snapshot the exact portable contract alongside the outputs.
    (args.output_dir/'profile.json').write_bytes(profile_data)
    records = []
    for source in sources:
        target = args.output_dir/source.relative_to(args.input).parent if batch else args.output_dir
        report = prepare_file(source, target, profile, sha256(profile_data), args.navigation,
                              args.max_lines, args.max_points)
        relative = target.relative_to(args.output_dir)
        records.append(dict(source=str(source.resolve()), status=report['status'],
                            report=str(relative/'report.json'),
                            input=str(relative/'input.json') if report['status']=='ready_for_inference' else None,
                            error=report.get('error')))
        print(f"{report['status']}: {source.name} ({source.parent.name})" +
              (f" — {report['error']}" if report.get('error') else f" -> {target/'input.json'}"))
    ready = sum(record['status']=='ready_for_inference' for record in records)
    manifest = dict(profile_sha256=sha256(profile_data), samples=len(records), ready=ready,
                    rejected=len(records)-ready, results=records)
    write_json(args.output_dir/'manifest.json', manifest)
    print(f"Ready {ready}/{len(records)}; manifest: {args.output_dir/'manifest.json'}")
    return 0 if ready else 1


if __name__ == '__main__':
    raise SystemExit(main())
