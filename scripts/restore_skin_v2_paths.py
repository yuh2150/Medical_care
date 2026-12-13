"""Restore Skin v2 filesystem paths only, preserving original manifests and training evidence."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def main() -> None:
    from medical_ai.ml.reliability.manifest_relocation import relocate_manifests

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT / 'artifacts/skin_v2/dataset')
    parser.add_argument('--raw', type=Path, default=ROOT / 'artifacts/data_ingestion/raw')
    parser.add_argument('--expected-total', type=int, default=10015)
    parser.add_argument('--apply', action='store_true', help='Archive originals and replace only image_path columns')
    args = parser.parse_args()
    receipt = relocate_manifests(args.dataset, args.raw, apply=args.apply, expected_total=args.expected_total)
    print(json.dumps({'status': receipt['status'], 'operation': receipt.get('operation', 'APPLY' if args.apply else 'DRY_RUN'),
        'total_images': receipt['total_images'], 'splits': {k: v['rows'] for k, v in receipt['splits'].items()},
        'image_sha256_verified': receipt['image_sha256_verified'], 'jpeg_verified': receipt['jpeg_verified'],
        'only_image_path_changed': receipt['only_image_path_changed'], 'training_executed': False}))


if __name__ == '__main__':
    main()
