"""Path-only manifest repair with archived originals and verified image identity.

Training/evaluation evidence is immutable. A relocation receipt proves the active
CSV differs only in image_path, including row order, and references identical JPEG
bytes. Evaluation can then check the original training identity without rewriting it.
"""
from __future__ import annotations

import copy
import csv
import json
import os
import re
from datetime import UTC, datetime
from hashlib import sha256
from io import StringIO
from pathlib import Path
from uuid import uuid4

from PIL import Image

from medical_ai.ml.reliability.dataset_audit import audit_manifests, file_sha256

SPLITS = ('train', 'val', 'test')
RECEIPT = 'path_relocation.json'
RAW_MARKER = '/artifacts/data_ingestion/raw/'


def _read(data: bytes) -> tuple[list[str], list[dict[str, str]]]:
    reader = csv.DictReader(StringIO(data.decode('utf-8-sig'), newline=''))
    fields = reader.fieldnames or []
    if not {'image_id', 'image_path', 'image_sha256', 'lesion_id', 'dx'}.issubset(fields):
        raise ValueError('Required image identity, split and checksum columns are missing')
    rows = list(reader)
    if not rows or any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError('Empty or malformed manifest')
    return fields, rows


def _same_rows(before: bytes, after: bytes) -> bool:
    before_fields, before_rows = _read(before)
    after_fields, after_rows = _read(after)
    return before_fields == after_fields and len(before_rows) == len(after_rows) and all(
        {k: v for k, v in old.items() if k != 'image_path'} ==
        {k: v for k, v in new.items() if k != 'image_path'}
        for old, new in zip(before_rows, after_rows)
    )


def _verify_image(path: Path, row: dict[str, str], raw_root: Path) -> None:
    if not path.resolve().is_relative_to(raw_root.resolve()) or path.stem != row['image_id'] or path.suffix.lower() != '.jpg':
        raise ValueError('Image path escapes raw root or does not match image_id')
    if not re.fullmatch('[a-f0-9]{64}', row['image_sha256']):
        raise ValueError('Invalid image checksum')
    if not path.is_file() or file_sha256(path) != row['image_sha256']:
        raise ValueError('Missing image or checksum mismatch')
    with Image.open(path) as image:
        if image.format != 'JPEG':
            raise ValueError('Expected a verified JPEG image')
        image.verify()


def _archived_path(dataset: Path, relative: str) -> Path:
    path = dataset / relative
    if Path(relative).is_absolute() or not path.resolve().is_relative_to(dataset.resolve()):
        raise ValueError('Unsafe relocation archive path')
    return path


def verify_relocation(dataset: Path) -> dict:
    """Verify the receipt, original/current CSVs, all JPEG hashes and path-only changes."""
    dataset = Path(dataset)
    receipt = json.loads((dataset / RECEIPT).read_text(encoding='utf-8'))
    if receipt.get('schema_version') != 1 or receipt.get('status') != 'VERIFIED' or set(receipt['splits']) != set(SPLITS):
        raise ValueError('Incomplete relocation receipt')
    raw_root = Path(receipt['raw_root'])
    total, seen = 0, set()
    for split in SPLITS:
        record = receipt['splits'][split]
        original = _archived_path(dataset, record['original_manifest'])
        current = dataset / split / 'manifest.csv'
        if file_sha256(original) != record['before_sha256'] or file_sha256(current) != record['after_sha256']:
            raise ValueError('Manifest/receipt hash mismatch')
        if not _same_rows(original.read_bytes(), current.read_bytes()):
            raise ValueError('Relocation changed labels, split membership or row order')
        _, rows = _read(current.read_bytes())
        if len(rows) != record['rows']:
            raise ValueError('Relocation row count mismatch')
        for row in rows:
            if row['image_id'] in seen:
                raise ValueError('Duplicate image identity')
            seen.add(row['image_id'])
            _verify_image(Path(row['image_path']), row, raw_root)
        total += len(rows)
    if total != receipt['total_images']:
        raise ValueError('Relocation total count mismatch')
    return receipt


def matches_training_audit(dataset: Path, expected: dict, *, current: dict | None = None) -> bool:
    """Accept an old training manifest hash only with cryptographically verified path equivalence."""
    current = current or audit_manifests(dataset)
    if current == expected:
        return True
    try:
        receipt = verify_relocation(Path(dataset))
        equivalent = copy.deepcopy(expected)
        for split in SPLITS:
            if expected['splits'][split]['manifest_sha256'] != receipt['splits'][split]['before_sha256']:
                return False
            equivalent['splits'][split]['manifest_sha256'] = receipt['splits'][split]['after_sha256']
        return current == equivalent
    except (OSError, ValueError, KeyError, TypeError):
        return False


def relocate_manifests(dataset: Path, raw_root: Path, *, apply: bool = False, expected_total: int = 10015) -> dict:
    dataset, raw_root = Path(dataset).resolve(), Path(raw_root).resolve()
    if (dataset / RECEIPT).exists():
        receipt = verify_relocation(dataset)
        if Path(receipt['raw_root']).resolve() != raw_root or receipt['total_images'] != expected_total:
            raise ValueError('Existing relocation receipt belongs to a different target/count')
        return {**receipt, 'operation': 'UNCHANGED'}
    originals, prepared, records, seen, image_hashes = {}, {}, {}, set(), {}
    for split in SPLITS:
        path = dataset / split / 'manifest.csv'
        originals[split] = path.read_bytes()
        fields, rows = _read(originals[split])
        image_hashes[split] = {row['image_sha256'] for row in rows}
        for row in rows:
            if row['image_id'] in seen:
                raise ValueError('Duplicate image identity')
            seen.add(row['image_id'])
            normalized = row['image_path'].replace('\\', '/')
            if RAW_MARKER not in normalized:
                raise ValueError('Expected an explicit HAM10000 raw path; no basename guessing is allowed')
            suffix = normalized.split(RAW_MARKER, 1)[1]
            candidate = raw_root / suffix
            _verify_image(candidate, row, raw_root)
            row['image_path'] = candidate.resolve().as_posix()
        output = StringIO(newline='')
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator='\r\n' if b'\r\n' in originals[split] else '\n')
        writer.writeheader()
        writer.writerows(rows)
        prepared[split] = output.getvalue().encode('utf-8')
        if not _same_rows(originals[split], prepared[split]):
            raise ValueError('Only image_path may change')
        records[split] = {'rows': len(rows), 'before_sha256': sha256(originals[split]).hexdigest(),
            'after_sha256': sha256(prepared[split]).hexdigest()}
    if len(seen) != expected_total:
        raise ValueError('Unexpected image count; no files were changed')
    hash_overlap = {f'{a}_{b}': len(image_hashes[a] & image_hashes[b])
        for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]}
    if any(hash_overlap.values()):
        raise ValueError('Cross-split image checksum overlap')
    receipt = {'schema_version': 1, 'status': 'READY', 'created_at': datetime.now(UTC).isoformat(),
        'raw_root': raw_root.as_posix(), 'total_images': len(seen), 'splits': records,
        'only_image_path_changed': True, 'image_sha256_verified': len(seen), 'jpeg_verified': len(seen),
        'cross_split_image_sha256_overlap': hash_overlap,
        'training_executed': False, 'model_or_historical_evidence_modified': False}
    if not apply:
        return receipt
    lock = dataset / '.path-relocation.lock'
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(descriptor)
    written, receipt_written = [], False
    try:
        if (dataset / RECEIPT).exists():
            raise ValueError('Relocation receipt was created during preflight')
        archive = dataset / 'path_relocations' / (datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid4().hex[:12])
        for split in SPLITS:
            current = dataset / split / 'manifest.csv'
            if current.read_bytes() != originals[split]:
                raise ValueError('Manifest changed during preflight')
            original = archive / 'before' / split / 'manifest.csv'
            original.parent.mkdir(parents=True, exist_ok=True)
            original.write_bytes(originals[split])
            records[split]['original_manifest'] = original.relative_to(dataset).as_posix()
        for split in SPLITS:
            staged = archive / (split + '.prepared.csv')
            staged.write_bytes(prepared[split])
            os.replace(staged, dataset / split / 'manifest.csv')
            written.append(split)
        after = audit_manifests(dataset)
        if not after['calibration_eligible']:
            raise ValueError('Restored dataset failed completeness/leakage gate')
        receipt.update(status='VERIFIED', audit_after=after)
        receipt_written = True
        (dataset / RECEIPT).write_text(json.dumps(receipt, indent=2), encoding='utf-8')
        verify_relocation(dataset)
        return receipt
    except (OSError, ValueError):
        for split in written:
            (dataset / split / 'manifest.csv').write_bytes(originals[split])
        if receipt_written:
            (dataset / RECEIPT).unlink(missing_ok=True)
        raise
    finally:
        lock.unlink(missing_ok=True)
