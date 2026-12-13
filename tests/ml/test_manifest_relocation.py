import csv
import json
from pathlib import Path

import pytest
from PIL import Image

from medical_ai.ml.reliability.dataset_audit import audit_manifests, file_sha256
from medical_ai.ml.reliability.manifest_relocation import (
    matches_training_audit,
    relocate_manifests,
    verify_relocation,
)


@pytest.fixture
def manifests(tmp_path):
    dataset = tmp_path / 'dataset'
    raw = tmp_path / 'raw'
    originals = {}
    for i, split in enumerate(['train', 'val', 'test']):
        image = raw / 'HAM10000_images_part_1' / (split + '.jpg')
        image.parent.mkdir(parents=True, exist_ok=True)
        Image.new('RGB', (8, 8), (i * 90, 20, 30)).save(image, 'JPEG')
        path = dataset / split / 'manifest.csv'
        path.parent.mkdir(parents=True)
        with path.open('w', encoding='utf-8', newline='') as output:
            writer = csv.DictWriter(output, fieldnames=['image_id', 'image_path', 'image_sha256', 'lesion_id', 'dx', 'age'])
            writer.writeheader()
            writer.writerow({'image_id': split, 'image_path': 'D:/old/repo/artifacts/data_ingestion/raw/HAM10000_images_part_1/' + split + '.jpg',
                'image_sha256': file_sha256(image), 'lesion_id': split, 'dx': 'nv', 'age': ''})
        originals[split] = path.read_bytes()
    return dataset, raw, originals


def test_relocation_restores_images_preserves_every_non_path_value_and_original_bytes(manifests):
    dataset, raw, originals = manifests
    before = audit_manifests(dataset)
    assert not before['files_complete']
    planned = relocate_manifests(dataset, raw, expected_total=3)
    assert planned['status'] == 'READY'
    assert not (dataset / 'path_relocation.json').exists()
    assert all((dataset / split / 'manifest.csv').read_bytes() == data for split, data in originals.items())
    repaired = relocate_manifests(dataset, raw, apply=True, expected_total=3)
    assert repaired['status'] == 'VERIFIED'
    assert repaired['jpeg_verified'] == repaired['image_sha256_verified'] == 3
    assert audit_manifests(dataset)['calibration_eligible']
    assert verify_relocation(dataset) == repaired
    for split, record in repaired['splits'].items():
        assert (dataset / record['original_manifest']).read_bytes() == originals[split]
        assert (dataset / split / 'manifest.csv').read_bytes() != originals[split]
    assert relocate_manifests(dataset, raw, apply=True, expected_total=3)['operation'] == 'UNCHANGED'


@pytest.mark.parametrize('failure', ['missing', 'checksum', 'traversal', 'wrong_count', 'invalid_jpeg'])
def test_failed_preflight_never_changes_any_manifest(manifests, failure):
    dataset, raw, originals = manifests
    target = raw / 'HAM10000_images_part_1/train.jpg'
    if failure == 'missing':
        target.unlink()
    elif failure == 'checksum':
        target.write_bytes(b'changed image bytes')
    elif failure in {'traversal', 'invalid_jpeg'}:
        path = dataset / 'train/manifest.csv'
        data = path.read_text(encoding='utf-8')
        if failure == 'traversal':
            data = data.replace('HAM10000_images_part_1/train.jpg', '../../train.jpg')
        else:
            original_hash = file_sha256(target)
            target.write_bytes(b'not a JPEG')
            data = data.replace(original_hash, file_sha256(target))
        path.write_text(data, encoding='utf-8')
    snapshot = {(dataset / split / 'manifest.csv'): (dataset / split / 'manifest.csv').read_bytes() for split in originals}
    with pytest.raises((ValueError, OSError)):
        relocate_manifests(dataset, raw, apply=True, expected_total=4 if failure == 'wrong_count' else 3)
    assert all(path.read_bytes() == data for path, data in snapshot.items())
    assert not (dataset / 'path_relocation.json').exists()


def test_partial_write_rolls_back_all_manifests(manifests, monkeypatch):
    import medical_ai.ml.reliability.manifest_relocation as module

    dataset, raw, originals = manifests
    replace = module.os.replace
    calls = []

    def fail_second(source, destination):
        calls.append(destination)
        if len(calls) == 2:
            raise OSError('simulated interruption')
        return replace(source, destination)

    monkeypatch.setattr(module.os, 'replace', fail_second)
    with pytest.raises(OSError, match='simulated interruption'):
        relocate_manifests(dataset, raw, apply=True, expected_total=3)
    assert all((dataset / split / 'manifest.csv').read_bytes() == data for split, data in originals.items())
    assert not (dataset / 'path_relocation.json').exists()
    assert not (dataset / '.path-relocation.lock').exists()


def test_cross_split_duplicate_bytes_are_rejected_even_with_distinct_image_ids(manifests):
    dataset, raw, _ = manifests
    source = raw / 'HAM10000_images_part_1/train.jpg'
    target = raw / 'HAM10000_images_part_1/val.jpg'
    before_hash = file_sha256(target)
    target.write_bytes(source.read_bytes())
    manifest = dataset / 'val/manifest.csv'
    manifest.write_text(manifest.read_text().replace(before_hash, file_sha256(source)))
    with pytest.raises(ValueError, match='Cross-split image checksum overlap'):
        relocate_manifests(dataset, raw, apply=True, expected_total=3)
    assert not (dataset / 'path_relocation.json').exists()


def test_partial_receipt_write_rolls_back_and_removes_incomplete_receipt(manifests, monkeypatch):
    dataset, raw, originals = manifests
    write_text = Path.write_text

    def fail_receipt(path, data, **kwargs):
        if path.name == 'path_relocation.json':
            write_text(path, '{incomplete', **kwargs)
            raise OSError('receipt write interrupted')
        return write_text(path, data, **kwargs)

    monkeypatch.setattr(Path, 'write_text', fail_receipt)
    with pytest.raises(OSError, match='receipt write interrupted'):
        relocate_manifests(dataset, raw, apply=True, expected_total=3)
    assert all((dataset / split / 'manifest.csv').read_bytes() == data for split, data in originals.items())
    assert not (dataset / 'path_relocation.json').exists()
    assert not (dataset / '.path-relocation.lock').exists()


def test_forged_after_hash_does_not_hide_changed_labels(manifests):
    dataset, raw, _ = manifests
    receipt = relocate_manifests(dataset, raw, apply=True, expected_total=3)
    expected = training_audit(dataset, receipt)
    manifest = dataset / 'train/manifest.csv'
    manifest.write_text(manifest.read_text().replace(',nv,', ',mel,'))
    receipt['splits']['train']['after_sha256'] = file_sha256(manifest)
    (dataset / 'path_relocation.json').write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match='labels, split membership or row order'):
        verify_relocation(dataset)
    assert not matches_training_audit(dataset, expected)


def training_audit(dataset: Path, receipt: dict) -> dict:
    expected = audit_manifests(dataset)
    for split in ['train', 'val', 'test']:
        expected['splits'][split]['manifest_sha256'] = receipt['splits'][split]['before_sha256']
    return expected


def test_original_training_hash_is_accepted_only_with_verified_path_only_equivalence(manifests):
    dataset, raw, _ = manifests
    receipt = relocate_manifests(dataset, raw, apply=True, expected_total=3)
    expected = training_audit(dataset, receipt)
    assert audit_manifests(dataset) != expected
    assert matches_training_audit(dataset, expected)
    expected['splits']['train']['manifest_sha256'] = 'f' * 64
    assert not matches_training_audit(dataset, expected)


@pytest.mark.parametrize('tamper', ['image', 'label', 'archive', 'receipt', 'archive_escape'])
def test_training_compatibility_fails_closed_on_tampering(manifests, tamper):
    dataset, raw, _ = manifests
    receipt = relocate_manifests(dataset, raw, apply=True, expected_total=3)
    expected = training_audit(dataset, receipt)
    if tamper == 'image':
        (raw / 'HAM10000_images_part_1/train.jpg').write_bytes(b'changed')
    elif tamper == 'label':
        manifest = dataset / 'train/manifest.csv'
        manifest.write_text(manifest.read_text().replace(',nv,', ',mel,'))
    elif tamper == 'archive':
        (dataset / receipt['splits']['train']['original_manifest']).write_bytes(b'tampered')
    elif tamper == 'receipt':
        (dataset / 'path_relocation.json').unlink()
    else:
        receipt['splits']['train']['original_manifest'] = '../outside.csv'
        (dataset / 'path_relocation.json').write_text(json.dumps(receipt))
    assert not matches_training_audit(dataset, expected)
