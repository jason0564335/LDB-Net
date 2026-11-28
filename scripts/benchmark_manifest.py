"""Freeze the released PraNet partition plus an internal source-stratified split."""
import argparse
import hashlib
import json
import random
from pathlib import Path
import cv2


def records(root, source):
    images, masks = root / 'images', root / 'masks'
    if not images.is_dir():
        images = root / 'image'
    assert images.is_dir() and masks.is_dir(), root
    rows = []
    for image in sorted(images.iterdir()):
        if not image.is_file() or image.name.startswith('.'):
            continue
        matches = [p for p in masks.iterdir() if p.stem == image.stem and p.is_file()]
        assert len(matches) == 1, image
        pixels = cv2.imread(str(image))
        assert pixels is not None, image
        rows.append(dict(source=source, name=image.name, image_root=str(images.resolve()),
                         mask_root=str(masks.resolve()), mask_name=matches[0].name,
                         sha256=hashlib.sha256(str(pixels.shape).encode() + pixels.tobytes()).hexdigest()))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('--output', default='configs/benchmark_manifest.json', type=Path)
    a = p.parse_args()
    pool = records(a.root / 'TrainDataset', 'pooled')
    tests = {s: records(a.root / 'TestDataset' / s, s) for s in
             ('Kvasir', 'CVC-ClinicDB', 'CVC-300', 'CVC-ColonDB', 'ETIS-LaribPolypDB')}
    assert {k: len(v) for k, v in tests.items()} == dict(zip(tests, (100, 62, 60, 380, 196)))
    assert len(pool) == 1450
    # Released training files: ClinicDB stems are numeric; Kvasir names are nonnumeric.
    for r in pool:
        r['source'] = 'CVC-ClinicDB' if Path(r['name']).stem.isdigit() else 'Kvasir'
    assert {s: sum(r['source'] == s for r in pool) for s in ('Kvasir', 'CVC-ClinicDB')} == {'Kvasir': 900, 'CVC-ClinicDB': 550}
    rng = random.Random(328)
    manifest = dict(train=[], val=[], test=tests, split_seed=328,
                    provenance='PraNet official TrainDataset and TestDataset archives')
    for source, nval in (('Kvasir', 90), ('CVC-ClinicDB', 55)):
        subset = [r for r in pool if r['source'] == source]
        rng.shuffle(subset)
        manifest['val'].extend(subset[:nval])
        manifest['train'].extend(subset[nval:])
    groups = [manifest['train'], manifest['val'], [r for rows in tests.values() for r in rows]]
    manifest['test_overlap_counts'] = {a+'__'+b:len({r['sha256'] for r in tests[a]} & {r['sha256'] for r in tests[b]}) for a in tests for b in tests if a < b}
    seen = {}
    for i, group in enumerate(groups):
        for r in group:
            if r['sha256'] in seen and seen[r['sha256']] != i:
                raise ValueError(f'Image content overlaps partitions: {r}')
            seen[r['sha256']] = i
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(manifest, indent=2))
    print('Frozen partitions:', len(manifest['train']), len(manifest['val']), {k: len(v) for k, v in tests.items()})


if __name__ == '__main__':
    main()
