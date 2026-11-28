"""Joint-source training; independent fixed tests run after the training queue."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from copy import deepcopy
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.ablation_suite import VARIANTS

ORDER = ['full', 'gcf_no_gate', 'gcf_addition', 'gcf_concat', 'gcf_se',
         'adu_fixed', 'adu_dcnv4', 'adu_standard']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', required=True)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch-size', type=int, default=None)
    p.add_argument('--num-workers', type=int, default=None)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--run', action='store_true')
    p.add_argument('--tag', default='benchmark_aug_v3')
    p.add_argument('--eat-color-train-only', action='store_true',
                   help='Enable LAB transfer only on training images (independent ablation).')
    p.add_argument('--color-full-only', action='store_true')
    p.add_argument('--reuse-completed-full', action='store_true')
    p.add_argument('--variants', nargs='+', choices=ORDER, default=ORDER)
    a = p.parse_args()
    if a.batch_size is not None and a.batch_size < 1:
        p.error('--batch-size must be positive')
    if a.num_workers is not None and a.num_workers < 0:
        p.error('--num-workers must be nonnegative')
    if a.color_full_only and not a.eat_color_train_only:
        p.error('--color-full-only requires --eat-color-train-only')
    manifest = json.loads(Path(a.manifest).read_text())
    assert len(manifest['train']) == 1305 and len(manifest['val']) == 145
    base = yaml.safe_load(Path('config.yml').read_text())
    if not a.tag.replace('_', '').replace('-', '').isalnum():
        p.error('Invalid tag')
    directory = Path('configs') / a.tag; directory.mkdir(parents=True, exist_ok=True)
    configs = []
    for name in a.variants:
        c = deepcopy(base)
        for dataset in c['dataset'].values():
            if a.batch_size is not None:
                dataset['batch_size'] = a.batch_size
            if a.num_workers is not None:
                dataset['num_workers'] = a.num_workers
        c['benchmark_manifest'] = str(Path(a.manifest).resolve())
        c['trainer'].update(train_separately=False, dataset_choose=['Kvasir_SEG', 'CVC_ClinicDB'],
                            seed=328, num_epochs=a.epochs, resume=a.resume)
        use_color = a.eat_color_train_only and (not a.color_full_only or name == 'full')
        c['color_augmentation'] = dict(mode='none')
        if use_color:
            c['color_augmentation'] = dict(mode='eat_lab_train_only',
                reference_pool='training_only', selection='EAT_numeric_0.3_nonnumeric_0.7_indexed',
                numerical_safeguards='std_epsilon_1e-6_and_clip_uint8')
        c['ablation'] = dict(name=name + '_' + a.tag, fusion='full', adu='adaptive',
                             branches='both', fixed_scale=1.5)
        c['ablation'].update(VARIANTS[name])
        path = directory / (name + '.yml')
        path.write_text(yaml.safe_dump(c, sort_keys=False))
        configs.append((name, path, c))
    if not a.run:
        return
    for name, path, c in configs:
        if name == 'full' and a.reuse_completed_full:
            import torch
            folder = Path('model_store', c['ablation']['name'], 'seed_328', 'Kvasir_SEG_CVC_ClinicDB')
            metadata = torch.load(folder / 'checkpoint/epoch.pth.tar', map_location='cpu')
            saved = yaml.safe_load((folder / 'config.yml').read_text())
            assert metadata['epoch'] + 1 >= a.epochs
            assert saved.get('color_augmentation') == c['color_augmentation']
            assert saved['benchmark_manifest'] == c['benchmark_manifest']
            print('Reusing completed LDB-Net; training the seven controls from scratch.', flush=True)
            continue
        subprocess.run([sys.executable, '-u', 'train.py', str(path)], check=True)
    # Test scores never select epochs, adjust training, or select later variants.
    import torch
    from easydict import EasyDict
    from src.models import give_model
    from src.CVCLoader import PolypDataset, give_augmentations
    from test import load_weight, evaluate_model
    results = []
    Path('run_logs').mkdir(parents=True, exist_ok=True)
    for name, path, raw in configs:
        c = EasyDict(raw)
        folder = Path('model_store', c.ablation.name, 'seed_328', 'Kvasir_SEG_CVC_ClinicDB', 'best')
        weights = list(folder.glob('best_dice*.pth')); assert len(weights) == 1, folder
        model = give_model(c).cuda()
        load_weight(model, str(weights[0]), torch.device('cuda'))
        for source, rows in manifest['test'].items():
            ds = PolypDataset(rows[0]['image_root'], rows[0]['mask_root'],
                give_augmentations(c.dataset.Kvasir_SEG, train=False), train=False,
                samples=[r['name'] for r in rows], mask_names={r['name']: r['mask_name'] for r in rows},
                enable_color_transfer=False)
            loader = torch.utils.data.DataLoader(ds, batch_size=8, num_workers=4)
            metrics = evaluate_model(model, loader, 352, torch.device('cuda'))
            results.append(dict(variant=name, dataset=source, **metrics, weight=str(weights[0]),
                                evaluation_color_augmentation=False))
            Path('run_logs', a.tag + '_test_results.json').write_text(json.dumps(results, indent=2))
        del model
        torch.cuda.empty_cache()
    print(a.tag.upper() + '_TRAINING_AND_TESTING_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
