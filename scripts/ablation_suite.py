"""Generate isolated configs, optionally run each dataset sequentially."""
import argparse
from copy import deepcopy
from pathlib import Path
import subprocess
import sys
import yaml

VARIANTS = {
    'full': {},
    'gcf_addition': {'fusion': 'addition'},
    'gcf_concat': {'fusion': 'concat'},
    'gcf_se': {'fusion': 'se'},
    'gcf_no_gate': {'fusion': 'cross_no_gate'},
    'adu_standard': {'adu': 'standard'},
    'adu_dcnv4': {'adu': 'dcnv4'},
    'adu_fixed': {'adu': 'fixed'},
    'dpb_adu_only': {'branches': 'adu_only'},
    'dpb_bsu_only': {'branches': 'bsu_only'},
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='config.yml')
    p.add_argument('--data-root', default='/root/autodl-tmp/dataset')
    p.add_argument('--output', default='configs/ablations')
    p.add_argument('--seeds', nargs='+', type=int, default=[328])
    p.add_argument('--variants', nargs='+', choices=VARIANTS, default=list(VARIANTS))
    p.add_argument('--run', action='store_true')
    p.add_argument('--stop-after', type=int, default=None, help='Epoch cap; preserves the original LR schedule.')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--epochs', type=int, default=None)
    p.add_argument('--tag', default='')
    args = p.parse_args()
    base = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for name in args.variants:
        for seed in args.seeds:
            cfg = deepcopy(base)
            cfg['trainer'].update(seed=seed, train_separately=True, resume=False)
            cfg['trainer']['resume'] = args.resume
            if args.epochs is not None:
                if args.epochs <= cfg['trainer']['warmup']:
                    p.error('--epochs must exceed warmup epochs')
                cfg['trainer']['num_epochs'] = args.epochs
            if args.stop_after is not None:
                if args.stop_after <= 0:
                    p.error('--stop-after must be positive')
                cfg['trainer']['stop_after_epoch'] = args.stop_after
            cfg['ablation'] = dict(name=name, fusion='full', adu='adaptive',
                                  branches='both', fixed_scale=1.5)
            cfg['ablation'].update(VARIANTS[name])
            if args.tag:
                cfg['ablation']['name'] = name + '_' + args.tag
            for key, ds in cfg['dataset'].items():
                folder = 'Kvasir' if key == 'Kvasir_SEG' else key.replace('_', '-')
                ds['data_root'] = args.data_root.rstrip('/\\') + '/' + folder
            path = output / f'{name}_seed_{seed}.yml'
            path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
            print(path, flush=True)
            if args.run:
                subprocess.run([sys.executable, 'train.py', str(path)], check=True)


if __name__ == '__main__':
    main()
