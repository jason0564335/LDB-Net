"""Train the complete LDB-Net and evaluate the held-out benchmark tests."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.benchmark_suite import main as run_benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, help='Frozen train/val/test image manifest')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--num-workers', type=int, default=None)
    parser.add_argument('--tag', default='full_aug_v3')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    # Reuse the existing validation checkpoint selection and held-out test evaluator.
    sys.argv = [sys.argv[0], '--manifest', args.manifest, '--epochs', str(args.epochs),
                '--tag', args.tag, '--variants', 'full', '--eat-color-train-only', '--run']
    if args.resume:
        sys.argv.append('--resume')
    if args.batch_size is not None:
        sys.argv.extend(['--batch-size', str(args.batch_size)])
    if args.num_workers is not None:
        sys.argv.extend(['--num-workers', str(args.num_workers)])
    run_benchmark()


if __name__ == '__main__':
    main()
