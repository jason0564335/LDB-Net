import argparse

import glob

import os

import re

from typing import Dict, Iterable, List, Optional, Tuple

import monai

import torch

import yaml

from easydict import EasyDict

from monai.utils import ensure_tuple_rep

from src import utils

from src.CVCLoader import get_dataloader

from src.models import give_model

BEST_METRIC_PATTERN = re.compile(

    r"best_dice_(?P<dice>[0-9]*\.?[0-9]+)_miou_(?P<miou>[0-9]*\.?[0-9]+)\.pth$"

)

def normalize_dataset_names(config: EasyDict, dataset_choose):

    dataset_names = dataset_choose if isinstance(dataset_choose, (list, tuple)) else [dataset_choose]

    normalized = list(dataset_names)

    missing = [name for name in normalized if name not in config.dataset]

    if missing:

        available = ", ".join(config.dataset.keys())

        raise KeyError(f"Unknown dataset(s): {missing}. Available datasets: {available}")

    return normalized

def parse_expected_metrics(weight_path: str) -> Tuple[Optional[float], Optional[float]]:

    match = BEST_METRIC_PATTERN.search(os.path.basename(weight_path))

    if match is None:

        return None, None

    return float(match.group("dice")), float(match.group("miou"))

def find_model_files(model_dir: str) -> List[str]:

    if os.path.isfile(model_dir):

        return [model_dir]

    patterns = [

        os.path.join(model_dir, "*.pth"),

        os.path.join(model_dir, "**", "*.pth"),

        os.path.join(model_dir, "*.bin"),

        os.path.join(model_dir, "**", "*.bin"),

    ]

    files = []

    for pattern in patterns:

        files.extend(glob.glob(pattern, recursive=True))

    return sorted(set(files))

def load_weight(model: torch.nn.Module, weight_path: str, device: torch.device) -> None:

    checkpoint = torch.load(weight_path, map_location=device)

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:

        checkpoint = checkpoint["state_dict"]

    if isinstance(checkpoint, dict) and "model" in checkpoint:

        checkpoint = checkpoint["model"]

    if not isinstance(checkpoint, dict):

        raise TypeError(f"Unsupported checkpoint format: {weight_path}")

    cleaned_state_dict = {}

    for key, value in checkpoint.items():

        if key.startswith("module."):

            key = key[len("module."):]

        cleaned_state_dict[key] = value

    model.load_state_dict(cleaned_state_dict, strict=True)

@torch.no_grad()

def evaluate_model(

    model: torch.nn.Module,

    val_loader: torch.utils.data.DataLoader,

    image_size: int,

    device: torch.device,

) -> Dict[str, float]:

    """Evaluate validation samples only; never include augmented training data."""

    model.eval()

    include_background = False

    inference = monai.inferers.SlidingWindowInferer(

        roi_size=ensure_tuple_rep(image_size, 2),

        overlap=0.5,

        sw_device=device,

        device=device,

    )

    metrics = {

        "dice_metric": monai.metrics.DiceMetric(

            include_background=include_background,

            reduction=monai.utils.MetricReduction.MEAN_BATCH,

            get_not_nans=True,

        ),

        "miou_metric": monai.metrics.MeanIoU(include_background=include_background),

    }

    post_trans = monai.transforms.Compose([

        monai.transforms.Activations(sigmoid=True),

        monai.transforms.AsDiscrete(threshold=0.5),

    ])

                                                              

    for image, mask in val_loader:

        image = image.to(device, non_blocking=True)

        mask = mask.to(device, non_blocking=True)

        logits = inference(image, model)

        val_outputs = post_trans(logits)

        for metric in metrics.values():

            metric(y_pred=val_outputs, y=mask)

    results = {}

    for metric_name, metric in metrics.items():

        batch_acc = metric.aggregate()[0].to(device)

        metric.reset()

        results[metric_name] = float(batch_acc.mean().detach().cpu().item())

    return results

def infer_datasets_from_path(weight_path: str, available_datasets: Iterable[str]) -> Optional[List[str]]:

    parts = os.path.normpath(weight_path).split(os.sep)

    if "model_store" not in parts:

        return None

    idx = parts.index("model_store")

    if idx + 1 >= len(parts):

        return None

    run_name = parts[idx + 1]

    matched = [name for name in available_datasets if any(name == part or name in part for part in parts[idx + 1:])]

    return matched or None

def main():

    parser = argparse.ArgumentParser(

        description="Evaluate saved model weights and verify Dice/mIoU against values saved in best weight filenames."

    )

    parser.add_argument("config", nargs="?", default="config.yml", help="Path to config yaml.")

    parser.add_argument(

        "--model-dir",

        default="model_store",

        help="A weight file or directory containing .pth/.bin weight files.",

    )

    parser.add_argument(

        "--datasets",

        nargs="+",

        default=None,

        help="Validation datasets. Default: infer from model_store/<run_name> or use trainer.dataset_choose.",

    )

    parser.add_argument("--gpu", default=None, help="GPU id. Use CPU when set to 'cpu'.")

    parser.add_argument("--tolerance", type=float, default=5e-3, help="Allowed abs diff for filename metrics.")

    args = parser.parse_args()

    if args.gpu is not None and args.gpu.lower() != "cpu":

        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    config = EasyDict(yaml.load(open(args.config, "r", encoding="utf-8"), Loader=yaml.FullLoader))

    if "seed" not in config.trainer:

        config.trainer.seed = 328

    utils.same_seeds(config.trainer.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and args.gpu != "cpu" else "cpu")

    weight_files = find_model_files(args.model_dir)

    if not weight_files:

        raise FileNotFoundError(f"No .pth/.bin files found under {args.model_dir}")

    failed = []

    for weight_path in weight_files:

        if args.datasets is not None:

            dataset_choose = normalize_dataset_names(config, args.datasets)

        else:

            dataset_choose = infer_datasets_from_path(weight_path, config.dataset.keys())

            if dataset_choose is None:

                dataset_choose = normalize_dataset_names(config, config.trainer.dataset_choose)

        first_dataset = dataset_choose[0]

        image_size = config.dataset[first_dataset].image_size

        train_loader, val_loader = get_dataloader(config, dataset_choose=dataset_choose)

        model = give_model(config).to(device)

        load_weight(model, weight_path, device)

        results = evaluate_model(model, val_loader, image_size, device)

        dice = results["dice_metric"]

        miou = results["miou_metric"]

        expected_dice, expected_miou = parse_expected_metrics(weight_path)

        dice_ok = expected_dice is None or abs(dice - expected_dice) <= args.tolerance

        miou_ok = expected_miou is None or abs(miou - expected_miou) <= args.tolerance

        ok = dice_ok and miou_ok

        print(f"\nModel: {weight_path}")

        print(f"Datasets: {dataset_choose}")

        print(f"Dice: {dice:.6f}" + (f" | expected: {expected_dice:.6f} | diff: {abs(dice - expected_dice):.6f}" if expected_dice is not None else ""))

        print(f"mIoU: {miou:.6f}" + (f" | expected: {expected_miou:.6f} | diff: {abs(miou - expected_miou):.6f}" if expected_miou is not None else ""))

        print(f"Result: {'PASS' if ok else 'FAIL'}")

        if not ok:

            failed.append(weight_path)

    if failed:

        raise SystemExit(f"Metric verification failed for {len(failed)} model file(s): {failed}")

if __name__ == "__main__":

    main()

