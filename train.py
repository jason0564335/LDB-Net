import argparse

import glob

import os

import sys

from datetime import datetime

from typing import Dict

import monai

             

import torch

import yaml

from accelerate import Accelerator

from easydict import EasyDict

from monai.utils import ensure_tuple_rep

from objprint import objstr

from timm.optim import optim_factory

from src import utils

from src.models import give_model

from src.optimizer import LinearWarmupCosineAnnealingLR

from src.utils import Logger

import warnings

warnings.filterwarnings('ignore')

def train_one_epoch(model: torch.nn.Module, loss_functions: Dict[str, torch.nn.modules.loss._Loss],

                    train_loader: torch.utils.data.DataLoader,

                    optimizer: torch.optim.Optimizer, scheduler: torch.optim.lr_scheduler._LRScheduler,

                    metrics: Dict[str, monai.metrics.CumulativeIterationMetric],

                    post_trans: monai.transforms.Compose, accelerator: Accelerator, epoch: int, step: int):

              

    for metric in metrics.values():
        metric.reset()
    model.train()

    for i, image_batch in enumerate(train_loader):

        logits = model(image_batch[0])

        total_loss = 0

        log = ''

        for name in loss_functions:

            alpth = 1

            loss = loss_functions[name](logits, image_batch[1])

            accelerator.log({'Train/' + name: float(loss)}, step=step)

            total_loss += alpth * loss

        val_outputs = post_trans(logits)

        for metric_name in metrics:

            metrics[metric_name](y_pred=val_outputs, y=image_batch[1])

        accelerator.backward(total_loss)

        optimizer.step()

        optimizer.zero_grad()

        accelerator.log({

            'Train/Total Loss': float(total_loss),

        }, step=step)

        accelerator.print(

            f'Epoch [{epoch + 1}/{config.trainer.num_epochs}] Training [{i + 1}/{len(train_loader)}] Loss: {total_loss:1.5f} {log}',

            flush=True)

        step += 1

               

    scheduler.step(epoch)

    metric = {}

    for metric_name in metrics:

        batch_acc = metrics[metric_name].aggregate()[0].to(accelerator.device)

        if accelerator.num_processes > 1:

            batch_acc = accelerator.reduce(batch_acc) / accelerator.num_processes

        metric.update({

            f'Train/mean {metric_name}': float(batch_acc.mean())})

    accelerator.print(f'Epoch [{epoch + 1}/{config.trainer.num_epochs}] Training metric {metric}')

    accelerator.log(metric, step=epoch)

    for metric_obj in metrics.values():
        metric_obj.reset()
    return step

@torch.no_grad()

def val_one_epoch(model: torch.nn.Module, loss_functions: Dict[str, torch.nn.modules.loss._Loss],

                inference: monai.inferers.Inferer, val_loader: torch.utils.data.DataLoader,

                config: EasyDict, metrics: Dict[str, monai.metrics.CumulativeIterationMetric], step: int,

                post_trans: monai.transforms.Compose, accelerator: Accelerator, epoch: int):

                

    for metric in metrics.values():
        metric.reset()
    model.eval()

    for i, image_batch in enumerate(val_loader):

        logits = inference(image_batch[0], model)

        total_loss = 0

        log = ''

        for name in loss_functions:

            loss = loss_functions[name](logits, image_batch[1])

            accelerator.log({'Val/' + name: float(loss)}, step=step)

            log += f' {name} {float(loss):1.5f} '

            total_loss += loss

        val_outputs = post_trans(logits)

        for metric_name in metrics:

            metrics[metric_name](y_pred=val_outputs, y=image_batch[1])

        accelerator.log({

            'Val/Total Loss': float(total_loss),

        }, step=step)

        accelerator.print(

            f'Epoch [{epoch + 1}/{config.trainer.num_epochs}] Validation [{i + 1}/{len(val_loader)}] Loss: {total_loss:1.5f} {log}',

            flush=True)

        step += 1

    metric = {}

    for metric_name in metrics:

        batch_acc = metrics[metric_name].aggregate()[0].to(accelerator.device)

        if accelerator.num_processes > 1:

            batch_acc = accelerator.reduce(batch_acc) / accelerator.num_processes

        metrics[metric_name].reset()

        metric.update({

            f'Val/mean {metric_name}': float(batch_acc.mean())})

    accelerator.print(f'Epoch [{epoch + 1}/{config.trainer.num_epochs}] Validation metric {metric}')

    accelerator.log(metric, step=epoch)

    return torch.Tensor([metric['Val/mean dice_metric']]).to(accelerator.device), metric, step

def normalize_dataset_names(config: EasyDict, dataset_choose):

    dataset_names = dataset_choose if isinstance(dataset_choose, (list, tuple)) else [dataset_choose]

    normalized = list(dataset_names)

    missing = [name for name in normalized if name not in config.dataset]

    if missing:

        available = ', '.join(config.dataset.keys())

        raise KeyError(f"Unknown dataset(s): {missing}. Available datasets: {available}")

    return normalized

def run_training(config: EasyDict, dataset_choose, run_name: str):

    dataset_choose = normalize_dataset_names(config, dataset_choose)

    utils.same_seeds(config.trainer.seed)

    experiment = config.get('ablation', {}).get('name', 'baseline')
    run_checkpoint = f'{experiment}/seed_{config.trainer.seed}/{run_name}'

    logging_dir = os.getcwd() + '/logs/' + run_checkpoint + str(datetime.now())

    accelerator = Accelerator(cpu=False, log_with=["tensorboard"], project_dir=logging_dir)

    Logger(logging_dir if accelerator.is_local_main_process else None)

    if accelerator.num_processes != 1:
        raise ValueError('Ablation metrics currently require single-process training.')
    accelerator.init_trackers(os.path.split(__file__)[-1].split(".")[0])

    if accelerator.is_main_process:
        os.makedirs(f'model_store/{run_checkpoint}', exist_ok=True)
        with open(f'model_store/{run_checkpoint}/config.yml', 'w', encoding='utf-8') as f:
            yaml.safe_dump(__import__('json').loads(__import__('json').dumps(config)), f, default_flow_style=False)
    accelerator.print(objstr(config))

    accelerator.print(f"Fixed seed: {config.trainer.seed}")

    accelerator.print(f"Train dataset: {dataset_choose}")

    accelerator.print('Load Model...')

    model = give_model(config)
    accelerator.print(f'Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}')

    first_dataset = dataset_choose[0] if isinstance(dataset_choose, (list, tuple)) else dataset_choose

    image_size = config.dataset[first_dataset].image_size

    accelerator.print('Load Dataloader...')

    from src.CVCLoader import get_dataloader

    train_loader, val_loader = get_dataloader(config, dataset_choose=dataset_choose)

    include_background = False

    inference = monai.inferers.SlidingWindowInferer(roi_size=ensure_tuple_rep(image_size, 2), overlap=0.5,

                                                    sw_device=accelerator.device, device=accelerator.device)

    metrics = {

        'dice_metric': monai.metrics.DiceMetric(include_background=include_background,

                                                reduction=monai.utils.MetricReduction.MEAN_BATCH, get_not_nans=True),

        'miou_metric': monai.metrics.MeanIoU(include_background=include_background),

        'f1': monai.metrics.ConfusionMatrixMetric(include_background=include_background, metric_name='f1 score'),

        'precision': monai.metrics.ConfusionMatrixMetric(include_background=include_background,

                                                        metric_name="precision"),

        'recall': monai.metrics.ConfusionMatrixMetric(include_background=include_background, metric_name="recall"),

        'hd95_metric': monai.metrics.HausdorffDistanceMetric(percentile=95, include_background=include_background,

                                                            reduction=monai.utils.MetricReduction.MEAN_BATCH,

                                                            get_not_nans=True)

    }

    post_trans = monai.transforms.Compose([

        monai.transforms.Activations(sigmoid=True), monai.transforms.AsDiscrete(threshold=0.5)

    ])

                                

    optimizer = optim_factory.create_optimizer_v2(model, opt=config.trainer.optimizer,

                                                weight_decay=config.trainer.weight_decay,

                                                lr=config.trainer.lr, betas=(0.9, 0.95))

    scheduler = LinearWarmupCosineAnnealingLR(optimizer, warmup_epochs=config.trainer.warmup,

                                            max_epochs=config.trainer.num_epochs)

    loss_functions = {

        'focal_loss': monai.losses.FocalLoss(to_onehot_y=False),

        'dice_loss': monai.losses.DiceLoss(smooth_nr=0, smooth_dr=1e-5, to_onehot_y=False, sigmoid=True),

    }

    step = 0

    best_eopch = -1

    val_step = 0

    starting_epoch = 0

    best_acc = torch.tensor(-1.0)

    best_class = []

                                     

                                                                                                              

                                              

                            

    model, optimizer, scheduler, train_loader, val_loader = accelerator.prepare(model, optimizer, scheduler,

                                                                                train_loader, val_loader)

    checkpoint_dir = f'model_store/{run_checkpoint}/checkpoint'
    metadata_path = os.path.join(checkpoint_dir, 'epoch.pth.tar')
    if config.trainer.resume and os.path.isfile(metadata_path):
        accelerator.load_state(checkpoint_dir)
        metadata = torch.load(metadata_path, map_location='cpu')
        starting_epoch = metadata['epoch'] + 1
        best_acc = metadata['best_acc']
        best_class = metadata.get('best_class', [])
        step = starting_epoch * len(train_loader)
        val_step = starting_epoch * len(val_loader)
        accelerator.print(f'Resumed checkpoint at epoch {starting_epoch}')

    best_acc = best_acc.to(accelerator.device)

                    

    accelerator.print("Start Training!")

    for epoch in range(starting_epoch, min(config.trainer.num_epochs, config.trainer.get('stop_after_epoch', config.trainer.num_epochs))):

                  

        step = train_one_epoch(model, loss_functions, train_loader,

                            optimizer, scheduler, metrics,

                            post_trans, accelerator, epoch, step)

                    

        mean_acc, batch_acc, val_step = val_one_epoch(model, loss_functions, inference, val_loader,

                                                    config, metrics, val_step,

                                                    post_trans, accelerator, epoch)

                    

        if mean_acc > best_acc:

            best_dir = f"{os.getcwd()}/model_store/{run_checkpoint}/best"

            accelerator.save_state(output_dir=best_dir)

            best_acc = mean_acc

            best_class = batch_acc

            best_eopch = epoch

            if accelerator.is_main_process:

                best_dice = float(mean_acc.detach().cpu().item())

                best_miou = float(batch_acc.get('Val/mean miou_metric', 0.0))

                best_weight_name = f"best_dice_{best_dice:.4f}_miou_{best_miou:.4f}.pth"

                for old_best_weight in glob.glob(os.path.join(best_dir, "best_dice_*_miou_*.pth")):

                    os.remove(old_best_weight)

                torch.save(

                    accelerator.unwrap_model(model).state_dict(),

                    os.path.join(best_dir, best_weight_name),

                )

        accelerator.print('Cheakpoint...')

        accelerator.save_state(output_dir=f"{os.getcwd()}/model_store/{run_checkpoint}/checkpoint")

        torch.save({'epoch': epoch, 'best_acc': best_acc, 'best_class': best_class},

                f'{os.getcwd()}/model_store/{run_checkpoint}/checkpoint/epoch.pth.tar')

        accelerator.print(

            f'Epoch [{epoch + 1}/{config.trainer.num_epochs}] best acc:{best_acc}, Now : mean acc: {mean_acc}, mean class: {batch_acc}')

    accelerator.print(f"best acc: {best_acc}")

    accelerator.print(f"best class : {best_class}")

    accelerator.print(f"best epochs: {best_eopch}")

if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument('config', nargs='?', default='config.yml')

    parser.add_argument('--datasets', nargs='+', default=None)

    parser.add_argument('--gpu', default=None)

    parser.add_argument('--log', default=None)

    parser.add_argument('--seed', type=int, default=None)

    args = parser.parse_args()

    if args.gpu is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    config = EasyDict(yaml.load(open(args.config, 'r', encoding="utf-8"), Loader=yaml.FullLoader))

    if args.datasets is not None:

        config.trainer.dataset_choose = args.datasets[0] if len(args.datasets) == 1 else args.datasets

        config.trainer.train_separately = False

    if args.seed is not None:

        config.trainer.seed = args.seed

    if 'seed' not in config.trainer:

        config.trainer.seed = 328

    dataset_choose = normalize_dataset_names(config, config.trainer.dataset_choose)

    config.trainer.dataset_choose = dataset_choose

    if config.trainer.get('train_separately', False) and args.datasets is None:

        for dataset_name in dataset_choose:

            run_training(config, dataset_name, dataset_name)

    else:

        run_training(config, dataset_choose, '_'.join(dataset_choose))

    sys.exit(0)

