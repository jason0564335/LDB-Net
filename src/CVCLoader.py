import os

import torch.utils.data as data

import numpy as np

import cv2

import albumentations as A

from albumentations.pytorch import ToTensorV2

import warnings
from src.color_augmentation import eat_lab_transfer

warnings.filterwarnings('ignore')

class PolypDataset(data.Dataset):

    def __init__(self, image_root, gt_root, augmentations, train=True, train_ratio=0.8, samples=None, mask_names=None,
                 color_references=None, evaluation_color_seed=None, enable_color_transfer=False):

        self.image_root = image_root

        self.gt_root = gt_root

        self.train = train
        self.mask_names = mask_names or {}
        self.color_references = color_references
        # Evaluation always uses the original RGB image, even for legacy configs.
        self.enable_color_transfer = bool(train and enable_color_transfer)
        self.evaluation_color_seed = evaluation_color_seed
        self.reference_groups = None
        if color_references is not None:
            if not color_references:
                raise ValueError('Color reference pool cannot be empty')
            self.reference_groups = (
                [r for r in color_references if os.path.splitext(r['name'])[0].isdigit()],
                [r for r in color_references if not os.path.splitext(r['name'])[0].isdigit()])


        self.samples = sorted(name for name in os.listdir(image_root) if not name.startswith('.'))
        if samples is not None:
            self.samples = list(samples)
        elif train==True:

            self.samples = self.samples[:int(len(self.samples) * train_ratio)]

        else:

            self.samples = self.samples[int(len(self.samples) * train_ratio):]

        self.transform = augmentations

        self.color1, self.color2 = [], []

        for name in self.samples:

            if name[:-4].isdigit():

                self.color1.append(name)

            else:

                self.color2.append(name)

    def __getitem__(self, idx):

        name  = self.samples[idx]

        image = cv2.imread(self.image_root+'/'+name)

        if self.enable_color_transfer and self.color_references is not None:
            numeric, other = self.reference_groups
            rng = np.random
            if other and rng.rand() < 0.7:
                record = other[idx % len(other)]
            elif numeric:
                record = numeric[idx % len(numeric)]
            else:
                # EAT falls back to the input when no numeric pool exists.
                record = None
            reference = cv2.imread(os.path.join(record['image_root'], record['name'])) if record else image
            if reference is None:
                raise FileNotFoundError(record)
            image = eat_lab_transfer(image, reference)
        elif self.train and self.enable_color_transfer:

            if len(self.color2) != 0 and np.random.rand()<0.7:

                name2 = self.color2[idx%len(self.color2)]

            elif len(self.color1) != 0:

                name2 = self.color1[idx%len(self.color1)]

            else:

                name2 = name  

            image2 = cv2.imread(self.image_root+'/'+name2)

            image = eat_lab_transfer(image, image2)

        else:

            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask  = cv2.imread(self.gt_root+'/'+self.mask_names.get(name, name), cv2.IMREAD_GRAYSCALE)/255.0

        pair  = self.transform(image=image, mask=mask)

        return pair['image'], pair['mask'].unsqueeze(0)

    def __len__(self):

        return len(self.samples)

                                

def give_augmentations(config, train=True):

    transforms_list = [

            # Albumentations uses nearest-neighbor interpolation for masks.
            A.Resize(config.image_size, config.image_size, interpolation=cv2.INTER_LINEAR),

        ]

    if train:

        transforms_list.extend([

            A.HorizontalFlip(p=0.5),

            A.VerticalFlip(p=0.5),
            A.ShiftScaleRotate(shift_limit=0.025, scale_limit=0.1, rotate_limit=15,
                               interpolation=cv2.INTER_LINEAR,
                               border_mode=cv2.BORDER_CONSTANT, p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.3),

                                      

        ])

    # Photometric augmentation must operate before ImageNet normalization.
    transforms_list.extend([A.Normalize(), ToTensorV2()])

    augmentations = A.Compose(transforms_list)

    return augmentations

def _resolve_polyp_roots(data_root):

    candidates = [

        ('images', 'masks'),

        ('Original', 'GroundTruth'),

        ('Original', 'Ground Truth'),

        ('PNG/Original', 'PNG/GroundTruth'),

        ('PNG/Original', 'PNG/Ground Truth'),

    ]

    for image_dir, mask_dir in candidates:

        image_root = os.path.join(data_root, image_dir)

        gt_root = os.path.join(data_root, mask_dir)

        if os.path.isdir(image_root) and os.path.isdir(gt_root):

            return image_root, gt_root

    tried = '\n'.join(

        f'  image: {os.path.join(data_root, image_dir)} | mask: {os.path.join(data_root, mask_dir)}'

        for image_dir, mask_dir in candidates

    )

    raise FileNotFoundError(

        f'Cannot find image/mask folders under {data_root}. Tried:\n{tried}'

    )

def get_dataloader(config, dataset_choose='CVC_ClinicDB'):

    color_mode = config.get('color_augmentation', {}).get('mode', 'none')
    if color_mode not in ('none', 'eat_lab_train_only'):
        raise ValueError('color_augmentation.mode must be none or eat_lab_train_only; '
                         'evaluation color transfer is no longer supported.')
    color_enabled = color_mode == 'eat_lab_train_only'
    if config.get('benchmark_manifest'):
        import json
        with open(config.benchmark_manifest) as f:
            manifest = json.load(f)
        datasets = {}
        loader_config = config.dataset[config.trainer.dataset_choose[0]]
        color_policy = config.get('color_augmentation', {})
        enabled = color_enabled
        for split in ('train', 'val'):
            parts = []
            sources = sorted({r['source'] for r in manifest[split]})
            for source in sources:
                records = [r for r in manifest[split] if r['source'] == source]
                assert len({(r['image_root'], r['mask_root']) for r in records}) == 1
                parts.append(PolypDataset(records[0]['image_root'], records[0]['mask_root'],
                    give_augmentations(loader_config, train=split == 'train'),
                    train=split == 'train', samples=[r['name'] for r in records],
                    mask_names={r['name']: r['mask_name'] for r in records},
                    color_references=manifest['train'] if enabled and split == 'train' else None,
                    evaluation_color_seed=color_policy.get('evaluation_seed', 328),
                    enable_color_transfer=enabled and split == 'train'))
            datasets[split] = data.ConcatDataset(parts)
        return tuple(data.DataLoader(datasets[split], batch_size=loader_config.batch_size,
            shuffle=split == 'train', num_workers=loader_config.num_workers,
            pin_memory=True) for split in ('train', 'val'))

    dataset_names = dataset_choose if isinstance(dataset_choose, (list, tuple)) else [dataset_choose]

    train_datasets = []

    val_datasets = []

    loader_config = config.dataset[dataset_names[0]]

    for name in dataset_names:

        dataset_config = config.dataset[name]

        image_root, gt_root = _resolve_polyp_roots(dataset_config.data_root)

        train_augmentation = give_augmentations(dataset_config, train=True)

        val_augmentation = give_augmentations(dataset_config, train=False)

        train_datasets.append(

            PolypDataset(image_root, gt_root, train_augmentation, train=True,
                         train_ratio=dataset_config.train_ratio, enable_color_transfer=color_enabled)

        )

        val_datasets.append(

            PolypDataset(image_root, gt_root, val_augmentation, train=False,
                         train_ratio=dataset_config.train_ratio, enable_color_transfer=False)

        )

    train_dataset = train_datasets[0] if len(train_datasets) == 1 else data.ConcatDataset(train_datasets)

    test_dataset = val_datasets[0] if len(val_datasets) == 1 else data.ConcatDataset(val_datasets)

    train_loader = data.DataLoader(dataset=train_dataset,

                                  batch_size=loader_config.batch_size,

                                  shuffle=True,

                                  num_workers=loader_config.num_workers,

                                  pin_memory=True)

    test_loader = data.DataLoader(dataset=test_dataset,

                                  batch_size=loader_config.batch_size,

                                  shuffle=False,

                                  num_workers=loader_config.num_workers,

                                  pin_memory=True)

    return train_loader, test_loader

