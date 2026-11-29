# LDB-Net

The complete source code of the LDB-Net model, training pipeline, data augmentation, and testing scripts, obtained from the server used for the `full_aug_v3` training run.

**Default configuration:** Input resolution of 352 × 352, batch size of 32, 8 data loading workers, 200 training epochs, and random seed 328. During training, data augmentation includes LAB color transfer, horizontal and vertical flipping, rotation, scaling, and brightness and contrast adjustments. Validation and testing use fixed resizing and normalization.

## Installation

The original server environment uses Linux, Python 3.8.10, PyTorch 2.0.0 with CUDA 11.8, and an NVIDIA RTX 3090 GPU. Dependency versions are specified in `requirements.txt`. An NVIDIA GPU and a CUDA compilation toolchain compatible with the installed PyTorch version are required.

```bash
pip install -r requirements.txt
cd DCNv4_op
python setup.py build_ext --inplace
cd ..
```

The source code does not include precompiled binaries. DCNv4 must be compiled on the target machine before execution. Flash Attention is an optional acceleration dependency. If it is not installed, standard attention is used instead.

## Datasets and Pretrained Weights

Place the pretrained PVT-v2-B2 weights at `pretrained/pvt_v2_b2.pth`. If the weights are unavailable, the current model implementation issues a warning and initializes the backbone without pretrained weights, which may lead to different experimental results.

The datasets should follow the `TrainDataset/TestDataset` directory structure used by PraNet:

```text
data/pranet/
  TrainDataset/
    images/
    masks/
  TestDataset/
    Kvasir/{images,masks}/
    CVC-ClinicDB/{images,masks}/
    CVC-300/{images,masks}/
    CVC-ColonDB/{images,masks}/
    ETIS-LaribPolypDB/{images,masks}/
```

Generate the fixed training, validation, and testing manifests using:

```bash
python scripts/benchmark_manifest.py data/pranet --output configs/benchmark_manifest.json
```

The manifest contains absolute file paths and should therefore be generated on the actual training machine. The script checks the sample counts and detects image-content overlap among the training, validation, and testing sets.

## Training and Testing the Complete Model

Run the following command to train and evaluate the complete LDB-Net:

```bash
python scripts/train_full.py --manifest configs/benchmark_manifest.json --epochs 200 --batch-size 32 --num-workers 8
```

Kvasir-SEG and CVC-ClinicDB are jointly used for training a single LDB-Net model. The best checkpoint is selected based on the validation Dice score. After training, the selected checkpoint is used to evaluate the model separately on all five test datasets.

To resume an existing run with the same run name and checkpoint, add the `--resume` argument. To create a new experiment, specify a custom tag using `--tag my_run`.

The default output locations are:

- **Best checkpoint:** `model_store/full_full_aug_v3/seed_328/Kvasir_SEG_CVC_ClinicDB/best/`
- **Testing results:** `run_logs/full_aug_v3_test_results.json`
