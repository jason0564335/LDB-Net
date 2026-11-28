# LDB-Net

完整 LDB-Net 的模型、训练、数据增强和测试源码，取自完成 `full_aug_v3` 训练的服务器。

默认配置：输入 352 × 352，batch size 32，数据加载进程 8，200 轮，种子 328。训练时启用 LAB 颜色迁移、翻转、旋转、缩放和亮度对比度增强；验证、测试使用固定缩放和归一化。

## 安装

服务器使用 Linux、Python 3.8.10、PyTorch 2.0.0 + CUDA 11.8 和 RTX 3090。依赖版本见 `requirements.txt`。需要可用的 NVIDIA GPU 和匹配 PyTorch 的 CUDA 编译工具链。

```bash
pip install -r requirements.txt
cd DCNv4_op
python setup.py build_ext --inplace
cd ..
```

源码不含编译产物；DCNv4 需要在运行机器上编译。Flash Attention 是可选加速依赖，未安装时使用普通注意力。

## 数据和预训练权重

将 PVT-v2-B2 预训练参数放到 `pretrained/pvt_v2_b2.pth`。未提供时，当前模型实现会警告并从头训练，结果可能不同。

数据使用 PraNet 的 TrainDataset/TestDataset 格式：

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

生成固定训练、验证、测试名单：

```bash
python scripts/benchmark_manifest.py data/pranet --output configs/benchmark_manifest.json
```

名单包含绝对路径，应在实际训练机器上生成。脚本会检查样本数量和训练、验证、测试之间的图像内容重复。

## 训练完整模型并测试

```bash
python scripts/train_full.py --manifest configs/benchmark_manifest.json --epochs 200 --batch-size 32 --num-workers 8
```

Kvasir 和 ClinicDB 联合训练一个完整 LDB-Net，根据验证集 Dice 保存最佳权重；训练结束后，用该权重分别测试五个数据集。不运行消融实验。

已有同名运行及检查点时，可添加 `--resume` 恢复；新实验可使用 `--tag my_run`。

默认最佳权重输出到 `model_store/full_full_aug_v3/seed_328/Kvasir_SEG_CVC_ClinicDB/best/`，测试结果输出到 `run_logs/full_aug_v3_test_results.json`。

## 源码范围和版本

- `src/ldbnet_model/ldbnet.py`：完整网络、PVT 主干和解码器。
- `src/CVCLoader.py`、`src/color_augmentation.py`：数据读取和增强。
- `train.py`、`test.py`：训练及指标计算。
- `DCNv4_op/`：DCNv4 Python/C++/CUDA 源码。
- `scripts/train_full.py`：完整网络训练和测试入口。

`src/ablations.py` 和两个 suite 脚本是原训练入口的实际依赖，保留它们以保持本次训练使用的模型构造逻辑。上述完整模型命令仅选择 `full`。

原运行前两轮使用 batch 8、4 个数据加载进程，随后从第 2 轮检查点恢复，改为 batch 32、8 个进程。本目录默认从头以 batch 32 训练；由于只提供源码，不包含旧检查点，不能逐步重现原运行的前两轮状态。

`SOURCE_SHA256.json` 记录从服务器下载的原始源码哈希；网络、训练和算子代码未作改写。仅将配置中的服务器路径改成相对路径，将新训练默认恢复选项设为 false，并补充安装说明、依赖清单及 Git 忽略规则。

不包含数据集、预训练或训练权重、检查点、实验日志、测试结果、论文、缓存及编译二进制文件。第三方源码中的版权和许可证声明保留原样。
