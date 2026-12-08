# SLENet: A Super-Lightweight yet Efficient Network for Image Steganalysis

Official PyTorch implementation of **SLENet**, published in *Signal Processing: Image Communication*.

SLENet is a super-lightweight network for spatial image steganalysis. Its backbone is built solely
from depthwise separable convolutions and dispenses with pooling, so steganographic detail is
preserved at a low parameter cost; a lightweight dual-view classifier then fuses two complementary
global statistics through a single layer. With only **0.027 M** parameters, SLENet reaches
**91.34%** accuracy on BOSSbase 1.01 under S-UNIWARD at 0.4 bpp.

## Requirements

- Python >= 3.8
- PyTorch >= 1.12 (CUDA recommended)
- See `requirements.txt`

```bash
pip install -r requirements.txt
```

Optional: `pip install torchinfo` to print the model summary via `python model/SLENet.py`.

## Dataset Preparation

SLENet expects **cover/stego image pairs** as 8-bit grayscale **PGM** files of size **256x256**,
named with consecutive integers starting from `1`:

```
1.pgm, 2.pgm, 3.pgm, ...
```

Arrange them into the following layout:

```
data/
├── cover/
│   ├── train/    # cover images, 1.pgm ... N.pgm
│   ├── valid/
│   └── test/
└── stego/
    ├── train/    # stego images, 1.pgm ... N.pgm (same names as the covers)
    ├── valid/
    └── test/
```

The `i`-th cover and the `i`-th stego image must form a pair. In the paper, covers are taken from
BOSSbase 1.01 and BOWS2, and stego images are generated with SUNIWARD (other schemes such as WOW
or HILL work equally well).

Default sizes are 6000 training, 1000 validation and 3000 test pairs, configurable via
`--train_size`, `--val_size` and `--test_size`.

## Training

```bash
python train.py \
    --cover_path ./data/cover/train \
    --stego_path ./data/stego/train \
    --valid_cover_path ./data/cover/valid \
    --valid_stego_path ./data/stego/valid \
    --test_cover_path ./data/cover/test \
    --test_stego_path ./data/stego/test \
    --batch_size 16 \
    --num_epochs 300 \
    --lr 0.002
```

Run `python train.py --help` for the full list of arguments.

The test set is evaluated only once, after the last epoch, so it never takes part in model
selection; the checkpoint with the best validation accuracy is kept during training.

Training writes to `logs/<timestamp>_SLENet_<stego_name>/`:

| File | Content |
| --- | --- |
| `training_log.csv` | per-epoch train/val accuracy and loss, learning rate and GeM `p`; the last row holds the test result |
| `training_info.txt` | hyper-parameters and optimizer/scheduler settings |
| `best_model_<acc>.pth` | checkpoint with the best validation accuracy |
| `tensorboard/` | TensorBoard event files (`tensorboard --logdir logs`) |

## Project Structure

```
.
├── dataset/
│   └── dataset2.py      # shared-memory / memory-mapped dataset loaders
├── model/
│   ├── SLENet.py        # network definition (SRMConv, CA, ECConv, GeM, ...)
│   └── kernels/         # SRM 3x3 and 5x5 high-pass filters
├── opts/
│   └── options.py       # command-line arguments
├── utils/
│   └── utils.py         # checkpointing and weight-initialization helpers
└── train.py             # training / validation / test entry point
```

## License

Licensed under the Apache License, Version 2.0. See `LICENSE` for the full text.

## Citation

If you find this code useful in your research, please cite:

```bibtex
@article{huang2027slenet,
  title     = {SLENet: A super-lightweight and efficient network for spatial image steganalysis},
  author    = {Huang, Zhipeng and Dai, Jingyi and Li, Haojun and Xie, Weixi and Zou, Weiping},
  journal   = {Signal Processing: Image Communication},
  volume    = {151},
  pages     = {117800},
  year      = {2026},
  issn      = {0923-5965},
  doi       = {10.1016/j.image.2026.117800},
  publisher = {Elsevier}
}
```

## Contact

Zhipeng Huang, Jingyi Dai, Haojun Li, Weixi Xie, Weiping Zou.
Issues and pull requests are welcome.

