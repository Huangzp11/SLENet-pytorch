"""This module provides method to enter various input to the model training."""

import argparse


def arguments() -> str:
    """This function returns arguments."""

    parser = argparse.ArgumentParser(
        description="Train SLENet for spatial image steganalysis."
    )

    # -------------------- Dataset --------------------
    parser.add_argument(
        "--cover_path",
        default="./data/cover/train",
        help="Directory of cover images used for training.",
    )
    parser.add_argument(
        "--stego_path",
        default="./data/stego/train",
        help="Directory of stego images used for training.",
    )
    parser.add_argument(
        "--valid_cover_path",
        default="./data/cover/valid",
        help="Directory of cover images used for validation.",
    )
    parser.add_argument(
        "--valid_stego_path",
        default="./data/stego/valid",
        help="Directory of stego images used for validation.",
    )
    parser.add_argument(
        "--test_cover_path",
        default="./data/cover/test",
        help="Directory of cover images used for test.",
    )
    parser.add_argument(
        "--test_stego_path",
        default="./data/stego/test",
        help="Directory of stego images used for test.",
    )

    # -------------------- Checkpoints --------------------
    parser.add_argument(
        "--checkpoints",
        action="store_true",
        help="Save a checkpoint at the end of every epoch.",
    )
    parser.add_argument("--checkpoints_dir", default="./checkpoints/")

    # -------------------- Optimization --------------------
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_epochs", type=int, default=300)
    parser.add_argument("--train_size", type=int, default=6000)
    parser.add_argument("--val_size", type=int, default=1000)
    parser.add_argument("--test_size", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=0.002)

    opt = parser.parse_args()
    return opt
