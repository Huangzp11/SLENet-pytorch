"""This module provides method to enter various input to the model training."""
import argparse


def arguments() -> str:
    """This function returns arguments."""

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cover_path",
        default=r"D:\dataset9\dataset9\cover\train",
    )
    parser.add_argument(
        "--stego_path",
        default=r"D:\dataset9\dataset9\SUNIWARD04\train",
    )
    parser.add_argument(
        "--valid_cover_path",
        default=r"D:\dataset9\dataset9\cover\valid",
    )
    parser.add_argument(
        "--valid_stego_path",
        default=r"D:\dataset9\dataset9\SUNIWARD04\valid"
    )
    parser.add_argument(
        "--test_cover_path",
        default=r"D:\dataset9\dataset9\cover\test",
    )
    parser.add_argument(
        "--test_stego_path",
        default=r"D:\dataset9\dataset9\SUNIWARD04\test",
    )
    parser.add_argument(
        "--checkpoints",
        default=False,
    )
    parser.add_argument("--checkpoints_dir", default="./checkpoints/")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_epochs", type=int, default=300)
    parser.add_argument("--train_size", type=int, default=6000)
    parser.add_argument("--val_size", type=int, default=1000)
    parser.add_argument('--test_size', type=int, default=3000)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--test_model_path", type=str,
                        default=r"C:\Users\hzp\Desktop\finlogs\对比试验\SLENet\SUNIWARD04\best_model_92.288.pth",
                        help="Path to the .pth model file")
    opt = parser.parse_args()
    return opt
