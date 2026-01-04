"""This module is used to train the Srnet model with optimized data loading."""

import os
import sys
import time
import torch
import csv
import logging

from torch.cuda.amp import autocast, GradScaler
from torch import nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torchvision import transforms
from dataset import dataset2
from model.SLENet import SLENet
from opts.options import arguments
from utils.utils import latest_checkpoint, saver
from torch.utils.tensorboard import SummaryWriter

# -------------------- Configuration --------------------
opt = arguments()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 设置线程数限制以减少CPU争用
torch.set_num_threads(2)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

# -------------------- Logging Setup --------------------
logging.basicConfig(
    filename="training.log",
    format="%(asctime)s %(message)s",
    level=logging.DEBUG,
)


class EarlyStopping:
    """Early stopping to prevent overfitting"""

    def __init__(self, patience=10, min_delta=0, restore_best_weights=True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_model_state = None

    def __call__(self, val_accuracy, model):
        score = val_accuracy

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(model)
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
                if self.restore_best_weights:
                    print('Restoring best model weights...')
                    model.load_state_dict(self.best_model_state)
        else:
            self.best_score = score
            self.save_checkpoint(model)
            self.counter = 0

    def save_checkpoint(self, model):
        """Saves model state when validation accuracy improves"""
        self.best_model_state = model.state_dict().copy()


def create_dataloaders(opt):
    """Create dataloaders with optimized dataset."""

    print("Loading training data...")
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=5),
        transforms.ToTensor(),
    ])
    train_data = dataset2.SharedMemoryDataset(
        opt.cover_path,
        opt.stego_path,
        opt.train_size,
        transform=transform
    )

    print("Loading validation data...")
    val_data = dataset2.SharedMemoryDataset(
        opt.valid_cover_path,
        opt.valid_stego_path,
        opt.val_size,
    )

    print("Loading test data...")
    test_data = dataset2.SharedMemoryDataset(
        opt.test_cover_path,
        opt.test_stego_path,
        opt.test_size,
    )

    # 使用更保守的配置减少CPU占用
    train_loader = DataLoader(
        train_data,
        batch_size=opt.batch_size,
        shuffle=True,
        num_workers=0,  # 单进程避免CPU争用
        pin_memory=True,
        persistent_workers=False,  # 禁用持久化worker
        prefetch_factor=None,  # 禁用预取
    )

    valid_loader = DataLoader(
        val_data,
        batch_size=opt.batch_size,
        shuffle=False,
        drop_last=True,
        num_workers=0,
        pin_memory=True,
        persistent_workers=False,
        prefetch_factor=None,
    )

    test_loader = DataLoader(
        test_data,
        batch_size=opt.batch_size,
        shuffle=False,
        drop_last=True,
        num_workers=0,
        pin_memory=True,
        persistent_workers=False,
        prefetch_factor=None,
    )

    print("DataLoaders created with shared memory optimization")
    return train_loader, valid_loader, test_loader


def training_step(model, batch, train_loss_fn, optimizer, scaler, device):
    """Optimized training step with memory efficiency."""
    # 直接使用预处理的tensors，避免额外的内存分配
    cover = batch["cover"].to(device, dtype=torch.float, non_blocking=True)
    stego = batch["stego"].to(device, dtype=torch.float, non_blocking=True)

    images = torch.cat((cover, stego), 0)
    batch_size = cover.size(0)

    # 预分配labels避免重复创建
    labels = torch.cat([
        torch.zeros(batch_size, dtype=torch.long, device=device),
        torch.ones(batch_size, dtype=torch.long, device=device)
    ])

    with autocast():
        outputs = model(images)
        loss = train_loss_fn(outputs, labels)

    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)  # 更高效的内存清零

    # 简化精度计算
    accuracy = (torch.argmax(outputs, 1) == labels).float().mean() * 100
    return loss.item(), accuracy.item()


def validation_step(model, batch, val_loss_fn, device):
    """Optimized validation step."""
    cover = batch["cover"].to(device, dtype=torch.float, non_blocking=True)
    stego = batch["stego"].to(device, dtype=torch.float, non_blocking=True)

    images = torch.cat((cover, stego), 0)
    batch_size = cover.size(0)

    labels = torch.cat([
        torch.zeros(batch_size, dtype=torch.long, device=device),
        torch.ones(batch_size, dtype=torch.long, device=device)
    ])

    with torch.no_grad(), autocast():
        outputs = model(images)
        loss = val_loss_fn(outputs, labels)

    accuracy = (torch.argmax(outputs, 1) == labels).float().mean() * 100
    return loss.item(), accuracy.item()


def test_model(model, test_loader, device):
    """测试模型在测试集上的性能"""
    model.eval()
    test_accuracy = []

    print("\n" + "=" * 60)
    print("Running Test on Test Dataset...")
    print("=" * 60)

    start_time = time.time()

    for i, test_batch in enumerate(test_loader):
        cover = test_batch["cover"].to(device, dtype=torch.float, non_blocking=True)
        stego = test_batch["stego"].to(device, dtype=torch.float, non_blocking=True)

        images = torch.cat((cover, stego), 0)
        batch_size = cover.size(0)

        labels = torch.cat([
            torch.zeros(batch_size, dtype=torch.long, device=device),
            torch.ones(batch_size, dtype=torch.long, device=device)
        ])

        with torch.no_grad(), autocast():
            outputs = model(images)

        accuracy = (torch.argmax(outputs, 1) == labels).float().mean() * 100
        test_accuracy.append(accuracy.item())

        # 进度显示
        sys.stdout.write(f"\rTest Progress: {i + 1}/{len(test_loader)} batches")
        sys.stdout.flush()

    avg_test_acc = sum(test_accuracy) / len(test_accuracy)
    test_time = time.time() - start_time

    print(f"\nTest Completed!")
    print(f"Test Accuracy: {avg_test_acc:.3f}%")
    print(f"Test Time: {test_time:.2f}s")
    print("=" * 60)

    return avg_test_acc


def extract_stego_name(stego_path):
    """从stego路径中提取隐写术名称"""
    # 去除末尾的斜杠
    path = stego_path.rstrip('/')
    # 获取最后一个斜杠前的目录名
    stego_name = os.path.basename(os.path.dirname(path))
    return stego_name


def get_gem_p_value(model):
    """获取GeM池化层的p值"""
    try:
        # 首先尝试获取GeM层
        if hasattr(model, 'layer2') and hasattr(model.layer2, 'gem_pool'):
            gem_layer = model.layer2.gem_pool

            # 检查是否是GeM层
            if gem_layer.__class__.__name__ == 'GeM':
                # 获取p值
                if isinstance(gem_layer.p, torch.nn.Parameter):
                    # 如果是可训练参数
                    raw_p = gem_layer.p.item()
                    # 计算实际使用的p值（经过clamp后）
                    used_p = max(raw_p, 1.0)  # clamp(min=1.0)
                    return raw_p, used_p
                else:
                    # 如果是固定值
                    fixed_p = gem_layer.p
                    return fixed_p, fixed_p
        return None, None

    except Exception as e:
        print(f"获取GeM p值时出错: {e}")
        return None, None


if __name__ == "__main__":
    # 强制单进程避免CUDA问题
    torch.multiprocessing.set_start_method('spawn', force=True)

    # 设置GPU优化
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True  # 加速卷积
        torch.backends.cudnn.deterministic = False  # 允许非确定性算法以获得速度

    scaler = GradScaler()

    # 创建数据加载器
    train_loader, valid_loader, test_loader = create_dataloaders(opt)

    # 模型和优化器设置
    model = SLENet().to(device)
    model_name = model.__class__.__name__

    # 在训练开始前检查GeM层的初始p值
    print("\n" + "=" * 60)
    print("检查GeM层的初始p值...")
    initial_raw_p, initial_used_p = get_gem_p_value(model)
    if initial_raw_p is not None:
        print(f"初始GeM p值: 参数值={initial_raw_p:.6f}, 实际使用值={initial_used_p:.6f}")
    else:
        print("未找到GeM层!")
    print("=" * 60)

    optimizer = AdamW(
        lr=opt.lr,
        params=model.parameters(),
        eps=1e-08,
        weight_decay=0.001
    )

    # 使用标准交叉熵损失函数
    train_loss_fn = nn.CrossEntropyLoss().to(device)
    val_loss_fn = nn.CrossEntropyLoss().to(device)

    DECAY_EPOCH = [200, 250, 280]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=DECAY_EPOCH, gamma=0.1)

    # 初始化早停
    # early_stopping = EarlyStopping(
    #     patience=opt.early_stop_patience,
    #     min_delta=opt.early_stop_min_delta,
    #     restore_best_weights=opt.early_stop_restore_best_weights
    # )

    # -------------------- Logging Setup --------------------
    # 从stego_path中提取隐写术名称
    stego_name = extract_stego_name(opt.stego_path)

    # Create log directory with timestamp, model name and stego name
    current_time_str = time.strftime("%Y%m%d_%H%M%S")
    log_dir = os.path.join("logs", f"{current_time_str}_{model_name}_{stego_name}")
    os.makedirs(log_dir, exist_ok=True)

    # Initialize TensorBoard writer
    writer = SummaryWriter(os.path.join(log_dir, 'tensorboard'))

    # Initialize CSV logger
    csv_filename = os.path.join(log_dir, 'training_log.csv')
    with open(csv_filename, 'w', newline='') as csvfile:
        csv_writer = csv.writer(csvfile)
        csv_writer.writerow(['epoch', 'lr', 'train_accuracy', 'val_accuracy',
                             'train_loss', 'val_loss', 'test_accuracy',
                             'gem_p_raw', 'gem_p_used', 'current_time'])

    # Initialize text logger
    txt_filename = os.path.join(log_dir, 'training_info.txt')
    with open(txt_filename, 'w') as f:
        f.write(f"Model Architecture: {model_name}\n")
        f.write(f"Initial Learning Rate: {opt.lr}\n")
        f.write(f"Batch Size: {opt.batch_size}\n")
        f.write(f"Steganography Method: {stego_name}\n")
        if initial_raw_p is not None:
            f.write(f"Initial GeM p value: {initial_raw_p:.6f}\n")
        f.write(f"Optimizer: {optimizer.__class__.__name__}\n")
        f.write("Optimizer Parameters:\n")
        for key in optimizer.param_groups[0]:
            if key != 'params':
                f.write(f"  {key}: {optimizer.param_groups[0][key]}\n")
        f.write(f"\nScheduler: {scheduler.__class__.__name__}\n")
        f.write(f"\nTraining Samples: {opt.train_size}")
        f.write(f"\nValidation Samples: {opt.val_size}")
        f.write(f"\nTest Samples: {opt.test_size}")
        f.write(f"\nData Loading: Shared Memory Optimized")
        # f.write(f"\nEarly Stopping: Patience={opt.early_stop_patience}, Min Delta={opt.early_stop_min_delta}")

    # -------------------- Checkpoint Handling --------------------
    max_val_acc = 0.0  # Track best validation accuracy
    check_point = latest_checkpoint()
    if check_point:
        pth = os.path.join(opt.checkpoints_dir, "net_" + str(check_point) + ".pt")
        ckpt = torch.load(pth, weights_only=False)
        START_EPOCH = ckpt["epoch"] + 1
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])

        # 从检查点加载后检查GeM p值
        checkpoint_raw_p, checkpoint_used_p = get_gem_p_value(model)
        if checkpoint_raw_p is not None:
            print(f"从检查点恢复的GeM p值: 参数值={checkpoint_raw_p:.6f}, 实际使用值={checkpoint_used_p:.6f}")

        print(f"Resuming training from epoch {START_EPOCH}")
    else:
        START_EPOCH = 1
        if not os.path.exists(opt.checkpoints_dir):
            os.makedirs(opt.checkpoints_dir)
        print("No checkpoints found. Starting new training.")

    # 训练循环
    print("\nStarting training with optimized data loading...")
    # print(f"Early stopping patience: {opt.early_stop_patience} epochs")

    # 添加内存监控
    if torch.cuda.is_available():
        initial_memory = torch.cuda.memory_allocated() / 1024 ** 3
        print(f"Initial GPU memory usage: {initial_memory:.2f} GB")

    for epoch in range(START_EPOCH, opt.num_epochs + 1):
        # 检查早停
        # if early_stopping.early_stop:
        #     print(f"Early stopping triggered at epoch {epoch}")
        #     break

        # 训练阶段
        model.train()
        training_loss, training_accuracy = [], []
        st_time = time.time()

        for i, train_batch in enumerate(train_loader):
            loss, accuracy = training_step(model, train_batch, train_loss_fn, optimizer, scaler, device)
            training_loss.append(loss)
            training_accuracy.append(accuracy)

            # 进度报告
            sys.stdout.write(
                f"\rEpoch: {epoch}/{opt.num_epochs} | "
                f"Batch: {i + 1}/{len(train_loader)} | "
                f"Loss: {training_loss[-1]:.4f} | "
                f"Acc: {training_accuracy[-1]:.2f}% | "
                f"LR: {optimizer.param_groups[0]['lr']:.2e}"
            )

        # 验证阶段
        model.eval()
        validation_loss, validation_accuracy = [], []

        for val_batch in valid_loader:
            loss, accuracy = validation_step(model, val_batch, val_loss_fn, device)
            validation_loss.append(loss)
            validation_accuracy.append(accuracy)

        # 计算指标
        avg_train_loss = sum(training_loss) / len(training_loss)
        avg_train_acc = sum(training_accuracy) / len(training_accuracy)
        avg_val_loss = sum(validation_loss) / len(validation_loss)
        avg_val_acc = sum(validation_accuracy) / len(validation_accuracy)
        current_time = time.strftime("%Y-%m-%d %H:%M:%S")

        # 学习率调度
        scheduler.step()

        # 早停检查
        # early_stopping(avg_val_acc, model)

        # 每个epoch都运行测试
        test_acc = test_model(model, test_loader, device)

        # 获取当前epoch的GeM p值
        gem_p_raw, gem_p_used = get_gem_p_value(model)

        # 保存最佳模型
        if avg_val_acc > max_val_acc:
            max_val_acc = avg_val_acc
            best_model_path = os.path.join(log_dir, f"best_model_{avg_val_acc:.3f}.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': max_val_acc,
                'test_acc': test_acc,
                'gem_p_raw': gem_p_raw,
                'gem_p_used': gem_p_used,
            }, best_model_path)
            print(f"\nNew best model saved with validation accuracy {max_val_acc:.3f}%")
            if gem_p_raw is not None:
                print(f"Best model GeM p值: 参数值={gem_p_raw:.6f}, 实际使用值={gem_p_used:.6f}")

        # -------------------- Logging --------------------
        # Update CSV log
        with open(csv_filename, 'a', newline='') as csvfile:
            csv_writer = csv.writer(csvfile)
            csv_writer.writerow([
                epoch,
                f"{optimizer.param_groups[0]['lr']:.2e}",
                f"{avg_train_acc:.3f}",
                f"{avg_val_acc:.3f}",
                f"{avg_train_loss:.4f}",
                f"{avg_val_loss:.4f}",
                f"{test_acc:.3f}",
                f"{gem_p_raw:.6f}" if gem_p_raw is not None else "N/A",
                f"{gem_p_used:.6f}" if gem_p_used is not None else "N/A",
                current_time
            ])

        # Update TensorBoard
        writer.add_scalars("Accuracy", {'train': avg_train_acc, 'val': avg_val_acc, 'test': test_acc}, epoch)
        writer.add_scalars("Loss", {'train': avg_train_loss, 'val': avg_val_loss}, epoch)
        writer.add_scalar('Learning Rate', optimizer.param_groups[0]['lr'], epoch)

        if gem_p_raw is not None:
            writer.add_scalar('GeM_p/raw', gem_p_raw, epoch)
            writer.add_scalar('GeM_p/used', gem_p_used, epoch)

        # Save checkpoint
        if opt.checkpoints and epoch % 1 == 0:
            saver({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": avg_train_loss,
                "val_loss": avg_val_loss,
                "val_acc": avg_val_acc,
                "test_acc": test_acc,
                "lr": optimizer.param_groups[0]['lr'],
                "gem_p_raw": gem_p_raw,
                "gem_p_used": gem_p_used,
            }, opt.checkpoints_dir, epoch)

        # -------------------- Console Reporting --------------------
        if gem_p_raw is not None:
            print(f"\nEpoch {epoch} Summary | "
                  f"Train Loss: {avg_train_loss:.4f} | "
                  f"Val Loss: {avg_val_loss:.4f} | "
                  f"Train Acc: {avg_train_acc:.3f}% | "
                  f"Val Acc: {avg_val_acc:.3f}% | "
                  f"Test Acc: {test_acc:.3f}% | "
                  f"GeM p: {gem_p_raw:.6f} (used: {gem_p_used:.6f}) | "
                  f"Time: {time.time() - st_time:.1f}s")
        else:
            print(f"\nEpoch {epoch} Summary | "
                  f"Train Loss: {avg_train_loss:.4f} | "
                  f"Val Loss: {avg_val_loss:.4f} | "
                  f"Train Acc: {avg_train_acc:.3f}% | "
                  f"Val Acc: {avg_val_acc:.3f}% | "
                  f"Test Acc: {test_acc:.3f}% | "
                  f"Time: {time.time() - st_time:.1f}s")

        # 如果p值小于1，给出警告
        if gem_p_raw is not None and gem_p_raw < 1.0:
            print(f"警告: GeM p值({gem_p_raw:.6f})小于1.0，但前向传播中使用clamp(min=1.0)后的值({gem_p_used:.6f})")

        # 定期清理GPU缓存
        if torch.cuda.is_available() and epoch % 5 == 0:
            torch.cuda.empty_cache()

    # 训练结束时运行最终测试
    print("\n" + "=" * 60)
    print("Training Completed! Running Final Test...")
    print("=" * 60)

    final_test_acc = test_model(model, test_loader, device)

    # 获取最终的GeM p值
    final_gem_p_raw, final_gem_p_used = get_gem_p_value(model)
    if final_gem_p_raw is not None:
        print(f"Final GeM p值: 参数值={final_gem_p_raw:.6f}, 实际使用值={final_gem_p_used:.6f}")

    # 记录最终测试结果
    with open(csv_filename, 'a', newline='') as csvfile:
        csv_writer = csv.writer(csvfile)
        csv_writer.writerow([
            'FINAL', '', '', '', '', '',
            f"{final_test_acc:.3f}",
            f"{final_gem_p_raw:.6f}" if final_gem_p_raw is not None else "N/A",
            f"{final_gem_p_used:.6f}" if final_gem_p_used is not None else "N/A",
            time.strftime("%Y-%m-%d %H:%M:%S")
        ])

    writer.add_scalar('Final Test Accuracy', final_test_acc, opt.num_epochs + 1)
    if final_gem_p_raw is not None:
        writer.add_scalar('Final GeM p/raw', final_gem_p_raw, opt.num_epochs + 1)
        writer.add_scalar('Final GeM p/used', final_gem_p_used, opt.num_epochs + 1)

    print(f"\nFinal Test Accuracy: {final_test_acc:.3f}%")
    print("Training and Testing Completed Successfully!")

    # 关闭TensorBoard writer
    writer.close()
