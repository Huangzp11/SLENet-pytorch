"""This module provide the data sample for training."""

import os
import time
from typing import Tuple
import torch
from torch import Tensor
from torch.utils.data import Dataset
import cv2
import numpy as np
from opts.options import arguments
import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory
import struct

opt = arguments()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class SharedMemoryDataset(Dataset):
    """Ultra-fast dataset using shared memory to avoid CPU memory duplication."""

    def __init__(
        self,
        cover_path: str,
        stego_path: str,
        size: int,
        transform=None,
    ) -> None:

        self.cover_path = cover_path
        self.stego_path = stego_path
        self.data_size = size
        self.transform = transform
        print(f"Loading {size} images into shared memory...")
        start_time = time.time()

        # 使用共享内存存储数据
        self.cover_shm = None
        self.stego_shm = None

        try:
            # 计算所需共享内存大小 (256x256 images, float32)
            image_size = 256 * 256 * 4  # 4 bytes per float32
            total_size = size * image_size

            # 创建共享内存
            self.cover_shm = SharedMemory(create=True, size=total_size)
            self.stego_shm = SharedMemory(create=True, size=total_size)

            # 将numpy数组映射到共享内存
            cover_buffer = np.ndarray((size, 256, 256), dtype=np.float32, buffer=self.cover_shm.buf)
            stego_buffer = np.ndarray((size, 256, 256), dtype=np.float32, buffer=self.stego_shm.buf)

            successful_loads = 0
            for i in range(1, size + 1):
                img_name = str(i) + ".pgm"

                try:
                    # 使用OpenCV加载图像
                    cover_array = cv2.imread(os.path.join(cover_path, img_name), cv2.IMREAD_GRAYSCALE)
                    stego_array = cv2.imread(os.path.join(stego_path, img_name), cv2.IMREAD_GRAYSCALE)

                    if cover_array is None or stego_array is None:
                        continue

                    # 归一化并存储到共享内存
                    cover_buffer[successful_loads] = cover_array.astype(np.float32) / 255.0
                    stego_buffer[successful_loads] = stego_array.astype(np.float32) / 255.0
                    successful_loads += 1

                except Exception as e:
                    print(f"Error loading {img_name}: {e}")
                    continue

                if i % 1000 == 0:
                    elapsed = time.time() - start_time
                    print(f"Processed {i}/{size} | Time: {elapsed:.2f}s")

            self.data_size = successful_loads
            print(f"Shared memory dataset loaded {successful_loads} images in {time.time() - start_time:.2f} seconds")

        except Exception as e:
            print(f"Shared memory initialization failed: {e}, falling back to normal memory")
            # 回退到普通内存存储
            self._fallback_init(cover_path, stego_path, size)

    def _fallback_init(self, cover_path, stego_path, size):
        """回退到普通内存初始化"""
        self.cover_tensors = torch.zeros((size, 1, 256, 256), dtype=torch.float32)
        self.stego_tensors = torch.zeros((size, 1, 256, 256), dtype=torch.float32)

        successful_loads = 0
        for i in range(1, size + 1):
            img_name = str(i) + ".pgm"

            try:
                cover_array = cv2.imread(os.path.join(cover_path, img_name), cv2.IMREAD_GRAYSCALE)
                stego_array = cv2.imread(os.path.join(stego_path, img_name), cv2.IMREAD_GRAYSCALE)

                if cover_array is None or stego_array is None:
                    continue

                self.cover_tensors[successful_loads] = torch.from_numpy(cover_array).float().unsqueeze(0)
                self.stego_tensors[successful_loads] = torch.from_numpy(stego_array).float().unsqueeze(0)
                successful_loads += 1

            except Exception as e:
                print(f"Error loading {img_name}: {e}")
                continue

        self.cover_tensors = self.cover_tensors[:successful_loads]
        self.stego_tensors = self.stego_tensors[:successful_loads]
        self.data_size = successful_loads
        self.cover_shm = None  # 标记为不使用共享内存

    def __len__(self) -> int:
        return self.data_size

    def __getitem__(self, index: int) -> dict:
        if self.cover_shm is not None:
            # 从共享内存读取
            cover_buffer = np.ndarray((self.data_size, 256, 256), dtype=np.float32, buffer=self.cover_shm.buf)
            stego_buffer = np.ndarray((self.data_size, 256, 256), dtype=np.float32, buffer=self.stego_shm.buf)

            cover_tensor = torch.from_numpy(cover_buffer[index].copy()).unsqueeze(0)
            stego_tensor = torch.from_numpy(stego_buffer[index].copy()).unsqueeze(0)
        else:
            # 从普通内存读取
            cover_tensor = self.cover_tensors[index]
            stego_tensor = self.stego_tensors[index]
        if self.transform:
            cover_tensor = self.transform(cover_tensor)
            stego_tensor = self.transform(stego_tensor)
        return {
            "cover": cover_tensor,
            "stego": stego_tensor,
            "label": [torch.tensor(0, dtype=torch.long), torch.tensor(1, dtype=torch.long)]
        }

    def __del__(self):
        """清理共享内存"""
        if self.cover_shm is not None:
            self.cover_shm.close()
            self.cover_shm.unlink()
        if self.stego_shm is not None:
            self.stego_shm.close()
            self.stego_shm.unlink()

class MemoryMappedDataset(Dataset):
    """使用内存映射文件的替代方案，减少内存占用"""

    def __init__(self, cover_path, stego_path, size):
        self.cover_path = cover_path
        self.stego_path = stego_path
        self.size = size

        # 预计算所有文件路径
        self.cover_files = [os.path.join(cover_path, f"{i}.pgm") for i in range(1, size+1)]
        self.stego_files = [os.path.join(stego_path, f"{i}.pgm") for i in range(1, size+1)]

        # 验证文件存在性
        self.valid_indices = []
        for i, (cover_file, stego_file) in enumerate(zip(self.cover_files, self.stego_files)):
            if os.path.exists(cover_file) and os.path.exists(stego_file):
                self.valid_indices.append(i)

        print(f"Memory mapped dataset ready with {len(self.valid_indices)} valid images")

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):

        actual_idx = self.valid_indices[idx]

        # 按需加载，减少内存占用
        cover_array = cv2.imread(self.cover_files[actual_idx], cv2.IMREAD_GRAYSCALE)
        stego_array = cv2.imread(self.stego_files[actual_idx], cv2.IMREAD_GRAYSCALE)

        cover_tensor = torch.from_numpy(cover_array).float().unsqueeze(0)
        stego_tensor = torch.from_numpy(stego_array).float().unsqueeze(0)

        return {
            "cover": cover_tensor,
            "stego": stego_tensor,
            "label": [torch.tensor(0, dtype=torch.long), torch.tensor(1, dtype=torch.long)]
        }

# 保持原有的数据集类兼���性
class OpenCVNoTransformDataset(Dataset):
    """兼容原有接口的快速数据集"""

    def __init__(self, cover_path, stego_path, size):
        # 默认使用内存映射版本以减少内存占用
        self.dataset = MemoryMappedDataset(cover_path, stego_path, size)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]
