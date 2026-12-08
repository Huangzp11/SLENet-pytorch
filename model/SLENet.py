"""SLENet: A Super-Lightweight yet Efficient Network for image Steganalysis."""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
import numpy as np

# SRM kernels are resolved relative to this file so that the model can be
# imported from any working directory.
KERNEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
SRM3_PATH = os.path.join(KERNEL_DIR, "SRM3_3.npy")
SRM5_PATH = os.path.join(KERNEL_DIR, "SRM5_5.npy")

SRM_npy1 = np.load(SRM3_PATH)
SRM_npy2 = np.load(SRM5_PATH)


class CA(nn.Module):

    def __init__(self, in_channels, reduction=4):
        super(CA, self).__init__()
        self.in_channels = in_channels
        self.reduction = reduction

        # 水平方向池化
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        # 垂直方向池化
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        # 中间通道数
        mid_channels = max(8, in_channels // reduction)

        # 1x1卷积用于特征变换
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.act = nn.Hardswish(inplace=True)

        # 分别处理水平和垂直方向的卷积
        self.conv_h = nn.Conv2d(mid_channels, in_channels, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mid_channels, in_channels, kernel_size=1, stride=1, padding=0)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        identity = x

        batch_size, c, h, w = x.size()

        # 水平方向池化: [b, c, h, 1]
        x_h = self.pool_h(x)
        # 垂直方向池化: [b, c, 1, w]
        x_w = self.pool_w(x)

        # 将x_w转置以便与x_h在相同维度上拼接
        x_w = x_w.permute(0, 1, 3, 2)  # [b, c, w, 1]

        # 拼接特征: [b, c, h+w, 1]
        y = torch.cat([x_h, x_w], dim=2)

        # 共享的1x1卷积
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)

        x_h, x_w = torch.split(y, [h, w], dim=2)

        # 水平方向注意力
        x_h = self.conv_h(x_h)  # [b, c, h, 1]
        x_h = self.sigmoid(x_h)

        # 垂直方向注意力
        x_w = self.conv_w(x_w)  # [b, c, w, 1]
        x_w = self.sigmoid(x_w)
        x_w = x_w.permute(0, 1, 3, 2)  # 转置回 [b, c, 1, w]

        # 应用注意力权重
        out = identity * x_h.expand_as(identity) * x_w.expand_as(identity)

        return out


class SRMConv(nn.Module):
    """
    合并 3x3 和 5x5 SRM 滤波器为单个 5x5 卷积层。
    - 3x3 核 zero-pad 到 5x5
    - 总共 30 个输出通道（25 + 5）
    - 权重固定（requires_grad=False），符合隐写分析先验
    """

    def __init__(self):
        super(SRMConv, self).__init__()
        # 加载原始核
        srm3 = np.load(SRM3_PATH)  # shape: (25, 1, 3, 3)
        srm5 = np.load(SRM5_PATH)  # shape: (5, 1, 5, 5)

        # 将 3x3 核 zero-pad 到 5x5
        srm3_padded = np.pad(srm3, ((0, 0), (0, 0), (1, 1), (1, 1)), mode='constant')  # (25, 1, 5, 5)

        # 拼接成 (30, 1, 5, 5)
        srm_weight = np.concatenate([srm3_padded, srm5], axis=0)  # (30, 1, 5, 5)

        # 转为 torch.Tensor 并注册为不可训练参数
        self.weight = nn.Parameter(torch.from_numpy(srm_weight).float(), requires_grad=False)
        self.bias = nn.Parameter(torch.zeros(30), requires_grad=False)

    def forward(self, x):
        # 使用 5x5 卷积，padding=2 保证 spatial 尺寸不变
        return F.conv2d(x, self.weight, self.bias, stride=1, padding=2)


class pre_layer(nn.Module):
    def __init__(self, num_ec_blocks=2,expan = 2):
        """
        Args:
            num_ec_blocks: ECConv模块的数量，默认为2
            expan: 扩展比例，默认为2
        """
        super(pre_layer, self).__init__()

        self.num_ec_blocks = num_ec_blocks
        self.expan = expan
        self.srm_conv = SRMConv()  # 输出 30 通道

        self.bn = nn.BatchNorm2d(30)

        self.tlu = nn.Hardtanh(-1, 1, inplace=True)

        # 动态创建ECConv模块
        ec_blocks = []
        for i in range(num_ec_blocks):
            ec_blocks.append(ECConv(30, 30, 3, 1, 1,expansion_ratio=self.expan))
        self.conv3 = nn.Sequential(*ec_blocks)

        self.ca = CA(in_channels=30)

    def forward(self, x):
        x = self.srm_conv(x)  # [B, 30, H, W]
        x = self.bn(x)
        x = self.tlu(x)
        x = self.conv3(x)
        x = self.ca(x)
        return x


# Elevated channel convolution
class ECConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, expansion_ratio=2):
        super(ECConv, self).__init__()
        # 扩展层 - 增加通道数
        expanded_channels = int(in_channels * expansion_ratio)

        # 升通道卷积核心思想：先扩展通道，然后使用深度卷积，最后投影回目标通道数
        self.expand_conv = nn.Sequential(
            nn.Conv2d(in_channels, expanded_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(expanded_channels),
            nn.Hardswish(inplace=True)
        )
        # 深度卷积 - 在扩展后的通道上进行空间卷积
        self.depthwise_conv = nn.Sequential(
            nn.Conv2d(expanded_channels, expanded_channels, kernel_size,
                      stride, padding, groups=expanded_channels, bias=False),
            nn.BatchNorm2d(expanded_channels),
            nn.Hardswish(inplace=True)
        )
        # 投影层 - 将扩展后的通道投影回目标通道数
        self.project_conv = nn.Sequential(
            nn.Conv2d(expanded_channels, out_channels, 1, 1, 0, bias=False),
        )
        # 快捷连接（如果输入输出维度匹配）
        self.use_residual = (in_channels == out_channels) and (stride == 1)
        if self.use_residual:
            self.residual_conv = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=False),
            )
        self.bn  = nn.BatchNorm2d(out_channels)
        self.act = nn.Hardswish(inplace=True)
    def forward(self, x):
        identity = x

        # 升维可分离卷积流程
        x = self.expand_conv(x)
        x = self.depthwise_conv(x)
        x = self.project_conv(x)
        # 添加快捷连接
        if self.use_residual:
            identity = self.residual_conv(identity)
            x = x + identity
        x = self.bn(x)
        x = self.act(x)
        return x


class DepthwiseSeparableConv(nn.Module):
    """
    深度可分离卷积，不进行通道扩充，没有残差连接
    """

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(DepthwiseSeparableConv, self).__init__()

        # 深度卷积 (depthwise convolution)
        self.depthwise = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size,
                      stride, padding, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.Hardswish(inplace=True)
        )

        # 逐点卷积 (pointwise convolution)
        self.pointwise = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.Hardswish(inplace=True)
        )


    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x

class GeM(nn.Module):
    def __init__(self, p=2.0, eps=1e-6, trainable=False):
        super(GeM, self).__init__()
        if trainable:
            self.p = Parameter(torch.ones(1) * p)
        else:
            self.p = p
        self.eps = eps

    def forward(self, x):
        # x: [B, C, H, W]
        if isinstance(self.p, Parameter):
            p = self.p.clamp(min=1.0)  # 确保 p >= 1
        else:
            p = self.p
        return torch.mean(x.clamp(min=self.eps).pow(p), dim=[2, 3]).pow(1.0 / p)

    def __repr__(self):
        return f"{self.__class__.__name__}(p={self.p})"

class conv_Layer(nn.Module):
    def __init__(self,gem = 2):
        super(conv_Layer, self).__init__()
        # 将四个EDConv替换为深度可分离卷积
        self.conv1 = DepthwiseSeparableConv(30, 32, 3, 1, 1)
        self.conv2 = DepthwiseSeparableConv(32, 32, 3, 2, 1)
        self.conv3 = DepthwiseSeparableConv(32, 64, 3, 2, 1)
        self.conv4 = DepthwiseSeparableConv(64, 128, 3, 2, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))  # 平均池化
        self.gem_pool = GeM(p=gem, trainable=True)  # GeM池化
        # 分类器（输入维度调整为 128 * 4 = 512）
        self.classifier = nn.Sequential(
            nn.Linear(256, 2),
        )

    def forward(self, x):
        x = self.conv1(x)  # [B, 32, H, W]
        x = self.conv2(x)  # [B, 32, H/2, W/2]
        x = self.conv3(x)  # [B, 64, H/4, W/4]
        x = self.conv4(x)  # [B, 128, H/8, W/8]
        avg_pool = self.avg_pool(x)  # [B, 128, 1, 1]
        avg_pool = avg_pool.view(avg_pool.size(0), -1)  # [B, 128]
        gem_pool = self.gem_pool(x)  # [B, 128, 1, 1]
        gem_pool = gem_pool.view(gem_pool.size(0), -1)  # [B, 128]
        x = torch.cat([gem_pool, avg_pool], dim=1)  # [B, 512]
        x = self.classifier(x)  # [B, 2]
        return x



class SLENet(nn.Module):
    def __init__(self, num_ec_blocks=2,expan = 2,gem = 2):
        """
        Args:
            num_ec_blocks: pre_layer中ECConv模块的数量
        """
        super(SLENet, self).__init__()

        self.num_ec_blocks = num_ec_blocks

        self.layer1 = pre_layer(num_ec_blocks=num_ec_blocks,expan=expan)
        self.layer2 = conv_Layer(gem=gem)

    def forward(self, x):
        # print(x.shape)
        x = self.layer1(x)
        x = self.layer2(x)
        return x


if __name__ == "__main__":
    # 创建不同配置的模型
    model_2_ec = SLENet(num_ec_blocks=2,expan=2)  # 2个ECConv

    model_2_ec.eval()

    # 测试输入
    x = torch.randn(1, 1, 256, 256)

    # 检查是否有可用的GPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_2_ec = model_2_ec.to(device)
    x = x.to(device)

    # 使用torchinfo显示模型结构信息（仅在直接运行时需要，故延迟导入）
    from torchinfo import summary

    summary(model_2_ec, input_size=(1, 1, 256, 256),
            col_names=["input_size", "output_size", "num_params", "kernel_size", "mult_adds"],
            verbose=1)

    print("\n" + "=" * 80)
    print("使用torch.profiler进行性能分析:")
    print("=" * 80)

    # 使用torch.profiler分析各模块运行时间
    with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA if torch.cuda.is_available() else None
            ],
            profile_memory=True,
            record_shapes=True,
            with_stack=True  # 这行可能需要删除，如果遇到问题的话
    ) as prof:
        # 预热（确保所有初始化已完成）
        for _ in range(10):
            _ = model_2_ec(x)

        # 正式记录性能
        with torch.profiler.record_function("model_inference"):
            _ = model_2_ec(x)

    # 打印profiler结果
    print(prof.key_averages().table(sort_by="cpu_time_total" if device.type == 'cpu' else "cuda_time_total",
                                    row_limit=20))

