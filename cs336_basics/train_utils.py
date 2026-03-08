import torch
from torch import Tensor
import math
import os
from collections.abc import Callable
from typing import BinaryIO, IO, cast
from torch.optim.optimizer import ParamsT
from collections.abc import Iterable
import numpy as np

def cross_entropy_loss(logits: Tensor, target: Tensor) -> Tensor:
    # breakpoint()
    logits = logits.float()
    logits = logits - logits.amax(-1, keepdim=True)
    target = target.unsqueeze(-1).to(torch.int64)
    loss = -torch.gather(logits, -1, target) + torch.log(torch.exp(logits).sum(-1, keepdim=True))
    return loss.mean()

class SGD(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr}
        super().__init__(params, defaults)

    def step(self, closure: Callable | None = None):  # type: ignore
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]  # Get the learning rate.
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]  # Get state associated with p.
                t = state.get("t", 0)  # Get iteration number from the state, or initial value.
                grad = p.grad.data  # Get the gradient of loss with respect to p.
                p.data -= lr / math.sqrt(t + 1) * grad  # Update weight tensor in-place.
                state["t"] = t + 1  # Increment iteration number.
        return loss

class AdamW(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr=1e-3,  # 初始学习率
        betas=(0.9, 0.999),  # 动量参数（一阶矩和二阶矩的指数衰减率）
        eps=1e-8,  # 防止分母为0的微小值
        weight_decay=0.01,  # 权重衰减系数
    ):
        # 参数合法性检查
        if lr < 0.0:
            raise ValueError(f"无效学习率: {lr}")
        if eps < 0.0:
            raise ValueError(f"无效epsilon值: {eps}")
        if weight_decay < 0.0:
            raise ValueError(f"无效weight_decay值: {weight_decay}")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"无效betas参数: {betas}")

        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    def step(self, closure: Callable | None = None):
        # 可选：计算闭包（用于某些特殊场景）
        loss = None if closure is None else closure()
        # 遍历参数组（支持不同参数使用不同学习率）
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            # 遍历参数
            for p in group["params"]:
                if p.grad is None:
                    continue  # 无梯度的参数跳过
                grad = p.grad.data  # 梯度
                state = self.state[p]  # 获取参数的状态字典
                # 初始化状态（首次更新时）
                t = state.get("t", 1)  # 迭代次数（初始为1）
                m = state.get("m", torch.zeros_like(grad))  # 一阶矩估计（动量）
                v = state.get("v", torch.zeros_like(grad))  # 二阶矩估计
                # 更新一阶矩和二阶矩（带偏差校正）
                m = beta1 * m + (1 - beta1) * grad
                v = beta2 * v + (1 - beta2) * grad**2
                # 学习率校正（偏差校正）
                lr_t = lr * (1 - beta2**t) ** 0.5 / (1 - beta1**t)
                # 参数更新：先减去梯度项，再应用权重衰减
                p.data = p.data - lr_t * m / (v**0.5 + eps)
                p.data = p.data - lr * weight_decay * p.data  # 权重衰减独立于梯度
                # 更新状态
                state["t"] = t + 1
                state["m"] = m
                state["v"] = v
        return loss
    
def lr_cosine_schedule(t: int, lr_max: float, lr_min: float, warmup_iters: int, cosine_cycle_iters: int):
    """
    带预热的余弦退火学习率调度
    参数：
    t: 当前迭代次数
    lr_max: 最大学习率（预热结束时达到）
    lr_min: 最小学习率（余弦衰减的下限）
    warmup_iters: 预热迭代次数
    cosine_cycle_iters: 余弦衰减的总迭代次数（含预热）
    返回：
    当前迭代的学习率
    """
    if t < warmup_iters:
        # 预热阶段：线性增长
        lr = t / warmup_iters * lr_max
    elif t < cosine_cycle_iters:
        # 余弦衰减阶段：从lr_max平滑衰减到lr_min
        # 计算当前相位（0到π之间）
        phase = (t - warmup_iters) / (cosine_cycle_iters - warmup_iters) * math.pi
        lr = lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(phase))
    else:
        # 衰减结束：固定为lr_min
        lr = lr_min
    return lr

def gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float, eps: float = 1e-6):
    """
    裁剪梯度的L2范数以防止梯度爆炸
    参数：
    parameters: 需裁剪梯度的参数列表
    max_l2_norm: 梯度L2范数的上限
    eps: 防止分母为0的微小值
    """
    # 收集所有有梯度的参数
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return  # 无梯度可裁剪
    # 计算所有梯度的总L2范数
    l2_norm = 0.0
    for g in grads:
        l2_norm += torch.sum(g ** 2)  # 累加平方和
    l2_norm = torch.sqrt(l2_norm)  # 开平方得L2范数
    # 计算裁剪系数（若范数超过上限，则按比例缩小）
    clip_coef = min(1.0, max_l2_norm / (l2_norm + eps))
    # 应用裁剪
    for g in grads:
        g *= clip_coef

def get_batch(
    dataset: np.ndarray, batch_size: int, context_length: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    从数据集中采样批次数据
    参数：
    dataset: 1D numpy数组，存储文本的token ID序列
    batch_size: 批次大小
    context_length: 每个样本的序列长度
    device: 数据存放的设备（如'cpu'或'cuda'）
    返回：
    x: (batch_size, context_length) → 输入序列
    y: (batch_size, context_length) → 标签序列（x向右偏移一位）
    """
    # 计算最大起始索引（确保序列不越界）
    max_start = len(dataset) - context_length - 1
    if max_start <= 0:
        raise ValueError("数据集长度小于指定的context_length")
    # 随机采样batch_size个起始索引
    starts = np.random.randint(0, max_start + 1, size=batch_size)
    x_batch = []
    y_batch = []
    for s in starts:
        # 截取序列：[s, s+context_length+1)
        seq = dataset[s : s + context_length + 1]
        x_batch.append(seq[:-1])  # 输入：前context_length个token
        y_batch.append(seq[1:])  # 标签：后context_length个token（偏移一位）
    # 转换为PyTorch张量并移动到指定设备
    x = torch.tensor(x_batch, dtype=torch.long, device=device)
    y = torch.tensor(y_batch, dtype=torch.long, device=device)

    return x, y

def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes],
):
    """保存训练状态到文件"""
    checkpoint = {
        "model_state": model.state_dict(),  # 模型参数
        "optimizer_state": optimizer.state_dict(),  # 优化器状态
        "iteration": iteration,  # 当前迭代次数
    }
    torch.save(checkpoint, out)


def load_checkpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> int:
    """从文件加载训练状态并恢复模型和优化器"""
    checkpoint = torch.load(src)
    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    return checkpoint["iteration"]  # 返回保存时的迭代次数
