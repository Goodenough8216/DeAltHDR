# PyTorch 2.1 + A6000 bfloat16 混合精度训练配置

## 核心思想
禁用全局隐式掉精度（TF32），启用显式的 bfloat16 前向传播，并强制使用真 float32 计算 Loss。

## 关键优势
- **bfloat16**: 与 FP32 相同的指数范围（8位），更宽的动态范围，不易溢出
- **无需 GradScaler**: bfloat16 的数值稳定性足够好，不需要动态缩放
- **显存节省**: 相比 FP32 节省约 30-40%
- **训练加速**: 相比 FP32 提升约 20-30%

---

## 修改文件汇总

### 1. train_dealthdr.py (已存在)
**无需修改** - 已经禁用了 TF32 和 Flash Attention

```python
# 已有的正确配置
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)
```

### 2. basicsr/models/dealthdr_model.py

#### 修改 1: 移除 GradScaler
```python
# 删除旧的 scaler 初始化（bfloat16 不需要）
# 原来：
# self.scaler = torch.cuda.amp.GradScaler(enabled=False)

# 改为：
print("[INFO] Using bfloat16 mixed precision training (A6000 optimal)")
```

#### 修改 2: 添加 bfloat16 autocast
```python
# 在 optimize_parameters 方法中：

# bfloat16 forward pass: use autocast for compute, loss remains FP32
with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
    out_g, _, _ = self.net_g(
        input_frames, None, None,
        exposure_type=batch_exposure,
        training_mode=batch_mode,
        sensitivity=batch_sensitivity
    )

# All loss computation in fp32 to prevent fp16 overflow.
# out_g can be bfloat16; .float() ensures tone mapping and loss are fp32.
out_g_fp32 = out_g.float()
```

#### 修改 3: 直接 backward（无需 scaler）
```python
# bfloat16 training: direct backward without GradScaler
l_total.backward()
torch.nn.utils.clip_grad_norm_(self.net_g.parameters(), max_norm=5.0)
self.optimizer_g.step()
```

### 3. options/DeAltHDR.yml

```yaml
train:
  optim_g:
    type: AdamW          # 改为 AdamW（原来为 Adam，但代码中实际使用 AdamW）
    lr: !!float 4e-4
    weight_decay: 0
    betas: [0.9, 0.99]
    eps: 1e-5            # 新增：适配较低精度的反向传播
```

---

## 完整代码模板

```python
import torch

# ==========================================
# 1. 全局设置：禁用隐式 TF32，确保 FP32 是"真 FP32"
# ==========================================
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

# 正常初始化模型和优化器
model = MyModel().cuda()
# 建议加上 eps=1e-5，更适配较低精度的反向传播
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, eps=1e-5) 

# 注意：bfloat16 绝对不需要 GradScaler！
# scaler = torch.cuda.amp.GradScaler()  <-- 删掉这行

for inputs, targets in dataloader:
    inputs = inputs.cuda()
    targets = targets.cuda()
    
    optimizer.zero_grad()

    # ==========================================
    # 2. 使用 PyTorch 2.x 的新版 autocast API
    #    明确指定使用 bfloat16
    # ==========================================
    with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
        # 这里的卷积、线性层会使用 bfloat16 加速计算
        outputs = model(inputs)
        
        # ==========================================
        # 3. 极其关键：把网络输出升回 float32 再算 Loss！
        # ==========================================
        # 因为 Loss 函数内部的指数/对数计算对精度极度敏感
        outputs_fp32 = outputs.to(torch.float32)
        loss = criterion(outputs_fp32, targets)

    # ==========================================
    # 4. 直接反向传播和更新（无需 scaler）
    # ==========================================
    loss.backward()  # PyTorch 引擎会自动处理 bfloat16 到 float32 梯度的转换
    
    # (可选) 如果你的模型容易梯度爆炸，加上这行梯度裁剪
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    
    optimizer.step()
```

---

## 预期效果

| 指标 | FP32 基准 | bfloat16 | 变化 |
|------|----------|----------|------|
| 显存占用 | 100% | ~60-70% | 节省 30-40% |
| 训练速度 | 100% | ~120-130% | 提升 20-30% |
| 数值稳定性 | 优秀 | 良好 | 接近 FP32 |

---

## 兼容性

- **GPU 要求**: 需要支持 bfloat16 的 GPU
  - ✅ NVIDIA A100, H100
  - ✅ NVIDIA RTX 30 系列 (Ampere)
  - ✅ NVIDIA RTX 40 系列 (Ada Lovelace)
  - ✅ NVIDIA A6000 (本项目目标 GPU)
  - ❌ V100, 20系列及以下不支持

- **PyTorch 版本**: >= 1.10

---

## 故障排查

### 如果遇到 NaN/Inf
1. 检查是否移除了 GradScaler
2. 检查 Loss 计算是否在 FP32 中
3. 检查 eps 是否设置为 1e-5
4. 尝试降低学习率

### 如何回滚到 FP32
```python
# 移除 autocast 上下文
# with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
#     ...
# 改为直接调用：
out_g, _, _ = self.net_g(...)
```

---

## 历史修复记录

### 2024-01-07: 禁用混合精度训练
- 问题: FP16 导致 GradScaler scale 崩溃到 0
- 方案: 完全禁用混合精度，使用 FP32
- 影响: 显存 +40-50%, 速度 -20-30%

### 2026-05-07: 启用 bfloat16 混合精度
- 改进: 使用 bfloat16 替代 FP32/FP16
- 优势: 数值稳定性优于 FP16，速度优于 FP32
- 方案: 使用 autocast + 无 GradScaler + FP32 Loss
