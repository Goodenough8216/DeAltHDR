# BFloat16 混合精度训练配置 - 修改总结

## 修改时间
2026-05-07

## 修改目标
将 DeAltHDR 模型从 FP32 训练迁移到 bfloat16 混合精度训练，以在 A6000 GPU 上获得更好的性能和显存效率。

---

## 修改文件列表

### 1. ✅ basicsr/models/dealthdr_model.py

#### 修改内容 1: 移除 GradScaler (第 50-52 行)
```python
# 之前：
self.scaler = torch.cuda.amp.GradScaler(enabled=False)
if self.scaler.is_enabled():
    print("[INFO] Mixed precision training enabled")
else:
    print("[INFO] Mixed precision training disabled (using FP32)")

# 之后：
print("[INFO] Using bfloat16 mixed precision training (A6000 optimal)")
```

#### 修改内容 2: 添加 bfloat16 autocast (第 178-185 行)
```python
# 之前：
# Forward pass in FP32 (autocast disabled for PyTorch 2.x compatibility)
out_g, _, _ = self.net_g(
    input_frames.float(), None, None,
    exposure_type=batch_exposure,
    training_mode=batch_mode,
    sensitivity=batch_sensitivity
)

# 之后：
# bfloat16 forward pass: use autocast for compute, loss remains FP32
with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
    out_g, _, _ = self.net_g(
        input_frames, None, None,
        exposure_type=batch_exposure,
        training_mode=batch_mode,
        sensitivity=batch_sensitivity
    )
```

**注意**: Loss 计算和 backward 部分保持不变（已在 FP32 中）

---

### 2. ✅ options/DeAltHDR.yml

#### 修改内容: 优化器配置 (第 99-104 行)
```yaml
# 之前：
train:
  optim_g:
    type: Adam
    lr: !!float 4e-4
    weight_decay: 0
    betas: [0.9, 0.99]

# 之后：
train:
  optim_g:
    type: AdamW
    lr: !!float 4e-4
    weight_decay: 0
    betas: [0.9, 0.99]
    eps: 1e-5
```

**关键变化**:
- 类型改为 `AdamW`（与代码中实际使用的匹配）
- 添加 `eps: 1e-5`（适配低精度反向传播）

---

### 3. ✅ train_dealthdr.py
无需修改 - 已正确配置 TF32 禁用和 Flash Attention 禁用

---

## 新增文件

### 1. test_bfloat16_setup.py
测试脚本，用于验证 bfloat16 配置是否正确

### 2. BFLOAT16_SETUP.md
详细文档，包含：
- 核心思想和配置模板
- 修改文件汇总
- 预期效果和兼容性说明
- 故障排查指南

---

## 验证结果

运行 `python test_bfloat16_setup.py` 输出：
```
✅ PyTorch version: 2.1.0
✅ CUDA available: True
✅ GPU: NVIDIA RTX A6000
✅ BFloat16 tensor on GPU: Success
✅ cuda.matmul.allow_tf32: False
✅ No self.scaler found (correct for bfloat16)
✅ bfloat16 found in code
✅ Autocast context works
```

---

## 预期效果

| 指标 | 变化 |
|------|------|
| 显存占用 | 减少 30-40% |
| 训练速度 | 提升 20-30% |
| 数值稳定性 | 接近 FP32，优于 FP16 |

---

## 使用方法

```bash
# 激活环境
conda activate th2.1  # 或你的环境名称

# 运行训练
python train_dealthdr.py -opt options/DeAltHDR.yml

# 验证配置
python test_bfloat16_setup.py
```

---

## 回滚方案

如遇问题，可快速回滚到 FP32：

1. 编辑 `basicsr/models/dealthdr_model.py`
2. 注释掉第 179 行的 autocast 上下文：
```python
# with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
out_g, _, _ = self.net_g(...)
```

---

## 注意事项

1. **bfloat16 不需要 GradScaler** - 已移除
2. **Loss 计算必须在 FP32** - 已正确配置
3. **优化器需要 eps=1e-5** - 已添加
4. **TF32 已禁用** - train_dealthdr.py 中已设置
5. **Flash Attention 已禁用** - train_dealthdr.py 中已设置
