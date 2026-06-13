# 孔洞修复网络蒸馏优化总览

## 一、背景与问题

当前孔洞修复网络采用 **双 U-Net 架构**：

| 网络 | 作用 | 输入 | 输出 | base |
|------|------|------|------|------|
| `AlphaUNet` | 透明度通道修复 | 41 ch | alpha（1 ch） | 64 |
| `HoleFillingUNet` | 几何/材质修复 | 41 ch | depth/normal/uv/matid（7 ch） | 64 |

将 alpha 与其余通道解耦分别训练，效果良好，但存在两大瓶颈：

1. **推理需两次前向**，单帧延迟约为单网络的两倍；
2. **参数量过大**，两个 base=64 的 U-Net 合计参数量约为单网络的两倍。

为此，参照专利文档"教师模型-学生模型知识蒸馏策略"的范式，设计三套蒸馏优化方案。
三套方案均以原始双 U-Net 作为冻结教师，采用"先训练教师、再蒸馏学生"的两步流程。

## 二、三套方案对比

| 方案 | 目录 | 学生结构 | 核心蒸馏机制 | 压缩思路 | 参数压缩比* |
|------|------|----------|--------------|----------|------------|
| **方案一** 响应+特征对齐 | `distill_response_feature/` | 单网络 base=24 | 响应蒸馏 + 解码器末层特征对齐（可学习 W） | 双网合一 + 通道瘦身 | ≈ 1/30 |
| **方案二** 注意力迁移 | `distill_attention_transfer/` | 双网络 base=16 | 多层级空间注意力图对齐（AT） | 保留双拓扑、通道瘦身 | ≈ 1/16 |
| **方案三** 多尺度 FitNets | `distill_multiscale_fitnet/` | 单网络 base=32 | 多尺度中间特征模仿 + 两阶段渐进蒸馏 | 双网合一 + 中间监督 | ≈ 1/16 |

> *压缩比为粗略量级估计（U-Net 参数量近似随 base 的平方变化），实际以脚本打印的
> `Teacher params / Student params` 为准。

## 三、统一损失范式

三套方案均可统一表示为"任务损失 + 蒸馏损失"的加权组合：

$$
L = L_{task} + \lambda_{resp}\,L_{resp} + \lambda_{*}\,L_{*}
$$

- $L_{task}$：复用原训练管线的 SDF 边缘加权多目标损失（监督真值）；
- $L_{resp}$：输出级响应蒸馏（alpha 软标签蒸馏 + 几何/材质响应蒸馏）；
- $L_{*}$：各方案特有的中间表征蒸馏项
  - 方案一：隐层特征对齐 $L_{feat}=\frac{1}{N}\|F_T-W F_S\|_2^2$
  - 方案二：注意力迁移 $L_{AT}=\sum_j\|\bar A(F_S^j)-\bar A(F_T^j)\|_2^2$
  - 方案三：多尺度特征模仿 $L_{hint}=\sum_j w_j\frac{1}{N_j}\|F_T^j-r_j(F_S^j)\|_2^2$

各方案的完整公式与符号说明见对应目录下的 `README.md`。

## 四、公共模块

`distill_common.py` 提供三方案共享的工具：

- `unet_forward_features(model, x)`：在不修改原 `model.py` 的前提下复现 `UNetBase.forward`，
  逐层取出编码器/瓶颈/解码器中间特征，供特征级蒸馏使用；
- `load_teachers(...)`：加载并冻结教师双网络；
- `count_params(...)`：统计参数量，便于对比压缩比；
- `spatial_attention(...)`：空间注意力图算子（方案二使用）。

## 五、运行方式

在本项目目录（`HoleFillingNet/`，即 `model.py` 所在目录）下执行：

```bash
python -m distill_response_feature.distill      # 方案一
python -m distill_attention_transfer.distill    # 方案二
python -m distill_multiscale_fitnet.distill     # 方案三
```

运行前请在各 `distill.py` 顶部确认数据集路径与教师权重路径
（`ALPHA_CKPT` / `MAIN_CKPT`）指向训练好的教师 checkpoint。
