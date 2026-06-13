# 方案一：响应蒸馏 + 隐层特征对齐蒸馏（Response + Feature KD）

## 一、方案动机

原孔洞修复网络采用 **双 U-Net 架构**：`AlphaUNet`（base=64，输出 alpha 1 通道）与
`HoleFillingUNet`（base=64，输出 depth/normal/uv/matid 共 7 通道）分别独立训练。该设计
将透明度通道与其余几何/材质通道解耦，效果良好，但带来两个问题：

1. **推理需两次前向**，单帧延迟约为单网络的两倍；
2. **参数量过大**，两个 base=64 的 U-Net 合计参数量为单网络的两倍。

本方案构建一个 **教师模型（Teacher Model）** 与一个 **学生模型（Student Model）**，采用
教师模型-学生模型知识蒸馏策略进行训练及量化部署：

- 教师模型：原始双 U-Net（`AlphaUNet` + `HoleFillingUNet`，base=64），训练完成后冻结；
- 学生模型：单流轻量 U-Net `MergedStudentUNet`（base=24），一次前向同时输出 8 通道
  （alpha + 7 路几何/材质），以最大化缩减参数容量并消除"两次前向"开销。

学生模型通过知识蒸馏隐式学习教师双网络中"alpha 与几何/材质解耦"所蕴含的特征表征能力，
克服单一小网络直接从头训练时的精度损失与边缘畸变问题。

## 二、训练流程

训练分为两步：

**第一步**，按原管线端到端训练教师双网络，得到冻结的教师权重 `best_alpha.pth` 与 `best.pth`。

**第二步**，利用教师模型指导训练学生模型，构建如下蒸馏损失函数。

## 三、损失函数公式

学生模型的整体损失函数为任务损失、响应蒸馏损失与特征对齐蒸馏损失的加权组合：

$$
L = L_{task} + \lambda_{resp}\, L_{resp} + \lambda_{feat}\, L_{feat}
$$

其中，$\lambda_{resp}$、$\lambda_{feat}$ 为权重系数。

### 3.1 任务损失 $L_{task}$

沿用原训练管线的 SDF 边缘加权多目标损失（监督真值），为深度 L1 损失、法向量余弦损失、
纹理坐标 L1 损失、材质编号 L1 损失、透明度交叉熵损失与代理渲染损失的加权组合：

$$
L_{task}=\lambda_d L_{depth}+\lambda_n L_{normal}+\lambda_{uv} L_{uv}+\lambda_{m} L_{matid}+\lambda_\alpha L_{alpha}+\lambda_r L_{render}
$$

各损失项均以 SDF 边缘权重图 $w_{sdf}$ 逐像素加权，强化物体边缘处的修复精度。

### 3.2 响应蒸馏损失 $L_{resp}$

响应蒸馏使学生输出对齐教师输出。透明度通道采用带温度 $T$ 的软标签蒸馏，几何/材质通道
在各自激活后做距离度量：

$$
L_{resp}=T^{2}\cdot \mathrm{BCE}\!\big(\sigma(z_S/T),\,\sigma(z_T/T)\big)+L_{geo}(O_S,O_T)
$$

$$
L_{geo}(O_S,O_T)=\big\|D_S-D_T\big\|_1+\big(1-\langle \hat N_S,\hat N_T\rangle\big)+\big\|UV_S-UV_T\big\|_1+\big\|M_S-M_T\big\|_1
$$

其中，$z_S$、$z_T$ 分别为学生、教师的 alpha logits；$\sigma(\cdot)$ 为 Sigmoid 函数；
$T$ 为蒸馏温度；$D$、$\hat N$、$UV$、$M$ 分别为激活后的深度、单位法向量、纹理坐标与
材质编号；下标 $S$、$T$ 分别表示学生与教师；$\langle\cdot,\cdot\rangle$ 为逐像素点积。

### 3.3 隐层特征对齐蒸馏损失 $L_{feat}$

为使学生隐式继承教师的高分辨率细节表征，对教师双网络解码器最后一层的隐藏层特征向量
$F_T$ 与学生解码器最后一层的隐藏层特征向量 $F_S$ 做对齐：

$$
L_{feat}=\frac{1}{N}\,\big\|\,F_T-W\!\cdot\!F_S\,\big\|_2^{2}
$$

其中，$F_T=\mathrm{Concat}\big(F_T^{\alpha},F_T^{geo}\big)$ 为教师 `AlphaUNet` 与
`HoleFillingUNet` 解码器末层特征在通道维拼接的结果；$F_S$ 为学生解码器末层特征向量；
$W$ 为可学习的线性变换矩阵（以 $1\times1$ 卷积实现），用于将学生隐藏层特征对齐到教师
隐藏层特征的维度空间（$\text{base}\to128$）；$N$ 为特征向量的元素总数；
$\|\cdot\|_2^{2}$ 为 L2 范数的平方。

## 四、效果与部署

学生模型把"两次前向"压缩为"一次前向"，参数量约为教师双网络的 1/30（base 由 64 降至 24，
且双网合一），在保持接近教师视觉保真度的同时显著降低推理延迟，训练完成后可进一步量化
部署。

## 五、文件说明

| 文件 | 说明 |
|------|------|
| `student.py` | 单流学生网络 `MergedStudentUNet`（base=24，输出 8 通道） |
| `distill.py` | 蒸馏训练脚本：教师冻结前向、响应蒸馏、特征对齐蒸馏 |

运行：`python -m distill_response_feature.distill`（在 `HoleFillingNet/` 目录下）。
