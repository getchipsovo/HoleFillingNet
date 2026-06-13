# 方案三：多尺度特征模仿 + 两阶段渐进式蒸馏（Multi-scale FitNets KD）

## 一、方案动机

将双 U-Net 合并为单一轻量网络（base=32）虽能消除"两次前向"开销，但容量受限的小网络
其深层中间表征难以直接优化，仅靠输出级蒸馏容易陷入次优解，表现为颜色偏暗、边缘细节
丢失。本方案借鉴 FitNets（Romero et al., 2015）思想，引入教师在 **多个尺度** 的中间层
"提示特征（hint）"，先以特征模仿初始化学生中间表征，再做输出级蒸馏与任务训练，构成
**两阶段渐进式蒸馏**。

- 教师模型：`AlphaUNet`(base=64) + `HoleFillingUNet`(base=64)，训练完成后冻结；
- 学生模型：`TinyStudentUNet`(base=32)，单网络、单次前向、输出 8 通道。

## 二、训练流程（两阶段）

**阶段一（Hint，特征模仿）**：冻结教师，仅最小化多尺度特征模仿损失 $L_{hint}$，使学生中间层
（guided layer）逼近教师对应层的提示特征，完成中间表征初始化。

**阶段二（KD + Task）**：在任务损失基础上叠加输出蒸馏与较小权重的特征模仿，端到端微调。

## 三、损失函数公式

### 3.1 多尺度特征模仿损失 $L_{hint}$

设提示层级集合 $\mathcal{J}=\{\text{enc4},\,\text{neck},\,\text{dec3},\,\text{dec1}\}$，
对每个层级 $j$，教师提示特征取两个教师网络对应层特征在通道维的拼接
$F_T^{j}=\mathrm{Concat}\big(F_{T,\alpha}^{j},F_{T,geo}^{j}\big)$，学生引导特征为 $F_S^{j}$。
由于学生与教师通道维度不同，为每层配一个可学习回归器 $r_j$（$1\times1$ 卷积）将学生特征
映射到教师维度后再对齐：

$$
L_{hint}=\sum_{j\in\mathcal{J}} w_j\cdot \frac{1}{N_j}\Big\|\,F_T^{j}-r_j\big(F_S^{j}\big)\,\Big\|_2^{2}
$$

其中，$w_j$ 为各层级权重系数；$r_j(\cdot)$ 为第 $j$ 层的可学习线性变换（回归器）；
$N_j$ 为该层特征的元素总数；$\|\cdot\|_2^{2}$ 为 L2 范数的平方。多尺度（深层 enc4/neck
提供语义与上下文，浅层 dec3/dec1 提供边缘与高频细节）的联合提示，使学生在不同感受野
上同时获得监督。

### 3.2 阶段二整体损失

$$
L = L_{task} + \lambda_{resp}\, L_{resp} + \lambda_{hint}\, L_{hint}
$$

其中，$L_{task}$ 为原管线的 SDF 边缘加权多目标损失；$L_{resp}$ 为输出级响应蒸馏损失
（alpha 软标签蒸馏 + 几何/材质响应蒸馏，定义同方案一）；$\lambda_{resp}$、$\lambda_{hint}$
为权重系数，阶段二中 $\lambda_{hint}$ 取较小值（如 $0.1$），使训练重心从"模仿中间特征"
平滑过渡到"完成修复任务"。

### 3.3 响应蒸馏损失 $L_{resp}$

$$
L_{resp}=T^{2}\cdot \mathrm{BCE}\!\big(\sigma(z_S/T),\,\sigma(z_T/T)\big)
+\big\|D_S-D_T\big\|_1+\big(1-\langle \hat N_S,\hat N_T\rangle\big)+\big\|UV_S-UV_T\big\|_1+\big\|M_S-M_T\big\|_1
$$

其中，$z_S$、$z_T$ 为学生与教师的 alpha logits；$T$ 为蒸馏温度；$\sigma(\cdot)$ 为 Sigmoid
函数；$D$、$\hat N$、$UV$、$M$ 分别为激活后的深度、单位法向量、纹理坐标与材质编号。

## 四、效果与部署

学生为单网络（base=32），参数量约为教师双网络的 1/16；两阶段渐进式蒸馏显著缓解小网络
深层优化困难，在合并双网络的同时较好保持修复质量，训练完成后可量化部署。

## 五、文件说明

| 文件 | 说明 |
|------|------|
| `student.py` | 单流学生网络 `TinyStudentUNet`（base=32，输出 8 通道） |
| `distill.py` | 两阶段蒸馏脚本：阶段一多尺度 hint，阶段二输出蒸馏 + 任务 |

运行：`python -m distill_multiscale_fitnet.distill`（在 `HoleFillingNet/` 目录下）。
