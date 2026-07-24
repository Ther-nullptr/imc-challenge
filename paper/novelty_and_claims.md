# AAAI 创新点与论证边界

本文档是论文写作与实验裁决的内部依据。它不代替 `main.tex`，而是固定“什么是本文创新、什么属于 prior/baseline、什么证据才能支持什么主张”。

## 1. 一句话主张

现有 ADC-aware QAT 通常在一个预先选定的输出量化或 partial-sum 量化抽象上重整分布并适配模型；本文把目标加速器的 ADC execution graph 变成配置、训练、遥测和部署共同遵守的优化契约，并通过 Base-FP/Adapted-FP/Clean-Q/HW 三段误差分解与 hardware-excess tail risk，在统一 low-bit ADC precision、近 100% eligible-MAC 覆盖、无 clean bypass 和无非线性逆补偿的条件下优化真正部署的函数。

## 2. RAOQ 的定位

RAOQ 是强基线，不是本文方法的别名。以下内容必须归功于 RAOQ：

- hardware-static ADC codebook，而不是按推理 batch 动态重设 ADC 量程；
- A-shift；
- W-reshape/kurtosis regularization；
- BitAug；
- ADC-LoRA；
- 两阶段 clean QAT 再 ADC QAT 的训练思路；
- 同一个 LSQ+ affine `QX` 在两阶段复用、floor ADC 以及由物理 array
  dimension 和 `k` 推导固定步长的具体协议。

论文报告两种 RAOQ：

| 名称 | 用途 | 是否可与本文直接比较 |
|---|---|---|
| RAOQ-P | 尽量复现论文协议，包括 first/last layer precision exception、原训练轮数和原目标 | 否；用于证明复现没有失真 |
| RAOQ-G | 将兼容的 RAOQ 组件放到本文声明的 execution graph 上，并锁定相同 W/A bits、ADC bits、覆盖率、数据、硬件状态和 forward budget | 是；这是必须击败的直接基线 |
| RAOQ-G+EGC | 验证两类方法是否正交 | 不能替代 EGC-QAT 与 RAOQ-G 的直接比较 |

如果 EGC-QAT 只在叠加 RAOQ 后有效，而不能优于 RAOQ-G，则论文只能声称“execution-graph framework 与 RAOQ 兼容”，不能声称新的 QAT 方法优于 RAOQ。

协议锁定如下。RAOQ-P 的 ResNet-50 W8A8 复现保留论文的 per-tensor W/A、首尾层不映射、物理 512-row array、`40 epoch clean QAT + 40 epoch ADC QAT`、batch 256、SGD momentum 0.9、weight decay `1e-4`、初始学习率 `0.002` 与 cosine scheduler。第一阶段 MSE 初始化并学习 LSQ+ affine `QX(x;s_x,beta)`，使用逐层求和的 quantized-weight kurtosis，`lambda_kappa=0.00011`；第二阶段必须从同一 `QX` 参数启动，只将 array operand 改成 `QX(x)-2^(b_x-1)`，使用由物理 `M` 和 `k=4` 决定的 floor ADC、target ADC loss，以及从相对位宽 `{-1,+1,+2}` 中每步均匀抽取一个的 BitAug loss，`lambda_b` 从 1 cosine 降到 0。二阶段重新校准 affine bounds 或按末 tile active rows 自动缩量程均不属于该协议。

RAOQ-G 保留该两阶段结构，但把 operand quantizer、覆盖率、execution graph、物理 row dimension、数据顺序、优化预算和 task/KD loss 锁成与 EGC-QAT 相同。所有二阶段方法必须从同一个 clean-Q checkpoint 启动，并在 artifact 中记录 checkpoint 路径、文件 SHA-256 和逐层 activation-quantizer contract hash；clean-final 与 ADC-initial hash 必须相等。LSQ/LSQ+ 参数梯度使用 `1/sqrt(N_F Q_P)` 缩放。target ADC6 时 BitAug 候选是 ADC5/7/8；它只是训练增强，部署仍为统一 ADC6。正式优劣比较还必须匹配 total differentiated forwards；在此之前的原生 RAOQ-G/三路径 EGC pilot 只能筛选稳定性。

## 3. 本文真正的创新

### 3.1 Execution graph 作为优化契约

创新不应表述成“首次量化 partial sum”。PIM-QAT、partial-sum QAT 和 ColumnQuant 已经考虑分解计算或物理 partial sum。本文更窄、更可防守的主张是：同一个声明的 graph 同时规定 ADC node placement、signed/unsigned codebook、digital reconstruction、static/dynamic state lifetime、硬件支持的配置集合、训练 forward、telemetry 和最终 reevaluation。

该契约带来可证伪后果：改变 ADC node placement 会改变函数、梯度、饱和统计和可选择的硬件变量，而不只是改变模拟器精度。Generic tiled AIMC 与 Jia BPBS 因而是两个独立 graph instance，不能混表或互相证明。

### 3.2 Graph-constrained configuration

本文只从目标 graph 实际暴露的有限集合 `H_l` 中选择 range/reference/row partition，不学习芯片并不支持的任意 per-layer 模拟参数。选择分数联合 downstream-weighted error、local reconstruction、saturation 和 hardware cost。梯度敏感度和 local MSE 都不是独立创新；创新点是候选空间和评分量都挂在最终部署的 ADC nodes 上。

必须用以下直接消融证明：

1. percentile/local-MSE；
2. projected score；
3. hybrid score；
4. 相同 graph、相同 calibration split、相同候选集合；
5. 同时报告 task gap、saturation、code utilization、NMSE/SQNR 和配置成本。

当前证据不支持把 selector 精度写成已验证创新。local-NMSE、downstream-weighted、feasible projection、单提案 full-graph replay 和候选完备 coordinate replay 均出现跨架构不一致；候选完备搜索甚至在校准 matched-KL 单调下降时降低 held-out top-1。checkpoint anchor 与 disjoint guard split 修复了协议和选择偏差，但 10k 结果仍未优于不重配 checkpoint。因此 graph-constrained configuration 目前只能作为可审计、可证伪的 formulation 与负消融；进入主方法效果主张必须等待完整数据直接胜过 local-MSE 和 RAOQ-G。

### 3.3 三路径误差分解与 hardware-excess tail QAT

对平均 CE/NLL，四态控制给出精确分解：

```text
L_HW - L_BaseFP
  = (L_AdaptedFP - L_BaseFP)
  + (L_CleanQ - L_AdaptedFP)
  + (L_HW - L_CleanQ).
```

三项分别是 adaptation drift、W/A quantization gap 和 graph hardware gap。本文的方法分别用 FP preservation、Clean-Q objective 和 matched hardware-excess risk 约束它们。CVaR 本身不是创新；创新是对 `loss(HW)-stopgrad(loss(Clean-Q))` 的上尾做风险优化，使天然困难样本不会仅因 clean loss 高而被误判为硬件异常值。

LLM 上还有精确的 PPL 比例分解，因此不能只报告一个最终 PPL。视觉 top-1 的四态标量差可以望远镜相加，但它不是可逐样本相加的平滑损失，也不继承 CVaR 上界，因此必须同时直接评估四态 top-1 和 CE。

### 3.4 自适应路径约束的定位

同一 batch 上的有符号 CE 增量

```text
c_adapt = CE(Adapted-FP) - stopgrad(CE(Base-FP))
c_W/A   = CE(Clean-Q) - stopgrad(CE(Adapted-FP))
c_graph = mean_h [CE(HW_h) - stopgrad(CE(Clean-Q))]
```

在数值上精确望远镜到 `mean_h CE(HW_h) - CE(Base-FP)`；`detach` 只改变梯度。若三项期望分别不超过非负预算，则硬件 CE 不超过 Base-FP CE 加预算之和，并由误分类样本 `p_y <= 1/2` 得到宽松的 `P(error) <= E[CE]/log(2)` 上界。该推导说明 CE 增量是任务对齐的审计量，不保证非凸 QAT 达到 baseline。

实现保留三种 projected-dual 消融：

- `kl`：三段都用相邻 KL；
- `loss_excess`：三段都用有符号 CE 增量；
- `hybrid`：适配段用有符号 CE，W/A 与 graph 段用相邻 KL。

这些 controller 当前都不是完整方法。8192/2048 pilot 中，KL-only 在 DeiT-Small 上相对源 checkpoint 降低 1.22 top-1 point；恢复 `CE+KD` 后，loss-excess 在 ResNet-50 上提高 0.29 point、在 DeiT-Small 上降低 0.54 point；hybrid/constant 分别变化 `+0.39/-0.39`，恢复源 cosine scheduler 后为 `0.00/-0.39`。因此它们只支持“有益 Adapted-FP 变化不应被 FP-KL 无差别惩罚”的机制判断，尚不支持跨架构自适应权重优于固定目标。正式 EGC-QAT 身份在 matched-budget V-GQAT/RAOQ-G/EGC 比较前不得写成这些 controller 中任意一个已经胜出。

### 3.5 可扩展、可审计的物理节点仿真

CUDA 向量化、随机流复现、reference parity、ADC-node telemetry 和 MAC-weighted coverage 是系统/工程贡献，不应与算法创新混在一起。其价值是让多硬件状态 QAT 在精确 graph 上可运行，并让每个结果能回答“量化发生在哪里、哪些状态被固定、哪些层真正映射”。算子加速不能表述为芯片速度或端到端训练加速，除非另有端到端测量。

## 4. 不应声称的内容

- 不声称首次提出 ADC-aware QAT、partial-sum QAT、固定 ADC range、A-shift、W-reshape、BitAug、LoRA、distillation、CVaR 或 sensitivity calibration。
- 不把 Jia 原型的物理 ADC 写成 low bit；其物理 ADC 为 8 bit，更低位宽只作为同一 BPBS 数据流的反事实实验。
- 不把 generic tiled AIMC 的结果当作 Jia BPBS 结果，反之亦然。
- 不用 dynamic per-batch ADC range、mixed ADC precision、clean-layer bypass 或 inverse compensation 支持主方法结论。
- 不用 V0/V1/V2 小数据结果支持最终 accuracy claim。
- 在 ResNet-50 和 DeiT-Small 的完整 ImageNet QAT 尚未完成前，不写“达到 full-precision baseline”。

## 5. AAAI 论证顺序

### Introduction

第一段定义严格部署条件：统一 low-bit ADCs、近全 eligible-MAC 覆盖、无 bypass、无 inverse compensation。第二段用 generic tile 与 BPBS 说明 ADC output 的语义由数据流决定。第三段指出仅有准确 simulator 仍不够，因为 calibration、training objective 和 reevaluation 可能使用不同抽象。第四段提出 EGC-QAT，并用三段 gap decomposition 解释为什么硬件精度单值会误导。最后一段给出三项贡献并立即划清 RAOQ 边界。

### Related Work

先承认 PIM-QAT/partial-sum QAT/ColumnQuant 已处理 decomposition 或 partial sums，再将 RAOQ 设为核心算法基线。最后指出本文研究缺口不是“有没有 ADC quantizer”，而是 graph-specific control、state lifetime、matched excess risk 和 deployment contract 是否统一。

### Method

顺序必须是 graph contract、hardware-supported configuration、four matched paths、exact gap decomposition、EGC objective、CUDA exact simulation。不要先介绍某个 loss 再补硬件语义，否则方法会被看成普通 QAT 加正则项。

### Experiments

先做 construct validity，再做 CNN/ViT 主结果，然后做机制消融、迁移、LLM tail、BPBS case 和成本。RAOQ-G 必须出现在主表；RAOQ-P 单独报告。每个主结果都同时列 Base-FP、Adapted-FP、Clean-Q、HW 和三段 gap。

### Conclusion

只有完整数据通过 gate 后才能写 effectiveness 结论。若 EGC-QAT 未显著优于 RAOQ-G，应把结论降级为 execution-graph formulation/framework，而不是掩盖负结果。

## 6. 主表与消融

### 主表最小行集

| 行 | 解决的问题 |
|---|---|
| Base-FP | 原模型锚点 |
| Clean-Q PTQ | W/A quantization floor |
| Naive graph ADC | 未校准 low-bit ADC 退化 |
| Local-MSE graph PTQ | 常规 calibration baseline |
| Vanilla graph QAT | 普通硬件均值 QAT baseline |
| RAOQ-G | 最强 prior baseline |
| EGC-Config | 仅配置选择 |
| EGC-Risk | 仅 matched four-state/three-gap risk |
| EGC-QAT | 完整方法 |
| RAOQ-G+EGC | 正交性，不作为唯一胜利证据 |

### 每行最小列集

每个模型至少报告 Base-FP、Adapted-FP、Clean-Q、HW mean/std/worst、三个 CE/NLL gap、top-1/top-5 或 PPL、saturation、code utilization、SQNR/NMSE、eligible MAC coverage、训练吞吐与显存。

### 统计门槛

- 三个 software seeds；有随机硬件噪声时每个 checkpoint 至少五个 hardware seeds。
- 完整方法相对 RAOQ-G、Vanilla graph QAT 和 Local-MSE 的配对差异给出 95% interval。
- 近 baseline 的视觉定义：至少一个 CNN 和一个 ViT 在统一 low-bit ADC 设置下距 Base-FP 不超过 0.5 top-1 point，Base-FP→Adapted-FP、Adapted-FP→Clean-Q、Clean-Q→HW mean 三段 top-1 gap 各不超过 0.5 point，worst hardware seed 不超过 1.0 point，eligible-MAC coverage 至少 99%。
- 若置信区间跨零，写 gap reduction 或 parity，不写 superiority。

## 7. 当前 pilot 对方法设计的证据

以下数值只用于筛选和论证方法需求，不进入摘要或主结果。

所有下表结果使用 W8A8、统一 ADC6、128-row generic tile、100% eligible module/parameter/profiled-MAC coverage；训练仅见 8,192 或 32,768 张图，因此仍是 pilot。10k 四态复评给出当前最清楚的边界：

| 模型/路径 | Base-FP | Adapted-FP | Clean-Q | HW | 三段 gap | 总 gap | 裁决 |
|---|---:|---:|---:|---:|---:|---:|---|
| ResNet-50 balanced EGC | 80.35 | 76.56 | 75.98 | 71.85 | 3.79 / 0.58 / 4.13 | 8.50 | graph 与 adaptation 均失败 |
| DeiT-Small matched-heavy EGC | 77.52 | 77.94 | 77.52 | 76.92 | -0.42 / 0.42 / 0.60 | 0.60 | 接近但未过 0.5 gate |
| DeiT-Small + matched-margin | 77.52 | 77.82 | 77.44 | 76.38 | -0.30 / 0.38 / 1.06 | 1.14 | 2k 通过未在 10k 复现 |
| ResNet-50 + guarded replay | 同上 | 同上 | 同上 | 71.82 | 3.79 / 0.58 / 4.16 | 8.53 | 与不重配持平，无收益 |
| DeiT-Small + guarded replay | 同上 | 同上 | 同上 | 76.67 | -0.42 / 0.42 / 0.85 | 0.85 | 2k 改善在 10k 反转 |

共享路径 controller 的 2k 直接硬件态结果同样没有跨架构晋升。下表只比较恢复源 `CE+KD` 主任务后的可比行；未恢复 KD 的早期 KL/CE rows 作为协议混杂保留，不参与优劣排序。

| Controller | ResNet-50 | DeiT-Small | 相对各自源 checkpoint | 裁决 |
|---|---:|---:|---|---|
| source fixed-weight checkpoint | 72.998 | 77.100 | 0 / 0 | 比较锚点 |
| CE-excess dual + KD, constant | 73.291 | 76.562 | +0.293 / -0.537 | 跨架构失败 |
| hybrid dual + KD, constant | 73.389 | 76.709 | +0.391 / -0.391 | 跨架构失败 |
| hybrid dual + KD, cosine | 72.998 | 76.709 | 0.000 / -0.391 | 跨架构失败 |

matched-margin 对 Clean-Q-correct 样本的 clean-to-HW flip indicator 给出逐样本上界，但 10k 结果说明代理上界不保证有限预算优化成功。它保留为理论与负消融，不进入当前完整方法。

配置搜索进一步证明“校准目标更低”不是任务证据。checkpoint-anchored coordinate replay 在 64 张校准图上将 ResNet matched-KL 从 0.294 降到 0.121、DeiT 从 0.0408 降到 0.0289，却将 2k top-1 分别从未重配的 72.998/77.100 降到 71.191/76.514。32/32 search/guard 双单调门控将单提案恢复到 72.656/77.148，但 10k 为 71.82/76.67，仍未优于未重配的 71.85/76.92。候选完备搜索只作为选择过拟合反例。

ResNet-50 的全局 mapped-range multiplier 也呈非单调边界：`clip=2/3/4/5/6` 的 2k top-1 分别为 `35.21/70.61/73.00/67.04/59.13`。这排除了“统一缩窄量程即可提升 SQNR”的简单解释，并指向 layer/tile 间 clipping-resolution 异质性；它不证明任何 per-layer selector 已经有效。

RAOQ 仍是强 baseline。此前“二阶段才校准 affine A-shift range”“末
tile 按 active rows 自动缩量程”的 pilots 改变了论文的量化器或硬件
满量程；上一版 78.03 top-1 pilot 还未锁定首尾数字边界，W-reshape 也
没有使用当前真正参与前向的 LSQ `QW`。这些结果全部降级为历史诊断，
不能进入 RAOQ 表。

最新的 ResNet-50 construct-only pilot 使用 per-tensor W8A8、LSQ+
weight/affine activation quantizers、物理 tile128、ADC8、`k=4` 和 floor。
全部 54 个 eligible operators 都量化，其中首尾 2 层走数字量化路径，
52 层映射到阵列，对应 97.06% profiled MAC。3-epoch/2,048-image clean
阶段各 epoch top-1 为 61.28/63.43/63.09；随后 3-epoch ADC + A-shift +
BitAug 为 0.05/0.20/0.10，未恢复任务精度。clean-final 与 ADC-initial
schema-v3 contract hash 同为
`272bdc15b8ff88cd4ec726661598141fca7d4e3a4e3f90d39f71cbfb1026d0a7`。
最终 activation/weight scales 仍为有限正数；ADC aggregate saturation
为 `2.46e-5`、SQNR 27.79 dB、NMSE 0.001665、mean error
`-0.490 LSB`。这只验证协议连续性、正尺度训练的数值可执行性和 floor
directional bias，不证明 RAOQ 或本文方法有效。`s=exp(rho)` 是保持正
尺度可行域的实现控制，不作为本文创新点。RAOQ-P 仍需物理 512 rows、
40+40 epoch 完整 ImageNet；RAOQ-G 仍需共享 clean-Q 初始化和 matched
differentiated-forward budget。

对应 artifacts：

- ResNet balanced EGC：`results/runs_v1_vision/20260723-040159-imagenet-qat-reeval-c42f7514`；
- DeiT-Small matched-heavy EGC：`results/runs_v1_vision/20260723-035603-imagenet-qat-reeval-48a80af1`；
- DeiT-Small matched-margin：`results/runs_v1_vision/20260723-043308-imagenet-qat-reeval-6bbbc01a`；
- ResNet/DeiT guarded 10k：`results/runs_v1_vision/20260723-050909-imagenet-qat-ptq_eval-aimc-13fb371c`、`results/runs_v1_vision/20260723-050927-imagenet-qat-ptq_eval-aimc-b2d65af8`；
- ResNet/DeiT candidate-complete：`results/runs_v1_vision/20260723-044844-imagenet-qat-ptq_eval-aimc-2ba1e764`、`results/runs_v1_vision/20260723-044932-imagenet-qat-ptq_eval-aimc-f6d287c8`；
- corrected RAOQ construct：`results/raoq_protocol_pilots/20260724-185745-imagenet-qat-qat_finetune-fake-9ba7ff80`、`results/raoq_protocol_pilots/20260724-185942-imagenet-qat-qat_finetune-aimc-3bccf0eb`；
- physical-`M` floor/nearest diagnostics：`results/construct_validity/20260723-135006-imagenet-qat-ptq_eval-aimc-e5cfd075`、`results/construct_validity/20260723-135139-imagenet-qat-ptq_eval-aimc-c580a464`；
- CE-excess dual + KD：`results/runs_v1_vision/20260723-110232-imagenet-qat-qat_finetune-aimc-92abb120`、`results/runs_v1_vision/20260723-110258-imagenet-qat-qat_finetune-aimc-44b5a91a`；
- hybrid dual + KD/constant：`results/runs_v1_vision/20260723-110939-imagenet-qat-qat_finetune-aimc-a05ec717`、`results/runs_v1_vision/20260723-111005-imagenet-qat-qat_finetune-aimc-16586a8d`；
- hybrid dual + KD/cosine：`results/runs_v1_vision/20260723-111341-imagenet-qat-qat_finetune-aimc-7b4f8fb3`、`results/runs_v1_vision/20260723-111432-imagenet-qat-qat_finetune-aimc-e8aff23b`；
- ResNet range boundary：`results/runs_v1_vision/20260723-105656-imagenet-qat-ptq_eval-aimc-5babea61`、`results/runs_v1_vision/20260723-105722-imagenet-qat-ptq_eval-aimc-7b2de589`、`results/runs_v1_vision/20260723-105836-imagenet-qat-ptq_eval-aimc-0f3fe2b3`、`results/runs_v1_vision/20260723-105903-imagenet-qat-ptq_eval-aimc-cc266602`。

这些结果验证四态 gate、checkpoint 状态契约和选择偏差审计是必要的，但仍不构成 EGC-QAT 的完整数据有效性证明。

## 8. Reviewer 风险与回答

| 可能质疑 | 必须提供的回答 |
|---|---|
| “RAOQ 已经做了 ADC QAT。” | 承认并提供 RAOQ-P/RAOQ-G；只声称 graph-conditioned config 与 matched excess 的增量 |
| “PIM-QAT 已经考虑 decomposition。” | 不声称 decomposition 首创；用 shared contract、state lifetime、heterogeneous codebook 和 tail objective 区分 |
| “只是 simulator 更精确。” | output-surrogate/graph 的同训练反例、梯度差异、配置差异和 task 差异 |
| “CVaR 是现成方法。” | 承认；创新是 matched hardware excess 的定义和 graph-conditioned pairing，并用 raw-loss CVaR 直接对照 |
| “靠绕过敏感层达到 baseline。” | 报告 module/parameter/MAC coverage 与 exception list，主方法不允许 clean bypass |
| “只在小数据上有效。” | V0--V2 明确标 pilot；最终只用完整 ImageNet/WikiText 和多 seeds |
| “Jia case 与 generic AIMC 混淆。” | 两张独立表、两套 codebook、物理 8-bit 与 counterfactual low-bit 明确分开 |
| “QAT 破坏了原模型。” | 四态 reevaluation 和三段 gap decomposition，checkpoint 必须同时通过 Base/Adapt/CQ/HW gate |

## 9. 近期执行顺序

1. 停止在 64 张配置校准集上增加 selector 自由度；local、single-proposal、coordinate、guard 全部保留为已锁定消融。
2. 停止继续 sweep KL/CE/hybrid dual；三者均作为已锁定负消融，不能替代完整方法。
3. 从同一带哈希 clean-Q checkpoint 启动固定定义的 EGC、vanilla graph QAT 和 RAOQ-G，匹配 data order 与 differentiated forwards；RAOQ-P 单独按论文预算运行。
4. 增加至少一个 CNN 和 Swin-Tiny/DeiT-Tiny；只有跨架构趋势成立后才进入 50k train/full val 冻结阶段。
5. 在 V3 完成 ResNet-50、DeiT-Small、Swin-Tiny 和额外 CNN 的完整 ImageNet、多 software seeds 与硬件 seeds。
6. 视觉主结论锁定后，再把相同 generic graph 和目标转移到 LLM；LLM 的 outlier/token-tail 机制不替代 CNN/ViT 证据。
