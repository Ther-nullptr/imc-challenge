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
- 两阶段 clean QAT 再 ADC QAT 的训练思路。

论文报告两种 RAOQ：

| 名称 | 用途 | 是否可与本文直接比较 |
|---|---|---|
| RAOQ-P | 尽量复现论文协议，包括 first/last layer precision exception、原训练轮数和原目标 | 否；用于证明复现没有失真 |
| RAOQ-G | 将兼容的 RAOQ 组件放到本文声明的 execution graph 上，并锁定相同 W/A bits、ADC bits、覆盖率、数据、硬件状态和 forward budget | 是；这是必须击败的直接基线 |
| RAOQ-G+EGC | 验证两类方法是否正交 | 不能替代 EGC-QAT 与 RAOQ-G 的直接比较 |

如果 EGC-QAT 只在叠加 RAOQ 后有效，而不能优于 RAOQ-G，则论文只能声称“execution-graph framework 与 RAOQ 兼容”，不能声称新的 QAT 方法优于 RAOQ。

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

### 3.4 可扩展、可审计的物理节点仿真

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
| EGC-Risk | 仅 matched three-path risk |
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

| ResNet-50 V1 路径 | Base-FP | Adapted-FP | Clean-Q | HW | 结论 |
|---|---:|---:|---:|---:|---|
| PTQ | 约 79.9 | 同 Base | 77.39 | 48.68 | W8A8 不是主要瓶颈，graph ADC gap 很大 |
| AdamW, `lambda_FP=0` | 79.93 | 71.78 | 66.16 | 71.44 | 硬件适配通过模型漂移换精度 |
| AdamW, `lambda_FP=1` | 79.93 | 76.37 | 72.41 | 71.14 | FP drift 改善，但 Clean-Q gap 仍大 |
| AdamW, `lambda_FP=10` | 79.93 | 79.25 | 75.93 | 70.36 | 过强 FP 约束抑制硬件适配 |
| batch-scaled SGD+cosine | 79.98 | 70.90 | 68.75 | 69.38 | RAOQ 的优化器数值不能脱离 batch/graph 直接复制 |

这些结果直接支持新增 `lambda_CQ` 路径和三段 gap 报告，但不证明它会有效。下一轮 V1 必须检验 `lambda_CQ` 是否在不牺牲 Adapted-FP 的情况下提高 Clean-Q，并观察 HW gap 是否随之下降。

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

1. 实现并测试 `lambda_CQ`，使代码与 Eq. (objective) 一致。
2. 完成 coverage-matched RAOQ-G baseline，而不是只把 W-reshape 的入口称为 RAOQ。
3. 在 V1 用 ResNet-50 与 DeiT-Tiny筛选 `lambda_CQ/lambda_FP/beta`，只看趋势和三段 gap。
4. 在 V2 用 50k train/full val 锁定配置，禁止从 formal seeds 调参。
5. 在 V3 完成 ResNet-50、DeiT-Small、Swin-Tiny 的完整训练/完整验证和多 seeds。
6. 视觉主结论锁定后，再把相同 generic graph 和 objective 转移到 TinyLlama/Mistral；LLM 负责验证 token-tail 机制，不替代视觉证据。
