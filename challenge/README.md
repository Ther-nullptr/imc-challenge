# CNN/ViT 存算噪声赛题

赛题部分回答两个问题：在相同、可审计的存算扰动下，CNN 与 ViT 的敏感层为何
不同；在不绕过主要计算的前提下，哪些方法能够减小精度损失。

## 研究范围

- 连续 AIMC 非理想：三次非线性、IR-drop 代理和编程波动分别测试。
- ADC/code 误差：低比特 ADC、固定量程、饱和、舍入、静态增益/偏置/INL 和
  动态读噪声分别测试。
- 数字存算误差：按声明的 code bit 注入 bit flip 与 stuck-at fault。
- 模型主对比为 ResNet-50 与 DeiT-Small，ResNet-18 与 Swin-Tiny 构成迁移
  对。四个模型使用各自锁定的本地 checkpoint 和预处理；完整验证集 baseline
  与映射覆盖率审计是正式结果入表前的硬门槛。

## 解释链

每个映射算子记录 weight distribution 与 activation distribution，包括标准差、
绝对最大值、峰度、三倍标准差外尾部质量、`q99.9/q50`、top-1% energy share
以及 channel/token range heterogeneity。分布统计与三类观测联合分析：

1. 单层扰动造成的输出和任务损失；
2. ADC 节点的饱和率、SQNR/NMSE 与 signed-LSB error；
3. clean margin 变化和 Jacobian-weighted error proxy。

层不是 architecture family 的独立重复样本。只有一个 CNN/ViT 时，结论必须
写成 ResNet-50/DeiT-Small pair comparison，而不能写成普遍的 CNN/ViT 排序。

## 抗噪方法

方法按硬件可部署性逐级比较：固定全局量程、支持的逐层量程或 row partition、
distribution-aware clipping/初始化、以及真实执行图上的 noise-aware QAT。
保护 clean layer 和非线性逆补偿只作为诊断上界，不作为高覆盖率推荐方案。

## 数据与证据

- V0：不超过 8 张图，只检查路由、数值有限性和 telemetry。
- V1：2,048 个训练样本与 2,048 个独立验证样本，用于淘汰不稳定设置。
- V2：更大训练子集和完整验证集，用于冻结最终方法。
- Final：所有报告结果使用完整 ImageNet 验证集；学习方法使用完整声明训练集。

正式矩阵对四个模型逐一执行七种协议：无附加非理想性的 low-bit ADC control、
四个单因素噪声、combined-noise PTQ，以及同一 combined-noise contract 下的
noise-aware QAT。三个软件种子形成 84 个正式单元；确定性图执行一次完整
50,000-image 复评，含 ADC 码噪声、编程波动或组合噪声的图执行五个预声明
硬件状态。PTQ 不虚构训练过程，只有学习方法必须遍历全部 1,281,167 张训练图。

Pilot 与正式实验分别由 `configs/challenge/vision_pilot.json` 和
`configs/challenge/vision_formal.json` 定义，结果只写入
`results/challenge`。当前主张及证据缺口见 `claim_evidence_matrix.csv`。
