# 精简实验矩阵

## 正式单元

| 模块 | 模型 | 单元 | 数据 |
|---|---|---:|---|
| 三次非线性敏感性 | ResNet-18、DeiT-Small | 每模型一次 `alpha=0,0.1,0.2` 联合运行 | 50,000 validation |
| 非线性感知训练 | ResNet-18、DeiT-Small | 每模型 `pretrained/random` 各一次；20% ramp + 80% hold | 1,281,167 train + 50,000 validation |
| 分布解释 | ResNet-18/50、DeiT-Small、Swin-Tiny | 每模型一次流式统计 | 1,281,167 train |
| low-bit ADCs 扩展 | ResNet-18、DeiT-Small | 四个既有全量方法单元 | 完整 train/validation |

所有单元使用软件种子 0。三次响应和锁定 ADC 图是确定性的，因此不重复制造
硬件种子方差，也不作统计显著性结论。

## 公平比较

1. CNN 与 ViT 使用各自 checkpoint 的官方预处理和同一 ImageNet split。
2. 三次映射严格位于 eligible `Conv2d/Linear` 激活输入，归一化按赛题给定
   的张量绝对最大值执行。
3. 敏感性与训练均要求 100% eligible operator coverage。
4. 随机初始化只回答“一轮完整数据预算内的收敛速度”，不外推长期从头训练。
5. 四模型分布只用于机制解释，不把层当作独立模型样本。

## 入表门槛

正式结果必须同时具有：完整样本计数、有限指标、干净 Git provenance、
完整层集合，以及可追溯的配置和 CSV 哈希。2,048 张筛选结果只留在运行目录，
不出现在主表。
