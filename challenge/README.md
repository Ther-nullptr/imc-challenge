# 三次非线性存算赛题

当前赛题报告只围绕三项必答任务组织，low-bit ADCs 与 CNN/Transformer
分布差异作为扩展，不再执行大而散的组合矩阵。

## 三项任务

1. **敏感性分析**：ResNet-18 与 DeiT-Small 在同一赛题三次映射下扫描
   `alpha=0,0.1,0.2`，报告完整 ImageNet top-1/top-5、全部 eligible
   算子的输出漂移和按网络顺序累计的漂移诊断。
2. **非线性感知训练**：在所有 eligible `Conv2d/Linear` 输入上加入三次
   映射，从第一个 step 起固定 `alpha=0.1`；同时比较预训练微调与随机
   初始化在相同一轮预算下的收敛。
3. **鲁棒增强**：主方法使用交叉熵与干净教师一致性，不改变推理硬件，
   不绕过矩阵算子，也不调用响应逆函数。

## 精简协议

- 两个任务模型：ResNet-18（CNN）与 DeiT-Small（ViT）。
- 单一软件种子（single software seed）：`0`。
- 每个最终训练单元遍历全部 `1,281,167` 张训练图像。
- 每个最终精度单元评估全部 `50,000` 张验证图像。
- 所有 eligible 算子覆盖率为 100%。
- 确定性三次映射只回放一次，不报告跨种子 statistical significance。
- 预训练微调保留原归一化统计；随机初始化使用训练模式学习归一化统计。

小数据仅用于检查批大小、数值稳定性和选择 aware/progressive 训练形式，
不会进入最终精度表。

## 扩展亮点

四模型 full-training-set distribution profiling 用于解释 CNN 的激活稀疏度、
权重长尾与 Transformer 的 token/channel range heterogeneity。既有
graph-exact QAT 结果用于说明 low-bit ADCs 必须放在物理 tile partial-sum
节点，而不能只量化整层输出。该扩展与赛题输入非线性分别建模、分别报告。

当前协议由
[`configs/challenge/cubic_full.json`](../configs/challenge/cubic_full.json)、
[`configs/challenge/nonlinearity_aware_full.json`](../configs/challenge/nonlinearity_aware_full.json)
和
[`configs/challenge/distribution_formal.json`](../configs/challenge/distribution_formal.json)
锁定。旧 `vision_formal.json` 已标记为未执行的历史方案。
