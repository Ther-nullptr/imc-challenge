# 精简赛题实验报告设计

## 目标

把现有混合了论文、LLM、诊断实验和待完成计划的长报告，改写为一份
6--8 页、面向比赛评审的中文实验报告。报告只回答三个问题：

1. AIMC 与 DIMC 的误差应如何分层建模；
2. low-bit ADCs 下，为什么必须在真实 partial-sum ADC 节点做 QAT；
3. CNN 与视觉 Transformer 的分布和抗噪表现有何不同。

## 方案选择

采用“直接重写 `report/main.tex`”方案。保留旧文件会让过时的子集实验、
LLM 结果和 AAAI 门槛继续混入比赛结论；另建第二套报告又会产生重复真相源。
因此旧正文整体替换，原始实验工件不移动。

## 证据口径

任务精度表只使用完整 ImageNet-1k 证据：

- 每个学习方法遍历 1,281,167 张训练图像；
- 每个精度结果评估 50,000 张验证图像；
- ResNet-18 与 DeiT-Small 均为单个预声明软件种子；
- 确定性硬件图只回放一次，不报告虚假的硬件种子方差；
- 所有 eligible `Conv2d`/`Linear` 和 100% eligible MAC 均映射；
- 不使用保护层、mixed ADC precision 或逆响应补偿。

四个模型的权重与激活分布统计来自完整训练集流式 profiling。它们用于
解释结构差异，不替代任务精度，也不把层数当作架构族的独立重复样本。

## 方法主线

报告采用一个统一执行图：

`W/A code -> row tile partial sum -> continuous AIMC error -> ADC code -> digital sum`

AIMC 的连续误差、AIMC 的 bit/code 误差和 DIMC bit fault 分开声明。Jia
JSSC 的 BPBS 数据流只用于说明 AIMC 也包含 bit-plane、ADC code 和数字
shift-add，不用 generic tile 结果冒充该芯片的实测结果。

主方法是 graph-exact QAT。它在每个物理 tile partial sum 上执行固定码本
ADC，并用 STE 保留硬件前向值。completed-output QAT 是位置错误的对照，
因为一般有

`Q(sum_t p_t) != sum_t Q(p_t)`。

GEC-QAT 只作为训练路径约束消融；它没有在两个模型上都优于 vanilla graph
QAT，因此不再包装成主创新。RAOQ-G 是同覆盖迁移基线，其失败按固定量程
失配和饱和解释，不否定原论文在不同硬件契约下的方法。

## 报告结构

1. 摘要：问题、方法、两条关键结果和边界；
2. 赛题理解与误差建模：一张执行图、一张误差分类表；
3. 抗噪方法：量程校准、graph-exact QAT、CUDA 等价加速；
4. 实验设置：完整数据、模型、硬件契约和单种子口径；
5. 主要结果：精度表、ADC telemetry 和两张结果图；
6. CNN 与 Transformer：四模型分布统计和两模型任务表现；
7. 结论与局限：已达到与未达到的目标。

## 生成与验证

增加一个小型报告工件生成器，从已审计 summary 和 distribution artifacts
生成提交所需的 JSON/CSV/TeX 数据，拒绝缺失全量数据、低映射覆盖或重复
cell。LaTeX 结果图直接读取生成的数值，避免手工复制不一致。

最终验证包括生成器单元测试、全测试、Ruff、XeLaTeX 编译、PDF 页数与文本
检查、页面截图目视检查，以及逐项赛题要求和证据路径审计。整个过程不启动
新的 GPU 训练任务。
