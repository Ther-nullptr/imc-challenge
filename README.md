# 当前项目范围

当前论文方法是硬件通用的 low-bit ADC QAT 框架，而不是固定到某一篇
JSSC 芯片。主抽象是显式 ADC execution graph，同一次部署使用统一 ADC
位宽、覆盖全部 eligible 矩阵算子，并且不使用 clean-layer bypass、mixed
ADC precision 或非线性逆补偿。

- `generic_tile`：通用 AIMC 多比特 tile partial sum、signed ADC、数字 tile
  累加，是论文的硬件通用主实例。
- `jia_bpbs`：Jia JSSC BPBS 数据流的独立 case study，ADC 输入是 unsigned
  binary population count，再进行二补码 bit-plane 重构。其 CUDA 和模型结果
  不与 `generic_tile` 混合汇总。
- Jia 原型的物理 ADC 为 8-bit。本文在该 BPBS 数据流上的更低位宽实验均为
  counterfactual low-bit ADC configurations，不是流片实测工作点。
- 小数据只用于 pilot 和方法筛选；正式结论必须来自完整训练/评估数据、多个
  模型及多个 seed。当前证据状态见 `paper/claim_evidence_matrix.csv`。

# 赛道五：存算算法赛题指南
赛道核心目标
面向高精度模拟存内计算（Analog In-Memory Computing，AIMC）技术，解决实际应用中的精度提升问题，突破冯·诺依曼架构瓶颈。
关键技术背景
1. 存算一体技术优势
- 突破冯·诺依曼瓶颈：传统架构中90%的延迟和功耗来自数据搬运
- 计算内置于存储：直接在存储单元内部完成计算，减少数据往返
- 能效提升：相比传统架构，能效可提升10-100倍
2. 模拟存内计算面临的挑战
四大类非理想性因素：
A. 单元级非理想性（Cell-level）
- 电导变化（Conductance variation）
- 随机电报噪声（Random telegraph noise）
- 编程漂移（Programming drift）
- 读取噪声（Read noise）
B. 阵列级非理想性（Array-level）
- IR压降（IR drop）：阵列中电压分布不均
- 线电容（Line capacitance）：阵列线间电容耦合
- 良率问题（Yield）：规模增大时的良率损耗
C. 读出电路非理想性（Readout circuit）
- 非线性（Nonlinearity）
- 偏移（Offset）
- 失配（Mismatch）
- 波动性（Variability）
D. ADC/DAC非理想性
- 量化误差（Quantization error）
- 非线性失真（Nonlinear distortion）
现有问题解决思路
1. 精度提升技术路线
A. 电路级补偿技术
- 自适应偏置校准：动态调整工作点补偿偏移
- 非线性校正算法：基于查找表的非线性补偿
- 失配补偿电路：采用参考单元进行失配校准
B. 算法级容错技术
- 冗余编码：增加冗余位提高容错能力
- 误差校正码：采用ECC算法校正计算误差
- 多路径计算：并行计算取平均减少随机误差
C. 架构级优化
- 混合精度计算：不同精度位宽的分层处理
- 层级化ADC设计：高权重位使用高精度ADC，低权重位使用低功耗ADC
- 分布式量化：将量化误差分散到多个计算周期
2. 具体实施方案
方案一：基于统计模型的误差补偿
暂时无法在飞书文档外展示此内容
方案二：自适应精度调整架构
- 实时监测计算误差
- 动态调整计算精度
- 在精度和能效间智能平衡
方案三：混合信号处理
- 模拟域完成主要计算
- 数字域进行误差校正
- 结合两者优势提升整体精度
引导思路
1. 创新方向建议
方向一：基于机器学习的精度预测
- 使用神经网络预测不同条件下的计算误差
- 建立误差模型提前补偿
- 实现智能化的精度管理
方向二：硬件-算法协同设计
- 算法设计考虑硬件非理想性
- 硬件优化针对算法特点
- 实现端到端的精度优化
方向三：动态可重构计算架构
- 根据任务需求动态调整计算单元
- 支持多种精度模式的灵活切换
- 适应不同应用场景的需求
2. 评估指标设计
精度指标：
- 计算误差率（< 1%）
- 信噪比（SNR > 40dB）
- 有效位数（ENOB > 8位）
能效指标：
- 能效比（TOPS/W）
- 单位面积计算密度
- 功耗延迟积（PDP）
实用性指标：
- 算法复杂度
- 硬件开销
- 可扩展性
