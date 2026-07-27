# AAAI 创新点与主张边界

## 一句话主张

低比特 ADC 位于 tile partial-sum 节点时，
`sum_t Q_ADC(p_t) != Q_ADC(sum_t p_t)`。因此，QAT 必须训练部署时真实执行的
转换图；同时，要回到全精度 baseline，不能只优化最终 HW loss，还必须显式控制
Base-FP 到 Adapted-FP、Clean-Q 和 HW 的三段退化。

## 核心方法

**Graph-Exact Constrained QAT (GEC-QAT)** 固定一个 generic tiled AIMC
contract：W/A 位宽、物理 row tile、统一 low-bit ADC、nearest codebook、冻结
量程、数字累加、状态生命周期和映射覆盖率。校准、训练、telemetry、CUDA 与
最终 reevaluation 共享该 contract。

训练构造四条匹配路径：

1. `Base-FP`：原始全精度 checkpoint；
2. `Adapted-FP`：学习后的权重，但关闭量化与 ADC；
3. `Clean-Q`：相同权重、W/A 量化和覆盖率，但关闭 ADC；
4. `HW`：在 Clean-Q 上启用真实 partial-sum ADC 节点。

CE loss excess 只作为四路径诊断量；主方法最小化 HW task loss，并约束三段
有害决策翻转风险。对相邻 source/destination 路径定义真类 margin
`m`、`tau=max(stopgrad(m_source), 1)` 和：

```text
phi(source -> destination)
  = relu(tau - m_destination) / tau
    on source-correct samples
```

若 source 正确而 destination 翻错，则 `phi >= 1`。三个条件风险分别覆盖
Base-FP→Adapted-FP、Adapted-FP→Clean-Q 和 Clean-Q→HW，并由三个非负乘子
作 projected dual ascent。违反预算的路径段自动增加权重，满足预算的路径段
释放权重，因此不需要为不同模型手工寻找一组固定 logit-MSE 系数。主实验使用
单位 margin floor 和零目标；其他设置只能作为预先声明的 ablation。

## 三项贡献

1. **Placement result**：证明 completed-layer ADC 与 tile ADC 的 forward
   function 不等价。即使两者都采用 identity ADC STE，不同 forward point 也会
   经过后续非线性和 task loss 产生不同的端到端梯度。
2. **Graph-exact path-constrained optimization**：首次正确到错误的转移分解
   加上 margin surrogate，可把约束可行性直接转化为 HW 相对 Base-FP 的
   分类错误率上界；dual weight 显示当前瓶颈位于 adaptation、W/A
   quantization 还是 ADC graph。
3. **Fail-closed full-data protocol and accelerated operators**：精确硬件前向与
   ADC-free surrogate gradient 合并，CUDA/vectorized path 保持 conversion
   order；ResNet-18/DeiT-Small、四个方法、完整 ImageNet 数据和 100%
   eligible-MAC coverage 构成聚焦证据门槛。

## 与 RAOQ 的边界

RAOQ 是 prior work，不是本文组成。A-shift、W-reshape、BitAug、affine
activation quantizer 和两阶段 schedule 均归 RAOQ。论文区分：

- `RAOQ-P`：保留论文的 floor codebook、row contract 和 boundary exceptions，
  仅作 published-protocol 复现；
- `RAOQ-G`：保留 RAOQ 训练组件，但使用与 GEC-QAT 相同的 generic graph、
  nearest low-bit ADC、完整数据和全映射覆盖率，是主表强基线。

GEC-QAT 在 ResNet-18 和 DeiT-Small 上必须处于更强 direct baseline 的
0.5-point 预声明非劣界内，并通过 FP recovery gate；若严格优于 vanilla
graph QAT 与 RAOQ-G，则作为额外观测结果报告。若 GEC-QAT 未在两个模型上
严格优于 graph QAT，则 graph-exact QAT 是主方法，路径约束作为 audit
ablation，不做验证集驱动的追加超参搜索。

## 理论链条

- placement counterexample 证明两个 forward function 不同；
- downstream-adjoint 推导证明 identity STE 下端到端 task gradient 仍可不同；
- nearest ADC 的 tile error 有 `T*Delta/2` 最坏界；floor 的累积偏置只用于解释
  RAOQ-P 为何属于另一 contract；
- CE 诊断仍满足
  `R_HW - R_Base = Delta_A + Delta_Q + Delta_G`，但不把它解释为 Top-1 保证；
- 若 Base-FP 正确而 HW 错误，四路径中必有第一段 correct-to-wrong transition；
- `phi` 逐样本上界该 transition，因而约束可行时
  `Err_HW <= Err_Base + epsilon_A + epsilon_Q + epsilon_G`；
- `tau >= 1` 使 destination margin 梯度有界，source 端 stop-gradient 防止通过
  降低参考 margin 取巧；
- `s=exp(rho)` 只保证 quantizer scale 可行，不作为创新或收敛结论。

上述结果不证明非凸 STE 训练收敛。正式 checkpoint 必须在完整验证集上直接测量
四路径风险和准确率。

## 不做的主张

- 不声称首次提出 QAT、partial-sum QAT、RAOQ 组件、固定 ADC range 或一般
  primal-dual optimization；
- 不使用 mixed ADC precision、clean-layer bypass、dynamic inference range
  或 nonlinear inverse compensation 支撑主结果；
- 不把 operator CUDA speedup 写成端到端训练或物理芯片 speedup；
- 不把 RAOQ-P 与 RAOQ-G 混在同一 coverage-matched 排名；
- 不从 pilot 精度推导 full-data effectiveness；
- 不从单个软件种子主张跨种子稳健性、统计显著性或 CNN/ViT 的普遍排序；
- 在 8 个正式训练单元和对应完整复评未结束前，不声称完成方法比较。

## 可证伪实验

1. 输出与梯度：reference graph、CUDA graph、output surrogate 三方比较；
2. Placement：ResNet-18/DeiT-Small 的 `layer_output_qat` 对比
   `vanilla_graph_qat`；
3. Method：两个模型上 GEC-QAT 对比 vanilla graph QAT 和 RAOQ-G；
4. Baseline gate：两个模型同时报告非劣界、FP、三段 gap 和 coverage；
5. Mechanism：以逐层饱和和 SQNR 解释 RAOQ-G 的两种模型级失效形态；
6. Cost：CNN/ViT 代表 shape 上报告 forward/backward latency、memory 和 parity。

所有学习方法都遍历 1,281,167 张训练图；所有最终指标都使用 50,000 张验证图。
未完成行保持 `pending`。
