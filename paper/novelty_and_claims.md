# AAAI 创新点与主张边界

## 一句话主张

低比特 ADC 位于 tile partial sum 节点时，
`sum_t Q_ADC(p_t) != Q_ADC(sum_t p_t)`；因此，QAT 必须训练部署时真实执行的
转换图，而不能用 completed-layer output quantizer 代替。

## 核心方法

**Graph-Exact Matched QAT (GEM-QAT)** 固定一个 generic tiled AIMC contract：
W/A 位宽、物理 row tile、统一 ADC 位宽、floor codebook、固定量程、数字累加、
状态生命周期和映射覆盖率。校准、训练、telemetry、CUDA 与最终 reevaluation
共享该 contract。

训练同时构造四条严格匹配的路径：

1. `Base-FP`：原始全精度 checkpoint；
2. `Adapted-FP`：学习后的权重，但去掉所有量化和 ADC；
3. `Clean-Q`：相同权重、W/A 量化和覆盖率，但关闭 ADC；
4. `HW`：在 Clean-Q 上启用真实 partial-sum ADC 节点。

主目标只保留四项：HW task/KD、HW-to-Clean-Q matched logit、Clean-Q
preservation、Adapted-FP preservation。它不再包含配置搜索、tail-risk 控制器或
其他任务分支。

## 三项贡献

1. **Placement result**：从前向、clipping mask 和 STE gradient 三方面证明
   layer-output ADC 与 tile ADC 不等价。
2. **Graph-exact matched optimization**：用共享状态的 Clean-Q/HW pair 隔离
   ADC graph gap，并用 Base-FP/Adapted-FP 防止模型漂移被硬件路径掩盖。
3. **Fail-closed full-data protocol**：以 source fingerprint、reference/CUDA
   parity、uniform ADC、100% eligible-MAC coverage 和完整 ImageNet 数据约束
   output-QAT、graph-QAT、RAOQ-G 与 GEM-QAT 的直接比较。

## 与 RAOQ 的边界

RAOQ 是 prior work，不是本文组成。A-shift、W-reshape、BitAug、affine
activation quantizer 和两阶段 schedule 均归 RAOQ。论文同时报告：

- `RAOQ-P`：遵循 published boundary exceptions，仅作复现；
- `RAOQ-G`：把 RAOQ 组件放到与 GEM-QAT 相同的 generic graph、统一 ADC、
  数据、训练预算和全映射覆盖率上，是主表强基线。

GEM-QAT 必须在 ResNet-50 和 DeiT-Small 上都优于 RAOQ-G，才支持增量方法
主张。

## 理论链条

- placement counterexample 证明两个 forward function 不同；
- clipping-mask 推导证明两个 STE gradient 不同；
- floor ADC 的 tile-wise bias 可按 tile 数累积；
- matched logit MSE 给出 Clean-Q margin 上的 prediction-flip 上界；
- 四路径 loss identity 说明达到 Base-FP 必须同时控制 adaptation、W/A 和
  ADC-graph 三段误差；
- `s=exp(rho)` 只保证 quantizer scale 可行，不作为创新或收敛结论。

## 不做的主张

- 不声称首次提出 QAT、partial-sum QAT、RAOQ 组件或固定 ADC range；
- 不使用 mixed ADC precision、clean-layer bypass、dynamic inference range
  或 nonlinear inverse compensation 支撑主结果；
- 不把 operator CUDA speedup 写成端到端训练或物理芯片 speedup；
- 不从一个 CNN 和一个 ViT 推导普遍 family 排序；
- 不从 pilot 精度推导 full-data effectiveness；
- 在完整训练和完整 50,000-image validation 未结束前，不声称达到全精度
  baseline。

## 可证伪实验

1. 输出与梯度：reference graph、CUDA graph、output surrogate 三方比较；
2. Placement：output-QAT 对比 vanilla graph-QAT；
3. Method：GEM-QAT 对比 vanilla graph-QAT 和 RAOQ-G；
4. Transfer：锁定方法后测试 ResNet-18 与 Swin-Tiny；
5. Cost：CNN/ViT 代表 shape 上报告 forward/backward latency、memory 和
   parity。

所有模型质量行都必须使用完整 ImageNet 训练计划和完整验证集。未完成行保持
`pending`。
