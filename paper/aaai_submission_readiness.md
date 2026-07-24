# AAAI 投稿叙事与证据锁

本文档回答四个问题：创新点是什么，论证如何闭环，正文如何组织，哪些实验完成后才能投稿。它是状态摘要；详细协议见 `experiment_matrix.md`，逐项证据见 `claim_evidence_matrix.csv`。

## 1. 当前裁决

当前稿件已经具备清晰的问题定义、execution-graph 建模、理论分析、CUDA reference parity 和严格的证据门槛，但 **尚未具备 generic AIMC 方法有效性的正式证据**。在完整 ImageNet CNN/ViT、coverage-matched RAOQ-G、matched-forward baselines 和多 seed 结果完成前，摘要与结论只能使用 `formulate`、`validate graph semantics` 和 `scoped operator acceleration`，不能使用 `outperform`、`reaches full precision` 或 `hardware-general`.

推荐标题：

> From Layer Outputs to ADC Nodes: Execution-Graph Contracts for IMC QAT with Low-Bit ADCs

一句话主张：

> 对统一 low-bit ADC、近全 eligible-MAC 映射的 IMC 部署，calibration、QAT、telemetry 和 reevaluation 必须共同遵守目标数据流的 ADC execution graph，而不能用 completed-layer output quantizer 替换物理转换节点。

## 2. 创新层级

### 核心贡献：ADC execution-graph contract

每个映射算子显式声明：

1. ADC 转换节点及其输入量；
2. signed/unsigned codebook；
3. digital reconstruction 和 bias placement；
4. mapping-static 与 read-dynamic 状态生命周期；
5. 芯片实际支持的 range/reference/partition 控制；
6. ADC-node telemetry 与 eligible-MAC coverage。

可防守边界：不是“首次 partial-sum QAT”，而是同一 graph 同时约束配置、训练、状态、遥测和部署函数。Generic tiled AIMC 与 Jia BPBS 是两个 graph instance，不能混表。

### 算法贡献：目前是 formulation，不是已验证 superiority

主方法候选由两部分组成：

- graph-supported configuration；
- Base-FP/Adapted-FP/Clean-Q/HW 四状态、三 gap 诊断与 matched hardware-excess risk。

现有 selector 和 adaptive dual 均有跨架构负证据。正式 `EGC-QAT` 只允许指向 `sections/method.tex` 中预先锁定的固定目标，不能把不同模型各自最优的 fixed weights、KL dual、CE dual 或 hybrid dual 拼成一行。

### 理论贡献：机制与审计，不承诺 baseline

主文保留四类直接服务实验的结论：

1. `sum_t Q(p_t) != Q(sum_t p_t)` 的 placement non-equivalence；
2. ADC rounding/clipping 分解、floor 的定向约 `-0.5 LSB` 偏置与 mapped-range clipping-resolution trade-off；
3. 四状态有符号 CE 增量的精确望远镜恒等式，以及宽松的 CE-to-error 上界；
4. BPBS exact-count 条件与匹配 token 集上的 PPL ratio 恒等式。

另有 `s=exp(rho)` 的正尺度可行域结论用于审计 LSQ/LSQ+ 数值实现；它
不作为算法创新，也不提供收敛或精度保证。

理论只能解释为什么需要 graph、四状态和 tail audit；优化有效性必须由 held-out 结果证明。

### 工程贡献：reference-equivalent scalable operators

CUDA 向量化、随机流复现、ADC telemetry 和 coverage audit 使精确 graph QAT 可运行。只能报告指定 shape/dtype 的 parity 与算子速度；没有端到端测量时不能写 QAT speedup、芯片速度或能效。

### RAOQ 边界

A-shift、W-reshape、BitAug、ADC-LoRA、固定 ADC range 和两阶段训练属于 RAOQ/prior。论文必须同时给出：

- `RAOQ-P`：论文协议复现，允许其原始 first/last exceptions，不参与 coverage-matched 排名；
- `RAOQ-G`：相同 execution graph、W/A/ADC bits、coverage、clean-Q hash、data order 和 differentiated-forward budget 的直接基线。

RAOQ 的 clean/ADC 两阶段必须复用同一个 LSQ+ affine activation
quantizer；第二阶段只增加 code shift 与 digital correction，不能重新校准
affine bounds。其 ADC 使用 floor，并由物理 array row dimension 与 `k`
推导步长；末 tile 的 active rows 不能隐式改变固定满量程。实现通过
clean-final/ADC-initial contract hash 和 `1/sqrt(N_F Q_P)` 参数梯度缩放锁定
这些语义。正尺度采用 log coordinate，并把 weight/activation quantizer
parameters 放在无 weight decay 的独立 optimizer groups；这是数值实现
控制，不是 RAOQ 或本文方法的新组件。

在 RAOQ-G 正式结果完成前，任何 pilot 都不能支持“优于 RAOQ”。

## 3. AAAI 论证链

1. **Deployment constraint**：一个 run 只有一种 low-bit ADC precision；近全映射；无 clean bypass；无 nonlinear inverse compensation。
2. **Technical gap**：数据流决定 ADC 输入量和误差生命周期；layer-output surrogate 改变部署函数。
3. **Abstraction**：execution graph 统一 conversion、codebook、state、control、telemetry 和 coverage。
4. **Optimization formulation**：只选硬件支持的 graph controls；用 matched four-state/three-gap audit 构造 task/risk objectives。
5. **Mechanism analysis**：placement、range trade-off、CE telescope、PPL identity 和 BPBS exactness。
6. **Construct validity**：手算反例、reference/CUDA parity、随机状态、完整模型 routing。
7. **Task evidence**：先 CNN/ViT generic AIMC，再 transfer/LLM，最后单独 BPBS case。
8. **Boundary**：每个 graph 的 codebook 与 control set 仍是硬件特定；simulation 不是 silicon validation。

任何主张都应沿这条链找到直接实验；找不到的内容移到 future work 或附录。

## 4. 正文与附录分工

### 七页正文

- Introduction：严格部署问题、layer-output gap、graph insight、三条贡献。
- Related Work：W/A/outlier quantization、ADC/partial-sum QAT、simulator/hardware；RAOQ 是核心 baseline。
- Problem：抽象 graph、generic tile、BPBS、状态生命周期和部署约束。
- Method：graph-supported configuration、matched forwards、固定 EGC objective、scalable execution。
- Analysis：只保留四个可实验验证的机制结论。
- Experiments：RQ0 construct validity；RQ1 generic CNN/ViT 主表；RQ2 mechanism；RQ3 transfer；RQ4 BPBS；RQ5 cost。
- Conclusion：只重复主表实际支持的最窄结论。

### 附录

- 完整证明和 BPBS variance/cost 推导；
- RAOQ-P/G 训练日程与公平预算；
- V0、2k、10k negative pilots；
- Gemma/Qwen protocol failures；
- 全部 ADC telemetry、额外 operator shapes 和 provenance。

正式投稿版本不得保留 `runs are not yet present` 一类项目日志语言；在主表完成前，当前 TeX 只是结构草稿。

## 5. 正式实验最小闭环

### Headline generic AIMC

模型：ResNet-50、DeiT-Small。

行：FP、Clean-Q、naive ADC、local-MSE、vanilla graph QAT、RAOQ-G、EGC-Config、EGC-Risk、EGC-QAT、RAOQ-G+EGC。

统一条件：W8A8、单一 ADC6 deployment、tile128、全 eligible mapping、完整 ImageNet、3 software seeds；随机硬件条件每 checkpoint 至少 5 hardware seeds。

列：Base-FP、Adapted-FP、Clean-Q、HW mean/std/worst、三段 CE 与 top-1 gap、top-1/top-5、saturation、code utilization、SQNR/NMSE、MAC coverage、训练 throughput 和 peak memory。

### Transfer

锁定方法后一次性迁移到 DeiT-Tiny、Swin-Tiny 和第二 CNN，不允许 model-specific validation tuning。LLM 使用 TinyLlama 和一个 clean-control 合格的 7B base model；LLM 是 token-tail transfer，不替代 CNN/ViT。

### ADC 与噪声

- ADC4/6/8 是三个独立 deployment，每次只有一个 ADC width；
- quantization-only、code/bit-fault-only、mapping-static、read-dynamic、joint 分开；
- programming variation 只用于声明的 NVM mapping，不能无条件施加到 Jia SRAM case；
- Jia prototype 的物理 ADC8 与 counterfactual low-bit rows 分表。

### 成功门槛

至少一个 CNN 和一个 ViT 距 Base-FP 不超过 0.5 top-1 point；三段 top-1 gap 各不超过 0.5；worst hardware seed 不超过 1.0；eligible-MAC coverage 至少 99%。相对 RAOQ-G、vanilla graph QAT 和 local-MSE 的 paired interval 若跨零，只能写 parity 或 gap reduction。

## 6. 当前证据与负结果

- Full-val FP anchors：ResNet-50 80.15 top-1，DeiT-Small 77.14。
- 当前 10k 最优 pilot：ResNet-50 HW 71.85，总 gap 8.50；DeiT-Small HW 76.92，总 gap 0.60。均未通过 headline gate。
- Candidate-complete/guarded selector、matched-margin、KL dual、CE-excess dual、hybrid dual 均未跨 ResNet/DeiT 一致改善。
- ResNet mapped range 的 `clip=2/3/4/5/6` top-1 为 `35.21/70.61/73.00/67.04/59.13`，证明全局量程存在非单调 clipping-resolution trade-off，但不证明 per-layer selector 有效。
- 修正后的 RAOQ construct-only pilot 量化全部 54 层，首尾 2 层走数字路径，52 层阵列映射、97.06% profiled MAC；3-epoch clean 最终 63.09 top-1，3-epoch ADC 最终 0.10。schema-v3 stage hash 一致，所有尺度保持有限正数；ADC saturation `2.46e-5`、SQNR 27.79 dB、NMSE 0.001665、mean error `-0.490 LSB`。它只验证数值可执行性和协议连续性。
- 独立 RAOQ-G V0 wiring run 明确选择 `coverage_matched`，得到 54/54 阵列映射和 100% profiled-MAC coverage；8+8 图预算只支持 routing/artifact claim。
- 上一版 78.03/0.15 pilot 未锁定首尾数字边界，且 W-reshape 未使用当前实际 LSQ `QW`，已降级为历史诊断。
- 相同物理范围的 nearest 对照把 mean error 降到近零、SQNR 从 20.84 提到 26.97 dB，但未恢复任务精度；floor 偏置不是唯一退化来源。
- TinyLlama ideal BPBS exact-count full-data row 只验证独立 architecture/codebook path；它不能证明 generic nonideal EGC-QAT 或 tail objective。
- Generic CUDA nearest 5.54x、generic floor 4.24x、detached-STE 1.10x、BPBS exact-count 381.62x 都是指定 shape 的 operator-only 结果。

## 7. 下一步执行锁

1. 停止 selector 和 dual 自由度 sweep；保留为负消融。
2. RAOQ 公共构造检查已完成：同一 affine `QX`、contract hash continuity、positive scales、physical-`M` range、floor telemetry，以及量化覆盖与物理映射覆盖分离均有测试；短预算 RAOQ-P-style pilot 保留为负证据，coverage-matched RAOQ-G 仍待正式运行。
3. 先按论文 40+40/full-ImageNet 预算完成 RAOQ-P sanity row；再从同一 hashed clean-Q checkpoint 分叉 V-GQAT、固定 EGC-R/EGC-QAT 和 RAOQ-G，锁定 data order、optimizer、scheduler、teacher 与 differentiated forwards。
4. 用 32k train/10k disjoint eval 单 seed 做唯一一次 V2 决策；任何方法若同时破坏 Adapted-FP/Clean-Q，直接淘汰。
5. 只有 CNN/ViT 同方向后才运行第二 CNN、DeiT-Tiny、Swin-Tiny 和 ADC4/8 端点。
6. 方法身份与噪声参数锁定后，启动完整 ImageNet 3x5 formal matrix；失败 rows 必须进入汇总。

## 8. 写作措辞锁

当前允许：

- `we formalize`;
- `we instantiate and validate`;
- `reference-equivalent at the stated shapes`;
- `the pilot exposes`;
- `the result motivates/rejects`;
- `full-data effectiveness remains pending`.

当前禁止：

- `we outperform RAOQ`;
- `we reach the full-precision baseline`;
- `hardware-general`;
- `validated on low-bit silicon`;
- `end-to-end QAT speedup`;
- `the Jia prototype uses a low-bit ADC`;
- 用 LLM 或 BPBS 结果替代 generic CNN/ViT 证据。
