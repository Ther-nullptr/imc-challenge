# 量化位宽与更激进配置策略

## 当前位宽

视觉 QAT/GEMM 路径的默认位宽是 **W8A8**：

- `QATConfig.input_bits=8`
- `QATConfig.weight_bits=8`
- Linear 路径：activation 先 fake-quant 到 `input_bits`，weight 按输出通道 fake-quant 到 `weight_bits`，再进入 AIMC tile MVM 或 DIMC bit-serial linear。
- Conv 路径：activation/weight 同样 fake-quant，Conv 的 AIMC cubic 默认按通道 scale。

当前 headline ImageNet 结果大多 **没有打开 ADC 量化**：

- `adc_bits=None` 表示不做 ADC fake quant。
- 完整 ImageNet 的 W8A8、ADC off 裸 PTQ：DeiT-Tiny top-1 `57.80%`。
- 完整 ImageNet 的 W8A8、ADC off、protected+distill QAT：DeiT-Tiny top-1 `66.04%`，但只包裹 25/74 eligible 模块，不满足严格多数层量化。
- 严格全层量化的 W8A8、ADC off、74/74 wrapped、channel scale：无补偿 top-1 `60.17%`；已标定逆响应补偿 top-1 `66.17%`。

已有完整激进视觉配置是 **W6A6 + ADC6**，但这些完整 ImageNet 行主要是 protected 低覆盖路径：

- DeiT-Tiny protected PTQ：`64.25%`
- DeiT-Tiny protected + distill QAT：`65.38%`
- DeiT-Small protected PTQ：`75.13%`
- DeiT-Base protected PTQ：`77.97%`
- Swin-Tiny protected PTQ：`73.25%`

如果芯片 ADC 固定只有 6 bit，则后续主线不再考虑 ADC5，也不采用 mixed-ADC。所有参与 IMC 的矩阵算子都按同一个 **ADC6 fixed hardware codebook** 建模；动态 ADC6 只作为“每个 tensor 都能自适应量程”的诊断上界。

ADC 目前有两种口径：

- `adc_mode=dynamic`：按 batch/tensor 动态范围量化，只适合诊断上限，不应作为硬件固定 ADC 的正式结论。
- `adc_mode=fixed`：显式给 `adc_clip` 或 `adc_step`，更接近硬件固定码本。2048 子集 sweep 显示 W6A6+ADC6 在 `clip=2.0` 时最好，DeiT-Tiny top-1 `64.31%`。

LLM 当前不是完整 GEMM W/A 量化路径：

- `run_llm_ppl.py` 主要用 `NonIdealWrapper` 扰动 Linear 输入，AIMC 中建模 cubic/noise/ADC，DIMC 中建模 activation bit slicing。
- LLM AIMC 默认 `activation_bits=8` 只在 DIMC 或 ADC/bit-code 相关字段中显式出现；weight GEMM 还没有像视觉 QAT 那样做 W/A fake quant。
- TinyLlama 全 trunk AIMC `alpha=0.2`、ADC off、155/155 wrapped：PPL `57.67`；加入 ADC6 dynamic 后 PPL `16603.01`，说明 LLM 对低 ADC 位宽极敏感。

## 如果芯片只有 6-bit ADC

当前结论是：**可以用 ADC6，但不能把 protected ADC6 结果直接当成多数层 ADC6 结论**。

新增 2048 子集、高覆盖 74/74 wrapped 诊断显示：

- W8A8 + dynamic ADC6：top-1 `51.90%`
- W6A6 + dynamic ADC6，alpha=0.1：top-1 `40.58%`
- W6A6 + dynamic ADC6，alpha=0.2：top-1 `19.87%`
- W8A8 + fixed ADC6, clip=2.0/4.0：top-1 `1.66%` / `10.94%`
- W6A6 + fixed ADC6, clip=2.0/4.0：top-1 `1.07%` / `16.46%`

解释很直接：ADC6 本身不是完全不可用，因为 dynamic ADC6 仍有信号；但 fixed ADC6 对量程极敏感，一个全局 clip 无法覆盖所有层、tile 和 partial-sum 分布。真实芯片只有 6-bit ADC 时，重点不是继续降到 ADC5，而是把 ADC6 的固定量程、step 和溢出概率作为训练约束。

## 低 GEMM 精度 + 高 ADC 位宽

如果硬件允许 ADC 位宽高于 6 bit，那么更可行的方向是 **低 GEMM 精度 + 高 ADC 位宽**，而不是继续压 ADC。新增 2048 子集、高覆盖 74/74 wrapped sweep 显示：

- W8A8、ADC off：top-1 `58.94%`
- W8A8 + dynamic ADC8/10：`58.35%` / `58.74%`
- W8A8 + fixed ADC8 clip=8：`54.30%`
- W6A6、ADC off：`47.12%`
- W6A6 + dynamic ADC8/10/12：`45.41%` / `46.29%` / `46.53%`
- W6A6 + fixed ADC8 clip=8：`46.92%`
- W6A6 + fixed ADC10 clip=8：`49.56%`
- W6A6 + fixed ADC10 clip=8 + clipaug/distill QAT：`53.91%`
- W6A6 + fixed ADC10 clip=8 + clipaug/distill QAT，完整 ImageNet：`54.678%`
- W4A4 即使配 dynamic ADC8/10/12 或 fixed ADC8/10，top-1 仍约 `0.3%` 到 `0.8%`

这说明两个边界：

1. ADC8/10 已经能把 W8A8 的高覆盖结果拉回接近 ADC-off 上界，fixed ADC8 只要 clip 合理也有可用信号。
2. W6A6 是当前低 GEMM 主线，配 ADC8/10 有训练空间；W4A4 在 74/74 全覆盖 PTQ 下主要受 GEMM 4-bit 本身限制，高 ADC 救不回来。

因此，如果芯片可选更高 ADC 位宽，优先级应改为：

1. **W6A6 + fixed ADC10**：当前最佳低 GEMM 高 ADC 组合，小样本 PTQ `49.56%`，短 QAT `53.91%`，完整 ImageNet validation `54.678%`。
2. **W6A6 + fixed ADC8**：硬件成本低一些，小样本 PTQ `46.92%`，适合作为 ADC10 的面积/功耗对照。
3. **W8A8 + fixed ADC8**：不压 GEMM，但能验证 ADC 校准链路，小样本 PTQ `54.30%`。
4. **W4A4 + 高 ADC**：暂不作为主线，除非后续增加 learned activation clipping、逐组/逐通道量化、outlier split 或更长 QAT。

## 能否更激进

可以。若 ADC 固定只有 6 bit，激进方向应从“降低 ADC 位宽”改成“在固定 ADC6 下压 W/A 位宽并做训练恢复”。若 ADC 可提高到 8/10 bit，当前更推荐 W6A6 + ADC8/10。现有证据支持四个层级：

1. **稳妥 ADC6 主线：W8A8 + fixed ADC6**

   先不要急着把 W/A 降到 6/6。应先用 W8A8 保持 GEMM 量化误差较低，只训练/校准 ADC6 量程和非线性误差。dynamic ADC6 的 51.90% 是上界，fixed ADC6 需要 per-layer/tile 量程标定和 QAT 才能接近这个上界。

2. **压缩主线：W6A6 + fixed ADC6**

   低覆盖 protected + distill QAT 的完整 ImageNet top-1 为 `65.38%`，说明 W6A6+ADC6 在敏感层受控时可恢复；但 74/74 全覆盖 PTQ 小样本只有 40.58% dynamic、16.46% fixed clip=4.0。因此 W6A6+ADC6 必须配合 ADC-aware QAT、W-reshape、A-shift/offset 校正和逐层 ADC clip/step 标定。

3. **极限候选：W4A4 + fixed ADC6**

   protected dynamic ADC6 小样本还有 `60.21%`，但 74/74 全覆盖 W4A4+dynamic ADC6 小样本只有 `0.59%`。因此 W4A4 不能作为当前主线，只适合在 W8A8/W6A6+ADC6 恢复后再做极限压缩。

4. **低 GEMM + 高 ADC 候选：W6A6 + fixed ADC8/10**

   若芯片允许 ADC8/10，W6A6+fixed ADC10 clip=8 是当前最好的高覆盖低 GEMM 点。短 QAT 已从 `49.56%` 提到 `53.91%`，完整 ImageNet validation 为 `54.678%`，说明它比 W6A6+ADC6 更适合继续做正式 QAT。

## 方法如何随位宽调整

### W8A8，ADC off

目标是验证非线性/bit-code 建模和高覆盖路径。

- 若允许传输函数校准：用 channel scale + Newton inverse response，可保持 74/74 wrapped 并接近 baseline。
- 若不允许补偿：不能只靠 PTQ；需要在 74/74 wrapped 路径上做 QAT/LoRA/adapter，而不是减少量化层数。

### Low-bit ADCs 统一部署策略

目标是所有 IMC 层都使用同一目标 ADC 位宽 `b_adc`，不靠 mixed-ADC；6-bit 只是其中一个实验工作点。

- 正式评估必须使用 `adc_mode=fixed`，并报告 `adc_clip` 或 `adc_step`；`adc_mode=dynamic` 只报告为上界。
- 先做 per-layer 或 per-operator-family clip 标定，统计每层 partial-sum 的 P99/P99.9/P99.99 和饱和率，选择满足低 clipping 概率的目标 ADC range。
- QAT 时保持目标 `b_adc` 不变，不采样相邻 ADC 位宽；可以采样 clip/step 抖动或温度漂移，模拟芯片校准误差。
- 用 W-reshape/kurtosis 正则降低权重长尾，用 activation clipping 或 A-shift/offset 校正压低 partial-sum 动态范围。
- sweep `tile_rows=32/64/128/256`：较小 tile 会降低单次 ADC 输入范围，但增加数字累加和面积/时延开销。

### W6A6，low-bit ADCs

目标是低风险压缩。

- 使用 teacher-KL distillation，不只做硬标签 CE。
- 训练时 ADC 位宽保持为选定目标；若做增强，只扰动该位宽下的 clip/step、gain、offset，而不是切到其他 ADC 位宽。
- 使用 W-reshape 正则降低权重长尾，压低 partial-sum 动态范围。
- 正式评估优先用 fixed ADC，并做 `adc_clip` 或 `adc_step` 校准；dynamic ADC 只保留为上界。

### W6A6，ADC8/10

目标是在降低 GEMM 位宽的同时，用更高 ADC 位宽避免 partial-sum 输出量化成为主瓶颈。

- 首选 fixed ADC10 clip=8，然后做 layerwise clip/step search；ADC8 clip=8 是低成本对照。
- QAT 使用 clean teacher KL，固定 ADC 位宽，不做 ADC bit mixed。
- 训练增强使用 `--adc-clipaug-factors 0.9,1.0,1.1 --adc-clipaug-weight 0.25`，模拟校准漂移。
- 配合 `--w-reshape-weight` 抑制权重长尾，降低 ADC 输入动态范围。
- 当前 QAT 已验证 74/74 wrapped W6A6+fixed ADC10 clip=8 从小样本 PTQ `49.56%` 提到小样本 QAT `53.91%`，完整 ImageNet validation 为 `54.678%`。

### W4A4，ADC6

目标是极限压缩，不能直接拿当前 PTQ 当最终方法。

- 使用 QAT 训练而不是 PTQ，至少 teacher-KL + progressive alpha + BitAug。
- activation 需要 learnable clipping 或 percentile calibration；否则异常激活会浪费 4-bit codebook。
- weight 需要 per-channel 或 group-wise scale，并配合 W-reshape/kurtosis 正则。
- 如果硬件也要求所有层同一 W/A 位宽，则 W4A4 必须推迟到 W6A6+ADC6 已经恢复后；若允许不同 GEMM W/A 位宽但 ADC 仍固定 6 bit，则可以先只对异常 projection 保持更高 W/A。
- 对 LLM 应优先用 LoRA/ADC-LoRA，在同一 wrapped path 上训练，而不是对 raw model 直接施加 ADC6。

## 建议的下一组正式实验

1. 视觉 full validation：
   - DeiT-Tiny W8A8 + fixed ADC6，逐层/逐算子 clip 标定，74/74 wrapped
   - DeiT-Tiny W8A8 + fixed ADC6，ADC-aware teacher-KL QAT，74/74 wrapped
   - DeiT-Tiny W6A6 + fixed ADC6，ADC-aware teacher-KL QAT，74/74 wrapped
   - DeiT-Tiny W6A6 + fixed ADC10 clip=8，clipaug + W-reshape + teacher-KL QAT，74/74 wrapped

2. 高覆盖视觉实验：
   - 74/74 wrapped W8A8 + fixed ADC6, `tile_rows=32/64/128/256`
   - 74/74 wrapped W6A6 + fixed ADC6, `tile_rows=32/64/128/256`
   - 74/74 wrapped W6A6 + fixed ADC8/10, layerwise clip/step search
   - 对每个 tile setting 报告 top-1、饱和率、ADC SQNR 和层漂移

3. LLM 实验：
   - 不报告 raw full-trunk ADC6 作为可用方案；TinyLlama full ADC6 PPL 已到 `16603.01`。
   - ADC6 固定在所有 wrapped Linear 上，先做 hidden/channel/token scale，再做 LoRA/ADC-LoRA。
   - DIMC bit flip 需要按层可靠度建模，不能用全局 p 直接扫到主干。

## 简短结论

当前正式主线仍是 **W8A8、ADC off**。如果芯片只有 **6-bit ADC**，下一条主线是 **W8A8 + fixed ADC6 + 74/74 高覆盖校准/QAT**，恢复后再压到 **W6A6 + fixed ADC6**。如果芯片允许高 ADC 位宽，则当前更有希望的是 **W6A6 + fixed ADC10 clip=8 + clipaug/distill QAT**，已经在完整 ImageNet validation、74/74 wrapped 下达到 `54.678%`。W4A4 即使配 ADC12 也基本不可用，后续不应作为优先路线。
