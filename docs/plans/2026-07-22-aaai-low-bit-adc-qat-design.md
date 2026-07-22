# 面向 Low-Bit ADCs 的全覆盖 IMC-QAT：AAAI 论文设计

## 1. 设计结论

本文应从当前的“竞赛框架功能汇总”收束为一篇方法论文。推荐题目为：

> **Range-Robust QAT for Full-Coverage In-Memory Computing with Low-Bit ADCs**

论文只回答一个中心问题：在所有可映射矩阵算子均经过 IMC 执行图和统一低位 ADC、且推理阶段不使用非线性逆补偿的条件下，如何通过硬件约束的量程配置和尾部鲁棒 QAT 缩小与全精度模型的精度差距。方法不绑定单一阵列：通用主抽象 `generic_tile` 表示多比特模拟 partial sum 后读出，Jia JSSC 数据流 `jia_bpbs` 表示二进制列计算、逐 bit-plane ADC 和数字 BPBS 重构。二者共享训练目标、覆盖率和证据协议，但使用各自真实的 ADC 放置与码本。

“Low-bit ADCs”指方法和理论以 ADC 位宽 `b_adc` 为变量，正式实验覆盖 4--8 bit。6 bit 是现实芯片约束下的重点实验点，不是方法名称或唯一适用条件。每个实验运行中所有可映射层采用相同 ADC 位宽；本文不采用逐层 mixed-ADC，也不通过把敏感 block 留在全精度路径来获得主结果。

## 2. 不可变研究约束

1. **全覆盖优先。** 主结果要求所有 eligible `Linear`、`Conv2d` 和模型中等价矩阵算子均经过量化、所声明硬件实例的完整 ADC execution graph 和数字重构路径。分类头或语言模型输出头若因硬件接口必须留在数字域，应单独报告，且主干 MAC-weighted coverage 必须接近 100%。
2. **统一 ADC 位宽。** 同一运行中所有 IMC 层使用同一个 `b_adc`。4、5、6、7、8 bit 是不同硬件配置的独立运行，不在一次推理内混合。
3. **无非线性逆补偿。** Newton inverse、查表逆函数和任何显式抵消 cubic transfer function 的推理操作不得进入本文方法。它们只可作为诊断 oracle 放入附录。
4. **硬件码本不随 batch 自适应。** 正式结果使用部署前确定的 ADC step/range。按当前 tensor `absmax` 动态设置范围仅作为不可部署的上界诊断。
5. **小数据只用于迭代。** 2,048/8,192 样本实验只用于排错、超参筛选和淘汰无效方案。论文主表必须使用完整训练集完成正式 QAT，并在完整测试集/验证集上汇报。
6. **全精度 baseline 是目标而不是预设结论。** 只有通过预先定义的统计门槛后才能写“near-baseline”或“closes the gap”；否则只能写“reduces the gap”。
7. **模拟精度先于实验规模。** 每种硬件实例必须分别锁定 tile/bit-plane、ADC、随机噪声和覆盖率语义，并通过参考实现验证；不能用 `generic_tile` 结果替代 `jia_bpbs` 结果，反之亦然。

## 3. AAAI 叙事

### 3.1 一句话问题

低位 ADC 的误差不只是分辨率不足，而是粗量化、静态硬件量程与执行图中 ADC 输入分布失配、以及少量饱和尾部共同作用；ADC 输入既可能是通用多比特 tile partial sum，也可能是 BPBS 二进制 population count。这些误差在全覆盖网络中经过数字重构和后续层放大，使普通 W/A QAT 和平均 MSE 校准无法保持全精度性能。

### 3.2 一句话方法

本文先把硬件数据流编译为显式 ADC execution graph，再从该硬件实例允许的离散配置中选择有效量程：通用阵列使用可用的 power-of-two gain/reference 档位，Jia BPBS 实例使用论文支持的 row gating/row partition。随后以“硬件路径相对匹配 clean 路径的超额损失”为对象做 CVaR/tail-risk QAT，从而在不改变 ADC 位宽、不清空敏感层和不使用逆补偿的条件下直接压低硬件长尾误差。

### 3.3 一句话结果模板

结果句只能在正式实验完成后填写：

> Across `[N]` vision and `[M]` language models, our method reduces the full-precision gap under uniform `[4/6/8]`-bit ADCs by `[x--y]`, while retaining `[MAC coverage]` of eligible computation on the IMC path and remaining robust across `[K]` hardware seeds.

不得预先填写“达到 baseline”。

## 4. 创新点及边界

### 4.1 候选核心创新

**基础一：bit-width-parameterized、execution-graph-faithful 的低位 ADC 前向。** 模拟对象是硬件实际送入 ADC 的节点，而不是笼统的层输入或最终层输出。`generic_tile` 中每个多比特 tile partial sum 经过一次 ADC；`jia_bpbs` 中每个输入 bit 周期与权重 bit 列的二进制 population count 分别经过 ADC，再由数字域按二补码符号和基二权重重构。Linear、Conv 和 LLM Linear 共享算子接口，但不强行共享错误的 ADC 放置；原始 ADC code、静态 mismatch、动态 read noise 和 bit/code fault 显式区分。

单独构建仿真器并不足以形成 AAAI 方法创新。该部分的作用是保证后续方法与实验的 construct validity，并提供可复现的统一评测协议。

**创新一：下游敏感度驱动的硬件约束量程配置。** 对固定物理 ADC codebook，在硬件明确支持的离散集合中选择配置 `h_l`。通用实例可使用 power-of-two gain/reference 档位；Jia BPBS 实例使用 row gating/row partition 控制每次二进制累加的有效行数，并承担更多 ADC 转换和数字累加开销。校准目标不使用局部 tensor MSE，而是使用 ADC 节点误差与 clean loss 梯度的投影，近似误差对下游任务损失的影响，同时显式惩罚饱和率和执行开销。该配置不改变 ADC 位宽，也不构成 mixed-precision。

**创新二：针对硬件超额损失的尾部鲁棒 QAT。** 在同一 `b_adc` 下采样量程容差、静态器件状态和动态读噪声，优化平均任务损失、clean-teacher KL 与硬件超额损失的 CVaR。超额损失减去 matched-clean 路径的样本/词元损失，避免把语义上本来就困难的样本误判为硬件异常值。

论文贡献保持“三条”写法时，第三条是由两种不同 ADC execution graph、视觉/LLM 和完整数据实验共同构成的系统性证据，而不是把 CUDA 算子或模拟器本身包装为算法创新。

### 4.2 不能声明为本文创新的内容

以下内容已经由 RAOQ 或更早量化工作提出，只能作为 baseline、组成模块或启发来源：

- A-shift；
- W-reshape/kurtosis regularization；
- 在邻近 ADC 位宽间训练的 BitAug；
- ADC-LoRA 本身；
- 普通 learned clipping、SmoothQuant 式 outlier equalization；
- clean-teacher KL、progressive nonlinearity 和 STE；
- Triton fake-quant kernel 本身；
- AIMC/DIMC 仿真框架本身，除非有测量芯片或独立参考模拟器验证。

LoRA 可以用于降低 LLM QAT 显存，但正式评估前必须把 adapter 合并回权重并重新经过 W/A 量化与 IMC ADC 路径；否则 LoRA 的数字旁路不能计入 IMC coverage。

### 4.3 与 RAOQ 的差异必须写清楚

RAOQ 通过 A-shift/W-reshape 改造输入统计，并通过跨位宽 BitAug 和 ADC-LoRA 适应输出量化。本文不把这些重新包装为贡献。本文的待验证差异是：

1. 训练和部署均保持单一、统一的目标 ADC 位宽；增强发生在相同位宽下的硬件 range/noise state，而不是邻近 ADC 位宽之间。
2. range/configuration 选择由各 ADC 节点误差对下游损失的一阶影响决定，而不是只优化局部 MSE、kurtosis 或全局 clipping。
3. 训练直接控制硬件相对 clean 路径的损失尾部，并把这一目标与分类 margin 和 token NLL 的误差传播分析连接起来。

在投稿前必须继续检索 2024--2026 年 sensitivity-aware range calibration、tail-risk/CVaR quantization 和低位 ADC QAT 工作。若发现同构方法，应降低创新表述或更换中心方法。

## 5. 硬件与数学定义

### 5.1 通用 ADC execution graph

对第 `l` 个矩阵算子，将硬件映射表示为有向图 `G_l=(V_l,E_l)`，其中 `V_l^ADC` 是实际发生模数转换的节点集合。量化后的输入和权重为

\[
\bar{x}_{l}=Q_x(x_l;b_x),\qquad
\bar{W}_{l}=Q_w(W_l;b_w).
\]

每个 ADC 节点 `v` 的模拟值写为

\[
p_{l,v}=H_{l,v}(\bar{x}_l,\bar{W}_l;\xi_s,\xi_d,h_l),
\]

其中 `xi_s` 是映射后保持不变的 static mismatch/fault state，`xi_d` 是每次读取变化的 dynamic state，`h_l` 是该硬件允许的离散量程/分块配置。数字重构算子 `R_l` 将全部 ADC code、tile 累加和 bias 组合为

\[
\hat y_l=R_l\!\left(\{Q_{b_{\rm adc}}(p_{l,v})\}_{v\in V_l^{ADC}};h_l\right)+b_l.
\]

该定义允许不同架构具有不同数量和位置的 ADC 节点，同时保证同一次运行使用统一 `b_adc`。

### 5.2 `generic_tile` 实例

对通用多比特模拟阵列，输入维度按 `M` 行划分为 tile `t`，每个 tile 形成一次多比特模拟 partial sum：

\[
p_{l,t}=H_{l,t}(\bar{x}_{l,t},\bar{W}_{l,t};\xi_s,\xi_d),\qquad
\hat y_l=b_l+\sum_t D_l\!\left(Q_{b_{\rm adc},\Delta_l}(A_lp_{l,t})\right).
\]

只有在该实例中，“每个 tile partial sum 经过一次 ADC”才成立。`A_l` 与 `D_l` 是硬件存在时的线性 gain/reference 与数字反缩放，不是非线性逆补偿。

### 5.3 `jia_bpbs` 实例

Jia 的 AND/BPBS 数据流采用二补码。令输入和权重整数码分别展开为

\[
q_x=\sum_{i=0}^{b_x-1}\gamma_i^x x_i,\qquad
q_w=\sum_{j=0}^{b_w-1}\gamma_j^w w_j,
\]

其中普通 bit 的 `gamma=2^i`，MSB 的 `gamma=-2^{b-1}`，且 `x_i,w_j` 为二值。对 row tile `t`，每个输入 bit 周期和权重 bit 列产生 population count

\[
c_{tij}=\sum_{k\in t}x_{k,i}w_{k,j}\in[0,N_t].
\]

该 count 独立经过无符号 ADC，随后由 BPBS SIMD 做 gain/offset 校准、符号处理和基二加权：

\[
\hat y=s_xs_w\sum_{t,i,j}\gamma_i^x\gamma_j^w
D_{tij}\!\left(Q^{\rm u}_{b_{\rm adc}}(c_{tij})\right)+b.
\]

因此一次逻辑 tile 输出包含 `b_x b_w` 个 ADC 节点，不能用一次多比特点积量化替代。当前实现以 AND/two's-complement 为主；XNOR 的非标准符号表示只有在独立参考测试完成后才加入。

ADC transfer 在 code domain 中进一步分解为静态与动态项：

\[
u_{tij}^{\rm pre}=g_{tj}u_{tij}^{\rm ideal}+o_{tj}
+f_{tj}^{\rm INL}(u_{tij}^{\rm ideal})+n_{tij},
\]

其中 gain、offset 和 endpoint-corrected residual INL 在映射后固定，`n_tij` 是逐读取更新的 LSB-referenced noise。实现使用按层稳定哈希派生的独立随机流；static state 跨 batch 缓存，dynamic state 每次 forward 推进。Jia 的 0.68-LSB 数据只用于 measured-scale noise simulation；合成 residual-INL 参数始终标为 stress test，而非实测 transfer curve。

### 5.4 架构相关 ADC 码本

`generic_tile` 默认使用有符号 two's-complement 读出：

\[
q_{\min}=-2^{b-1},\quad q_{\max}=2^{b-1}-1,\quad
Q_{b,\Delta}(p)=\Delta\,\mathrm{clip}(\mathrm{round}(p/\Delta),q_{\min},q_{\max}).
\]

`jia_bpbs` 的原始列 ADC code 是无符号的：

\[
u=\mathrm{clip}\!\left(\mathrm{round}\!\left(c\frac{2^b-1}{N_{\rm FS}}\right),0,2^b-1\right),\qquad
\hat c=u\frac{N_{\rm FS}}{2^b-1}.
\]

更一般地，若每个 tile 的 active rows 不超过 `N_FS`，且 `(2^b-1)/N_FS` 为正整数，则每个二进制 count 可被精确表示；`N_FS=2^b-1` 是最直接的充分条件。该结论只消除理想码本的 rounding/clipping，不消除 gain、offset、INL 和 read noise。原始 code、校准后有符号值和最终 BPBS 输出必须分别记录，不能共用一个“symmetric ADC”标签。

### 5.5 硬件约束量程配置

统一写成从有限集合 `h_l in H_l` 中选择配置。对支持可编程 reference/gain 的通用阵列，可令 `A_l=2^{k_l}`、`D_l=2^{-k_l}`；有效步长变细必然伴随更高饱和风险。若芯片不支持该旋钮，就不能报告该结果为可部署。

Jia BPBS 不默认假设逐层模拟 gain。其论文明确支持 row gating/输入维度分块，因此 `h_l` 选择 `N_FS` 或 row partition：更少 active rows 提高 count-level 分辨率，但增加 ADC 转换、数字累加、延迟和能耗。实验必须同时报告精度和转换次数/MAC，不能把无限分块当作免费精度恢复。

### 5.6 下游感知校准目标

对候选硬件配置 `h`，记录重构误差 `e_l(h)=hat_y_l(h)-y_l_clean` 和 clean teacher/task loss 对层输出的梯度 `g_l`。用

\[
S_l(h)=\mathbb{E}\left[\|g_l\odot e_l(h)\|_2^2\right]
+\lambda_{\rm sat}\,\rho_l(h)+\lambda_{\rm cost}C_l(h)
\]

选择 `h_l`，其中 `rho_l` 是 ADC code 饱和比例，`C_l` 是转换次数、数字累加次数或配置 metadata 的代理成本。第一项是从一阶损失平方中删除跨坐标项得到的 diagonal-Fisher 代理；它避免坐标间相消，但不是完整任务损失变化的等式。候选集合、校准样本数和配置共享粒度必须作为硬件成本消融报告。

## 6. 尾部鲁棒 QAT

### 6.1 Matched-clean 与硬件路径

同一组可训练参数执行两个前向：

- `clean-q`：保持相同 W/A quantization 和覆盖率，但关闭 ADC 误差及 AIMC 非理想；
- `hardware`：打开目标 ADC 位宽、静态状态和动态噪声。

这样定义能把普通低位 W/A 误差与 ADC/器件引入的额外误差分开。全精度 teacher 只提供软标签和最终 baseline，不作为推理旁路。

### 6.2 超额损失与 CVaR

对样本或语言模型有效 token `i`、硬件状态 `h`，定义

\[
d_{i,h}=\ell(f_{\rm hw}(x_i;h),y_i)-
\ell(f_{\rm clean-q}(x_i),y_i).
\]

训练目标为

\[
\mathcal L=
\mathbb E_{i,h}[\ell_{\rm task}^{\rm hw}]
+\lambda_{\rm KD}\mathbb E_{i,h}[\mathrm{KL}(p_i^T\|p_{i,h}^{\rm hw})]
+\beta\,\mathrm{CVaR}_{\tau}(d),
\]

其中可微 CVaR 使用

\[
\mathrm{CVaR}_{\tau}(d)=
\min_\eta\left[\eta+\frac{1}{1-\tau}
\mathbb E(d-\eta)_+\right].
\]

每次训练只使用目标 `b_adc`，不采样其他 ADC 位宽。可以采样的状态包括 ADC reference 容差、gain/offset mismatch、read noise、cubic strength 小范围漂移和 bit/code fault realization。static state 必须跨 batch 保持，dynamic state 才能逐 forward 更新。

### 6.3 LLM 异常值处理

LLM 中需要区分两种“异常值”：

1. 自然困难 token/chunk，它们在 clean 模型中也有高 NLL；
2. 因 ADC-node clipping/rounding 或非理想传播新增的硬件异常值。

CVaR 只作用于 `d_i,h`，避免优化目标被第一类异常值主导。range calibration 另外记录每层 ADC 输入的 P99/P99.9/P99.99、饱和率和 code utilization；BPBS 还应按 bit-plane 报告。SmoothQuant、OmniQuant、QuaRot 等作为 outlier baseline；若使用它们初始化本文方法，必须在消融中单列，不能吸收到本文创新中。

正式 PPL 由所有有效 token 的总 NLL 计算：

\[
\mathrm{PPL}=\exp\left(\frac{\sum_i \mathrm{NLL}_i}{N_{\rm token}}\right).
\]

trimmed PPL、finite-only PPL 和 IQR outlier count 只能用于诊断，不得替代 raw PPL。出现任意非有限 chunk 时该运行标记为 diverged。

## 7. 理论论证链

理论部分的目标是证明训练目标与误差来源一致，而不是“理论证明一定达到 baseline”。正文给出以下命题，完整证明放附录。

### 7.1 Cubic 非线性界

令 `z=x/s` 且 `|z|<=1`，则

\[
\phi_\alpha(x)-x=\alpha s(z^3-z),\qquad
|\phi_\alpha(x)-x|\le \frac{2|\alpha|s}{3\sqrt 3}.
\]

这给出连续非理想的确定性单点上界。

### 7.2 通用 ADC 误差分解

对未饱和 partial sum，round-to-nearest 满足 `|e_adc|<=Delta/2`。对一般输入，误差可写为量化项与正/负 clipping excess：

\[
|Q_{b,\Delta}(p)-p|\le
\frac{\Delta}{2}
+(p-R_+)_+
+(-R_- - p)_+.
\]

该式直接展示位宽、量化步长和饱和尾部之间的权衡。所有结论均写成 `b` 的函数，不绑定某个单一 ADC 位宽。

### 7.3 BPBS 逐 plane 误差分解

令 count ADC 的误差为 `epsilon_tij=hat_c_tij-c_tij`，则 BPBS 重构误差为

\[
e_{\rm BPBS}=s_xs_w\sum_{t,i,j}\gamma_i^x\gamma_j^w\epsilon_{tij}.
\]

因此

\[
|e_{\rm BPBS}|\le |s_xs_w|\sum_{t,i,j}|\gamma_i^x\gamma_j^w|
\left(\frac{\Delta_t}{2}+c_{tij}^{\rm clip}+a_{tij}\right).
\]

该式显示高有效位 plane 的 ADC code 误差会被指数权重放大，也严格说明“先做完整多比特点积、再量化一次”与 BPBS 不等价。row partition 通过减小 `Delta_t=N_FS/(2^b-1)` 改善分辨率，但 tile 数和 ADC 转换数同步增加。

在进一步假设各 ADC 节点的 code-domain read noise 独立、零均值且方差为 `sigma_code^2` 时，`b` 位二补码重构系数的平方和有闭式

\[
S_b=\sum_i(\gamma_i)^2=\frac{4^b-1}{3}.
\]

因此 BPBS 输出读噪声方差为

\[
\operatorname{Var}(e_{\rm read})=(s_xs_w)^2\sigma_{\rm code}^2
S_{b_x}S_{b_w}\sum_t\Delta_t^2.
\]

若总行数 `K` 被均匀分成 `T` 个 tile，且 `N_FS=K/T`，则方差与 `K^2/[T(2^{b_adc}-1)^2]` 成正比，而转换次数为 `T b_x b_w`。所以 row partition 在独立噪声模型下把方差按约 `1/T` 降低，但以线性增加 ADC 转换为代价。该推导也说明 count-level SQNR 不能直接替代最终 MVM SQNR，因为重构会乘上 `S_bx S_bw`。当前 W8A8 CUDA 合成 sweep 覆盖 ADC4/6/8、四种 row partition 和五个 hardware seed；read-noise-only 的 integer-MVM ADC SQNR与该近似最大相差 0.743 dB。该结果是算子级 simulation validation，不是模型精度或芯片实测结论。

### 7.4 Tile 数字累加界

若一层包含 `T_l` 个 tile，则

\[
\|e_l\|\le \sum_{t=1}^{T_l}
\left(\frac{\Delta_l}{2}+c_{l,t}^{+}+c_{l,t}^{-}+a_{l,t}\right),
\]

其中 `c+/-` 是两侧 clipping excess，`a` 汇总连续非理想和 bit/code fault 的误差界或高概率界。该式说明对整层数字和再做一次 ADC 会改变硬件语义；它可能高估或低估误差，方向取决于各 tile/plane 的符号、相关性和饱和状态。

### 7.5 下游传播与分类 margin

一阶近似下，logit 误差为

\[
\delta z\approx\sum_l J_{>l}e_l.
\]

因而校准 `g_l^T e_l` 或 `J_{>l}e_l` 比最小化 `||e_l||^2` 更贴近任务损失。如果 clean 预测的 top-1 margin `m(x)` 满足

\[
m(x)>2\|\delta z(x)\|_\infty,
\]

硬件路径保持同一分类结果。

### 7.6 Token NLL 与 PPL

交叉熵对 logits 的梯度 `softmax(z)-onehot(y)` 的一范数不超过 2，因此

\[
|\ell(z+\delta z,y)-\ell(z,y)|\le 2\|\delta z\|_\infty.
\]

控制硬件超额 NLL 的上尾即可限制少数 token 对平均 NLL 及指数化 PPL 的放大。该结论说明 CVaR 目标为何与 LLM PPL 异常值有关，但不等价于给出固定的 PPL 数值保证。

### 7.7 CVaR 解释

`CVaR_tau(d)` 是最差 `1-tau` 比例硬件超额损失的均值上界。与只最小化期望损失相比，它直接惩罚由 clipping、稀有激活或不利硬件状态产生的尾部。理论部分应同时说明：CVaR 改善需要以平均精度、校准误差和训练稳定性实验验证，不能仅凭风险度量定义宣称有效。

## 8. 仿真正确性门槛

在任何正式训练前完成以下修正和验证：

1. 删除 Linear wrapper 对 tile 数字累加结果的第二次 ADC。
2. 为 Conv 提供真正的 input-channel/tile-row 分块 partial-sum ADC，而不是对完整卷积输出做一次 ADC。
3. LLM `Linear` 必须对矩阵乘 partial sum 做 ADC；现有 `apply_input()` 路径不能用于正式 ADC 结论。
4. bias 只在数字 tile accumulation 后加入，不经过 ADC。
5. static mismatch/fault state 与 dynamic read noise 使用不同生命周期和随机流；不同层不能因为相同 seed 获得相同噪声样本。该项现已由 per-layer stable stream、重建 replay 和跨 forward advance 测试覆盖。
6. DIMC QAT 训练路径也必须真正注入 bit/code fault，而不是只在 eval 分支执行 bit-serial 模拟。
7. 添加小矩阵 bit-true/reference tests，覆盖单 tile、多 tile、饱和、非饱和、bias、Conv lowering、不同位宽及 CPU/CUDA 一致性。
8. `jia_bpbs` 必须额外验证二补码 bit-plane 可逆、无符号 count ADC、逐 plane 转换、整数 BPBS shift-add、row partition、参考循环/向量化 CUDA 数值一致性；Jia 论文的 `N=255, ADC=8-bit` 精确 count 条件应可复现。
9. 与 RAOQ 方程复现至少一个公开设置；通用路径与 AIHWKit/CrossSim 交叉验证，BPBS 路径与 Jia 芯片 SQNR/transfer-curve 趋势交叉验证。无法获得原始测量数据时明确标为 trend validation。
10. 输出每层/每 plane 的 ADC saturation、code histogram/utilization、partial-sum 或 count SQNR/NMSE，防止只看 end metric 掩盖模型错误。当前 observer 已位于 generic tile partial sum 与 BPBS plane-count 转换点；正式模型运行仍需生成完整逐层产物。

只有上述门槛通过，旧 ADC 结果才能被标为 legacy diagnostic，新结果才能进入论文表格。

## 9. 实验设计

### 9.1 阶段划分

**阶段 A：算子与模型诊断。** 使用合成矩阵和 256--2,048 个样本分别验证 `generic_tile` 与 `jia_bpbs` 的数值正确性、配置搜索和梯度。CUDA 基准必须先通过 reference parity；该阶段不产生论文主结果。

**阶段 B：小数据方法筛选。** ImageNet train 使用固定且记录 hash 的 2,048 样本子集，validation 使用独立的 2,048 样本子集；LLM 使用最多 32k--128k token。只用一个训练 seed，淘汰不能明显优于 naive ADC 和 local-MSE range calibration 的方案。

**阶段 C：中等规模确认。** 使用 50k ImageNet train 子集与完整 50k validation，确认训练稳定性、超参和 ADC 位宽趋势。禁止使用 validation 标签选择每层 range；range 只由 train/calibration split 产生。

**阶段 D：正式完整实验。** 视觉 QAT 使用完整 ImageNet-1k train，最终评估完整 50k validation。LLM adapter/QAT 使用预先声明的完整训练语料 split，最终用完整 WikiText-2 test 的标准 sliding-window 协议。主模型运行 3 个训练 seed；含随机硬件噪声时每个 checkpoint 至少评估 5 个独立 hardware seed，并报告均值、标准差和最差值。

### 9.2 模型集合

视觉主模型：

- DeiT-Tiny：快速主开发模型；
- ResNet-50：CNN 架构对照；
- DeiT-Small：同家族规模迁移；
- Swin-Tiny：层次化 Transformer 对照。

DeiT-Base 可放附录，不能替代 ResNet/Swin 的架构多样性。

LLM 主模型优先使用本地 base 模型：

- TinyLlama-1.1B；
- Mistral-7B-v0.1 或 Llama-2-7B；
- 另一个不同家族的 2--3B 模型，前提是 clean PPL protocol 正常。

Qwen2.5-3B-Instruct 和 Gemma-2B 的现有结果可保留在附录诊断，但 instruction 模型与异常 clean PPL 不应在协议修正前承担 headline claim。

### 9.3 量化与硬件矩阵

主矩阵：

- W/A：W8A8 为主，用于隔离 ADC 问题；W6A6 为更激进次主结果；W4A4 仅做失败边界。
- ADC：主表 4、6、8 bit；趋势图补充 5、7 bit。
- Hardware instance：`generic_tile` 是通用主结果；`jia_bpbs` 是独立硬件数据流 case study，结果不得混表冒充同一噪声模型。
- Generic tile rows：主设置 128；消融 32、64、256。
- Jia BPBS rows：复现实测架构时使用 1152-row CIMA/8-bit ADC 及论文支持的配置；low-bit ADCs 反事实实验使用 row gating/partition sweep，并记录 `N_FS`、tile 数和每逻辑输出的 `b_x b_w T` 次 ADC 转换。
- AIMC nonlinearity：ADC-only、cubic-only、ADC+cubic 三组；主联合设置由芯片/赛题参数确定并预先固定。
- ADC range：single-global、operator-family、per-layer、允许时的 tile-group 四档，分别报告硬件 metadata 开销。
- Coverage：同一运行内 ADC 位宽统一，所有 eligible 主干矩阵层进入 IMC 路径。

ADC4 很可能是性能边界。论文不承诺它达到全精度；它用于证明方法随位宽的趋势以及识别不可恢复区间。

Jia 2022 原型的物理 ADC 是 8-bit。4--7 bit 结果应写为 “counterfactual low-bit ADC configurations on the Jia-style BPBS dataflow”，不能写成该流片的实测工作点。Jia 的 measured noise/INL 只用于 8-bit transfer-function/SQNR sanity check；人为扩大后的非理想参数属于 stress test。

### 9.4 Baselines

1. FP32/BF16 clean baseline。
2. 相同 W/A 位宽、ADC off 的 clean-q baseline。
3. Naive low-bit ADC：固定全局 range，无 QAT。
4. Local-MSE/P99 range calibration。
5. 普通硬件感知 QAT：CE + teacher KL，无 tail term。
6. Progressive QAT/clip augmentation。
7. RAOQ：A-shift、W-reshape、BitAug；LLM 另加 ADC-LoRA。应按论文训练预算复现，或明确写成 component reproduction。
8. LLM outlier baselines：SmoothQuant，资源允许时加 OmniQuant/QuaRot。
9. 本文 range calibration only。
10. 本文 tail QAT only。
11. 本文完整方法。

Dynamic-range ADC、inverse compensation 和 clean-block protection只作为 oracle/diagnostic，不与可部署方法混在主排名中。

### 9.5 Ablations

- local MSE 对比 gradient-projected sensitivity；
- mean loss 对比 raw-loss CVaR 和 hardware-excess CVaR；
- `tau`、`beta` 和每 batch hardware states 数 `K`；
- power-of-two range 对比自由浮点 range；
- static/dynamic noise 分离；
- single-global/per-layer/tile-group range；
- ADC-only/cubic-only/joint nonideality；
- W8A8/W6A6；
- tile rows；
- generic/BPBS execution graph；
- BPBS row partition 与 ADC-conversion overhead；
- BPBS quantization-only、0.68-LSB read-noise 和 residual-INL stress；
- 是否加入 RAOQ W-reshape/A-shift 初始化；
- LLM adapter 合并前后数值一致性与 coverage。

### 9.6 指标

任务指标：ImageNet top-1/top-5、cross-entropy；LLM raw PPL 和平均 token NLL。

baseline gap：视觉报告绝对百分点差；LLM 同时报 PPL ratio 与 NLL delta。不能用不同模型的绝对 PPL 横向比较方法好坏。

硬件指标：ADC saturation ratio、code utilization、ADC-node SQNR/NMSE、每层 P99/P99.9/P99.99、hardware-seed mean/std/worst；BPBS 额外报告 per-plane 指标和 ADC conversions/MAC。

覆盖率：module count、parameter count、MAC-weighted 三种 coverage。主张“full coverage”以 eligible MAC-weighted coverage 和逐层清单为准，不能只使用 `74/74` 模块数。

效率：QAT images/s 或 tokens/s、峰值显存、额外 forward 数、校准时间；算子 microbenchmark 与端到端 speedup 分开报告。现有 7.28x 只能描述特定 fake-quant kernel/shape；BPBS reference/vectorized CUDA 加速也只能描述通过 parity 的具体形状，二者都不能写成 QAT 端到端加速。

### 9.7 统计协议与主张门槛

- 主模型 3 个训练 seed；硬件随机性至少 5 个 seed。
- 表格报告 mean ± std，并给出 clean baseline gap 的 95% bootstrap CI 或 seed CI。
- 所有超参由 train/calibration split 选择，full validation/test 只在锁定配置后运行。
- 失败、NaN 和被淘汰的正式运行保留在汇总中，防止选择性报告。

建议预注册的 headline gate：

- W8A8 + ADC6/ADC8 在至少两个视觉架构上距离 FP top-1 不超过 0.5 个百分点，且最差 hardware seed 不超过 1.0 个百分点，才能写“near-baseline”。
- W6A6 为次主目标，建议门槛为 1--2 个百分点；达不到时如实报告 trade-off。
- LLM 以相同训练后合并权重、解除量化 wrapper 的 matched adapted-FP control 为参照，要求 `Delta NLL <= 0.02` 或 PPL ratio `<=1.02`，并要求主干 eligible MAC coverage 接近 100%。未适配原始 FP 基模仍单独报告，但不能把下游适配收益误记为硬件收益。
- ADC4 可作为 failure boundary，不纳入“所有 low-bit ADCs 都达到 baseline”的泛化主张。

## 10. 论文结构与页数预算

按 AAAI 7 个技术页组织，参考文献与 reproducibility checklist 另计时遵循当届官方模板。

### Abstract（约 150--180 词）

只写问题、方法、严格部署约束、完整数据集主要数字和意义。不罗列框架文件、CUDA 功能或所有噪声类型。

### 1. Introduction（约 1.0 页）

第一段说明 low-bit ADCs 的能效动机和 full-coverage 精度问题。第二段指出关键困难是固定硬件码本与架构相关 ADC 输入长尾失配，且错误会经数字重构和后续层传播。第三段说明 RAOQ 等工作的能力与本文缺口。第四段给出本文方法和三条贡献。引言不使用现有“赛题任务一/二/三”叙事。

### 2. Related Work（约 0.6 页）

按三组假设比较：IMC simulation/hardware modeling、ADC/output-quantization-aware training、LLM low-bit/outlier handling。每段结尾明确本文与该组工作的差异。引用需扩展至 AIHWKit、CrossSim、MemTorch、DNN+NeuroSim、RAOQ、SmoothQuant、OmniQuant、QuaRot/SpinQuant 及近期低位 ADC 工作。

### 3. Problem Setup and Observation（约 0.8 页）

定义 ADC execution graph、统一 ADC 位宽、架构相关固定码本、coverage 和 no-compensation 条件。正文用 `generic_tile` 给出紧凑数学定义，将 `jia_bpbs` 作为具体实例和外部有效性检查。用一张观察图展示 dynamic ADC 的乐观性、全局固定 range 的 collapse、以及误差由 rounding 与 clipping tail 构成。该观察必须由修正后的模拟器重新生成。

### 4. Method（约 2.0 页）

依次介绍 execution-graph-faithful forward、downstream-aware hardware-configuration search、hardware-excess CVaR QAT。power-of-two range 与 BPBS row partition 是同一配置接口下的两个硬件实现，不在主方法中假设所有芯片都支持相同旋钮。方法图应把 FP/clean-q/hardware 三条训练路径和单一部署路径画清楚。

### 5. Analysis（约 0.8 页）

给出 cubic bound、ADC rounding/clipping decomposition、tile accumulation、Jacobian propagation、classification margin 与 token NLL bound。正文只保留关键命题，证明放附录。

### 6. Experiments（约 1.6 页）

先说明协议和完整数据，再给主结果、ablation、robustness/generalization 和 efficiency。LLM 结果若尚未达到稳定协议，可缩为一个表或附录，不能挤压视觉主证据。

### 7. Limitations and Conclusion（约 0.2 页）

明确 simulator-to-silicon gap、不同硬件配置旋钮的合同、极低 ADC 位宽边界和未建模电路效应。结论只重复由主表支持的最窄结论。

## 11. 图表计划

1. **Figure 1：方法总图。** 左侧给通用 ADC execution graph，插图并列一个 `generic_tile` 节点和一个 BPBS bit-plane 节点；上方展示硬件约束配置搜索，下方展示 clean-q/hardware-excess CVaR QAT。
2. **Figure 2：核心观察。** 每个 ADC 位宽下 rounding error、clipping error、saturation 与 accuracy/PPL gap 的关系；dynamic ADC 仅作 oracle 虚线。
3. **Figure 3：尾部效果。** baseline 与本文方法的 per-sample/per-token hardware-excess loss CCDF 或 quantile curve，并展示多个 hardware seeds。
4. **Table 1：完整数据主结果。** 模型、W/A、统一 ADC 位宽、方法、三类 coverage、saturation、task metric、FP gap。
5. **Table 2：方法消融。** range、tail、两者组合及 RAOQ components。
6. **Table 3：跨模型、跨 tile 和噪声漂移鲁棒性。**
7. **Table 4：Jia BPBS case study。** 8-bit sanity check、low-bit ADCs 反事实配置、row partition、ADC 转换开销、reference/CUDA parity 与端到端指标。
8. **Appendix tables：** DIMC、inverse oracle、protected-layer diagnostic、旧 legacy runs、额外模型和完整训练配置。

AAAI 论文不需要期刊式 graphical abstract。方法总图承担第一页视觉入口；不使用装饰性图片。

## 12. 写作与主张规则

1. 全文使用英文成稿；本设计文档保留中文便于项目协作。
2. 每段遵循“claim -> evidence/mechanism -> implication”的顺序，不堆叠功能列表。
3. 使用 `low-bit ADCs`、`uniform ADC precision per run`、`hardware-static codebook` 和 `full eligible-layer coverage` 等精确定义。
4. `full precision`、`clean-q`、`ADC off`、`dynamic ADC oracle` 必须区分。
5. “有效”需要同时有主任务结果、误差机制指标和 ablation；单一 top-1/PPL 下降不足以证明机制。
6. “硬件可信”只表示满足声明的抽象硬件合同，不等于已在流片上验证；只有 Jia 8-bit 测量趋势对齐部分可称为 measurement-grounded，low-bit ADCs 仍是反事实配置。
7. 不报告未经电路模型支撑的 TOPS/W、面积或能耗结论。
8. 不把小样本 validation 数字写成正式结果，也不把 protected/compensated 结果改名为 full-coverage no-compensation。
9. 对结果使用比例恰当的动词：`reduces`、`approaches`、`matches within CI`；避免 `solves`、`eliminates`、`proves`。

## 13. 失败条件与叙事降级

若修正模拟后方法无法在 W8A8 + ADC6/8 达到预设门槛，论文题目继续保留 “Range-Robust”，但摘要与贡献改为 “reducing the accuracy gap”，并把最强价值转为：精确识别 low-bit ADC 全覆盖部署的 rounding/clipping 边界，给出统一评测和能稳定改善尾部的训练方法。

若 sensitivity-aware range 与 local-MSE calibration 无显著差异，则不能作为核心创新；应优先检查硬件 range 自由度、梯度估计方差和模拟正确性，再决定是否改用端到端 discrete range search。

若 CVaR 只改善 worst-case 而显著损害平均精度，应报告 Pareto curve，不选择单个有利点。若 LLM 训练预算不足，LLM 降为迁移实验，不与视觉任务并列宣称通用性。

若无法获得芯片测量或外部模拟器交叉验证，论文不得把框架本身列为主要贡献，只把它作为方法评测工具。

## 14. 完成标准

论文设计只有在以下证据同时存在时才算落实：

- `generic_tile` 与 `jia_bpbs` 的 Linear/Conv/LLM forward reference tests 全部通过；
- BPBS 二补码、无符号 ADC code、逐 plane 数字重构以及 CUDA/reference parity 有独立证据；
- 主实验配置中无 double ADC、无 dynamic range、无 inverse compensation、无 mixed ADC、无 clean-block bypass；
- 完整 ImageNet train/validation 和完整 LLM test 运行可由 manifest 与 metrics 证明；
- 主模型、baseline、ablation、多个 ADC 位宽和多个 seed 均有结果；
- module/parameter/MAC coverage 均达到声明值；
- 论文中的每个数字能追溯到唯一 run/config/checkpoint；
- 每条贡献都有至少一个直接 baseline 和一个机制 ablation；
- 所有表格显式标注 hardware instance，且 generic 与 BPBS 结果不交叉代用；
- 摘要、引言和结论中的主张通过 claim-evidence audit，且不超过实验支持范围。
