const pptxgen = require("pptxgenjs");
const fs = require("fs");
const path = require("path");

const pptx = new pptxgen();
pptx.layout = "LAYOUT_16x9";
pptx.author = "IMC Challenge";
pptx.subject = "Compute-in-memory non-ideality modeling";
pptx.title = "IMC Non-ideality Modeling and Robust Inference";
pptx.company = "IMC Challenge";
pptx.lang = "zh-CN";
pptx.theme = {
  headFontFace: "Aptos Display",
  bodyFontFace: "Aptos",
  lang: "zh-CN",
};

const C = {
  charcoal: "263238",
  ink: "1F2933",
  teal: "00897B",
  mint: "B2DFDB",
  coral: "EF6C5B",
  amber: "F6B44B",
  paper: "F7F8F5",
  white: "FFFFFF",
  gray: "64706D",
  light: "E6ECE8",
};

function addTitle(slide, title, subtitle) {
  slide.addText(title, { x: 0.55, y: 0.35, w: 8.9, h: 0.5, fontSize: 25, bold: true, color: C.ink, margin: 0 });
  if (subtitle) {
    slide.addText(subtitle, { x: 0.58, y: 0.88, w: 8.2, h: 0.24, fontSize: 8.8, color: C.gray, margin: 0 });
  }
}

function footer(slide, idx) {
  slide.addText(`IMC Challenge · ${idx}`, { x: 8.75, y: 5.28, w: 0.75, h: 0.14, fontSize: 6.5, color: "8A9692", align: "right", margin: 0 });
}

function rect(slide, x, y, w, h, fill, line = fill) {
  slide.addShape(pptx.ShapeType.rect, { x, y, w, h, fill: { color: fill }, line: { color: line, transparency: 100 } });
}

function label(slide, text, x, y, w, h, opts = {}) {
  slide.addText(text, {
    x, y, w, h,
    fontFace: opts.fontFace || "Aptos",
    fontSize: opts.fontSize || 12,
    bold: !!opts.bold,
    color: opts.color || C.ink,
    align: opts.align || "left",
    valign: opts.valign || "mid",
    margin: opts.margin === undefined ? 0.04 : opts.margin,
    fit: "shrink",
  });
}

function pill(slide, text, x, y, w, color) {
  slide.addShape(pptx.ShapeType.roundRect, { x, y, w, h: 0.34, rectRadius: 0.06, fill: { color }, line: { color, transparency: 100 } });
  label(slide, text, x + 0.06, y + 0.055, w - 0.12, 0.18, { fontSize: 8.5, color: C.white, bold: true, align: "center" });
}

function metric(slide, value, caption, x, y, color, captionColor = C.gray) {
  label(slide, value, x, y, 1.65, 0.48, { fontSize: 26, bold: true, color, align: "center" });
  label(slide, caption, x, y + 0.54, 1.65, 0.28, { fontSize: 7.8, color: captionColor, align: "center" });
}

// Slide 1
{
  const slide = pptx.addSlide();
  slide.background = { color: C.charcoal };
  for (let i = 0; i < 12; i++) {
    rect(slide, 0.55 + i * 0.26, 4.55 - (i % 4) * 0.18, 0.16, 0.16, i % 3 === 0 ? C.teal : "405057");
  }
  slide.addShape(pptx.ShapeType.line, { x: 0.55, y: 4.72, w: 3.0, h: -0.4, line: { color: C.mint, width: 2 } });
  label(slide, "存算一体非理想误差建模与推理鲁棒优化", 0.65, 1.05, 7.9, 0.8, { fontSize: 28, bold: true, color: C.white, margin: 0 });
  label(slide, "AIMC 噪声 + DIMC 比特级建模 · CUDA 张量化仿真 · 可追溯实验报告", 0.68, 1.92, 7.8, 0.34, { fontSize: 13, color: C.mint, margin: 0 });
  metric(slide, "2", "存算后端", 0.72, 3.0, C.mint, "D8E5E1");
  metric(slide, "39", "单元测试", 2.55, 3.0, C.amber, "D8E5E1");
  metric(slide, "50k", "完整验证集", 4.38, 3.0, C.coral, "D8E5E1");
  metric(slide, "7.28x", "Triton算子加速", 6.22, 3.0, C.white, "D8E5E1");
}

// Slide 2
{
  const slide = pptx.addSlide();
  slide.background = { color: C.paper };
  addTitle(slide, "赛题拆解：两类存算、三项任务", "目标不是只跑一个 cubic 函数，而是建立可扩展的硬件非理想仿真口径");
  rect(slide, 0.65, 1.35, 4.1, 3.35, C.white);
  rect(slide, 5.15, 1.35, 4.1, 3.35, C.white);
  pill(slide, "AIMC 模拟存算", 0.9, 1.62, 1.55, C.teal);
  pill(slide, "DIMC 数字存算", 5.4, 1.62, 1.55, C.coral);
  label(slide, "输入相关三次非线性\n增益/偏移/漂移与读噪声\nADC 量化与输出分布漂移", 0.95, 2.16, 3.1, 1.05, { fontSize: 13, color: C.ink });
  label(slide, "激活量化码\nbit flip / stuck-at\nbit-slice 级错误传播", 5.45, 2.16, 3.1, 1.05, { fontSize: 13, color: C.ink });
  label(slide, "任务 1：敏感性分析\n任务 2：非线性感知训练\n任务 3：鲁棒增强设计", 2.25, 4.0, 5.5, 0.6, { fontSize: 14, bold: true, color: C.teal, align: "center" });
  footer(slide, 2);
}

// Slide 3
{
  const slide = pptx.addSlide();
  slide.background = { color: C.paper };
  addTitle(slide, "框架结构：模型包装 + 双后端 + 追溯落盘", "在 PyTorch 模型中只包装矩阵算子输入，权重和模块 API 保持原样");
  const xs = [0.65, 2.8, 4.95, 7.1];
  const titles = ["本地基模", "算子包装", "AIMC/DIMC", "结果追溯"];
  const bodies = ["~/models\nDeiT / Swin\nTinyLlama", "Linear\nConv2d\nConvTranspose2d", "cubic/noise/ADC\nbit-level faults\nCUDA tensors", "config/env\nsample SHA-256\nmetrics/drift"];
  xs.forEach((x, i) => {
    rect(slide, x, 1.45, 1.75, 2.65, i === 2 ? "E0F2EE" : C.white);
    label(slide, titles[i], x + 0.15, 1.72, 1.45, 0.28, { fontSize: 14, bold: true, color: i === 2 ? C.teal : C.ink, align: "center" });
    label(slide, bodies[i], x + 0.22, 2.28, 1.32, 0.92, { fontSize: 11.5, color: C.gray, align: "center" });
    if (i < xs.length - 1) {
      slide.addShape(pptx.ShapeType.chevron, { x: x + 1.86, y: 2.42, w: 0.42, h: 0.38, fill: { color: C.amber }, line: { color: C.amber, transparency: 100 } });
    }
  });
  label(slide, "输出：ImageNet top-k/loss、LLM PPL、逐层均值/方差漂移、MAE/MSE/cosine、累计 MSE", 0.9, 4.65, 8.2, 0.35, { fontSize: 12.5, color: C.ink, bold: true, align: "center" });
  footer(slide, 3);
}

// Slide 4
{
  const slide = pptx.addSlide();
  slide.background = { color: C.paper };
  addTitle(slide, "AIMC 后端：从赛题 cubic 到完整模拟非理想链路", "确定性响应、随机噪声、漂移和 ADC 量化分层建模");
  rect(slide, 0.65, 1.28, 4.2, 3.55, C.white);
  label(slide, "y = s [ alpha (x/s)^3 + (1-alpha)(x/s) ]", 0.95, 1.78, 3.55, 0.45, { fontSize: 15, bold: true, color: C.teal, align: "center" });
  label(slide, "s = max |x|，支持 tensor / channel 校准粒度", 1.05, 2.42, 3.25, 0.28, { fontSize: 10.5, color: C.gray, align: "center" });
  ["gain", "offset", "drift", "read noise", "ADC"].forEach((t, i) => pill(slide, t, 0.95 + i * 0.72, 3.24, 0.62, i === 4 ? C.coral : C.teal));
  rect(slide, 5.2, 1.28, 3.95, 3.55, "263238");
  label(slide, "关键改进", 5.55, 1.65, 3.25, 0.35, { fontSize: 17, bold: true, color: C.white, align: "center" });
  label(slide, "非线性注入在算子输入端\n层漂移与累计误差同步记录\nNewton 逆响应可精确补偿确定性 cubic", 5.62, 2.28, 3.05, 1.05, { fontSize: 13.5, color: C.mint, align: "center" });
  footer(slide, 4);
}

// Slide 5
{
  const slide = pptx.addSlide();
  slide.background = { color: C.paper };
  addTitle(slide, "DIMC 后端：显式比特级扰动", "数字存算不混用模拟噪声，直接在激活量化码 bit slice 上建模");
  const y0 = 1.58;
  label(slide, "activation", 0.72, y0, 1.1, 0.3, { fontSize: 12, bold: true, color: C.ink });
  slide.addShape(pptx.ShapeType.chevron, { x: 1.82, y: y0 - 0.02, w: 0.45, h: 0.34, fill: { color: C.amber }, line: { color: C.amber, transparency: 100 } });
  label(slide, "quantize", 2.35, y0, 0.95, 0.3, { fontSize: 12, bold: true, color: C.ink });
  slide.addShape(pptx.ShapeType.chevron, { x: 3.28, y: y0 - 0.02, w: 0.45, h: 0.34, fill: { color: C.amber }, line: { color: C.amber, transparency: 100 } });
  label(slide, "bit slices", 3.86, y0, 0.95, 0.3, { fontSize: 12, bold: true, color: C.ink });
  slide.addShape(pptx.ShapeType.chevron, { x: 4.82, y: y0 - 0.02, w: 0.45, h: 0.34, fill: { color: C.amber }, line: { color: C.amber, transparency: 100 } });
  label(slide, "faults", 5.42, y0, 0.72, 0.3, { fontSize: 12, bold: true, color: C.coral });
  slide.addShape(pptx.ShapeType.chevron, { x: 6.15, y: y0 - 0.02, w: 0.45, h: 0.34, fill: { color: C.amber }, line: { color: C.amber, transparency: 100 } });
  label(slide, "dequantize", 6.72, y0, 1.0, 0.3, { fontSize: 12, bold: true, color: C.ink });
  for (let b = 0; b < 8; b++) {
    const color = b === 2 || b === 5 ? C.coral : C.teal;
    rect(slide, 1.12 + b * 0.88, 3.1, 0.55, 0.48, color);
    label(slide, `b${b}`, 1.18 + b * 0.88, 3.24, 0.42, 0.12, { fontSize: 8.5, color: C.white, bold: true, align: "center" });
  }
  label(slide, "bit flip / stuck-at 错误在整数码上发生；随后反量化进入原模型算子", 1.0, 4.32, 8.0, 0.35, { fontSize: 13, color: C.gray, align: "center" });
  footer(slide, 5);
}

// Slide 6
{
  const slide = pptx.addSlide();
  slide.background = { color: C.paper };
  addTitle(slide, "鲁棒增强：高 SNR 映射 + Teacher QAT", "最终主方法不使用输入逆补偿，而是借鉴电路映射和硬件感知训练");
  rect(slide, 0.68, 1.32, 4.0, 3.3, C.white);
  rect(slide, 5.0, 1.32, 4.25, 3.3, C.white);
  label(slide, "Jia 电路启发", 1.0, 1.65, 3.35, 0.35, { fontSize: 18, bold: true, color: C.teal, align: "center" });
  label(slide, "高 SNR IMC + ADC/INL 量测\n敏感层映射到高可靠资源\n前 8 个 block 保护", 1.08, 2.24, 3.22, 1.05, { fontSize: 12.8, color: C.ink, align: "center" });
  label(slide, "Zhang 训练启发", 5.32, 1.65, 3.52, 0.35, { fontSize: 18, bold: true, color: C.coral, align: "center" });
  label(slide, "硬件统计模型进训练\nclean-teacher KL 对齐 logits\n后 4 个 block 保持 AIMC", 5.42, 2.24, 3.32, 1.05, { fontSize: 12.8, color: C.ink, align: "center" });
  footer(slide, 6);
}

// Slide 7
{
  const slide = pptx.addSlide();
  slide.background = { color: C.paper };
  addTitle(slide, "完整 ImageNet 结果：多模型恢复到全精度附近", "50,000 张 validation 图像；主方法不使用输入逆补偿");
  slide.addChart(pptx.ChartType.bar, [{
    name: "Top-1",
    labels: ["Tiny", "Small", "Base", "Swin"],
    values: [66.04, 76.78, 80.33, 80.50],
  }], {
    x: 0.65, y: 1.32, w: 5.4, h: 3.25,
    barDir: "col",
    chartColors: [C.teal],
    showLegend: false,
    showValue: true,
    valAxisMaxVal: 100,
    valAxisMinVal: 0,
    valGridLine: { color: C.light, size: 0.5 },
    catAxisLabelColor: C.gray,
    valAxisLabelColor: C.gray,
  });
  rect(slide, 6.45, 1.45, 2.85, 2.95, C.white);
  metric(slide, "≤0.48", "四模型最大 baseline 差距", 6.72, 1.78, C.teal);
  metric(slide, "+8.24", "Tiny 相对裸 PTQ top-1", 6.72, 2.78, C.coral);
  metric(slide, "4", "完整 ImageNet 模型数", 6.72, 3.58, C.gray);
  label(slide, "Clean / raw PTQ / protected：Tiny 66.52/57.80/66.04，Small 77.14/70.58/76.78，Base 80.20/76.38/80.33，Swin 80.61/77.21/80.50。", 0.78, 4.82, 8.45, 0.25, { fontSize: 8.2, color: C.gray, align: "center" });
  footer(slide, 7);
}

// Slide 8
{
  const slide = pptx.addSlide();
  slide.background = { color: C.charcoal };
  label(slide, "交付状态与下一步", 0.65, 0.65, 5.5, 0.58, { fontSize: 27, bold: true, color: C.white, margin: 0 });
  label(slide, "已完成：双后端建模、QAT/CIM 仿真、完整 ImageNet val、WikiText-2 PPL、报告/PPT/视频", 0.7, 1.58, 8.5, 0.35, { fontSize: 12.5, color: C.mint, margin: 0 });
  const items = [
    ["继续扩展", "更多 alpha / bit-width / ADC sweep"],
    ["训练对照", "四模型均在 baseline 0.5pp 内"],
    ["交付材料", "PDF / DOCX / PPTX / MP4 已生成"],
  ];
  items.forEach((it, i) => {
    rect(slide, 0.8 + i * 3.0, 2.55, 2.45, 1.45, i === 1 ? "344C50" : "314247");
    label(slide, it[0], 1.02 + i * 3.0, 2.82, 2.0, 0.28, { fontSize: 15, bold: true, color: C.amber, align: "center" });
    label(slide, it[1], 1.02 + i * 3.0, 3.28, 2.0, 0.42, { fontSize: 10.6, color: C.white, align: "center" });
  });
  label(slide, "所有数据均在 results/runs 下保存 config、env、dataset manifest、metrics 与 layer drift。", 0.95, 4.85, 8.1, 0.28, { fontSize: 10.5, color: "D8E5E1", align: "center" });
}

pptx.writeFile({ fileName: path.join("report", "imc_challenge_presentation.pptx") });
