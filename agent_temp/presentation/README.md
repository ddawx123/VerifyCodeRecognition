# 答辩 PPT 生成材料

- `collect_metrics.py`：读取当前文本模型的独立 600 张强干扰测试结果，复算滑块 / 旋转指标，并测量预热后 CPU 单样本视觉推理耗时。
- `build_defense_deck.py`：用 Matplotlib 渲染 12 张 1920×1080 幻灯片，再打包成根目录 `presentation.pptx`。
- `experiment_metrics.json`、`slide_eval.csv`：图表引用的实验结果与逐样本滑块评估。
- `rendered/`、`contact_sheet.png`：幻灯片渲染预览。

文本最新结果以 `agent_temp/text_refresh/final_evaluation.json` 为准：强干扰独立 600 张测试集上，双 CNN 概率集成为 91.1% 字符准确率、62.5% 整串准确率。不要把历史 530 张低干扰留出结果当作当前强干扰性能。

从项目根目录重新生成：

```bash
venv/bin/python -m captcha_solver.evaluate_slide --labels data/slide/labels.csv --output agent_temp/presentation/slide_eval.csv --calibration-count 50
venv/bin/python agent_temp/presentation/collect_metrics.py
venv/bin/python agent_temp/presentation/build_defense_deck.py
```

PPTX 中每页以高清全页图像呈现；调整文案或图表请改生成脚本后重建。
