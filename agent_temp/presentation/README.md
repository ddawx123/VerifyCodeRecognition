# 答辩 PPT 生成材料

- `collect_metrics.py`：复算三类任务的留出集指标，并测量预热后 CPU 单样本视觉推理耗时。
- `build_defense_deck.py`：用 Matplotlib 渲染 12 张 1920×1080 幻灯片，再打包成标准 16:9 PPTX。
- `experiment_metrics.json`、`slide_eval.csv`：图表引用的实验结果与逐样本滑块评估。
- `rendered/`、`contact_sheet.png`：幻灯片渲染预览。

从项目根目录重新生成：

```bash
venv/bin/python -m captcha_solver.evaluate_slide --labels data/slide/labels.csv --output agent_temp/presentation/slide_eval.csv --calibration-count 50
venv/bin/python agent_temp/presentation/collect_metrics.py
venv/bin/python agent_temp/presentation/build_defense_deck.py
```

PPTX 中每页以高清全页图像呈现；调整文案或图表请改生成脚本后重建。
