# CAPTCHA 识别实验

本工程针对本机演示页 `http://127.0.0.1:8000`，使用 Selenium 驱动页面，使用 OpenCV 和 TensorFlow 处理页面中的三种验证码。浏览器流程从页面读取图片并通过页面自己的控件提交，保留页面已有的 challenge 状态。

目前包含可解释的视觉基线和已训练的文本识别模型。常规 challenge 图片不含答案；本地训练专用接口可生成带标签样本。旋转图的方形边框存在 90° 对称性，代码会报告多个候选角度，不会默认猜一个角度提交。

## 三类验证码的原理

### 滑动拼图

滑块 PNG 有透明通道。程序从 alpha 通道提取拼图轮廓，把轮廓与背景分别转换为 Canny 边缘图，再用 OpenCV `matchTemplate` 查找最佳轮廓位置。目标缺口通常会被暗化，因此比较轮廓比直接比较颜色更可靠。已知的纵向位置 `piece_top` 会限制搜索范围。识别结果包含缺口横坐标、最佳与次佳边缘匹配分数，以及基于分差计算的置信度。

Selenium 根据拼图块和背景图在页面上的实际位置换算 `piece_top`，再依据二者自然尺寸把横坐标换算成轨道比例并拖动。页面在拖动柄释放时自动验证，不需要单独点击提交按钮。低置信度结果会跳过。50 张校准样本显示边缘定位存在稳定的 +2 像素偏差，默认用 `--slide-x-offset -2` 修正。页面素材、遮罩或坐标约定变化时应重新校准；当前映射假设滑块初始位置对应背景图左侧。

### 图片旋转

观察到的图片是放在近白色画布上的旋转方图。程序先从白色背景分出图片区域，再用 Hough 直线检测估计边框方向。方形边框的方向每 90° 重复，因此仅凭边框无法区分四种朝向；结果会列出可落入页面 0–300° 滑块范围的候选值。

首次校准时可以用 `--dry-run` 查看候选角度，再根据本地页面的控件方向和服务端反馈选定索引。确定正确映射后，使用 `--rotation-candidate-index N` 提交。页面的角度正负约定和服务端容差尚未从服务端源码确认。

### 文本验证码

文本图固定为 320×112。验证码长度由平台后端配置。模型使用 TensorFlow CNN 提取图像特征，并按标注数据中的字符数生成从左到右的分类位置，每个位置分类一个字符。默认字符集为 `0–9` 与大写 `A–Z`。训练器会从标签自动推断长度；当前模型按 5 位配置训练，平台调整长度后需要采集匹配的新数据并重新训练。

训练/验证按图片拆分，日志包含字符准确率和整串准确率。一个训练集内的标签长度必须一致；如果验证码实际有多种长度，应按长度分组分别训练模型。字符集或排版变化时也应重新检查模型和标注格式。

## 滑块与旋转验证码的监督训练方案

训练专用接口现已开放，二者均返回 `samples` 数组和答案标签，单次 `count` 范围为 1–50。采集器应分批请求并复用 429 的 5、10、15……50 秒退避策略。

### 滑动缺块拼图

接口 `/api/internal/slide-dataset/?count=N` 返回 320×180 JPEG 背景、46×46 RGBA 拼图块、`piece_top` 与 `answer.target_x`。初始颜色匹配容易受暗化缺口影响；Canny 边缘模板匹配在 500 组样本上的原始 ±3 像素命中率为 91.8%。

当前校准评估使用 50 张样本估计系统性横坐标偏差，再在剩余 450 张上评估。应用 -2 像素修正后，MAE 为 0.26 像素、P95 为 0 像素，±3 与 ±5 像素命中率为 99.8%。默认置信度门限 0.45 接受 92.4% 的留出样本，接受样本全部在 ±3 像素内；唯一的大误差样本置信度为 0.23，会被跳过。目前传统 OpenCV 方法已经足够，拼图类型暂时不需要 CNN。样本来自本地训练接口，实际提交前先用浏览器 `--dry-run` 查看识别结果；接口坐标约定变化时重新校准。

采集器把带标签样本存入 `data/slide/`；评估器用 CSV 前 50 行校准偏差，并在其余样本上报告指标。评估 CSV 会保存原始与修正后坐标、分数、置信度和数据划分。若接口返回 HTTP 429，会等待 5、10、15……50 秒后重试；最终仍失败时保留已保存样本。

### 旋转图片转正

接口 `/api/internal/rotate-dataset/?count=N` 返回 180×180 JPEG 图片和 `answer.correction` 校正角度。几批抽查标签覆盖 62°–295°。另 10 张样本中，现有 Hough 边框估计都产生了包含真实校正角的候选，候选与标签平均差 0.26°、最大差 0.8°；剩下的关键任务是从四个候选中选出正确朝向。

首选方案是把问题拆成两步：OpenCV 估计边框角并生成四个候选，然后训练一个轻量四分类 CNN 选择应提交的候选。标签类别由 `answer.correction` 与四个候选的环形角距离确定；推理时用原候选角作为最终值。这样网络只需判断图片内容处于哪种 90° 朝向，无须从头回归 0–300° 连续角。若边框检测在更多样本上不稳定，再比较直接预测 `sin(angle)` / `cos(angle)` 的角度回归模型。

首轮建议采集约 500–1000 张并检查四类分布。训练/验证应按底图分组，避免同一底图的不同旋转版本同时进入两边。报告四分类准确率、环形角 MAE、±3/±5° 命中率和页面通过率。训练数据确定标签方向与页面滑块映射后，再接入 Selenium；低置信度候选继续跳过。

## 环境

- Python 3.9
- Selenium 4.27.1
- OpenCV headless 4.11.0.86
- NumPy 1.26.4
- TensorFlow 2.15.1
- macOS Apple Silicon 可选 TensorFlow Metal 1.2.0

依赖在 `requirements.txt` 中列出。Metal 插件会在 TensorFlow 运行时自动注册 GPU；运行训练程序时会打印 TensorFlow 可见的 GPU。Codex 沙箱内的命令通常看不到 Metal 设备，因此需要用 macOS 终端在项目虚拟环境中运行训练命令，才能验证或使用 GPU。

```bash
source venv/bin/activate
```

## 运行

先启动本地演示服务，再启动浏览器脚本。默认使用 Firefox；也可选择 `chrome` 或 macOS `safari`。

```bash
python -m captcha_solver.collect_slide --count 500 --batch-size 50 --output data/slide
python -m captcha_solver.evaluate_slide --labels data/slide/labels.csv --calibration-count 50

# 单次 dry-run：查看识别位置，不拖动或提交
python -m captcha_solver.cli --types slide --browser firefox --dry-run --slide-confidence 0.45

# 预览模式：等页面就绪后按任意键开始；挑战刷新后再按键处理下一轮
python -m captcha_solver.cli --types slide --browser firefox --preview --slide-confidence 0.45
```

仅选择 `--types slide --preview` 时，程序进入交互模式：等待滑动验证码就绪后才提示按键，不会启动后立即识别；每轮完成后等待拼图图像刷新，再提示开始下一轮。按 Ctrl+C 或关闭 Firefox 会退出。没有 `--preview` 时只识别一轮并退出。滑块拖动释放会触发页面自己的验证；若加 `--dry-run`，则只打印坐标、不拖动。预览模式运行期间 Firefox 会保持打开。

完整默认类型为 `slide,rotate,text`。没有文本模型时，文本卡片会跳过；没有校准旋转索引时，旋转卡片只打印候选角度并跳过。可分别运行单类，避免一个未准备好的模型影响其他类型。

```bash
# 先看候选角度；索引从 0 开始，按本机结果校准后再实际提交
python -m captcha_solver.cli --types rotate --dry-run
python -m captcha_solver.cli --types rotate --rotation-candidate-index 0

# 文本模型准备好以后
python -m captcha_solver.cli --types text --text-model models/text/text_recognizer.keras

# 持续监控文本验证码刷新并预览预测；按 Ctrl+C 停止
python -m captcha_solver.cli --types text --preview
```

预览模式会监控页面加载和文本验证码图片变化；每次检测到新图片都会重新识别，把结果填入输入框，并在旁边显示置信度。低于阈值的结果也会显示，但标记为低置信度。模式不会提交答案，按 Ctrl+C 停止监控。当前 530 条带标签样本的 106 张留出验证集上，字符准确率为 94.7%，整串准确率为 75.5%；这是本地同源验证结果，实际效果仍需用新生成的验证码观察。

命令会自动从卡片中的 data URI 图片、自然尺寸、滑块和输入控件识别验证码元素。如果页面改了 DOM 结构或控件不再是标准滑块，Selenium 适配器可能需要按新的页面结构更新。

## 文本样本与训练

收集器调用本地训练专用接口 `/api/internal/text-dataset/`，同时获取图片和真实答案，并直接写入 `labels.csv`。`--count` 是本次新增的样本数量，默认每批请求 50 张；结果追加到默认目录 `data/text/`，已有的空标签行会被训练器忽略。

训练接口返回 HTTP 429 时，收集器按线性退避等待 5、10、15……50 秒，最多重试 10 次。重试后仍返回 429 时会退出并提示平台请求异常；此前下载的图片和 CSV 会保留在输出目录。

```bash
python -m captcha_solver.collect_text --count 500 --batch-size 50 --output data/text
python -m captcha_solver.train_text --labels data/text/labels.csv --epochs 30 --batch-size 16
```

训练后输出 `models/text/text_recognizer.keras` 和 `models/text/vocab.json`。建议先检查标签和留出的验证准确率，再在浏览器流程中使用；少量样本可以验证代码流程，不能代表可用识别率。验证码服务若有测试生成器或可重复的带标签数据，应优先用它建立训练集。

## 目录

```text
captcha_solver/
  browser.py       Selenium 页面适配与控件操作
  cli.py           运行入口
  vision.py        拼图匹配、旋转候选角估计
  text_model.py    文本 CNN、图像预处理与模型加载
  collect_text.py  收集带标签文本样本
  collect_slide.py 收集带标签拼图样本
  evaluate_slide.py 评估并校准 OpenCV 拼图定位
  train_text.py    训练和保存文本模型
```

生成的 `data/` 和 `models/` 默认不纳入版本控制。
