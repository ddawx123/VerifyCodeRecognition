# CAPTCHA 识别实验

本工程针对本机演示页 `http://127.0.0.1:8000`，使用 Selenium 驱动页面，使用 OpenCV 和 TensorFlow 处理页面中的三种验证码。浏览器流程从页面读取图片并通过页面自己的控件提交，保留页面已有的 challenge 状态。

目前包含 OpenCV 拼图定位、Hough + CNN 旋转识别和已训练的文本识别模型。常规 challenge 图片不含答案；本地训练专用接口可生成带标签样本。旋转模型会从 Hough 产生的候选角度中选择朝向，并按置信度门槛决定是否拖动。

## 三类验证码的原理

### 滑动拼图

滑块 PNG 有透明通道。程序从 alpha 通道提取拼图轮廓，把轮廓与背景分别转换为 Canny 边缘图，再用 OpenCV `matchTemplate` 查找最佳轮廓位置。目标缺口通常会被暗化，因此比较轮廓比直接比较颜色更可靠。已知的纵向位置 `piece_top` 会限制搜索范围。识别结果包含缺口横坐标、最佳与次佳边缘匹配分数，以及基于分差计算的置信度。

Selenium 根据拼图块和背景图在页面上的实际位置换算 `piece_top`，再依据二者自然尺寸把横坐标换算成轨道比例并拖动。页面在拖动柄释放时自动验证，不需要单独点击提交按钮。低置信度结果会跳过。50 张校准样本显示边缘定位存在稳定的 +2 像素偏差，默认用 `--slide-x-offset -2` 修正。页面素材、遮罩或坐标约定变化时应重新校准；当前映射假设滑块初始位置对应背景图左侧。

### 图片旋转

图片放在近白色画布上。OpenCV 从背景边缘估计方框角度，并生成四个相差 90° 的校正候选。正方形边框无法区分这四种朝向，因此 CNN 将原图分别按候选角度旋正，判断哪张候选图处于正向；提交值仍使用 Hough 的候选角度，避免网络直接回归连续角度带来的抖动。旋转图由页面的 CSS `background-image` 提供，Selenium 从该 data URI 读图。拖动到目标位置后，页面在 `pointerup` 时自行验证。

训练器从 `answer.correction` 生成每个候选图的朝向标签，并按旋正后底图的感知哈希分组拆分训练与验证，尽量避免同一底图跨集合。当前采集 1000 张，Hough 候选在 966 张中覆盖真实答案 ±5°；34 张被排除。按源图分组后使用 772 张训练、194 张验证。留出集候选选择准确率为 88.1%，角度 MAE 为 14.76°，±5° 命中率为 88.1%。将 CNN 分差门槛设为 0.40 后，接受 80.9% 的留出样本，其中 99.4% 在 ±5° 内。该验证集只有 194 张，后续应再用新生成样本复核。

默认 CNN 分差门槛为 0.40，Hough 边框置信度门槛为 0.15；低置信度时跳过，不拖动。若要观察每次预测而不提交，使用 `--dry-run`。`--rotation-candidate-index N` 可强制选择 Hough 候选，用于方向映射诊断；正常情况下模型自动选择候选。

```bash
python -m captcha_solver.collect_rotate --count 1000 --batch-size 50 --output data/rotate
python -m captcha_solver.train_rotate --labels data/rotate/labels.csv --epochs 30 --batch-size 64
```

采集器遇到 HTTP 429 时等待 5、10、15……50 秒后重试，最多 10 次；重试仍失败会退出并保留已经保存的图片和标签。训练结果还会写出 `models/rotate/metrics.json` 和 `validation_predictions.csv`，便于检查角度误差和置信度门槛。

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

完整默认类型为 `slide,rotate,text`。没有文本或旋转模型时，相应验证码卡片会跳过。可分别运行单类，避免一个未准备好的模型影响其他类型。

```bash
# 使用 CNN 识别并打印结果，不拖动或提交
python -m captcha_solver.cli --types rotate --browser firefox --dry-run

# 保持 Firefox 打开；每个新挑战按键后识别，dry-run 时只显示角度、不拖动
python -m captcha_solver.cli --types rotate --browser firefox --preview --dry-run

# 实际拖动；释放滑块后由页面触发验证
python -m captcha_solver.cli --types rotate --browser firefox --rotation-confidence 0.40

# 文本模型准备好以后
python -m captcha_solver.cli --types text --text-model models/text/text_recognizer.keras

# 持续监控文本验证码刷新并预览预测；按 Ctrl+C 停止
python -m captcha_solver.cli --types text --preview
```

预览模式会监控页面加载和文本验证码图片变化；每次检测到新图片都会重新识别，把结果填入输入框，并在旁边显示置信度。低于阈值的结果也会显示，但标记为低置信度。模式不会提交答案，按 Ctrl+C 停止监控。当前 530 条带标签样本的 106 张留出验证集上，字符准确率为 94.7%，整串准确率为 75.5%；这是本地同源验证结果，实际效果仍需用新生成的验证码观察。

旋转 `--preview` 会保持浏览器打开，挑战就绪后等待按键再识别；识别后持续监控旋转图片刷新，并在新挑战出现时再次等待按键。加 `--dry-run` 时只显示角度和置信度，不移动滑块；未加时会拖动并由页面验证。按 Ctrl+C 或关闭 Firefox 退出。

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
  rotate_model.py  旋转候选四分类 CNN 与推理
  collect_rotate.py 收集带标签旋转样本
  train_rotate.py  训练并按底图分组验证旋转 CNN
  text_model.py    文本 CNN、图像预处理与模型加载
  collect_text.py  收集带标签文本样本
  collect_slide.py 收集带标签拼图样本
  evaluate_slide.py 评估并校准 OpenCV 拼图定位
  train_text.py    训练和保存文本模型
```

采集图片保存在 `data/`；模型权重、训练指标和验证预测写入 `models/`。本工程已有文本模型随代码库保存；新旋转模型权重当前位于 `models/rotate/rotation_classifier.keras`，可直接供 CLI 使用。原始样本及训练评估 CSV/JSON 适合保留在本机，不需要提交。
