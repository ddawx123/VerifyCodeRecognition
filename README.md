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

文本图固定为 320×112。验证码长度由平台后端配置。模型使用 TensorFlow CNN 提取图像特征，并按标注数据中的字符数生成从左到右的分类位置，每个位置分类一个字符。训练器会从标签自动推断长度；当前模型是 5 位、31 类字符，字符集为 `2345678ABCDEFGHJKLMNPQRSTUVWXYZ`。平台调整长度、字符集或干扰图形后，应重新采集对应样本并训练。

训练/验证按图片拆分，日志包含字符准确率和整串准确率；早停与权重恢复以验证集整串准确率为准。一个训练集内的标签长度必须一致；如果验证码实际有多种长度，应按长度分组分别训练模型。字符集或排版变化时也应重新检查模型和标注格式。文本预览启动时会打印实际加载的模型路径，避免误把旧权重当作新训练模型使用。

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

预览模式会监控页面加载和文本验证码图片变化；每次检测到新图片都会重新识别，把结果填入输入框，并在旁边显示置信度。低于阈值的结果也会显示，但标记为低置信度。模式不会提交答案，按 Ctrl+C 停止监控。新干扰权重在 200 张未参与训练的新样本上达到 80.3% 字符准确率、32.0% 整串准确率；旧样式的 106 张留出样本上达到 98.3% / 92.5%。这些是本地同源数据集结果，真实页面表现仍需继续观察。

旋转 `--preview` 会保持浏览器打开，挑战就绪后等待按键再识别；识别后持续监控旋转图片刷新，并在新挑战出现时再次等待按键。加 `--dry-run` 时只显示角度和置信度，不移动滑块；未加时会拖动并由页面验证。按 Ctrl+C 或关闭 Firefox 退出。

命令会自动从卡片中的 data URI 图片、自然尺寸、滑块和输入控件识别验证码元素。如果页面改了 DOM 结构或控件不再是标准滑块，Selenium 适配器可能需要按新的页面结构更新。

## 文本样本与训练

收集器调用本地训练专用接口 `/api/internal/text-dataset/`，同时获取图片和真实答案，并直接写入 `labels.csv`。`--count` 是本次新增的样本数量，默认每批请求 50 张；结果追加到默认目录 `data/text/`，已有的空标签行会被训练器忽略。

训练接口返回 HTTP 429、临时 5xx，或发生 `RemoteDisconnected` / 超时等连接中断时，收集器按线性退避等待 5、10、15……50 秒，最多重试 10 次。重试后仍失败会提示平台接口异常；此前下载的图片和 CSV 会保留在输出目录。

```bash
python -m captcha_solver.collect_text --count 500 --batch-size 50 --output data/text
python -m captcha_solver.train_text --labels data/text/labels.csv --epochs 30 --batch-size 16 --output models/text_manual_candidate
```

训练器默认使用 `0–9A–Z`；后端字符集受限时，可通过 `--alphabet` 指定实际字符集。当前平台对应命令示例：

```bash
python -m captcha_solver.train_text --labels data/text_interference_v2/labels.csv --alphabet 2345678ABCDEFGHJKLMNPQRSTUVWXYZ --epochs 30 --batch-size 16 --output models/text_single_dataset_candidate
```

本轮混合旧样式与新干扰数据的复现命令：

```bash
python -m captcha_solver.collect_text --count 1000 --batch-size 50 --output data/text_interference_v2
python agent_temp/text_refresh/train_candidate.py --epochs 100 --batch-size 16
```

`captcha_solver.train_text` 未指定 `--output` 时会写入 `models/text/`，覆盖当前默认权重；单配置更新建议使用上面的 `--output` 指向候选目录，按后台配置重训则使用下文的 `captcha_solver.retrain_text`。1k 混合模型保存在 `models/text_interference_v2/`，未参与训练的旧样式验证图也完全独立。该模型将 424 张旧样式训练图与 700 张新干扰训练图混合训练；另用 100 张新图做早停调参、200 张新图做最终测试。新干扰测试上字符/整串准确率为 80.3% / 32.0%，旧样式留出集为 98.3% / 92.5%。

本轮通过沙箱外进程使用 Apple A18 Pro Metal GPU 训练。Codex 沙箱内的命令可能看不到 GPU；后续训练继续在可访问 Metal 的 macOS 进程中执行。

### 按后台配置建立独立模型

后台可以改变长度、字符集和干扰方式，因此当前使用按配置档案训练，不把不同设置静默混在一起。每次运行必须提供新的 `--profile` 名称和 `--config-note`，注明长度、字符集、干扰元素/强度及后台配置版本；采集过程中保持该设置不变。接口遇到 429、临时 5xx 或连接中断时，按 5、10、15……50 秒退避重试，最多 10 次。`retrain_text --count` 表示该 profile 的目标样本总数；网络中断后重跑相同命令，会先读取已落盘标签并只采集剩余数量。若服务端仍频繁断连，可加 `--collect-batch-size 10` 减小单次请求。模型按标签长度自动分组，每种长度单独训练固定长度 CNN；字符表可由标签推断，也可用 `--alphabet` 明确指定。每次运行生成带时间戳的模型目录，不覆盖默认权重。训练器用验证集整串准确率选择并恢复最佳权重。

采集当前后台配置并直接训练：

```bash
python -m captcha_solver.retrain_text \
  --profile wave_blob_high_len5 \
  --count 3000 \
  --config-note "length=5; alphabet=31; waves+colored blobs; severity=high" \
  --alphabet 2345678ABCDEFGHJKLMNPQRSTUVWXYZ
```

切换低干扰或强干扰后，保持后台设置不变，分别用新的档案名采集和训练。示例假设验证码长度为 5、字符集为当前 31 类；若后台改了长度或字符集，更新 `--config-note` 和 `--alphabet`。建议每种样式至少采集 1,000 张，条件允许时采集 3,000 张；运行会按验证码长度分别训练模型。

```bash
# 低干扰配置
python -m captcha_solver.retrain_text \
  --profile low_noise_len5_v1 \
  --count 3000 \
  --config-note "backend=v1; length=5; alphabet=31; interference=low" \
  --alphabet 2345678ABCDEFGHJKLMNPQRSTUVWXYZ

# 强干扰配置
python -m captcha_solver.retrain_text \
  --profile high_noise_len5_v1 \
  --count 3000 \
  --config-note "backend=v1; length=5; alphabet=31; interference=high" \
  --alphabet 2345678ABCDEFGHJKLMNPQRSTUVWXYZ
```

如果后台设置为每张验证码随机采用低/强干扰，可以直接在随机模式下用同一入口采集较大的混合样本集；标签接口返回每张图的真实答案，训练器不需要单独的“样式标签”。建议使用独立档案名，并在说明中记录随机方式和当时的长度、字符集：

```bash
python -m captcha_solver.retrain_text \
  --profile low_high_random_len5_v1 \
  --count 6000 \
  --config-note "backend=v1; length=5; alphabet=31; random low/high interference" \
  --alphabet 2345678ABCDEFGHJKLMNPQRSTUVWXYZ
```

若想强制两种样式各占一半，先分别切换后台配置、采集到不同目录，再合并训练：

```bash
python -m captcha_solver.collect_text --count 3000 --output data/text_low_len5
# 在后台切换到强干扰后再采集
python -m captcha_solver.collect_text --count 3000 --output data/text_high_len5
python -m captcha_solver.retrain_text \
  --profile low_high_balanced_len5_v1 \
  --labels data/text_low_len5/labels.csv \
  --labels data/text_high_len5/labels.csv \
  --config-note "backend=v1; length=5; alphabet=31; balanced low/high mix" \
  --alphabet 2345678ABCDEFGHJKLMNPQRSTUVWXYZ
```

混合训练的关键是确保采集数据确实覆盖两种样式；后台随机比例不确定时，分目录采集再合并更容易控制配比。不要在同一次接口采集中途切换设置。每次设置或训练数据变化都使用新的 `--profile`。训练结束后，从输出中复制该 profile 对应的 `text_recognizer.keras` 和同目录 `vocab.json` 路径用于识别；训练不会替换默认权重。

**识别时的模型选择不会自动跟随最近一次训练。** 不传 `--text-model` 时，CLI 固定加载 `models/text/text_recognizer.keras`；不传 `--text-vocab` 时加载 `models/text/vocab.json`。目前默认权重是强干扰双模型集成。要识别新训练的低干扰、强干扰或混合 profile，必须把训练输出路径显式传入：

```bash
python -m captcha_solver.cli --types text --browser firefox --preview \
  --text-model models/text_profiles/<profile>/<run_id>/length_5/text_recognizer.keras \
  --text-vocab models/text_profiles/<profile>/<run_id>/length_5/vocab.json
```

按验证码长度选对应的 `length_<N>` 子目录；同一个启动命令格式适用于三种样式，只替换 `<profile>/<run_id>`。只有显式替换 `models/text/` 下的默认文件，普通无参数命令才会切换使用的权重；独立 profile 训练本身不会改动默认模型。

当前可直接切换使用的模型：默认 `models/text/text_recognizer.keras` 是强干扰集成；旧样式兼容较好的混合模型在 `models/text_interference_v2/`。例如，低干扰时显式指定混合权重：

```bash
python -m captcha_solver.cli --types text --browser firefox --preview \
  --text-model models/text_interference_v2/text_recognizer.keras \
  --text-vocab models/text_interference_v2/vocab.json
```

强干扰可直接使用默认预览命令；新训练模型则用其实际输出路径替换上面的 `--text-model` 和 `--text-vocab`。目前没有单独保留的低干扰专用权重，`text_interference_v2` 是低/强混合模型，在旧样式留出集上整串准确率为 92.5%。

也可重复传入 `--labels` 合并已有配置数据；若有一整组没参与训练的测试图，使用 `--test-labels` 单独指定。默认划分为 70% 训练、10% 早停调参、20% 随机留出测试；提供外部测试标签后，该组图片完全不参与训练和调参。档案清单保存在 `models/text_profiles/<profile>/profile.json`，其中给出各长度模型、词表和指标的路径。运行结果会打印可直接复制到预览命令的模型/词表路径：

```bash
python -m captcha_solver.cli --types text --browser firefox --preview \
  --text-model models/text_profiles/strong_noise_3k/20261125_230614_157249/length_5/text_recognizer.keras \
  --text-model models/text_profiles/strong_noise_exact3k/20261126_000449_036079/length_5/text_recognizer.keras \
  --text-vocab models/text_profiles/strong_noise_3k/20261125_230614_157249/length_5/vocab.json
```

重复传入 `--text-model` 会对模型概率取平均；所有模型必须具有相同的输入、标签长度和字符表顺序。默认 `models/text/text_recognizer.keras` 已保存此强干扰集成，普通预览命令可直接使用默认模型。后续配置变化时，把路径换成 `retrain_text` 打印出的新模型，或从对应档案的 `profile.json` 读取。

3k 强干扰专用模型用 2,160 张训练、240 张调参。它在原留出 600 张上为 89.6% 字符准确率、58.0% 整串准确率；随后又在另一组全新 600 张上达到 90.3% / 59.8%。在这第二组图上，旧的混合权重只有 81.4% / 35.8%；20 张最新接口样本上专用模型命中 15 张，混合模型命中 9 张（小样本结果仅用于诊断）。将 3k 专用模型与另一独立训练模型做概率平均后，全新 600 张达到 91.1% / 62.5%。默认权重 `models/text/text_recognizer.keras` 现在是这组强干扰集成；混合权重仍保存在 `models/text_interference_v2/`。强干扰专用模型在旧样式留出图上只有 55.3% / 6.6%；平台切回旧样式时，应显式选择混合权重，或为低干扰配置重新训练专用 profile。

另一次训练把 3,000 张同配置样本全部纳入训练/验证，并以整串准确率选检查点；全新 600 张上是 90.3% / 59.2%，没有超过当前默认的强干扰专用模型。尝试更重的 CTC 与注意力网络时，Metal 训练速度或收敛表现不理想，因此没有替换现用模型。当前约 60% 的整串准确率仍未达到目标；单纯把字符准确率推到 90% 不够，五个位置的错误会累积。不同配置仍须采集对应样本，后续实验以整串准确率和全新留出集为准。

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
  retrain_text.py  按后台配置采集、分组、训练和留出评估文本模型
```

采集图片保存在 `data/`；模型权重、训练指标和验证预测写入 `models/`。本工程已有文本模型随代码库保存；新旋转模型权重当前位于 `models/rotate/rotation_classifier.keras`，可直接供 CLI 使用。原始样本及训练评估 CSV/JSON 适合保留在本机，不需要提交。
