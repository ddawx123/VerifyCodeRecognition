# 智能体工作指引

## 项目范围

- 本工程用于用户自己的本机演示页 `http://127.0.0.1:8000`。网页交互和验证提交只针对用户明确授权的本地服务。
- 优先通过 Selenium 操作页面，让页面自身管理 challenge ID、会话和提交状态；不要另造直接 POST 验证的流程。
- 低置信度或有歧义的识别应跳过并说明原因。旋转边框有 90° 对称性；无标注时不能假定某个候选角一定正确。
- 文本 `--preview` 模式持续监控页面刷新和验证码图片变化，每次新图片都重新识别；只显示结果、不提交答案，Ctrl+C 停止。

## Python 与依赖

- 目标环境是 Python 3.9，虚拟环境目录为 `venv/`。
- 依赖版本以 `requirements.txt` 为准：NumPy 1.26.4、OpenCV headless 4.11.0.86、Selenium 4.27.1、TensorFlow 2.15.1；Apple Silicon/macOS 使用 TensorFlow Metal 1.2.0。
- 用户负责安装依赖。未获用户要求时，不运行 pip 或修改虚拟环境。
- TensorFlow Metal 在 macOS 原生进程中自动发现 GPU。Codex 沙箱通常无法访问 Metal；用户已授权后续训练按需在沙箱外使用 GPU，无需再次询问。执行时只将具体训练命令放到沙箱外，不扩大持久权限；常规代码检查仍在沙箱内完成。

## 数据与模型

- 常规 challenge 图片没有监督标签；用户提供了本地训练专用接口 `/api/internal/text-dataset/`，其样本包含真实答案。优先用该接口采集标注数据，不要伪造标签。验证码长度和干扰由平台后台动态设置；收集、训练时记录配置说明，不能假定不同轮次是同一种设置。`train_text` 支持 `--alphabet`，默认 36 类只是通用值。当前默认文本词表在 `models/text/vocab.json`，是 5 位、31 类 `2345678ABCDEFGHJKLMNPQRSTUVWXYZ`；默认 Keras 权重是两份强干扰模型概率集成。旧/强干扰混合模型保存在 `models/text_interference_v2/`，低干扰时可作为当前兼容权重。已清理过时文本基线、重复副本、失败微调权重和弱小样本模型；不要在文档中再引用它们。加载模型时必须使用同目录的 `vocab.json`，不要假定模型输出固定为 36 类。
- 快速配置档案入口为 `python -m captcha_solver.retrain_text`。每次配置用唯一 `--profile` 和必填 `--config-note`；接口采集期间不要修改后台配置。该入口按标签长度分组，每种长度单独训练、单独保存，记录字符表与数据来源；重复 `--labels` 可合并配置数据，`--test-labels` 可留出整组外部测试数据。`retrain_text --count` 是该 profile 的目标总样本数；同 profile 重跑会基于已落盘标签续采。默认模型和模型词表保存在 `models/text_profiles/<profile>/<run_id>/length_<N>/`，每次训练用新目录，不覆盖默认权重。需要使用指定配置时，通过 CLI 的 `--text-model` 与 `--text-vocab` 选择匹配的一组文件。
- 普通 `python -m captcha_solver.train_text` 未指定 `--output` 时会覆盖默认 `models/text/`；多配置重训优先使用 `retrain_text`，单次实验显式传入独立输出目录。
- 低干扰、强干扰分别固定后台设置并用新的 profile 采集训练；随机混合配置可在随机模式下直接采集，或分目录采两种配置后通过重复 `--labels` 合并。采集结束后读取 CLI 打印的模型/词表路径，预览时一起指定。当前默认模型适合强干扰；`models/text_interference_v2/` 是唯一保留的低/强混合备用权重，并非低干扰专用模型。
- CLI 未传 `--text-model` / `--text-vocab` 时固定使用 `models/text/text_recognizer.keras` / `models/text/vocab.json`，不会自动找最近训练的 profile。新模型必须从 profile 输出显式指定同长度模型和同目录词表；不要因重训完成就声称默认模型已更新。
- 文本训练默认从头开始；若用 `--initial-model` 微调，只有结构和类表顺序兼容的层才会迁移，字符表不同会重置输出分类头。风格明显变化时优先从头训练；同一风格的小变化可比较微调。训练器按验证集整串准确率早停并恢复最佳权重，同时报告字符准确率。当前强干扰模型集成在全新 600 张图上为 91.1% / 62.5%，旧样式表现明显下降。CLI 可重复传 `--text-model` 对多模型概率取平均；各模型必须使用相同词表顺序和输出长度。预览启动后会打印实际加载的模型路径；按其它后台配置识别时，必须用匹配 profile 的 `--text-model` 和 `--text-vocab`。
- 滑块和旋转训练分别使用 `/api/internal/slide-dataset/`、`/api/internal/rotate-dataset/`；接口单次 count 上限为 50。滑块标签为 `answer.target_x`，旋转标签为 `answer.correction`。先用小批样本核对坐标/角度约定，再分批采集；评估必须留出未参与训练的样本。旋转数据由 `captcha_solver.collect_rotate` 采集，CNN 训练入口是 `captcha_solver.train_rotate`，模型默认保存到 `models/rotate/rotation_classifier.keras`。
- 滑块使用拼图 alpha 轮廓与背景 Canny 边缘图做模板匹配，并用 `piece_top` 限定 y 搜索。页面运行时要按自然尺寸/显示尺寸比例从两张图的 DOM 坐标推算 `piece_top`。目前默认 x 修正为 -2 像素、置信度门限为 0.45；这两个值由本地样本校准得出，平台改版后重新采样评估。低置信度时跳过，不要盲目拖动。当前 450 张留出样本上的 ±3px 命中率为 99.8%，置信度门限 0.45 接受样本的命中率为 100%；暂不需要为滑块加 CNN。如果新数据或服务端容差表现变差，再比较 CNN 热图模型。
- 滑块句柄是 `#slide-knob.slide-knob`。页面 `pointerup` 事件会调用自己的验证流程，因此拼图分支只拖动并释放，不要再搜索/点击文本验证码的提交按钮。仅 `--types slide --preview` 进入交互循环：等挑战就绪后提示按键，每次图片刷新后再提示；没有 `--preview` 时只处理一轮。Ctrl+C 或浏览器关闭时正常结束。
- 旋转识别先用 Hough 检测方形边框并生成四个朝向候选，再由 CNN 判别每个候选旋正后的图片是否朝上；最终拖动值取 Hough 候选。候选图使用页面 CSS 正角度映射到 OpenCV 图像变换时，需保持与训练预处理一致。当前默认 CNN 分差门槛为 0.40、边框置信度门槛为 0.15；新样本表现变化时重新校准。旋转卡片图片在 `.rotate-image` 的 CSS `background-image` 中，旋转滑块释放时页面自行验证，不搜索单独提交按钮。
- 仅 `--types rotate --preview` 时，浏览器保持打开；旋转挑战就绪后等待按键再识别，随后等待图片变化并提示下一轮。加 `--dry-run` 时只打印、不拖动；没有 `--dry-run` 时拖动滑块并由页面在释放时验证。Ctrl+C 或浏览器关闭正常退出。
- 文本、滑块与旋转样本收集遇到 HTTP 429 时，按 5 秒起始、每次增加 5 秒的线性退避，最多重试 10 次；文本收集还需对临时 5xx、超时、RemoteDisconnected 等连接中断做同样退避重试。失败退出时保留已收集文件。
- 采集样本保存在 `data/`，训练权重与评估输出保存在 `models/`。保留用户需要直接运行的模型权重；不要把大批原始样本或训练评估 CSV/JSON 加入版本控制。
- 页面图片尺寸、接口语义或验证容差改变时，先重新检查本机页面，再调整视觉坐标映射和 Selenium 选择逻辑。
- 新增代码保持 Python 3.9 语法兼容，依赖尽量使用现有 `requirements.txt` 中的库。

## 文档与改动

- 算法原理、限制、训练流程和运行方式更新在根目录 `README.md`。
- 学术汇报演示稿根目录为 `presentation.pptx`，源生成器和指标脚本在 `agent_temp/presentation/`；更新时一并同步脚本和文本记录。当前文本主结果应引用强干扰独立 600 张测试集的 91.1% 字符 / 62.5% 整串准确率，并区分它与历史低干扰留出集结果。
- 更新实现后，保持此文件与实际依赖、命令和数据约定一致。
