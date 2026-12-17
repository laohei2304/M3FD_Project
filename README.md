# M3FD 双模态检测 · LH

> **仓库版本：轻量 main（2026-12-17 精简）。** 这里保留源码、测试、最终报告 PDF、ChatGPT 详细讲解、关键指标和 FLIR 提交包。完整训练权重、图表、日志、可编辑 DOCX、审核材料和全部实验结果见 `full-archive` 分支（标签 `snapshot-full-2026-12-17`）；本地备份在 `M3FD_Backups/`。

Linux / Python 3.12 / NVIDIA GPU。默认实验标识 LH、M3FD_YOLOv8s、DUAL。两份原始 DOCX 已放入 inputs/templates/。源码、单测和模板不含训练数据、结果或权重。以下命令都在解压后的 M3FD_Project 目录执行。

## 1　安装与 CUDA 验证

先用 `nvidia-smi` 确认 GPU 可见，`libreoffice --version` 确认 PDF 转换程序。建议安装中文字体（如 fonts-noto-cjk）及系统的 libGL.so.1、libglib-2.0.so.0。脚本默认从官方 cu128 索引安装本机已验证的 torch 2.11.0 + torchvision 0.26.0，实际版本记录在 outputs/logs/requirements.lock。可用 `TORCH_INDEX` 覆盖源，但请先确认目标组合支持本机 GPU 与驱动。脚本会检查 CUDA 版本、GPU、矩阵运算和 torchvision CUDA NMS，在依赖安装前后各做一次。任一次失败即停止。

```bash
bash install.sh
source .venv_m3fd/bin/activate
python src/check_cuda.py
```

install.sh 已包含下面这些核心安装步骤，使用脚本后无需再执行一次。

```bash
python3.12 -m venv .venv_m3fd
source .venv_m3fd/bin/activate
python -m pip install -U pip
python -m pip install -U torch torchvision --index-url https://pypi.org/simple
python src/check_cuda.py
python -m pip install -U -r requirements.txt
python -m pip check
python src/check_cuda.py
python -m pip freeze > outputs/logs/requirements.lock
python -m py_compile src/*.py tests/*.py
python -m unittest discover -s tests -v
```

依赖范围见 requirements.txt；本机实测版本为 opencv-python 5.1.0.95、Pillow 13.0.0、NumPy 2.5.5、pycocotools 2.0.11，requirements.txt 已覆盖这些版本。torch 和 torchvision 成对从同一个源安装。不要用系统 python3.14 或 CPU wheel。若目标版本与本机驱动不匹配，可在虚拟环境中卸载原配对后从官方 cu128 索引安装兼容组合，也可指定更高的受支持 CUDA 索引。CUDA 12.8 为下限，实际运算通过才继续。

```bash
.venv_m3fd/bin/python -m pip uninstall -y torch torchvision
TORCH_INDEX=https://download.pytorch.org/whl/cu128 bash install.sh
```

如果提示 driver too old 或 no kernel image，检查当前 NVIDIA 驱动、CUDA_VISIBLE_DEVICES、GPU 架构和 wheel 构建是否相符，升级驱动或改用兼容构建，重跑 check_cuda.py。若 pip 报 externally managed，请检查 `which python` 指向本项目的 venv。venv 创建失败时安装发行版的 Python 3.12 venv 组件。不要用 sudo pip。训练脚本从不回退到 CPU。只使用可信来源的权重和本机生成的断点。

## 2　放置输入

| 路径 | 内容 |
|---|---|
| inputs/M3FD_Detection.zip | 原始 Annotation、Vis、Ir，允许外层目录 |
| inputs/FLIR_ADAS_v2_inference_test.zip | 每个 split 一个 image_info.json，按其 file_name 访问 |
| inputs/templates/M3FD多模态目标检测实验报告模板.docx | 已附，保留原件 |
| inputs/templates/FLIR_ADAS_v2_模型推理结果提交要求.docx | 已附，供复核 |
| inputs/weights/yolov8s.pt、yolov8n.pt | 可选，预置官方 COCO 权重。缺少时由 Ultralytics 按需获取 |

不提前解压。M3FD 只导出配对 PNG 与派生标签，FLIR 从 ZIP 顺序逐图读取，临时排序库在 outputs/flir_cache/。Ultralytics 首次 AMP 自检还可能下载自检模型，未把自检模型用于预测。请在稳定路径运行，生成的训练器 YAML 和断点会记录本机绝对路径。

```bash
bash run.sh --stage all
```

all 依次执行下表。可按阶段运行，失败后修复再执行相同命令。每次运行都会更新 outputs/logs/<stage>.log 或 all.log、effective.yaml 与 outputs/results/METRICS_FOR_CHAT.md。训练器另有分支 train.log。输出目录有进程互斥锁。按 Ctrl+C 中断的正式训练可由最近一个完整轮次的 last.pt 恢复。建议先做 prepare 并目检审计图。全量运行完成时是草稿，转正式版见第 6 节。

| 命令 | 预期结果，除 docs 外相对 outputs/ |
|---|---|
| `bash run.sh --stage prepare` | data/audit.json、pairs.json、各 split 的清单/COCO JSON、split.json、split.sha256、RGB 与 IR 的 YOLO 目录、figures/audit/ |
| `bash run.sh --stage smoke` | AutoBatch、两支共用整数 batch，runs/smoke_*/ 两轮训练，results/train_plan.json |
| `bash run.sh --stage train` | 自动检查冒烟，runs/train_*/、weights/{RGB,IR}/、results/training.json |
| `bash run.sh --stage fuse` | 仅用 val，results/metrics_val.json、frozen.json，包含网格与阈值 |
| `bash run.sh --stage eval` | results/metrics_test.json、bootstrap.json、test_predictions.json、test_eval_manifest.json、TEST_ACCESS_LOG.md |
| `bash run.sh --stage flir` | submissions/LH_M3FD_YOLOv8s_all.zip、results/flir_run.json、submission_validation.json |
| `bash run.sh --stage report` | figures/、results/scenes.json、scene_candidates.json、failure_cases.json、docs/M3FD_多模态目标检测实验报告_LH.docx 与同名 PDF |
| `bash run.sh --stage validate` | 核对冻结来源、提交包、报告结构和数字，results/report_validation.json 与 submission_validation.json |

可选 `--config configs/default.yaml` 与多次 `--set key=value`，嵌套键使用点号。路径相对工程根目录，也可传本机绝对路径。每次调用使用相同覆盖，长期修改优先编辑配置。明确指定的输出路径下派生固定子目录。安装日志默认写 outputs/logs。

```bash
bash run.sh --stage prepare --set paths.m3fd=/mnt/data/M3FD_Detection.zip
bash run.sh --stage all --set paths.m3fd=/mnt/data/M3FD_Detection.zip --set paths.flir=/mnt/data/FLIR_ADAS_v2_inference_test.zip
```

## 3　审计与训练

- XML 文件名 stem 是配对唯一依据。忽略 XML 内部的 filename、目录与 depth。原图宽高来自完整解码。把 VOC 给出的数值直接视为连续 xyxy 边界，裁至 [0,W] × [0,H]，不额外做 ±1。仅丢失非正宽高框。截断、困难、边缘小框均计数且正面积即保留。检查 4200 对、原始各类数、分辨率、红外通道相等性。异常和计数差异见 audit.json，坏图和未配对直接报错。抽查 figures/audit 下训练样本叠加图。
- 以图像对的六维类别存在性向量迭代分层。优先分配剩余最稀有标签到需求缺口最大的分区，余量和种子 42 破同分，空标签按剩余容量分配。固定 2940 / 630 / 630。三个独立配对清单共用同一 split.json。test 未列入训练器 YAML。Ultralytics 自身可能清除完全重复行，核对 train.log 的标签警告。
- 训练参数见 configs/default.yaml。YOLO 和 COCO 序号及 FLIR 映射由 classes.yaml 行序定义。两支使用同一原始 COCO 文件 SHA256。请求 lr0=0.01，optimizer=auto 可改实际学习率，参数组、实际 AMP、峰值显存与每轮耗时见 weights/<支>/epochs.json。best.pt 用训练器在 val 上的选择；最高 val mAP 轮次单独记录。显存是 PyTorch 单轮峰值分配的最大值。冒烟从相同的 train/val 文件名中抽取 160/40 张，两轮，关闭末轮 mosaic 切换，完全隔离正式训练。
- AutoBatch 探测后取不超过建议值的 8、4、2 档，最低试 2。OOM 两支同步降档，2 仍 OOM 切换 yolov8n，必要时再统一降尺寸。DataLoader 故障同步 4 → 2 → 0。冒烟第二轮含验证的时间按训练样本量外推，超过 12 小时则依次 100 → 50 轮、s → n、640 → 512 → 384 → 320。估算不承诺墙钟上限。最低配置仍超预算会停并留日志。释放其他 GPU 进程，检查共享内存和磁盘，使用同命令重试。历史方案单独归档，不混用分支。模型名作为指定提交标识固定，实际降级型号写入 README 和报告。
- 训练完成后复用权重。变更数据源、训练参数、类别或划分会被一致性检查拦截。实验开始前确定配置。不得利用 test 反馈重新选择配置。

## 4　评测与锁

1. RGB 与 IR 独立检测，默认 FP32、640 方形 letterbox、conf=0.001、NMS IoU=0.7、max_det=1000、按类、无 TTA。仅使用已还原到原图坐标的 Results。若训练计划统一降尺寸，两支、验证、测试、测速和四个提交 split 使用同一尺寸，先经过 M3FD val 冻结。
2. NumPy 实现按类 WBF。归一化 xyxy，按模型标量乘置信度排序，同类 IoU 严格超过阈值才入最佳簇，坐标按加权置信度平均。簇分数为平均加权分数乘 min(模型数,框数) 再除以权重和，截至 1。V1 在 val 上枚举 3 组权重 × 3 个 IoU，最大化全量 mAP50:95。V2 固定 V1 IoU，按 A、B 两组独立执行，缓存每组每种权重。val 用 seed=42 打乱配对后奇偶各 315 对，9 组只有两半均严格优于对应 V1 才入选，再最大化两半均值。无通过者原样复用 V1。没有训练 V2 网络。
3. COCOeval bbox，category_id=1..6，area=all，maxDets=100，101 点插值。分类 AP、COCO 尺寸 AP 与宏平均 PR 曲线来自 precision 张量。P/R 按图、按类、按降分贪心匹配未占用真值，IoU≥0.5，val 在 0.05 到 0.95 步长 0.01 搜索六个类别 F1 均值，平局取最高阈值。每模型分别冻结。附录混淆图用跨类定位贪心匹配，类别错配独立记账，与逐类 FP/FN 数法不同。
4. 成本在 M3FD val 上实测。batch=1，预热 10 帧、计时 50 帧，中位延迟取倒数。计入 CPU 到 GPU、预处理、NMS、回传和适用的 WBF，排除读盘解码。参数为实际网络参数总数，THOP 前向 MAC×2，双支求和，不含后处理运算。test 表沿用这套基准。
5. test 先落盘访问记录再推理。四模型一次统一评测。固定 seed 对图像级 COCO 匹配结果做 1000 次配对有放回重采样，按抽样次数重新累积排序 PR 和 AP，分数相同按原图 ID 顺序，取 V2 − V1 的 2.5% 和 97.5% 分位数。无重采样结果与官方 COCOeval 交叉核验。V2 完全复用时所有配对差为零。只读取已生成的预测画图，重建报告无须重跑 test。
6. 重复 eval 只校验已有结果。仅在真实程序错误修复后，使用 `bash run.sh --stage eval --repair-reason '具体程序错误和修复内容'`。保留旧清单、预测、指标和分析至 results/repairs/，新评测仍须使用原冻结文件。之后重新核对分析、报告和提交包。勿删除锁绕过此流程。

## 5　盲测提交

按 split 单独读 image_info.json，路径相对该 split，保留 data/。RGB 用 RGB 权重，thermal 先转 L 再复制三通道给 IR。images 与 video 均不配对。FLIR 不用于训练、选参、伪标签或计算指标。每隔 50 张持久化，数据库隔离 split，源 ZIP 和冻结配置摘要决定缓存。无框图没有虚构检测，逐图完成清单保留在 results/flir_run.json。提交包只含四个同名 JSON 与 README.txt，根目录扁平。仅输出 People→1、Car→3、Bus→6、Motorcycle→4、Lamp→10、Truck→8。原图绝对 xywh，score≥0.001，按分数全局降序，每图每类最多 100 框。没有全图 300 截断。只提交 `outputs/submissions/LH_M3FD_YOLOv8s_all.zip`。

```bash
.venv_m3fd/bin/python src/validate_submission.py
```

## 6　从草稿到最终报告

1. 打开 outputs/figures/contact_1.jpg、contact_2.jpg、contact_3.jpg。分别按低亮度、亮区和局部反差、低对比度接近中亮度排序。它们仅是代理筛选。核查原图后编辑 outputs/results/scenes.json。每项 stem 用带前导零的字符串，不带扩展名。可从 test 的任意合格样本选择。未找到时保持 null 并将 confirmed 设为 true。仅第三行可用接近阴天低对比度的样本并设 substitute=true。示例表示三行均已核实无合格样本，请按真实情况填写。
   
```json
{
  "Night": {"stem": null, "confirmed": true, "substitute": false},
  "Glare / Challenge": {"stem": null, "confirmed": true, "substitute": false},
  "Overcast / Haze": {"stem": null, "confirmed": true, "substitute": false}
}
```

2. 运行 `bash run.sh --stage report`，检查图。4.2 四模型采用统一显示阈值 0.25，GT 绿虚线，预测橙色实线并标分数。失败样本使用对应冻结阈值，按漏检、背景误检和错类总数选择不同样本，优先 V2。真实失败不足三张时披露实际数量。
3. 回传 **outputs/results/METRICS_FOR_CHAT.md** 的完整文本即可，不上传图片库或权重。它至多 150 行，每行含标签与 JSON，依次记录审计/划分、环境、降级记录和训练状态、val/test 每模型指标与分类错误、两套网格、配对区间、场景、失败案例、校验和待修问题。若中断，另贴对应日志末尾的异常堆栈。
4. 将收到的纯 JSON 存为 **outputs/results/report_analysis.json**（UTF-8，无 Markdown 围栏）。schema 为对象，下列六个键必填且值为非空中文字符串。2_1 对应路线，2_2 对应 WBF 机制，3_v1 与 3_v2 对应两版验证表现，4_3 对应总结，4_4 对应消融与区间。每条量化结论引用本地实测和表图位置。正文不粘贴工具日志。禁止推断未观测的场景因果。缺文件时自动显示“待最终分析”。正式校验拒绝占位及夸大词。
5. 完成后执行以下命令。报告由原模板副本原位填充，附加图表以高清图嵌入，原九表不增删。LibreOffice 用独立用户配置导出同名 PDF。检查中文字体、跨页、图像可读性和正文引用。自动校验覆盖表结构、关键数字、来源哈希、场景状态、分析文本和 PDF 文件头，不代替逐页目检。

```bash
bash run.sh --stage report --final
bash run.sh --stage validate --final
```

若 LibreOffice 不在 PATH，使用 `--set office=/实际路径/soffice`。若安装后出现中文方框，安装中文字体、刷新字体缓存后仅重建报告。报告及正式提交包独立交付。原 DOCX、训练日志、缓存和本地检查文件均不进入提交 ZIP。

## 7　测试与故障定位

```bash
source .venv_m3fd/bin/activate
python -m py_compile src/*.py tests/*.py
python -m unittest discover -s tests -v
tail -n 80 outputs/logs/all.log
```

单测只用临时合成数据和附带的原模板，覆盖划分、坐标、WBF、严格双半筛选、官方 COCOeval 的完美/空预测、配对累积、提交拒绝条件、断点、报告读回和篡改拦截。未安装 pycocotools 时跳过其集成测试。测试不需要 GPU，也不调用 LibreOffice。正式运行请确保 install.sh 中的检查均成功。

## 8　本机实测交付与附加材料

- 最终报告：`docs/M3FD_多模态目标检测实验报告_LH.pdf`；可编辑 DOCX 在 `full-archive` 分支。
- 正式提交包：`outputs/submissions/LH_M3FD_YOLOv8s_all.zip`。
- 本轮实测摘要：`DELIVERABLES.md`、`outputs/results/METRICS_FOR_CHAT.md`。
- E2 近重复审计：`scripts/e2_near_duplicates.py`；运行结果见 `full-archive` 分支。
- ChatGPT 详细讲解：`docs/M3FD_项目详细讲解_ChatGPT.md`。
- 答辩大纲、审核与独立核验：见 `full-archive` 分支的 `docs/extras/`。
- VS Code 任务：`.vscode/tasks.json`；Python 解释器见 `.vscode/settings.json`。
