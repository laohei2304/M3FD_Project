# M3FD 多模态目标检测最终交付清单

> **仓库版本说明（2026-12-17 精简）：** `main` 只保留源码、测试、报告 PDF、ChatGPT 讲解、关键指标和 FLIR 提交包；可编辑 DOCX、权重、完整图表/日志/审核材料及全部中间结果在 `full-archive` 分支，本地备份在 `M3FD_Backups/`。以下完整清单对 `full-archive` 分支有效；在 main 上不可见的历史产物请切换到该分支查看。

实验人：LH　｜　完成日期：2026-12-17（Asia/Shanghai）　｜　项目根：`M3FD_Project/`

## 1. 先看这三个文件

| 用途 | 文件 | 状态 |
|---|---|---|
| 正式 FLIR 提交包 | `outputs/submissions/LH_M3FD_YOLOv8s_all.zip` | 校验通过（15 MB；4 JSON + README.txt） |
| 实验报告（可编辑） | `docs/M3FD_多模态目标检测实验报告_LH.docx` | 见 `full-archive` 分支，已通过本地校验 |
| 实验报告（版式固定） | `docs/M3FD_多模态目标检测实验报告_LH.pdf` | final，14 页 |

提交包 SHA256：`87afcb41b5ccc4c7908c3d9596c46758c09f0508821187dcb7122c3f86f95ab6`
报告 DOCX SHA256：`e5bd4ad939abdaaf4595c593b7e50e357b938a6df2460d685751c2f9629771c6`
报告 PDF SHA256：`9112b4998e9ea0f7647232593affb973a234960a74c3d7401dd7f0dc8ddd6505`

## 2. 运行环境

- Linux，NVIDIA GeForce RTX 5060 Laptop GPU 8 GB，AMD Ryzen 9 8945HX，30.6 GiB RAM
- Python 3.12.16，PyTorch 2.11.0+cu128，torchvision 0.26.0+cu128，CUDA 12.8
- Ultralytics 8.4.244，NumPy 2.5.5，pycocotools 2.0.11，OpenCV 5.1.0.95，Pillow 13.0.0
- 实测依赖快照：`outputs/logs/requirements.lock`
- `install.sh` 已固定本机验证过的 cu128 组合；`requirements.txt` 已覆盖实测版本。
- VS Code 配置：`.vscode/settings.json`、`.vscode/tasks.json`（Python 解释器指向 `.venv_m3fd`，任务可选择阶段）。

## 3. 数据与划分

- M3FD：4,200 对 RGB/IR，34,407 个框；六类：People 11,477、Car 18,296、Bus 700、Motorcycle 521、Lamp 2,405、Truck 1,008。
- 原图分辨率：1024×768 共 3,926 对，其余 274 对为其他八种尺寸；Vis/Ir 逐对同尺寸。
- 数据质量：2,284 个 XML 的 `<filename>` 与图像 stem 不一致，按 stem 配对；空标签/裁剪/丢弃框均为 0；truncated=2,873，≤1 px 框=1。
- 划分：固定 seed 42，多标签迭代分层，train 2,940 / val 630 / test 630（70/15/15）。
- 数据 SHA256 与统计：`outputs/data/split.json`、`outputs/data/audit.json`。 

## 4. 训练与验证选择

- 两分支均为 YOLOv8s（COCO 初始化），输入 640×640，实际 batch 8，100 epochs，AMP；未触发降级。
- 自动优化器为 AdamW，参数组实际初始学习率 0.001；显存峰值约 1.83 GiB/支；单轮中位耗时 RGB 23.39 s、IR 23.80 s。
- V1 在 val 上从 9 组 WBF 配置中选择：RGB/IR 等权 0.5/0.5，IoU=0.60。
- V2 在固定 IoU=0.60 下对 A/B 两组各搜索 0.3/0.5/0.7；9 组均未在两个验证半集上同时超过 V1，**负结果，回退 V1**（无新增训练）。
- 选参/冻结逻辑：`outputs/results/metrics_val.json`、`outputs/results/frozen.json`。

## 5. 最终测试结果（M3FD test 630 对，冻结后单次）

| 模型 | mAP@0.5 | mAP@0.5:0.95 | P | R | FPS | Params | GFLOPs |
|---|---:|---:|---:|---:|---:|---:|---:|
| RGB Only | 0.8141 | 0.5392 | 0.8537 | 0.7807 | 200.87 | 11,137,922 | 28.66 |
| IR Only | 0.7760 | 0.5069 | 0.8489 | 0.7324 | 200.75 | 11,137,922 | 28.66 |
| V1.0（WBF 等权） | 0.8399 | 0.5639 | 0.8036 | 0.8271 | 93.59 | 22,275,844 | 57.32 |
| V2.0（回退 V1） | 0.8399 | 0.5639 | 0.8036 | 0.8271 | 93.59 | 22,275,844 | 57.32 |

- V1 相对 RGB/IR 的 mAP@0.5:0.95 分别提升 2.47 和 5.71 个百分点。
- 每类 AP@0.5（test，V1）：People 0.8387、Car 0.9166、Bus 0.8556、Motorcycle 0.7320、Lamp 0.8350、Truck 0.8616。
- V2 与 V1 逐图预测相同；V2−V1 的配对 bootstrap ΔmAP 为 0，95% CI [0,0]。
- 指标来源：`outputs/results/metrics_test.json`、`bootstrap.json`、`test_predictions.json`。

## 6. E2 近重复审计（当前固定划分）

- 主阈值：dHash≤6、pHash 变体≤8、灰度 MAE≤12，同时满足才计候选。
- train-test：3,290 对候选（1,852,200 个组合）；test 中 300/630（47.62%）至少与一张 train 图匹配；两集之间像素级完全相同 0 对。
- 这是**视觉相似候选**，不能解释为数据泄露率，也不能据此估计 mAP 偏差；本次未据此重划、选模或调参。
- 全文：`outputs/results/near_duplicate.md`、`docs/E2_近重复审计.md`；工具：`scripts/e2_near_duplicates.py`。
- 报告 4.3 已把该审计作为泛化局限写入。

## 7. FLIR 推理交付

- 只交一个 `outputs/submissions/LH_M3FD_YOLOv8s_all.zip`，根目录五个文件：四个 split JSON + README.txt。
- 统计：

| split | 图片数 | 预测框数 | 零检测图 |
|---|---:|---:|---:|
| images_rgb_val | 1,085 | 55,091 | 7 |
| images_thermal_val | 1,144 | 32,787 | 42 |
| video_rgb_test | 3,749 | 183,431 | 337 |
| video_thermal_test | 3,749 | 114,970 | 417 |
| 合计 | 9,727 | 386,279 | 803 |

- 映射：People→1、Car→3、Bus→6、Motorcycle→4、Lamp→10、Truck→8；其余类别未训练、不输出。
- 逐图原图绝对像素 xywh，score≥0.001，每图每类最多 100 框；按 score 降序；UTF-8 无 BOM。
- 386,279 个预测框的 schema/ID/bbox/分类/分值/排序/上限检查由 `validate_submission.py` 和 ChatGPT 独立核验通过（实际文件）。
- FLIR 无标签，不计算 mAP；零检测图不等于漏检率。

## 8. 报告与附件

- 报告：14 页，严格使用原模板 9 张表；4.1 test 四模型表；4.2 三个真实场景（Night 00605、Glare 02123、Haze 00783，均人工核实、无替代）；4.3 含 E2 审计；4.4 含 val 消融与 bootstrap；附录含分类/尺寸/成本、曲线、PR、混淆矩阵、场景全幅、失败例、复现说明。
- 补充材料：
  - `docs/report_analysis.json`（最终报告分析 JSON）
  - `docs/M3FD_项目详细讲解_ChatGPT.md`（ChatGPT 项目详细讲解，含 3 分钟讲稿与 8 个答辩问题）
  - `docs/extras/FINAL_AUDIT.md`（A4 审核）
  - `docs/extras/defense_slides.md`（15 页答辩大纲与高风险问答）
  - `docs/extras/INDEPENDENT_VERIFICATION.md`（实际 ZIP/PDF 独立核验，结论 PASS；仅有非阻塞排版小问题）
  - `docs/extras/POST_A4_FIX.md`（OpenCV/Pillow 依赖范围与 install.sh 的复现性补齐）
  - `docs/extras/E1_patch_README.md`、E1/E2 patch 包
- 独立核验：提交包与 PDF 的 32 个主表指标全部一致；386,279 个预测框全部通过字段/ID/边界/排序/上限检查；无阻塞问题。

## 9. 复现命令

```bash
cd M3FD_Project
bash install.sh
source .venv_m3fd/bin/activate
# 数据 ZIP 放到 inputs/ 后：
bash run.sh --stage prepare
bash run.sh --stage smoke
bash run.sh --stage train
python E1_patch/apply.py --check && python E1_patch/apply.py --apply
python E1_patch/apply.py --test && python E1_patch/apply.py --verify-run
bash run.sh --stage fuse
bash run.sh --stage eval
bash run.sh --stage flir
python scripts/e2_near_duplicates.py --workers 2
# 核对/填写 scenes.json 与 report_analysis.json 后：
bash run.sh --stage report --final
bash run.sh --stage validate --final
```

本交付目录已经执行过上述流程并保存了产物；复现实验请使用独立副本，不要覆盖当前冻结的 test 记录。

## 10. 仍需注意

- 本实验 test 为一次性自建划分；E2 显示场景相关候选较多，泛化结论有限。未做多次重划/多随机种子训练。
- 报告有少量非阻塞排版问题（2.3 表跨页、4.2 表头未重复、Motorcycle 表头换行等），不影响指标、文件校验和提交。
- ChatGPT Plus 5 小时额度为平台按模型/任务/算力动态计量，不能由提示词精确保证归零；本轮已用额度完成工程生成、E1/E2、A3/A4 与实际文件独立核验，最终交付不依赖剩余额度。
