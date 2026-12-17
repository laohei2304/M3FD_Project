# M3FD E1 补丁 · A1 → E1

适用 A1 的 M3FD_Project.zip（SHA256 2b8e972e9b6ae15218ecf1e5c2a7b4a60e7a9e96d9b1f095bf3cadde86909beb）。安装按文件内容匹配，只检查涉及的 .py 文件。原 15 个测试全部保留，原合成夹具只补一行 thresholds。新增 9 个测试。

## 顺序

等当前 bash run.sh --stage train **正常退出**，然后在 M3FD_Project 根目录执行以下命令。假定压缩包在工程上一级目录。如用过 --set paths.output=其他目录，在 apply.py 的每次调用后都追加 --output 其他目录，确保检查的是同一把锁。运行期间不要并发启动训练或流水线。不要使用 patch 直接绕过锁。用 Linux 自带的 GNU patch 和已装好的 Python 3.12 虚拟环境，无需更新依赖。

```bash
unzip ../M3FD_E1_Patch.zip
source .venv_m3fd/bin/activate
python E1_patch/apply.py --check &&
python E1_patch/apply.py --apply &&
python -m py_compile E1_patch/apply.py src/*.py tests/*.py &&
python E1_patch/apply.py --test &&
python E1_patch/apply.py --verify-run
```

--test 调用 unittest 的 discover，一次运行全部 24 项。跳过任何测试都返回非零。标准等价的发现命令是 `python -m unittest discover -s tests -v`，标准命令会允许跳过。测试含小型临时合成数据生成，完全不需要真实数据和训练。--verify-run 只读现有导出目录、划分摘要、training.json、best.pt 的 SHA256 和训练记录，检查文件名集合和实际轮次。它不解码 test 图，不计算指标，也不加载模型。完成后再进入 `bash run.sh --stage fuse`。不要为安装本补丁重跑 prepare、smoke、train 或 all。

## 文件和分项验证

每条命令从工程根目录运行。已经完成 --test 时无需重复执行。

| 项 | 修改 | 单独验证命令 |
|---|---|---|
| P1 #1 | src/prepare_data.py 仅在新导出后核对两模态目录、缺失、残留与跨集重复。现有数据用 --verify-run 检查 | `python -m unittest discover -s tests -p test_e1.py -k test_01 -v` |
| P1 #2 | src/evaluate.py、src/predict.py、src/build_report.py 负结果只测 RGB、IR、V1，V2 复用完整成本记录并注明 | `python -m unittest discover -s tests -p test_e1.py -k test_02 -v` |
| P1 #3 | src/utils.py、tests/test_project.py 冻结参数、负结果状态、四个阈值与 val 逐项核验 | `python -m unittest discover -s tests -p test_e1.py -k test_03 -v` |
| P1 #4 | src/train_branches.py、src/utils.py 新任务增加返回凭据，核验连续轮次、有限数、日志和完成记录，允许早停 | `python -m unittest discover -s tests -p test_e1.py -k test_04 -v` |
| P1 #5 | src/infer_flir.py、src/validate_submission.py 缓存签名绑定代码、数据源、冻结文件、划分和类别映射，校验时复算 | `python -m unittest discover -s tests -p test_e1.py -k test_05 -v` |
| P2 #8 | src/summary.py 仅在 complete 且摘要通过后输出 test、失败案例、场景和报告状态 | `python -m unittest discover -s tests -p test_e1.py -k test_08 -v` |
| P2 #9 | src/build_report.py、src/validate_report.py 生成时绑定 DOCX 与 PDF，校验时不自动重新生成绑定 | `python -m unittest discover -s tests -p test_e1.py -k test_09 -v` |
| P2 #10 | 同上，results/figure_manifest.json 记录源 JSON、图表和报告哈希，并核对 DOCX 内嵌图 | `python -m unittest discover -s tests -p test_e1.py -k test_10 -v` |

## 安全和兼容范围

- 安装器在指定输出目录尝试非阻塞获取已有 logs/pipeline.lock。该锁由 A1 的 run.sh 入口持有。直接调用单个训练脚本或其他输出路径的作业不一定持有这把锁，请以训练进程确实结束为准。
- 安装器在临时目录应用 changes.diff、检查 hashes.json 和语法，再备份到工程根目录 .e1-backup/，只替换 10 个 src 文件和 2 个 tests 文件（含 1 个新增）。同版本重复应用无改动。发现本地编辑、补丁不完整或校验失败时保留现场。不要强制覆盖。
- 不回填既有训练的返回凭据。A1 已完成记录兼容；已有 last.pt 不可续训且无 done.json 和正常返回凭据时将停止自动认定完成，先查日志。当前运行不受新规则追溯干预。
- 不改变训练超参数、划分、WBF 公式、AP、bootstrap 或 test 锁。P2 #6 未改。源 ZIP 校验共用 #5 的签名。该补丁按本次训练完成、首次 fuse 之前设计。已有的旧冻结结果不自动改写。旧 FLIR 缓存不会被新签名混用。旧报告需在正常报告阶段重建以获得配对凭据。
- 归档中的报告测试只验证哈希、嵌入图片及来源对应关系，PDF 用临时字节构造，不能替代真实 LibreOffice 导出和版面检查。未执行任何真实训练、推理、评测。
- 如需撤销，在没有流水线运行时从根目录执行 `python E1_patch/apply.py --rollback`。只恢复源码和测试，保留备份，不回滚数据和已产生指标。建议在进入 fuse 前完成应用和验证。
