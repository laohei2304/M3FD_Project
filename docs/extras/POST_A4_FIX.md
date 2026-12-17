# A4 之后的复现性补齐

A4/独立核验指出：实际环境记录为 OpenCV 5.1.0.95，而 A1 的 requirements 原约束为 `<5`；实际 Pillow 为 13.0.0，而原约束为 `<13`。

已完成但不改变指标的修正：

- `requirements.txt`：改为 `opencv-python>=4.10,<6`、`Pillow>=10,<14`，覆盖实际运行版本。
- `install.sh`：默认固定到本机验证过的官方 cu128 组合 `torch==2.11.0` + `torchvision==0.26.0`；仍允许 `TORCH_INDEX` 覆盖。
- `outputs/logs/requirements.lock`：由实际虚拟环境 `pip freeze` 生成。
- 新增 `.vscode/settings.json` 与 `.vscode/tasks.json`，指向 `.venv_m3fd` 并提供分阶段运行任务。
- 重新运行 `pip check` 与 `py_compile` 通过；未改动源代码、权重、数据划分、指标或报告。

因此，独立核验中唯一的环境版本风险已关闭。
