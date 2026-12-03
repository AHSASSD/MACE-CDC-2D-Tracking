# MACE CDC 快速运行包

- 默认运行入口是 `python -m mace_tracking`。检查输入格式、输出字段和稳定权重信息时从 README 开始。
- `assets/example_event.npz` 是从仓库原先公开的示例事件派生的单事件测量，只含 CellID、HitID 和 d。
- `assets/epoch24.pth` 保持与稳定发布相同的 SHA-256。
- 训练、基线备份和实验目录在 `archive/full-research-20261203`。评估指标及匹配口径见 `docs/results.md`。
