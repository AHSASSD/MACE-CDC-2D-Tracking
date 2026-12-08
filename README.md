# MACE CDC 直丝与斜丝联合寻迹

## AI6 多片段补轨运行版

[下载便携包](https://github.com/AHSASSD/MACE-CDC-2D-Tracking/releases/download/ai6-tracking-20261208-fusion-r2/mace-cdc-ai6-20261208-fusion-r2.zip) · [本版代码与说明](AI工程化6/tracking-20261207/)

新版默认使用第 42 轮建主图、第 42 和 41 轮最大分补轨。初始 AA 严格、宽松阈值为 `0.675`、`0.55`。下载解压后双击 `run-demo.cmd`，或在仓库根目录直接运行同名入口。

以下是第 24 轮快速运行包的使用说明。

快速运行包内含第 24 轮稳定权重、探测器丝几何和一个示例事件。默认用 CPU 运行，输出每条候选径迹的直丝命中、已确认斜丝、待确认斜丝和粗三维种子状态。

## 运行示例

1. 从 [快速运行包发布页](https://github.com/AHSASSD/MACE-CDC-2D-Tracking/releases/tag/ai6-quickstart-v1) 下载 `mace-cdc-quickstart.zip` 并解压。
2. Windows 安装 Python 3.10–3.12 后双击 `run-demo.cmd`。第一次运行会创建虚拟环境并下载依赖。打开同目录下的 `result.json` 查看结果。

已有 Python 环境，或使用 Linux 和 macOS，可在解压目录执行

```text
python -m pip install -r requirements.txt
python -m mace_tracking
```

## 使用自己的数据

```text
python -m mace_tracking --input my_event.csv --output my_tracks.json
```

输入一个事件。CSV 字段为 `CellID`、`HitID`、`d`。也可传入包含 `cell_id`、`hit_id`、`d` 一维数组的 NPZ。漂移距离以毫米计，命中编号在事件内唯一。输入应为探测器实际可见命中，已按需要完成外部死时间处理。使用其他探测器丝图时，可用 `--geometry` 提供按丝编号索引、列为 `x,y,u,v,w,length` 的 NPY 文件。

`seed_ready=true` 表示已形成可交给后续拟合的粗三维种子。脚本同时保留有直丝候选但斜丝证据仍不足的径迹。

## 效果与研究代码

在无噪音的 400 个新事件中，第 24 轮粗三维种子效率达到 **96.38%–96.50%**。带合成噪音的 150 个事件中为 **96.29%**。每组对比、匹配口径、假轨和克隆变化见 [结果说明](docs/results.md)。

[完整训练和实验目录](https://github.com/AHSASSD/MACE-CDC-2D-Tracking/tree/archive/full-research-20261203) · [噪音补轨实验发布](https://github.com/AHSASSD/MACE-CDC-2D-Tracking/releases/tag/ai6-noise-experiments-20261203)
