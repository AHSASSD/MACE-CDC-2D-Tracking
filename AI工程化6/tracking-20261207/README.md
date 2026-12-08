# AI6 直丝与斜丝联合寻迹

便携包含默认寻迹入口、主辅模型权重、恢复门控、丝几何和一个示例事件。默认流程为含 `d` 联合打分、直丝二维分组、斜丝粗三维确认、多片段补轨和整轨占点。

## Windows 运行

解压后双击 `run-demo.cmd`。脚本优先尝试已激活的 Conda 环境、当前 Python、其 Conda 安装下的已有环境及随包目录中的 `.venv`。如果都没有所需的依赖，才用本机 64 位 Python 3.10–3.12 创建 `.venv`，并联网安装 CPU 版 PyTorch 和依赖。结果写入 `result.json`，重复运行会另存带时间的结果。

已有 Python 环境也可安装 `requirements.txt` 后运行 `python -X utf8 run_demo.py`。需使用自己的 GPU 环境时，直接调用寻迹入口。

## 寻迹自己的事件

```powershell
.venv\Scripts\python.exe -X utf8 两级寻迹补轨.py --event 42 --input-npz my_event.npz --output my_tracks.json
```

输入 NPZ 包含等长的一维数组 `cell_id`、`hit_id`、`d`。丝编号对应随包几何，命中编号在事件内唯一，漂移距离单位为毫米。传入探测器实际可见命中，原始模拟命中应先完成相应的死时间重放。输出记录候选的直丝命中、确认斜丝、待确认斜丝、来源和粗三维种子状态 `seed_ready`。输出文件路径须尚未存在。

## 研究对照

默认入口用普通标签第 42 轮构建主图，在多片段补轨阶段逐边取第 42 轮和共享兼容标签第 41 轮的最大分，沿用现有几何和整轨门控。初始 AA 严格、宽松阈值依次为 `0.675`、`0.55`。如需用同一融合配置复查旧阈值，可加 `--aa-thresholds 0.70 0.575`。运行旧版可加 `--multifragment-recovery`。参数空间双头网络使用另一组冻结的联合模型和补轨配置，在两个不重叠的测试批次中，加入双头网络后比该实验的已有补轨增加 4 条匹配真轨和 5 条假轨。这个数字属于研究对照。双头网络和分段寻迹脚本位于 [GitHub 版本目录](https://github.com/AHSASSD/MACE-CDC-2D-Tracking/tree/main/AI%E5%B7%A5%E7%A8%8B%E5%8C%966/tracking-20261207)，完整对照复跑需要单独准备原测试数据和中间缓存。
