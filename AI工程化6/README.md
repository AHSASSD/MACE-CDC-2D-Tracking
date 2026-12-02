# AI工程化6

## G 盘数据的两级寻迹与补轨

用 `两级寻迹补轨.py` 独立运行寻迹和补轨。G 盘原始事件须先按评估流程完成 100 ns 死时间重放，再将实际观测到的 `cell_id`、`hit_id` 和 `d` 存成单事件 NPZ。脚本输出各候选的直丝、确认斜丝、待定斜丝 HitID 和 `origin`。

```powershell
python 两级寻迹补轨.py --multifragment-recovery --event 2452 --input-npz observed_event02452.npz --output tracking_event02452.json
```

`--validated-recovery` 启用直丝短段拼接与斜丝补全。`--multifragment-recovery` 在此基础上增加多段拼接和专用验收器。两步都保护已确认种子的 hit 归属。500 个独立 G 盘事件的同批对照中，粗三维匹配从 14,248/14,907（95.579%）增加到 14,302/14,907（95.942%），假轨率从 2.223% 到 2.321%，克隆从 3 条到 4 条。结果见 [累计独立复验](joint_training/shared_with_d_20261128/additive_pipeline_replication_20261221/summary.json)。

`--circle-growth-recovery` 启用前两步，再对剩余 hit 做圆拟合拓展及固定几何验收。用此参数替换上面命令中的 `--multifragment-recovery` 即可。另 450 个独立事件上，这一步多找回 8 条真轨，增加 4 条假轨，克隆保持 3 条。局部替换仍在实验阶段。结果见 [圆拟合拓展独立对照](joint_training/shared_with_d_20261128/joint_growth_candidate_gate_20261222/summary.json)。

省略补轨参数时，独立寻迹入口采用 `--multifragment-recovery`。

**2026-11-07新增：保护直丝的粗三维斜丝选点与GenFit交接。** 已参考用户提供的Z.L. Yu三维实现，接入有限斜丝与R及R±d圆柱面的交点、纵向一致性、有限直丝z范围和斜丝竞争。精确拟合仍交给GenFit。200验证事件选方案并复核后，固定300测试事件中79,876个直丝hit全部保留，直丝真轨效率95.3051%保持不变；确认斜丝在有效直丝候选内纯度99.0863%→99.4620%，但进入确认集的正确斜丝94,786→91,695，体现了允许舍弃部分斜丝的取舍。成员达标的粗三维种子8,262/8,818=93.6947%，假种子3.3902%、克隆0.0234%；这些不是GenFit精确拟合成功率。报告见 [粗三维斜丝选点与GenFit交接](joint_training/local_evaluation_epoch126_20261107/coarse_3d_v4_fast_report/粗三维斜丝选点与GenFit交接.md)。

新入口：`python STEP18_粗三维寻迹与GenFit导出.py --event 9408 --output genfit_event09408.json`。默认第126轮，输出全部受保护直丝、确认/待定/剔除斜丝、有限丝段端点、漂移距离、粗位置/方向和多个纵向初值。GenFit成员列表不自动包含待定斜丝，未形成粗种子的直丝候选仍保留。已用无truth字段的输入核对实际导出与验证结果一致。

**2026-11-07最新权重对比已完成：服务器验证损失最佳权重为第126轮。** 在同一1500测试事件、同一80%纯度/50%完整度口径下，第126轮直接连通分量分组效率47.8254%、假轨率28.1693%；原两级流程95.3504%、2.8872%；改进联合流程95.5791%、2.8672%。相对第95轮同联合流程净多匹配475条真轨、假轨1283→1259条，但克隆16→17条，克隆未改善。报告与成对置信区间见 [新旧模型与寻迹流程对比](joint_training/local_evaluation_epoch126_20261107/model_comparison_v1/新旧模型与寻迹流程对比.md)。联合流程固定沿用第95轮候选校准器和阈值，未按新测试结果调参。

推理入口已支持显式选择新快照：`python STEP4_联合寻迹推理.py --snapshot local_evaluation_epoch126_20261107 --event 4779 --output inference_epoch126_04779.json`。入口验证新权重、数据、几何、冻结校准器及源码哈希；默认第95轮仍保留以兼容原调用。

**2026-11-07后续实测：已找到并实现更好的保守联合方案。** 固定第95轮GNN，联合候选池、候选可靠性校准与保护基线的成员选择在额外300验证事件复核后，完整1500测试事件的寻迹效率从94.0815%提高到94.5142%，假候选1307降到1283，克隆18降到16。报告见 [联合寻迹最佳已验证方案](joint_training/local_evaluation_epoch095_20261107/joint_tracking_improvement_report/联合寻迹最佳已验证方案.md)。本轮未使用skills。

可用推理入口为STEP4_联合寻迹推理.py：仅从事件NPZ读取cell_id、hit_id和d，输出独立HitID成员集合及二维几何信息；不读取truth或任何时间字段。调用示例：`python STEP4_联合寻迹推理.py --event 4779 --output inference_event_04779.json`。默认使用已经冻结验证的第95轮GNN与对应候选校准器，不支持随意混用其他权重。

2026-11-07已下载并固定服务器验证损失最佳的第95轮模型，完成1500测试事件边关联、200验证事件寻迹方案比较及1500测试事件冻结方案复测。报告见 [最新模型效果与寻迹改进报告](joint_training/local_evaluation_epoch095_20261107/最新模型效果与寻迹改进报告.md)。边宏F1为88.27%；原两级寻迹效率94.08%、假候选比例3.02%、克隆比例0.0416%。碎片修复、剩余恢复和四组阈值未在验证复核中同时改善三项指标，默认保留原方案。

作业1528054已到期，完整断点到95轮，第96轮未完成，尚未达到200轮，不能宣布收敛。早间核查时无运行GPU作业；后续实时配额以squeue为准。本次测试在本机完成，未申请新GPU配额。

当前远程训练已启用正式Slurm步骤、自动断点恢复与授权止损策略，参见 [无人值守训练守护](无人值守训练守护.md)。

服务器当前采用图分片缓存、预取/异步传输和自适应部分重算；具体配置与实测见 [服务器训练加速说明](服务器训练加速说明.md)。正式网络结构及输入保持不变。

**正式流程已重建，入口与设计说明见 [模型与数据约定](模型与数据约定.md)。** 正式代码为 common.py、STEP1_生成AI6数据集.py、STEP2_训练模型.py、STEP3_推理评估.py；新数据位于 joint_event_dataset，新训练位于 joint_training。使用显式斜丝倾斜角，hidden=256、8次消息传递，全量重新制集并从随机初始化训练。

第51轮联合模型已完成本机快照评估，以及200个固定验证事件的两级寻迹试验。入口为STEP4_本机快照评估.py、STEP5_两级寻迹.py；后者先联合预测，再做AA严格/宽松两级寻迹，最后以AS/SS及有限丝段几何必要条件分配斜丝。它尚不包含完整三维拟合。结果见 [两级寻迹可行性评估](joint_training/local_evaluation_epoch051_20261106/two_stage_validation_v1/两级寻迹可行性评估.md)。实验事件、参数、权重和代码哈希已固定，后续新模型可复用同一评估入口。

用户后续明确当前优先找出同轨hit成员、暂缓昂贵三维拟合。STEP6_联合两级分组.py用于无拟合的高置信核心与剩余hit竞争分组，和STEP5在相同200个验证事件比较。三维拟合草稿_暂未启用.py仅是未验证草稿，未接入任何运行入口。成员分组结果不代表三维参数或动量已经重建。

该首版无拟合分组的验证效率63.09%、假候选18.13%，尚弱于STEP5的93.95%、3.72%。暂以STEP5二维验收＋联合斜丝归属作为效果较好的成员基线；不新增运行三维拟合。无拟合实验是对照，不作为生产替换。

用户随后确认拟合可作为成员合理性的判断依据。STEP5仍保留二维拟合；STEP7_三维几何验收试验.py仅用小样本独立检查有限丝段三维距离和纵向约束，不替换成员基线。三维草稿已通过与独立标量最小化器的距离比较及非退化合成参数恢复检查，仍不具备正式三维寻迹验收结论。上文暂缓三维拟合属于此前决策记录。

以下内容是上一轮 hidden=64 的历史探索记录，不是正式 AI6 模型定义、正式训练结果或最终验收结论。

## 历史探索记录

本目录从 AI工程化4 - 副本读取原始 CSV、几何生产清单、事件划分和基线权重，不修改原项目。当前是小规模方法验证，不代表全量训练或完整三维重建。

## 输入与实现

- 每个 EvtID 整体处理；固定随机种子 20261105，从既有划分抽取 128 train / 32 validation / 32 pilot test。
- d 直接使用既有带误差值；不添加误差、不使用任何时间字段。Good 与 CreatProc 过滤保持原完整事件流程一致。
- CellID 仅定位几何；HitID 保留独立记录身份，不作为网络特征。重复击中同一丝不会被去重。
- 12 维节点：丝参考 x/y/r、d、方位正余弦、u/v/w、长度、丝类型、归一化半径。末项与已有半径特征冗余，首轮保留以冻结实验配置。
- 11 维边：参考半径差、参考横向距离、方位差及距离归一化方位差、共同有限 z 范围内最小横向距离及其 z、共同半长、d 差、方向点积、两端丝类型。
- 在 z=0 参考点及归一化方向、丝长约定下，使用两丝共同有限 z 范围内最小横向距离 <=120 mm 建边。参考点绝不作为斜丝的真实 hit 位置进行圆拟合。此规则仍是宽松局部候选，不等于三维径迹兼容性判据。
- 网络复用原 InteractionNetwork，hidden=64、3 次消息传递；联合网络与旧 hidden=256、8 次传递的基线容量不同，不能将结果差异全部归因于是否加入斜丝。
- BCE 标签仅为同一事件中的同 TrkID；真值不参与特征或建边。

## 已完成检查

`check_joint.py` 检查重复 CellID 的独立 hit、输入记录顺序不变性、真值/时间变化不影响输入，以及有限前向反向。

`audit_graphs.py` 对验证集进行仅评分用真值诊断。首轮 957 条至少有 5 个直丝 hit 的真轨全部保持图内连通。节点度数中位数 106、95 分位 194。全对同轨边覆盖不等于局部相邻真边召回。

## 实验目录

- `pilot_v1/`：8 轮 GPU 训练，数据缓存、原始 CSV/几何/基线哈希、划分、检查点、测试报告。
- `mean_ablation/`：仅将消息求和改为按入度取均值，固定相同初始化种子与 8 轮训练，仅验证，不重新测试。
- `extended_sum/`：从 pilot 最佳模型继续训练；保存 3 轮检查点后，因 GPU 接近满显存且长时间不推进，停止该训练进程。
- `cpu_extension/`：从上面的 last.pt 继续本机 CPU 训练，完成两轮后保存权重；优化器重新初始化。
- `memory_safe_gpu/`：从 CPU 阶段最后权重继续训练 24 轮；反向重算边 MLP 激活，限制 CUDA 进程显存预算，并释放事件间缓存。输出和梯度等价性已验证。此目录保存最终检查点、独立测试结果与比较图。
- `evaluate_fresh.py`：训练/阈值冻结后，从原 test 划分抽取另一批未见过的 32 个事件进行一次评估；明确排除 pilot test。

首轮 sum/mean 的最佳验证 AA/AS/SS 宏 F1 分别为 0.56066 / 0.55492，因此暂时保留 sum。pilot 测试 AA/AS/SS F1=0.6172/0.4453/0.3913，基线 AA F1=0.8966。此时联合模型不优于基线。后续选择只依据 validation，pilot test 视为已暴露探索集。

## 评分限制

本轮主要验证 hit 关联。候选评分对两模型使用同一连通分量解码器，候选至少包含 5 个直丝 hit，以直丝 purity/completeness 均 >=70% 匹配；真轨分母只由直丝决定。最终独立评估时，候选阈值另行仅按验证集上的 (matched -0.25*fake -0.25*clones)/truth 选择，不直接沿用边 F1 阈值；记录见 decoding_validation.json。此解码器容易受少量假边串联影响，结果不得替代原项目两级寻迹的正式性能。报告另列斜丝纯度/完整度、假候选、克隆和耗时；斜丝完整度仅对成功匹配候选计算，应与总匹配率一起阅读。

没有将斜丝参考位置送入直丝漂移圆拟合。当前没有三维拟合成功率和动量结果；在关联质量足够之前，不宣称已完成三维重建。

## 复现

在 PowerShell 中执行：

```powershell
$python = 'D:\amancoda\envs\pytorch\python.exe'
$work = 'D:\pycharm\root操作\AI工程化6'
& $python "$work\check_joint.py"
& $python "$work\joint_experiment.py" --train 128 --validation 32 --test 32 --epochs 8 --run another_pilot
& $python "$work\joint_experiment.py" --reuse pilot_v1 --aggregation mean --epochs 8 --run another_mean --skip-test
& $python "$work\joint_experiment.py" --reuse pilot_v1 --initialize cpu_extension/last.pt --epochs 24 --run another_memory_safe --device cuda --memory-safe
& $python "$work\evaluate_fresh.py" --run memory_safe_gpu --events 32
& $python "$work\make_report.py"
```

新 run 名必须尚不存在，防止覆盖。缓存读取使用 torch.load(weights_only=False)，只应加载本地可信缓存。全量预处理不能直接沿用当前内存内缓存实现：全量联合图可能占数十 GB，当前磁盘余量不足，应先改成逐事件分片和惰性读取。

## 关闭应用

用户明确要求首次训练开始半小时后关闭 Endfield 与 MaaEnd。原始截止时间保存在 pilot_v1/training_started.json；当前独立隐藏进程运行 close_requested_apps.py，PID 见 app_close_helper.pid。它即使在训练结束或切换训练阶段后仍按原截止时间执行，并将进程关闭结果写入 app_close_result.json。训练开始时间不会因后续实验而重置。
