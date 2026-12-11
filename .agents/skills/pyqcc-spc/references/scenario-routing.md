# SPC 场景路由与选型矩阵

## 输入先分类

1. 目标是排序已有缺陷类别 → `pareto_analysis`。按时间判断过程变化则继续。
2. 同一件或同一子组的多项指标相关 → 保留配对，用 `mqcc`。互不关联的特性分别建图。
3. 连续测量 → 先确认真实取样单位；单值用 `xbar_one`，合理子组按散度配均值图。观察很小、持续的均值偏移，再配 EWMA/CUSUM。
4. 一件产品只有通过/失败两种结论 → 二项 `p/np`。一件产品可记录多个缺陷 → 泊松 `c/u`。记录的是相邻稀有事件间检验机会数 → `g`。
5. 要比较抽样量对指定偏移的检出概率 → 从等样本量基线走 `oc_curves`。若要制定整批接收抽样、AQL 或生产者/消费者风险，先明确验收抽样模型与允收数。
6. 要做能力判断 → 查图纸规格、目标、时期和两张控制图，再进入能力路线；跨批的整体波动用 Pp/Ppk。

## 计量与多变量

| 现场结构 | 基线 / 推荐方法 | 特殊情况和行动 |
|---|---|---|
| 每时点只测一件，破坏性检测、小批量 | `xbar_one(std_dev="MR", k=2)`，逐件时间序列 | 输出 `k` 和间隔；工艺混批、非等时距或自相关会改变 MR 的解释；若用 `SD`，说明估计口径 |
| 通常 2–10 件的合理子组，组大小接近 | 先 `R` 后 `xbar`，`UWAVE-R` 作为起点 | 每组至少两件。看实际组大小生成的阶梯限，10 为选型经验值 |
| 合理子组明显变大或组大小差异大 | 先 `S` 后 `xbar`；`UWAVE-SD`，或根据共同组内方差假设采用 `RMSDF` | `RMSDF` 合并组内自由度。记录两个结果实际采用的方法；超过 25 时仅均值图的默认方法自动切换 |
| 不等组大小，仍希望用校正极差 | 在 `R` 及 `xbar` 显式 `std_dev="MVLUE-R"` | qcc 模式依赖两张极差表；新分析优先 exact。若改按组内 S 加权，明确 `MVLUE-SD` |
| 有独立的已知过程 σ | 在计量图用 `std_dev=数值`，注明来源和适用期 | 若只有小部分组缺重复，不把这些组偷偷设成已知 σ；留存补测、重组或独立基线依据 |
| 一个多列矩阵混有单值或全缺测组 | 核查抽样设计、漏测与子组标识 | 空组保留追溯；变组大小允许 NaN 填充，但单值组不能估计组内方差。首次基线组数少于 25 时提示覆盖工况，不自动否决 |
| 持续微小偏移 / 连续流 | 基线确定后 `ewma(lambda_=0.2)` 或 `cusum(se_shift=1, decision_interval=5)` 作起点 | λ 与采样频率、目标偏移协商。参数冻结后续算监控段；先检采样间隔和自相关，不把多个高相关报警当独立证据 |
| 同时监控多个配对测量，每组一件 | `mqcc(type="T2.single", pred_limits=True)` | 保留变量顺序、单位、样本配对，校准 Beta、预测 F；共线/奇异须核查重复特征和基线自由度 |
| 同时监控多个配对测量，每组有重复 | `mqcc(type="T2", pred_limits=True)`，估计池化组内协方差 | 三维输入轴顺序为组×组内重复×变量。两变量同时生成控制椭圆，预测决策回到监控 T² |
| 外部已验证的总体均值与协方差 | `parameter_mode="known"` 加 `center`、`cov` | 两者必须来自独立依据。已知模式允许成行全缺测的填充重复，每组至少一个完整配对；残缺向量、奇异协方差先调查 |

**模式判定。** 新建单变量分析明确 `mode="exact"`；R qcc 2.7 重放明确 `"qcc"`。`d2` 查表至 25，`d3` 至 50；只在调用这些常数的分支触发。`xbar` 的默认方法切换在两种模式中都存在。`mqcc` 独立使用 `parameter_mode`。

## 计数、分母与过度离散

| 分子 | 分母或机会 | 选择 | 门禁 |
|---|---|---|---|
| 不合格品数 | 固定检验件数 | 报告个数用 `np`，报告比例用 `p` | `overdispersion_test(counts, size=逐组检验数, type="binomial")` |
| 不合格品数 | 变检验件数 | 通常 `p` | 按相同检验数分层看二项离散。直接汇总原始计数会混入分母变化 |
| 缺陷总数 | 等面积、等时长或等机会 | `c` | 各期规模可比时用 `overdispersion_test(counts, type="poisson")` |
| 缺陷总数 | 暴露量改变 | `u`，传入真实 `sizes/newsizes` | 体检仅在相同暴露量内做原始计数泊松检验。不要把缺陷率作为泊松整数计数 |
| 等待机会数 | 相邻事件间机会定义相同 | `g(confidence_level=...)` | 核实包含/排除事件本身的计数约定；几何等待数据另行评估。该图不走泊松/二项门禁 |

体检按校准期运行，输出每个层的样本数、右尾 p 值与原始检验快照。p < 0.05 提示该层过度离散；层数多时有多重筛查效应。若各暴露量都不同、层内只有一个计数或理论方差为零，标为无法判定。先调查同源工艺、重复检验、漏报与分层，不把“未检出”解读为模型已证实。严重过度离散时暂缓依靠经典界限自动放行。

## 能力与整体绩效

- 按同一特性、单位、规格和时期并列 `process_capability` 与 `overall_performance`。前者使用组内 σ，后者使用所有有效原始测量的样本标准差（ddof=1，包含组间变化）。Pp/Ppk 的“长期”取决于样本是否真正跨越代表性时期。
- 校准与监控分开算。若另报全期 Pp/Ppk，必须注明起止、混合工况和监控报警。单侧规格下整体 Ppk 取可用侧；报告中明确其定义，与 qcc 的单侧 Cpl/Cpu 区分。
- 目标给定，`process_capability(..., target=..., include_cpmk=True)`。双侧 Ppm 的分母包含整体偏差与目标偏离。整体指数用小写键 `pp, ppl, ppu, ppk, ppm`，其中 `ppm` 表示 Ppm 指数；尾部每百万件用明示单位。
- 正态性异常先查分层与测量系统。仍需非正态描述时，用经验 0.135%、50%、99.865% 分位数形成左右参考跨度，报告采用线性插值，单侧相对中位数计算，含并列导致零宽时停止。只有很少端点观测时，结果对单个极值敏感。[ISO 22514-4:2016 参考区间](https://cdn.standards.iteh.ai/samples/65289/325f727a372b47518aa9d047a5b2eee8/ISO-22514-4-2016.pdf#page=15)
- 数据和规格限均为正时可选择 Box-Cox。测量与规格先除以同一个校准中位数 `reference_scale`，再用同一个 λ 变换。紧公差零件的 λ 可能很大，这一步能避免原单位下的变换值在估计方差时溢出。记录 λ、参考量及变换后规格，在该尺度上检查正态性并计算整体绩效。若拟合不佳，保留实测超差，注明结论的限制。

## 可执行的输入约定

`preflight_check.py` 的 `--values` 接受列名列表。`long` 用 `--group`；`wide` 的列必须是同一特性的重复测量；`multivariate` 的列是同一行配对的不同特性；`count` 每行一个计数。对不同阶段命名，传 `--phase 阶段列 --calibration I --monitoring II`。校准在前、监控在后；未提供阶段列时整表都是校准数据。

```powershell
uv run --locked python "$skillDir/scripts/preflight_check.py" counts.csv --layout count --values reject --kind p --size inspected --phase phase
uv run --locked python "$skillDir/scripts/spc_extras.py" percentile measurements.csv --value diameter --lsl 9.9 --usl 10.1 --phase phase
uv run --locked python "$skillDir/scripts/spc_extras.py" refit measurements.csv --group batch --value diameter --rounds decisions.json --phase phase --output audit.json
```

`decisions.json` 示例为 `[[{"index": 2, "reason": "量具校准记录 M-07 确认该批测量失准"}]]`。索引始终指校准原表子组位置（0-based），后续轮次不重新编号。提供可追溯证据，保留未删减原始记录和修订版本。

`phase1_exclude_and_refit` 可在九种 Shewhart 图上重拟合。每轮沿用所传的规则、置信度或 σ 倍数；修订均值与散度两张图时复用同一份决议。计量图提供原始测量；计数图每行一个原始子组，使用 `--size` 指定适用的分母列。计数审计会重新记录每轮门禁。请将 `rules`、`confidence_level`、`std_dev` 等设为原基线实际值，并对照 `before/after`；原来未指定估计法时，改变组大小构成可能切换自动估计法。

在体检 JSON 中，`valid_observations` 对计量表表示有效原始读数，对计数表表示“计数和分母完整的记录数”，多变量表则表示完整配对向量数。计数表的大小分布描述检验数或暴露量。层内 `not_detected` 本身无法判断多个暴露层是否可以共用一个中心。

多变量表每行对应一个配对向量。每批有多次配对测量时，给 `--group 批号列`，体检按完整重复数区分 `T2` 与 `T2.single`，并按组均值检查时序。读取 `mode_parameter` 与 `recommended_mode` 配对传参。多变量默认建议 `parameter_mode="qcc"`，有独立总体参数才改选 `"known"`。
