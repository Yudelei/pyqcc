# pyqcc

简体中文 · [English](README.en.md)

pyqcc 是面向 Python 3.13 的统计过程控制（SPC）库，适合把按 R `qcc` 2.7 建立的控制图迁入 Python。用历史子组拟合基线，通过 `newdata` 监控后续批次。每个子组的控制限和触发报警的位置都保存在不可变的结果对象中。监控程序可以直接读取这些数值，需要图形时再调用 Matplotlib。R 仅用于生成和复核基准。[拟合与监控示例](#拟合控制图并监控新数据)

除了九种单变量 Shewhart 图，还可以用 EWMA 或 CUSUM 检测小幅偏移，用 Hotelling T² 和控制椭圆监控相关变量，以及估计组内标准差、分析过程能力、检验过度离散和绘制 OC 曲线与 Pareto 图。

pyqcc 采用 GNU 通用公共许可证第 2 版或任何后续版本（`GPL-2.0-or-later`）。统计实现以 Luca Scrucca 的 qcc 2.7 为参照，部分数值与绘图算法改编自 R 源码。[许可证全文](LICENSE) · [上游版权与数据来源](THIRD_PARTY_NOTICES.md)

## 何时选择 pyqcc

- **迁移已有控制计划。** 用相同的历史子组重算控制图，逐组核对控制限、首次报警位置和后续报警顺序。随库提供的参考案例包含输入数据和预期结果，可作为复核样例。[基准与复核方法](#生成与验证)
- **各批次的抽检数量不同。** 在均值图上，通过 `newdata` 加入监控子组。中心线和组内 σ 沿用校准段的估计，上下控制限按每个新子组的实际样本量计算。[拟合与监控示例](#拟合控制图并监控新数据)
- **需要记录哪一次观测触发报警。** 启用 `rules="nelson"` 后，结果按规则返回触发点的索引。例如中心为 0、σ 为 1 时，序列 `[2.5, 2.5, 0]` 在第三个观测到达时满足第 5 条规则，`violations["nelson_5"]` 为 `(2,)`。[Nelson 八条规则](#nelson-八条规则)
- **按规格限报告过程能力。** 将拟合好的均值图或个体图和规格限传给 `process_capability`，可用校准段的组内 σ 计算 Cpk，并同时报告置信区间、实测超规格比例和预期超规格比例。[过程能力分析](#过程能力)

## 用 pyqcc-spc 生成 SPC 报告

`pyqcc-spc` 是随源码提供的 Agent Skill。它先检查数据和子组划分，再调用 pyqcc 拟合控制图，将报警点对应到原始批号。可以在本仓库的 Codex 对话中输入「用 `$pyqcc-spc` 分析这份轴径 CSV，按校准段和监控段列出报警批号，并生成英文报告」。图片、报告和摘要优先使用你指定的语言，未指定时跟随当前对话。JSON 字段名和原始批号均按原样保留。[Skill 使用说明](.agents/skills/pyqcc-spc/SKILL.md)

在仓库根目录运行以下命令，可用随附的合成轴径数据生成中文 Xbar–R 报告。

```shell
uv run --locked --extra plot python .agents/skills/pyqcc-spc/examples/demo_end_to_end.py --lang zh-CN --output-dir outputs/spc-zh-CN
```

打开 `outputs/spc-zh-CN/report.md` 查看均值图、极差图、能力分析和逐批异常明细。同一目录还包含文本摘要 `summary.txt`、异常表 `violations.md` 和数值快照 `snapshot.json`。需要英文版时，使用 `--lang en --output-dir outputs/spc-en`。

## qcc 2.7 功能覆盖表

下表按本机 R 命名空间的 67 个导出函数计数，包括 14 个 S3 方法。Python 列给出可调用入口。数值验证针对黄金案例；图形通过 Agg 图元测试，文本通过结果字段和格式测试。

| R 导出（按功能合并） | 数量 | pyqcc 0.6.3 入口与覆盖边界 |
|---|---:|---|
| `qcc` | 1 | `qcc` 及九个具名图入口。内置类型全部支持，自定义 R 函数名的动态派发未提供。 |
| `qcc.groups` | 1 | `qcc_groups` 将数值长表转为子组矩阵；观测必须可转为浮点。 |
| `stats.*`、`sd.*`、`limits.*`（九个单变量后缀） | 27 | 27 个具名公开函数，保留底层函数自己的输出长度与标量规则，见下文。 |
| `beyond.limits`、`violating.runs`、`shewhart.rules` | 3 | `pyqcc.rules.beyond_limits`、`violating_runs`、`evaluate_rules`。读取结果中保存的界限；调用级 `limits=` 覆盖未提供。 |
| `qcc.overdispersion.test`、`process.capability` | 2 | `overdispersion_test`、`process_capability`。能力图使用 Scott 分箱，R 的自选 `breaks` 未提供。 |
| `ewma`、`cusum` | 2 | 同名函数，跨阶段连续计算，支持 σ 标量或估计方法。 |
| `ewmaSmooth` | 1 | 平滑递推已在 `ewma` 内实现；独立的任意横坐标排序与 `start` 接口未移植。 |
| `mqcc`、`stats.T2`、`stats.T2.single`、`limits.T2`、`limits.T2.single`、`ellipseChart` | 6 | `mqcc`、`stats_t2`、`stats_t2_single`、`limits_t2`、`limits_t2_single`、`ellipse_chart`。支持两期界限、监控段和双变量轮廓。 |
| `oc.curves` 和五个方法 `oc.curves.{xbar,R,S,p,c}` | 6 | `oc_curves` 按已拟合图型分派。`p/np` 共用二项法，`c/u` 共用泊松法，`plot_oc_curves` 展示结果。 |
| `pareto.chart` | 1 | `pareto_analysis` 返回完整排序频数表及百分比。 |
| `plot.qcc`、`plot.ewma.qcc`、`plot.cusum.qcc`、`plot.mqcc`、`plot.pareto.chart` | 5 | `plot_control_chart`、`plot_ewma`、`plot_cusum`、`plot_mqcc`、`plot_pareto`。接受外部 `ax`；参数采用 Matplotlib 约定，仅多变量图和椭圆支持仅展示监控段。 |
| 五个 `print.*` 与四个 `summary.*`（`qcc`、`ewma.qcc`、`cusum.qcc`、`mqcc`，另有 `print.pareto.chart`） | 9 | `format_summary` 返回纯文本。Pareto 报告逐行列出五列；R 控制台排版及交互式 `identify` 属于展示层差异。 |
| `qcc.options`、`blues.colors`、`cause.and.effect` | 3 | 按项目约定省略，详见下文 Intentional Differences。 |

## 拟合控制图并监控新数据

```python
import pandas as pd
from pyqcc import qcc_groups, xbar

observations = pd.DataFrame(
    {"lot": ["A", "B", "A", "B", "A"], "diameter": [10.0, 10.1, 10.2, 10.0, 9.9]}
)
trial = qcc_groups(observations["diameter"], observations["lot"])
chart = xbar(trial, newdata=[[10.6, 10.7]], newlabels=["C"], run_length=7)
print(chart.std_dev_method, chart.sizes, chart.new_sizes)
print(chart.ucl, chart.violations["beyond_limits"])
```

四个入口均接受按行分组的二维数组、不等长序列及 pandas 输入。子组大小只统计有效观测，NumPy `MaskedArray` 的掩码与 `NaN` 均视作缺测。可用 `sizes`、`newsizes` 显式给出样本量，标量会扩展到该段每一行。单列输入对于 `R`、`S` 图表示已汇总的组极差或组标准差，可以同时传入已知的样本量和 σ。个体图通常传入一维序列；多列时遵循 R 的按列展开顺序，原始行及其样本量仍保存在结果中。

`qcc_groups(values, sample)` 返回 DataFrame，保留组内观测顺序，按组键排序。pandas Categorical 遵循显式类别顺序，包括未使用的类别。缺失的组键会被跳过，组内缺测值留在原位置。复现 R 的矩阵化简时，若每个组最多只有一条观测，返回一行，各组名在列上。数值分组至少需要一条有组键的观测。

| 参数 | 对结果的影响 |
|---|---|
| `newdata` | 与校准段共用中心和 σ。控制限按每个监控子组的样本量计算。仅监控组超过 25 时，校准段的默认估计方法仍然有效。 |
| `center`、`std_dev` | 支持指定中心值、σ 数值或 σ 方法名。结果的 `std_dev_method` 记录实际方法，已知 σ 标记为 `specified`。 |
| `nsigmas`、`confidence_level` | 默认 3σ。两个参数都给出时由 `confidence_level` 优先，再按 R 的数值分支解释：有效值 ≥1 是 σ 倍数，介于 0 和 1 之间是中央概率。结果仅填入对应字段。 |
| `limits` | 接受一个 `[LCL, UCL]` 或每个点一对控制限，覆盖计算限。`limits_source` 记录 `specified`、`nsigmas` 或 `confidence_level`。 |
| `k` | `xbar_one` 的移动极差窗口，默认 2，只使用校准段的重叠窗口。仅当方法为 `MR` 时结果的 `k` 有值。qcc 2.7 的图级入口未将 `k` 传给估计器，因此非默认窗口的黄金基准先调用 `sd.xbar.one(k=...)` 求 σ，再将 σ 传入 R 控制图。 |
| `labels`、`newlabels` | 显式行标签优先，其次取 pandas 索引。普通数组使用 R 风格的连续编号作为显示标签。判异索引从 0 起。 |

`R`、`S` 的 σ 下限截在 0。概率限分别根据正态极差和卡方分位数计算，使用拟合 σ，不随自定义中心平移。兼容模式的极差分位数沿用 R Mathlib 的积分与停止条件，包括部分下尾返回 `NaN` 的情形。理论模式使用 SciPy 分位数。[R Mathlib 实现及授权](src/pyqcc/charts/_tukey.py)

**概率限的末位精度。** 在个体图上设定 `center=0, std_dev=1, confidence_level=0.903350830078125` 时，Windows R 的 x87 对数和 Python 标准数学库的舍入可使上限相差 1 ULP（约 `2.22e-16`）。若将 R 的上限原样作为一个观测值，两端可能给出不同的判异结果。黄金基准收录五个非标准置信度，本机上下限末位差异为 1 至 4 ULP。测试以固定容差校验限值，用距 R 界值 `1e-12` 的内外点精确校验跨语言索引，并在 Python 自身的控制限上验证压线不会报警。规则直接使用严格的大于和小于比较。

### 判异规则

`beyond_limits` 只报告严格越过控制限的点。`violating_runs` 从同侧连续链达到 `run_length` 的那一点开始报告，等于中心线的点会打断链。校准段末尾的链延续到监控段。两条规则均按上侧、再下侧的顺序返回全局 0-based 索引。R 的缺失索引保留为 `None`。`run_length=0` 关闭连续链规则，`rules={}` 关闭全部规则。

通过 `rules` 映射可以替换默认规则。每个函数接收冻结的 `ControlChartResult`，返回全局索引。也可用 `pyqcc.rules.evaluate_rules` 在已有结果上重新判异。

```python
from pyqcc.rules import beyond_limits, violating_runs

rules = {
    "beyond_limits": beyond_limits,
    "same_side_5": lambda result: violating_runs(result, run_length=5),
}
custom_chart = xbar(trial, newdata=[[10.6, 10.7]], rules=rules)
```

#### Nelson 八条规则

九种单变量 Shewhart 图均可传入 `rules="nelson"`。用 `rules=("qcc", "nelson")` 同时运行 qcc 与 Nelson 规则，也可以用 `nelson_rules(chart)` 对已有结果判异。默认调用仍使用 qcc 的两条规则。下表的 σ 指该点所绘**统计量**的标准差，例如均值图使用组内 σ 除以该组样本量的平方根。[Nelson 原文（1984）](https://doi.org/10.1080/00224065.1984.11978921)

| 结果键 | 触发条件 |
|---|---|
| `nelson_1` | 1 点严格越过中心线 ±3σ。 |
| `nelson_2` | 连续 9 点在中心线同一侧，压中心线会中断。 |
| `nelson_3` | 连续 6 个统计量严格递增或严格递减。 |
| `nelson_4` | 连续 14 个统计量逐点交替上升、下降，可从任一方向开始。 |
| `nelson_5` | 连续 3 点中至少 2 点在同一侧严格越过 2σ。 |
| `nelson_6` | 连续 5 点中至少 4 点在同一侧严格越过 1σ。 |
| `nelson_7` | 连续 15 点都严格落在 ±1σ 内，中心线上的点计入。 |
| `nelson_8` | 连续 8 点都严格落在 ±1σ 外，窗口内中心线上下两侧都要有点。 |

```python
from pyqcc import xbar_one

nelson_chart = xbar_one(
    [0.2] * 7,
    newdata=[0.2, 0.2, 3.5],
    center=0,
    std_dev=1,
    rules=("qcc", "nelson"),
)
print(nelson_chart.violations["nelson_2"])  # (8, 9)
print(nelson_chart.violations["nelson_1"])  # (9,)
```

每次报警记录**完整窗口的末点**，按时间升序返回校准段接监控段的全局 0-based 索引。重叠窗口分别报告。例如统计量为 `[2.5, 2.5, 0]`、中心为 0、σ 为 1 时，第 5 条在索引 2 报警。同一点可命中多条规则。第 3、4 条比较绘出的原始统计量，相邻值相等会中断趋势或交替。非有限观测或中心会中断窗口，零或无效的 σ 会中断依赖 σ 的规则。第 2 条的长度固定为 9，`run_length` 用于 qcc 的连续链。

Nelson 区带由模型中心和逐点 σ 确定。指定概率限、截断控制限或手工限值时，第 1 条仍使用 ±3σ；同时启用的 `beyond_limits` 检查图上保存的实际限值。变样本量 `np` 图沿用结果中按全序列循环的中心，每点按该期中心计数与样本量之比计算二项概率。Nelson 原文的误报率讨论以近似正态的均值图与个体图为前提，偏斜的计数、极差和等待时间图使用同样的判据时，误报率会随分布改变。[Nelson 原文，第 237–239 页](https://doi.org/10.1080/00224065.1984.11978921)

## 绘制控制图

在项目根目录运行以下命令可生成 Xbar–R 双联图。示例包含大小不同的校准子组和四个监控子组，两幅图使用同一批号轴。[完整示例](examples/xbar_r.py)

```sh
uv run --locked --extra plot python examples/xbar_r.py xbar-r.png
```

已有的 `ControlChartResult` 可直接传给 `plot_control_chart`。函数返回 `(fig, ax)`。传入 `ax=` 可绘制到已有坐标轴。横坐标从 1 开始，默认使用结果中的子组标签；点数较多时抽稀刻度并保留首末点。通过 `labels=` 可按校准段接监控段的顺序为每个点指定显示标签。`result.violations` 使用的全局索引从 0 开始。

```python
from pyqcc import plot_control_chart

fig, ax = plot_control_chart(chart, title="Diameter by batch", ylabel="Diameter (mm)")
fig.savefig("diameter.png", dpi=150)
```

变样本量控制限从每个子组的位置水平延伸到下一组，在下一组的位置跳变，遵循 R `plot.qcc` 的阶梯方向。校准段与监控段之间的竖线位于两个点的中间。图上按规则标记结果中保存的失控点。摘要给出组数、中心、组内标准差及控制限，随子组变化的数值显示为 `variable`。`Signalled` 是至少命中一条规则的点数，同一点只计一次。`add_stats=False` 可隐藏摘要，`legend=False` 可隐藏图例。[Matplotlib 阶梯线](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.step.html)

项目开发环境通过 `uv sync --locked --extra plot` 安装绘图依赖。下游项目可选择 `pyqcc[plot]`。仅在调用绘图函数时加载 Matplotlib。

## 计数型控制图

| 入口 | 输入和绘图统计量 | 样本量与概率限 |
|---|---|---|
| `p` | 输入不合格品数，显示不合格品数 / 检验数 | 需要 `sizes` 与监控段的 `newsizes`。二项概率限按组换算为比例。 |
| `np` | 输入并显示不合格品数 | 需要检验数。σ 控制限截在 0 与该组检验数之间。 |
| `c` | 输入并显示缺陷数 | 可省略 `sizes`。每段内部的检验规模须相等。概率限使用泊松分位数。 |
| `u` | 输入缺陷数，显示单位检验量的缺陷数 | 需要检验量，支持非整数暴露量。泊松概率限按组换算为率。 |
| `g` | 输入相邻事件之间的等待计数，直接绘制观测值 | 概率参数为 `1 / center`。概率限取 R 的零起点几何分位数，即首次成功前的失败次数。 |

```python
from pyqcc import p, plot_control_chart

rejects = p(
    [3, 2, 4], sizes=[100, 80, 120], newdata=[8], newsizes=[90], confidence_level=0.95
)
fig, ax = plot_control_chart(rejects, ylabel="Fraction nonconforming")
```

所有计数图只用校准段估计参数。控制限使用中心；`p`、`np`、`u` 还使用样本量。指定的 `std_dev` 保存在结果中。变样本量 `np` 图保留 R 的校准中心向量，计算跨段限值时按 R 的向量循环规则使用中心。`p` 图在合并后有三个或更多等量子组、且请求概率限时，R 的 `limits.p` 会报矩阵维度错误。默认 `mode="qcc"` 保留此边界，`mode="exact"` 支持该配置。

几何分布通常右偏。`g` 图默认使用 3σ 限，和 R 一样提示可用 `confidence_level` 选择概率限。下面的四个校准点给出中心 2.5，两个监控点沿用同一中心。所有九种图也都可通过通用入口 `qcc(data, type=..., **options)` 拟合。

```python
from pyqcc import format_summary, qcc

waits = qcc([1, 4, 2, 3], type="g", newdata=[3, 12], confidence_level=0.95)
print(format_summary(waits))
# 有绘图依赖时，可直接调用 plot_control_chart(waits)。
```

## 过度离散检验

`overdispersion_test(x)` 默认检验泊松计数。传入逐组检验数 `size` 时默认检验二项计数，也可显式设置 `type="poisson"` 或 `type="binomial"`。检验将观测样本方差与分布假设下的理论方差比较，使用右尾卡方概率。返回的 `p_value` 遵循 qcc 2.7 的五位有效数字。

```python
from pyqcc import format_summary, overdispersion_test

test = overdispersion_test([1, 4, 7], size=[12, 15, 20])
print(test.variance_ratio, test.statistic, test.p_value)
print(format_summary(test))
```

## 单变量底层函数与文本摘要

以下 27 个函数可直接从 `pyqcc` 导入。每列使用相同的九个后缀，`r`、`s` 对应 R 的大写图名。

| 函数系列 | 后缀 | 返回值 |
|---|---|---|
| `stats_*` | `xbar`、`r`、`s`、`xbar_one`、`p`、`np`、`c`、`u`、`g` | 冻结的 `StatsResult`，含 `statistics` 与 `center` |
| `sd_*` | 同上 | 标准差。变样本量下的 `sd_np` 可以返回逐组估计的元组 |
| `limits_*` | 同上 | 冻结的 `LimitsResult`，含 `lcl`、`ucl` 元组，保留 R 辅助函数返回的行数 |

```python
from pyqcc import limits_xbar, sd_xbar, stats_xbar

groups = [[1, 3], [2, 4, 6]]
stats = stats_xbar(groups)
sigma = sd_xbar(groups)
bounds = limits_xbar(stats.center, sigma, [2, 3], 3)
print(stats.statistics, bounds.lcl, bounds.ucl)
```

直接调用 `stats_xbar` 时可省略 `sizes`，由每行非缺测观测数确定权重。显式指定时，建议逐组给出完整向量。按 R 的底层语义，单个 `sizes` 在加权分子中按组循环，但分母只计一次。图级 `xbar` 则先将单个样本量扩展到每一组。

`format_summary(result, *, digits=6)` 接受控制图、过程能力、过度离散、标准差估计以及底层统计量与控制限结果，返回字符串，可交给日志或自行打印。图摘要区分校准和监控两段，使用全局 0-based 违例索引。长向量展示首三项、末两项与总长度，完整值保存在结果对象中。

## Intentional Differences

| R 接口或行为 | pyqcc 的约定 |
|---|---|
| `qcc.options` 全局可变配置 | 在每次调用中显式传入 `mode`、`run_length` 等参数。 |
| `blues.colors` | 颜色由绘图后端管理，Matplotlib 用户可直接选用 `Blues` 色板。 |
| `cause.and.effect` | 鱼骨图属于静态因果图，位于本库的统计分析与结果绘图范围之外。 |
| 计量型 `sd.*` 收到已算好的数值 σ 向量时原样返回 | 估计器接受方法名或已知标量 σ。变样本量 `sd_np` 根据数据计算出的 σ 向量仍然是正式结果。 |

## 多变量 Hotelling T² 与控制椭圆

分组变量使用 DataFrame 时，映射和矩阵序列中的各变量须使用相同的子组行索引及顺序。组内重复观测列按标签配对，以第一个带标签的分组变量的列顺序为准。重复或不匹配的列标签会报错。无标签数组按位置配对。

`mqcc` 的二维数组和 DataFrame 按「观测 × 变量」解释。三维 ndarray 的轴顺序是 **组 × 组内观测 × 变量**。映射和矩阵序列采用 R 列表的表示法，每个变量一张「组 × 组内观测」矩阵。`center` 的元素及 `cov` 的行列遵循校准变量顺序。命名的监控变量会按校准变量名对齐。监控点使用实际点数生成标签，两阶段的规则索引共用一套 0-based 编号。

```python
import pandas as pd
from pyqcc import mqcc, ellipse_chart, plot_mqcc, plot_ellipse

trial = pd.DataFrame(
    {"pressure": [21, 18, 22, 20, 23, 19], "temp": [70, 72, 71, 69, 73, 68]}
)
watch = pd.DataFrame({"pressure": [20, 29], "temp": [71, 79]}, index=["A", "B"])
fit = mqcc(trial, type="T2.single", newdata=watch, pred_limits=True)
region = ellipse_chart(fit)
fig, ax = plot_mqcc(fit)
fig_region, ax_region = plot_ellipse(region)
```

| 参数来源与数据形态 | Phase I 控制限 | Phase II 预测限 |
|---|---|---|
| `parameter_mode="qcc"`，每组多次观测 | 池化组内协方差，按 F 分位数和校准组数计算 | 同一 F 分位数，使用预测期的比例因子 |
| `parameter_mode="qcc"`，个体观测 | 按 Beta 分位数计算 | 按 F 分位数计算 |
| `parameter_mode="known"`，同时给定总体 `center` 与 `cov` | 自由度为变量数的 χ² 分位数 | 同一 χ² 分位数 |

默认置信度是 `(1 - 0.0027) ** p`，其中 `p` 为变量数。qcc 2.7 在显式给出中心或协方差时仍按前两行计算界限；只有显式选用 `known` 才使用已知总体参数公式。默认开启 `limits`，用 `pred_limits=True` 同时得到预测限，也可分别提供界限。原版对每套已启用的限值检查整个校准和监控序列，因此同一点可能分别命中两个规则。奇异协方差会报错。

`ellipse_chart` 要求恰有两个变量和已启用的控制限，预先计算 T² 网格、等值线段和两轴单变量参考限。通常轮廓取控制上限；若传入多行控制限，兼容 R 的列优先第二个元素。覆盖置信度和多重校正只影响边际参考限。用 `ellipse_chart(fit, chart_all=False)` 选择监控点，标注保留对应的全局索引。绘图直接使用已保存的线段和点。

在 `parameter_mode="known"` 下，可用整行 `NaN` 填充组内重复观测。`sizes` 和 `new_sizes` 分别记录校准段与监控段各组的完整观测数，T² 和椭圆按有效样本量计算。每组至少需要一条完整观测；仅部分变量缺测的观测会报错。自动坐标范围包含已知总体参数对应的控制椭圆，也可通过 `xlim`、`ylim` 指定展示区域。

当监控组大小与校准组不同时，`ellipse_chart(fit, chart_all=False)` 按监控组大小计算轮廓。双阶段同图时，`t2_grid` 和 `segments` 描述主轮廓。如果监控段首组的样本量与校准段首组不同，`monitoring_t2_grid` 和 `monitoring_segments` 保存其轮廓。在已知参数模式中，`contour_sizes` 给出各条轮廓对应的有效样本量；其余样本量的轮廓保存在 `additional_segments`。

## OC 曲线与 Pareto 分析

在 `mode="exact"` 下，离散 OC 曲线按图上实际接受的整数计数求概率，恰好压线的计数计入接受区间。二项图各行控制限的共同接受区间为空时，β 为 0。`mode="qcc"` 沿用 R 包 qcc 2.7 对计数边界的取整约定。

`oc_curves` 接受校准段样本量恒定的 `xbar`、`R`、`S`、`p`、`np`、`c`、`u` 图。返回的 `beta[i][j]` 是第 `i` 个网格点、第 `j` 个样本量的第二类错误概率。`xbar` 网格表示均值偏移的 σ 倍数，`R/S` 表示尺度倍数；`p/np` 表示不合格概率，`c/u` 表示每组平均缺陷数。计数图读取拟合时保存的控制限，只有一列 β。

```python
from pyqcc import (
    xbar,
    oc_curves,
    plot_oc_curves,
    pareto_analysis,
    plot_pareto,
    format_summary,
)

chart = xbar([[10, 11, 12], [11, 13, 12], [9, 12, 11]])
oc = oc_curves(chart, n=[3, 5], grid=[0, 0.5, 1, 1.5, 2])
fig_oc, ax_oc = plot_oc_curves(oc)

table = pareto_analysis({"scratch": 18, "chip": 7, "dent": 7})
print(format_summary(table))
fig_pareto, ax_frequency = plot_pareto(table)
```

`pareto_analysis` 接受映射、带索引的 Series 或带可选 `labels` 的一维数值序列。频数降序排列，同频类别保留输入顺序，缺失值排在末尾。百分比采用 0–100 标度，分母取非缺失累计频数的最大值。全零频数的占比为 NaN。普通 Python 序列使用 R 的双精度数值约定；显式 32 位整数数组或 Series 遇到整数累计溢出时，从该行开始返回缺失值并发出警告。双轴图的左轴显示频数，右轴显示已保存的累计百分比。

## 过程能力

```python
from pyqcc import plot_capability, process_capability, xbar

fit = xbar([[9.8, 10.1, 10.0], [10.2, 9.9], [9.9, 10.0, 10.1]])
cap = process_capability(fit, (9.5, 10.5), target=10.0)
print(cap.cpk, cap.confidence_intervals["cpk"], cap.obs_above, cap.exp_above)
fig, ax = plot_capability(cap)
```

`process_capability` 使用 `xbar` 或 `xbar_one` 的校准原始观测及已保存的中心、组内 σ。概率限控制图需要显式传入 `nsigmas`。常规输出包括 Cp、Cpl、Cpu、Cpk、Cpm 及各自的置信区间。单边规格可写为 `(None, usl)` 或 `(lsl, None)`，与 qcc 一样，仅对应的 Cpu 或 Cpl 可用，缺侧尾概率及不可用指标为 `NaN`。

`obs_below`、`obs_above`、`exp_below`、`exp_above` 均为比例。实测尾部分别使用严格的小于和大于比较，预期比例小于 0.0001 时按 R 记为 0。`include_cpmk=True` 可额外计算 Cpmk，默认值为 `None`。扩展公式为 `min(center − LSL, USL − center) / (nsigmas × hypot(std_dev, center − target))`。置信区间仅覆盖 qcc 2.7 提供的五个指标。绘图使用结果中已保存的直方图边界、密度与 250 个正态曲线采样点。

## EWMA 与 CUSUM

```python
from pyqcc import cusum, ewma, plot_cusum, plot_ewma

trial = [10.1, 9.9, 10.0, 10.2, 9.8]
watch = [10.2, 10.3, 10.3]
smooth = ewma(trial, newdata=watch, lambda_=0.2)
sums = cusum(trial, newdata=watch, head_start=0, decision_interval=5, se_shift=1)
fig_ewma, ax_ewma = plot_ewma(smooth)
fig_cusum, ax_cusum = plot_cusum(sums)
```

两种图均支持原始子组，跨入监控段时延续校准段末尾的状态。`EwmaResult.y` 保存平滑值，`sigma`、`lcl` 和 `ucl` 按点保存当期标准误和限值。变样本量的标准误沿用 qcc 的当期样本量公式。`CusumResult.pos`、`neg` 分别保存正向和带负号的负向累积和；决策界限为 `±decision_interval`，单位为标准误。`violations` 在 EWMA 中是沿时间排序的索引元组，在 CUSUM 中按 `lower` 和 `upper` 分组，均从 0 开始。绘图函数可传 `ax=`，由已保存的曲线与索引直接绘制。

精确模式下，CUSUM 从第一条观测就累计并判异。EWMA 的 `lambda_=0` 固定在中心线。取 `lambda_=1` 时，平滑值逐点等于原统计量，缺测只影响当期。含单观测子组的多列输入按列展开时，精确模式分别按各段自己的样本量计算，追加监控组会保留既有校准曲线和报警。默认 `mode="qcc"` 复现 R 包 qcc 2.7 的单点 CUSUM 和跨段样本量循环行为。

## Shewhart 常数与标准差估计

```python
from pyqcc import estimate_std_dev
from pyqcc.constants import d2

groups = [[10.0, 12.0, None], [11.0, 13.0, 15.0]]
fit = estimate_std_dev(groups, chart_type="xbar", std_dev="MVLUE-R")
print(fit.std_dev, fit.method, fit.mode)
print(d2(2), d2(2, mode="exact"))  # 1.128, 1.128379167...
theoretical = estimate_std_dev(groups, std_dev="MVLUE-R", mode="exact")
```

每行一个子组，缺测位可用 `NaN` 填充。不同长度的 Python 子组序列会自动补齐。也支持 NumPy 数组和 pandas DataFrame / Series。估计只使用传入的校准数据。`estimate_std_dev` 返回冻结的 `StdDevResult`。`pyqcc.stats` 的 `sd_xbar`、`sd_r`、`sd_s`、`sd_xbar_one` 直接返回标量，用于复现对应的 R 底层调用。两种模式都支持传入已知的数值标准差。对于 `xbar`，两种模式沿用相同的默认方法选择，若需在大组上做极差估计，可显式指定 `std_dev="UWAVE-R"` 或 `"MVLUE-R"` 并选 `mode="exact"`。

### qcc 2.7 源码与边界

下表基于本机 `Rscript` 打印的 `qcc`、`sd.xbar`、`sd.R`、`sd.S`、`sd.xbar.one`、`.qcc.c4`、`limits.R`、`limits.S` 及实际调用。Python 常数函数接受整数 `n >= 2`。兼容模式下，超出常数表的 R `NA` 对应 Python 的 `NaN`。[qcc 2.7 源码](https://raw.githubusercontent.com/cran/qcc/2.7/R/qcc.R)

| 函数或因子 | 来源与行为 |
|---|---|
| `d2`、`d3` | 默认分别读取 `exp.R.unscaled` 的 2–25 项和 `se.R.unscaled` 的 2–50 项。两表均保留上游精度。 |
| `c4` | qcc 计算 `sqrt(2/(n-1)) * exp(lgamma(n/2)-lgamma((n-1)/2))`。兼容模式保留大参数相减时的舍入行为。 |
| `UWAVE-R`、`UWAVE-SD` | 对各子组的 `R/d2` 或 `S/c4` 取算术平均。组内样本方差使用 `n-1` 个自由度。 |
| `MVLUE-R`、`MVLUE-SD` | 对上述组估计加权平均。权重分别为 `(d2/d3)²` 和 `c4²/(1-c4²)`，由子组大小即时计算。R 接受无歧义缩写，包括 `UWAVE-S` 和 `MVLUE-S`。 |
| `RMSDF` | 以各组自由度合并样本方差，开方后除以 `c4(总自由度+1)`。 |
| 分组默认方法 | 直接调用 `sd_xbar` 始终默认为 `UWAVE-R`。图级估计入口仅在 `xbar` 的任一校准子组超过 25 时切换为 `RMSDF`。`R` 默认用 `UWAVE-R`，`S` 默认用 `UWAVE-SD`。底层分组估计器遇到大小为 1 的组会报错，图级入口可直接接受已知 σ。 |
| 全缺测子组 | 兼容模式保留 R 的空组行为。例如单个全缺测组的 `UWAVE-R` 返回 0，和常规子组混合时可得到负无穷。理论模式要求用于估计的子组有足够观测。 |
| 个体图 | `MR` 使用长度 `k` 的重叠窗口，以平均极差除以 `d2(k)`，默认 `k=2`。兼容模式在窗口长度超过 25 时返回 `NaN`（窗口须能放入序列）。`SD` 使用样本标准差除以 `c4(n)`。 |
| `limits.R` 的独立边界 | 兼容模式的 σ 限用 `d3`，校准或监控组超过 50 即报错，即使已提供 σ。概率限走 `qtukey` 分支。 |
| `A2/A3`、`B3/B4`、`D3/D4` | 等样本量的三倍标准差因子。`A2/A3` 分别为 `3/(√n·d2)`、`3/(√n·c4)`。`B3/B4` 为 `1 ± 3√(1-c4²)/c4`，`D3/D4` 为 `1 ± 3d3/d2`。两组下限均截在 0。模式同时作用于公式中的所有常数。 |

同一版本的 `cusum` 和 `ewma` 也对分组数据使用 25 的默认方法切换点。`oc.curves.R` 的 σ 分支同时依赖两张极差表，上限为 25。`oc.curves.S` 的 σ 分支使用解析 `c4`。

### 理论精确模式

`mode="exact"` 通过正态次序统计量数值积分计算极差期望与标准差。积分在对数概率坐标中进行，直接计算中心矩以减小大样本时的相消误差。`c4` 使用 Gamma 函数比值，大样本时用等价的对数比值展开。算法按指定的子组大小计算，返回双精度浮点数。

测试独立检查 `d2(2) = 2/√π`、`d3(2) = √(2−4/π)`，并在 4、10、26、52、1000、10⁹ 六个样本量对照 50 位精度的数值积分。运行 `uv run scripts/reference_normal_range.py` 可复算参考值。脚本在原始正态坐标上对极值联合密度积分，并报告两种网格密度之间的差异。

### 结果接口

可以用 `dataclasses.asdict(result)` 导出结果并交给 JSON 编码器，也可以用 `pickle` 保存或跨进程传递完整结果。反序列化后的违例映射和置信区间仍为只读。

`StdDevResult` 保留实际方法、模式和 σ。`ControlChartResult` 保存校准和监控的原始观测、统计量、样本量、中心、控制限和分规则失控索引。控制限按点展开，唯有兼容模式下 R 图的 σ 限在所有组大小均为 0 时保留为空。`CapabilityResult` 定义过程能力指标、区间、尾部概率及绘图所需的直方图和曲线坐标。数值序列在构造时复制为元组，规则和区间使用只读映射，可直接传给 NumPy 作后续分析。

## 准备环境

`pyqcc` 自身全部以 Python 编写，使用 `uv build` 生成 `py3-none-any` wheel。项目要求 Python 3.13，运行分析只需安装声明的数值依赖，可从下游项目执行 `uv add <wheel路径>`。R 用于生成和复核黄金基准。

在源代码项目根目录同步环境。默认包含 NumPy、SciPy、pandas、pytest 和 Ruff。需要 matplotlib 时可执行 `uv sync --locked --extra plot`。

```powershell
uv sync --locked
uv run --locked python --version
```

基准生成使用独立的 R 环境。以下 PowerShell 命令为当前 Windows 用户安装 CRAN R，将其加入当前终端的搜索路径，并在用户包目录中安装 jsonlite 和固定版本的 qcc 2.7。

```powershell
winget install --id RProject.R --exact --source winget --silent --custom "/CURRENTUSER" --accept-package-agreements --accept-source-agreements
$rBin = Join-Path (Get-ItemProperty 'HKCU:\Software\R-core\R').InstallPath 'bin'
$env:Path = $rBin + ';' + $env:Path
Rscript --vanilla -e "lib <- Sys.getenv('R_LIBS_USER'); dir.create(lib, recursive=TRUE, showWarnings=FALSE); .libPaths(c(lib, .libPaths())); install.packages('jsonlite', lib=lib, repos='https://cloud.r-project.org', type='binary')"
Rscript --vanilla -e "install.packages('https://codeload.github.com/cran/qcc/tar.gz/refs/tags/2.7', lib=Sys.getenv('R_LIBS_USER'), repos=NULL, type='source')"
Rscript --vanilla -e "library(qcc); stopifnot(packageVersion('qcc') == '2.7', requireNamespace('jsonlite', quietly=TRUE)); print(packageVersion('qcc'))"
```

## 生成与验证

```powershell
Rscript --vanilla scripts/generate_golden_data.R
Rscript --vanilla scripts/generate_attribute_data.R
Rscript --vanilla scripts/generate_capability_data.R
Rscript --vanilla scripts/generate_advanced_data.R
Rscript --vanilla scripts/generate_geometric_data.R
Rscript --vanilla scripts/generate_helpers_data.R
Rscript --vanilla scripts/generate_dispersion_data.R
Rscript --vanilla scripts/generate_multivariate_data.R
Rscript --vanilla scripts/generate_ellipse_data.R
Rscript --vanilla scripts/generate_oc_data.R
Rscript --vanilla scripts/generate_pareto_data.R
Rscript --vanilla scripts/generate_nelson_data.R
uv run --locked --extra plot pytest -q -rs
uv run --locked ruff check .
```

每个脚本将 JSON 基准写入 `tests/fixtures/`，也可在命令末尾指定其他输出路径。pytest 在临时目录中用 R 重新生成十二套基准并逐例比较。多变量基准使用 `boiler` 和 qcc 包帮助页的 Ryan 分组数据。椭圆基准对照 R 的网格、轮廓与边际线，OC 基准对照返回的 β 数值，Pareto 基准对照类别顺序和完整频数表。Nelson 基准由 qcc 2.7 拟合控制图，再用独立的 R 滑动窗口逐条计分，覆盖八条规则的人工序列和变样本量 `pistonrings` 数据。连续值先核对形状，再以 `rtol=1e-6, atol=1e-8` 比较。失控索引逐项核对数值与顺序。

测试从 PATH 或 Windows 的 R 安装注册表中寻找 `Rscript`，也可用环境变量 `RSCRIPT` 指定可执行文件的完整路径。纯 Python 机器仍可运行基准结构和边界检查，pytest 会将实时 R 复核显示为跳过。

## 黄金文件约定

- `reference` 保存 R 的版本与平台、qcc 和 jsonlite 版本、连续链长度、控制限列名及索引约定。生成器校验参考包版本为 2.7。
- 每个案例有稳定的 `id`、数据来源、R 图型名、输入参数及结果。输入观测为二维数组，每行一个子组。`null` 表示 R 的缺测值。参数名中的点转换为下划线，例如 `std.dev` 保存为 `std_dev`。
- `statistics`、`sizes` 对应校准段，`new_statistics`、`new_sizes` 对应监控段。`limits` 的每行为 `[lcl, ucl]`，保留 R 返回的行数。单行控制限适用于整段。
- 两类 `violations` 使用校准段接监控段后的全局 **1-based** 索引，保留 R 返回的顺序。与 Python 对照时逐个减 1。
- `pistonrings`、`orangejuice`、`circuit`、`pcmanufact` 由已安装的 qcc 包读取。`viscosity` 使用作者示例中列出的 15 个观测值。样例还包含人工构造的越界点、恰落在控制限上的点、跨段连续链和零方差数据。[qcc 官方示例](https://cran.r-project.org/web/packages/qcc/vignettes/qcc_a_quick_tour.html)
- `constants` 保留 qcc 实际使用的 `d2`、`d3` 选项表与解析 `c4` 参考值。qcc 的极差估计直接读取表值。例如 `n = 2` 时表中 `d2 = 1.128`，正态极差的理论值为 `2 / sqrt(pi) ≈ 1.128379167`。以理论值替换表值会超出指定容差。[qcc 2.7 源码](https://raw.githubusercontent.com/cran/qcc/2.7/R/qcc.R)
- `estimation_probes` 保存 R 函数名、可重放输入、结果状态和原始诊断。它们区分有限数、`NA`、`NaN`、无穷值和错误，包含估计器以及 `limits.R` 的边界调用。
- `measurement_cases`、`chart_errors` 和 `grouping_cases` 分别记录图级调用、报错边界和 R 分组矩阵。概率限边界样本以十六进制浮点数保存，保留生成时的双精度数值。
