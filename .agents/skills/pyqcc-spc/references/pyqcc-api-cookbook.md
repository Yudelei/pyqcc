# pyqcc 0.6.3 API 速查

以下调用以本仓库 `src/pyqcc` 为准。页末逐项列出公开函数签名与 Result 字段。
`R`、`S` 是大写入口；`np` 是不合格品数图，建议 `import pyqcc as qc` 以免与 NumPy 混淆。

## 接入、拟合与索引

```python
import pandas as pd
import pyqcc as qc

batch = ["B2", "B2", "B10", "B10", "B11", "B11"]
keys = pd.Categorical(batch, categories=pd.unique(pd.Series(batch)), ordered=True)
cal = qc.qcc_groups([10.1, 10.0, 9.9, 10.1, 10.0, 10.2], keys)
common = dict(newdata=[[10.3, 10.4]], newlabels=["B12"], mode="exact")
ranges = qc.R(cal, **common)
means = qc.xbar(cal, rules=("qcc", "nelson"), **common)
print(qc.format_summary(ranges), qc.format_summary(means), sep="\n")
```

`qcc_groups(data, sample)` 默认按组键排序，组内保持输入顺序；Categorical 按类别顺序，包括未使用的类别。缺失组键会被丢弃。全部组只有一条记录时会返回一行、组名在列上。Skill 的 `grouped_values` 保留出现次序、检查缺失/非连续组键并修正单行化简。输入序列应先按实际采样时间排列。

| 统计量 | 入口与原始数据 | 必须检查 |
|---|---|---|
| 子组均值 | `xbar`，每行一组，可用 NaN 填充 | 用真实原始测量保存能力分析所需的数据；额外的 `sizes` 需与组内信息一致 |
| 子组极差 / 标准差 | `R` / `S` | 多列输入计算组内散度；单列可表示已算好的极差/标准差，需明确样本量与 σ |
| 单件测量 | `xbar_one`，按生产顺序的一维输入 | `k=2` 是 MR 跨度。多列会按列展开，优先逐条输入和标记 |
| 不合格品比例 / 个数 | `p` / `np`，原始不合格品数 | 两期分别给 `sizes` / `newsizes`。变样本量 `np` 的向量中心按 qcc 约定循环；变检验数优先解释 `p` |
| 缺陷个数 / 单位暴露率 | `c` / `u`，原始缺陷个数 | `c` 每段内等规模，工程上两期也要可比；`u` 支持正的非整数暴露量 |
| 相邻稀有事件的等待计数 | `g` | 核实计数起点；概率参数为 1/center，概率限使用零起点几何分位数。优先 `confidence_level` |

`qcc(data, type=..., **options)` 支持表内九图，个体图类型可写 `"xbar.one"` 或 `"xbar_one"`，结果保留 `"xbar.one"`。Shewhart 公共选项为 `sizes, center, std_dev, newdata, newsizes, nsigmas, confidence_level, limits, labels, newlabels, mode, run_length, rules`。默认 `mode="qcc", nsigmas=3.0, run_length=7`，可选项未给时由库拟合。`confidence_level` 优先，按有效数值区分中央概率及 σ 倍数；手工 `limits` 覆盖计算限。`limits_source` 记录来源。计数图限值依中心和分母计算，传入 `std_dev` 可记录在结果里。
对等样本量总计至少三组的 `p` 图概率限，`mode="qcc"` 可复现 R 的维度错误；新分析可用 `"exact"`。

`stats_*` 返回 `StatsResult(statistics, center)`；`limits_*` 的单变量入口返回 `LimitsResult(lcl, ucl)`。`sd_*` 直接返回数值，变样本量 `sd_np` 可为向量。`estimate_std_dev` 返回含有效 `method` 的 `StdDevResult`。九套底层函数各有自身默认值，直接调用时以页末签名为准；图级估计器的大组自动切换仅发生在适用的图型上。

## 规则与连续流

`qc.evaluate_rules(means, ("qcc", "nelson"))` 或 `qc.nelson_rules(means)` 返回按规则分组的索引。`beyond_limits` 和 `violating_runs` 位于 `pyqcc.rules`。`rules={}` 关闭规则；用户自定义规则为 `{名字: callable(result)}`。`run_length` 仅控制 qcc 同侧链。多规则可同时命中，窗口类索引指首次可作判断的末点。完整阈值见[八条规则对照](./nelson-and-ocap.md)。

```python
smooth = qc.ewma(cal, lambda_=0.2, **common)
sums = qc.cusum(cal, head_start=0, decision_interval=5, se_shift=1, **common)
print(smooth.y[-1], sums.pos[-1], sums.neg[-1])
```

EWMA/CUSUM 的 `**options` 为 `sizes, center, std_dev, labels, newdata, newsizes, newlabels, mode`。两期连续递推，EWMA 报警索引是元组，CUSUM 的 `violations` 键是 `lower/upper`，`neg` 带负号。若用单列子组均值并给 `sizes>1`，CUSUM 需显式提供 `std_dev`。混有单值组的多列校准矩阵会进入个体路径，先核实合理子组。

## 计数门禁与能力

```python
disp = qc.overdispersion_test([2, 3, 4, 1], size=[80] * 4, type="binomial")
rejects = qc.p([2, 3, 4, 1], sizes=80, newdata=[8], newsizes=90, mode="exact")
cap = qc.process_capability(
    means, (9.8, 10.3), target=10.0, nsigmas=3, include_cpmk=True
)
print(disp.p_value, cap.cp, cap.cpk, cap.confidence_intervals["cpk"])
```

门禁用原始计数，参数名为 `size`；控制图使用 `sizes`。源代码比较原始计数样本方差与理论方差，二项用平均检验量、合并不合格概率；泊松分支没有暴露量校正。`p_value` 为右尾概率，采用 qcc 的五位有效数字。
不同暴露层参见[分层决策](./scenario-routing.md)。

`process_capability` 仅读取均值图或个体图的校准原始测量。`spec_limits=(None, usl)` 或 `(lsl, None)` 表示单侧；只有对应的 `cpu` 或 `cpl` 可用。`confidence_level` 选择能力指数区间覆盖率。`nsigmas` 指能力宽度倍数，概率限控制图需另给。`include_cpmk=True` 开启扩展点估计，R 的五组区间不含 Cpmk。

`obs_below/obs_above` 与 `exp_below/exp_above` 是读取尾部元组的属性，都是比例。实测采用严格越规格，预期小于 0.0001 的比例按 R 记 0。报告中分别乘以一百万得到 PPM；记录为 0 的预期不能推断零缺陷。`Ppm` 是考虑目标偏移的整体绩效指数，注意与计数单位 PPM 区分。

## 多变量、功效与排序

```python
pairs = pd.DataFrame(
    {
        "diameter": [10.0, 10.2, 9.9, 10.1, 10.3],
        "length": [20.1, 20.0, 20.2, 20.4, 20.3],
    }
)
t2 = qc.mqcc(
    pairs,
    type="T2.single",
    newdata=pairs.iloc[[0]],
    newlabels=["M1"],
    limits=True,
    pred_limits=True,
)
ellipse = qc.ellipse_chart(t2)
oc = qc.oc_curves(means, n=[2, 4, 8], grid=[0, 0.5, 1.0])
pareto = qc.pareto_analysis({"scratch": 12, "burr": 5, "dent": 5})
```

- `T2` 接受变量名 → 组×重复矩阵，或三维 ndarray（组、组内重复、变量）；传矩阵序列时每个元素代表一个变量。`T2.single` 用行×变量的二维数组或 DataFrame。两期配对和变量列名必须能对齐。
- `parameter_mode="qcc"` 的分组两期限均涉及 F，不同阶段比例不同；单值校准用 Beta，预测用 F。默认置信度为 `(1-0.0027)**p`。即便给出 `center/cov` 仍走 qcc 界限；`"known"` 要求两者均来自外部总体并使用 χ²。协方差须可逆，已知模式需要正定。`ngroups/size/nvars` 是结果属性。
- `limits` 和 `pred_limits` 保存上下限对。每套启用的界限都检查整条合并序列。解释校准段看 `beyond_limits`，监控段看 `beyond_pred_limits`。双变量控制椭圆需要启用 `limits`。`ellipse_chart(chart_all=False)` 可只展示监控点，保留原始全局 `indices`；改变椭圆函数的 `confidence_level` 影响边际线，轮廓取模型控制界。
- OC 要求校准各组样本量相等。支持 `xbar/R/S/p/np/c/u`。`xbar` 的 `grid` 是位置偏移（σ 单位），`R/S` 是尺度乘数，`p/np` 是不合格概率，`c/u` 是每组平均缺陷数。计量图可比较 `n` 列，计数图固定拟合样本量且不传 `n`。`beta[i][j]` 是网格 i、样本量 j 对应的单次漏报概率。OC 描述单次限值判定；多规则窗口、累积图及整批接收概率要分别建模。
- Pareto 接受映射、带索引 Series 或数值序列加 `labels`。降序、同频保留输入顺序。`percentages/cumulative_percentages` 已是 0–100，`percentage_base` 为分母；全零类别不生成有意义的占比。归因时保留类别定义和收集时期。

## 快照、摘要和绘图

```python
from dataclasses import asdict
import json

# 将本 Skill 的 scripts 目录加入模块路径后导入
from preflight_check import json_ready
from spc_dashboard import format_violation_table, plot_localized
from spc_language import localized_summary

payload = json.dumps(json_ready(asdict(means)), ensure_ascii=False, allow_nan=False)
events = format_violation_table(means)
lang = "zh-CN"  # 本次交付语言，由用户或当前对话确定
text = localized_summary(means, digits=6, lang=lang)
fig, ax = plot_localized(means, lang=lang)  # 已安装 plot extra 时使用
```

快照中的数据已冻结。`statistics/new_statistics`、`labels/new_labels` 按阶段分开保存。Shewhart 控制限按点展开；`center/std_dev` 对变样本量 `np` 可能是向量。不要用 `zip(statistics,lcl)` 只扫校准段而漏掉监控段。`ControlChartResult` 没有 `x` 字段。图号等于全局索引加一。`None` 索引在原始快照中保留，异常表只列可定位事件。

所有 `plot_*` 接受类型相符的 Result、可传 `ax=` 并返回 `(fig, ax)`。`plot_pareto` 返回频数主轴，累计百分比用右轴。仪表板负责布局和导出。`CapabilityResult` 的直方图和模型曲线坐标已保存。无需自行分箱或重画控制限。

## 源码签名索引

以下为本仓库公开签名，省略类型注解以便对照位置参数、关键字参数与默认值。只有标注模块前缀的两个函数需从规则子模块导入。

~~~text
R(data, **options)
S(data, **options)
c(data, sizes=None, **options)
cusum(data, *, head_start=0.0, decision_interval=5.0, se_shift=1.0, **options)
ellipse_chart(result, *, chart_all=True, ngrid=50, confidence_level=None, correct_multiple=True, xlim=None, ylim=None)
estimate_std_dev(data, chart_type='xbar', std_dev=None, *, sizes=None, mode='qcc', k=2)
evaluate_rules(result, rules=None, *, run_length=None)
ewma(data, *, lambda_=0.2, nsigmas=3.0, **options)
format_summary(result, *, digits=6)
g(data, sizes=None, **options)
limits_c(center, std_dev=None, sizes=None, conf=3.0, *, mode='qcc')
limits_g(center, std_dev=None, sizes=None, conf=3.0, *, mode='qcc')
limits_np(center, std_dev=None, sizes=None, conf=3.0, *, mode='qcc')
limits_p(center, std_dev=None, sizes=None, conf=3.0, *, mode='qcc')
limits_r(center, std_dev, sizes, conf=3.0, *, mode='qcc')
limits_s(center, std_dev, sizes, conf=3.0, *, mode='qcc')
limits_t2(ngroups, size, nvars, conf, *, parameter_mode='qcc')
limits_t2_single(ngroups, size=1, nvars=None, conf=0.95, *, parameter_mode='qcc')
limits_u(center, std_dev=None, sizes=None, conf=3.0, *, mode='qcc')
limits_xbar(center, std_dev, sizes, conf=3.0, *, mode='qcc')
limits_xbar_one(center, std_dev, sizes=None, conf=3.0, *, mode='qcc')
mqcc(data, type='T2', *, center=None, cov=None, limits=True, pred_limits=False, labels=None, newdata=None, newlabels=None, confidence_level=None, parameter_mode='qcc')
nelson_rules(result)
np(data, sizes=None, **options)
oc_curves(result, *, n=None, grid=None, nsigmas=None)
overdispersion_test(x, size=None, *, type=None)
p(data, sizes=None, **options)
pareto_analysis(counts, *, labels=None)
plot_capability(result, *, ax=None, title='Process capability', xlabel='Measurement', ylabel='Density', add_stats=True, legend=True)
plot_control_chart(result, *, ax=None, title=None, xlabel=None, ylabel=None, labels=None, add_stats=True, legend=True)
plot_cusum(result, *, ax=None, title='CUSUM chart', xlabel='Group', ylabel='Cumulative sum (standard errors)', labels=None, add_stats=True, legend=True)
plot_ellipse(result, *, ax=None, show_id=False, title='Ellipse chart', xlabel=None, ylabel=None, legend=True)
plot_ewma(result, *, ax=None, title='EWMA chart', xlabel='Group', ylabel='Group statistic', labels=None, add_stats=True, legend=True)
plot_mqcc(result, *, ax=None, chart_all=True, title=None, xlabel='Group', ylabel='Hotelling T²', add_stats=True, legend=True)
plot_oc_curves(result, *, ax=None, title=None, xlabel=None, ylabel='Probability of Type II error (β)', legend=True)
plot_pareto(result, *, ax=None, title='Pareto chart', xlabel='Category', ylabel='Frequency', ylabel2='Cumulative percentage')
process_capability(result, spec_limits, *, target=None, std_dev=None, nsigmas=None, confidence_level=0.95, include_cpmk=False)
pyqcc.rules.beyond_limits(result)
pyqcc.rules.violating_runs(result, run_length=7)
qcc(data, type='xbar', **options)
qcc_groups(data, sample)
sd_c(data, sizes=None)
sd_g(data, sizes=None)
sd_np(data, sizes)
sd_p(data, sizes)
sd_r(data, sizes=None, std_dev='UWAVE-R', *, mode='qcc')
sd_s(data, sizes=None, std_dev='UWAVE-SD', *, mode='qcc')
sd_u(data, sizes)
sd_xbar(data, sizes=None, std_dev='UWAVE-R', *, mode='qcc')
sd_xbar_one(data, sizes=None, std_dev='MR', k=2, *, mode='qcc')
stats_c(data, sizes)
stats_g(data, sizes=None)
stats_np(data, sizes)
stats_p(data, sizes)
stats_r(data, sizes=None)
stats_s(data, sizes=None)
stats_t2(data, center=None, cov=None)
stats_t2_single(data, center=None, cov=None)
stats_u(data, sizes)
stats_xbar(data, sizes=None)
stats_xbar_one(data, sizes=None)
u(data, sizes=None, **options)
xbar(data, **options)
xbar_one(data, *, k=2, **options)
~~~

## Result 快照字段

以下为实际序列化字段（属性另见上文）。

~~~text
CapabilityResult = nobs, center, std_dev, lsl, usl, target, nsigmas, confidence_level, cp, cpl, cpu, cpk, cpm, cpmk, confidence_intervals, observed_tails, expected_tails, bin_edges, bin_density, curve_x, curve_density, has_target
ControlChartResult = chart_type, data, statistics, sizes, center, std_dev, lcl, ucl, nsigmas, confidence_level, new_data, new_statistics, new_sizes, labels, new_labels, violations, mode, std_dev_method, k, run_length, limits_source
CusumResult = data, statistics, sizes, center, std_dev, std_dev_method, sample_type, mode, labels, new_data, new_statistics, new_sizes, new_labels, x, head_start, decision_interval, se_shift, pos, neg, violations
EllipseChartResult = variable_names, center, contour_level, confidence_level, marginal_confidence_level, correct_multiple, x_limits, y_limits, x_grid, y_grid, t2_grid, segments, points, indices, labels, calibration_count, violations, monitoring_t2_grid, monitoring_segments, contour_sizes, additional_segments, within_phase_sizes_vary
EwmaResult = data, statistics, sizes, center, std_dev, std_dev_method, sample_type, mode, labels, new_data, new_statistics, new_sizes, new_labels, x, lambda_, nsigmas, y, sigma, lcl, ucl, violations
LimitsResult = lcl, ucl
MultivariateControlChartResult = statistics, means, center, cov, chart_type, data, new_data, new_statistics, new_means, labels, new_labels, variable_names, limits, pred_limits, confidence_level, parameter_mode, violations, sizes, new_sizes
OcCurvesResult = chart_type, grid, n, beta, xlabel, reference_point
OverdispersionResult = distribution, n, df, observed_variance, theoretical_variance, variance_ratio, statistic, p_value
ParetoResult = categories, frequencies, cumulative_frequencies, percentages, cumulative_percentages, percentage_base
StatsResult = statistics, center
StdDevResult = chart_type, method, std_dev, mode
T2LimitsResult = control, prediction
T2StatsResult = statistics, means, center, cov
~~~
