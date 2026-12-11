# R qcc 2.7 → pyqcc 0.6.3 对账清单

## 函数与对象映射

| R 入口 | Python 入口 / 用法 | 对账时保留 |
|---|---|---|
| `qcc.groups` | `qcc_groups(data, sample)` | 因子顺序、原始重复次序、NA 填充、全单值时矩阵化简 |
| `qcc(type=...)` | `qcc`，或 `xbar/R/S/xbar_one/p/np/c/u/g` | `newdata/newsizes/newlabels` 按段传，区分 σ 界限、概率限和手工限 |
| `stats.* / sd.* / limits.*` | 对应 `stats_xbar` … `limits_g` 共 27 个公开函数 | `R/S/xbar.one` 后缀变 `r/s/xbar_one`；底层标量压缩规则与图级展开单独对比 |
| `beyond.limits / violating.runs / shewhart.rules` | `pyqcc.rules.beyond_limits`、`pyqcc.rules.violating_runs`、`evaluate_rules` | `rules="qcc"`，默认连续链长度 7，压限不报，压中心断链 |
| `qcc.overdispersion.test` | `overdispersion_test(x, size, type=...)` | 传原始计数；泊松或二项分开，p 值五位有效数字 |
| `process.capability` | `process_capability` → `plot_capability` | 校准期数据、目标、规格、`nsigmas`、置信度及预期尾部的归零规则 |
| `ewma / cusum` | `ewma / cusum` | `lambda_`、`head_start/decision_interval/se_shift`；合并时间轴，但限值的估计只用基线 |
| `ewmaSmooth` | `ewma` 内部平滑结果 `y` | 无独立可排序任意横坐标及 `start` 的 Python 入口 |
| `mqcc` | `mqcc(type="T2" 或 "T2.single", parameter_mode="qcc")` | 校准及预测限开关分开；给定样本中心/协方差仍留在 qcc 模式 |
| `stats.T2 / stats.T2.single` | `stats_t2 / stats_t2_single` | 均值、协方差、每组统计量；核实配对与重复轴 |
| `limits.T2 / limits.T2.single` | `limits_t2 / limits_t2_single` | 校准组数、子组大小、变量数、置信度、两期界限 |
| `ellipseChart` | `ellipse_chart` → `plot_ellipse` | 计算网格与已保存线段；保留显示点的全局索引 |
| `oc.curves` 及 `oc.curves.{xbar,R,S,p,c}` | `oc_curves` → `plot_oc_curves` | 校准样本量等大；p/np 与 c/u 各共用分布路线 |
| `pareto.chart` | `pareto_analysis` → `plot_pareto` | 同频时输入出现顺序、频数、累计数和百分比 |
| 各 `plot.*` 方法 | `plot_control_chart/plot_ewma/plot_cusum/plot_mqcc/plot_pareto` | 传入对应 Result，返回 Matplotlib `(fig, ax)` |
| 各 `print.* / summary.*` | `format_summary(result)` | 文本与结构化字段分开交付 |

## 逐步复核

1. 记录 R、qcc 和 pyqcc 的版本、原始数据集与 R 参数。相同顺序生成子组；R 矩阵按列展开，二维个体图尤其要核对形状。Python 每行作为子组的输入，尽量提供真实标签。
2. 单变量显式 `mode="qcc"`；多变量用 `parameter_mode="qcc"`。设相同的 `center/std_dev`、`confidence_level/nsigmas`、`limits` 和规则，原版默认只有两条 qcc 规则。Nelson 为 Python 扩展。
3. 按段先对 `sizes/statistics`、`new_sizes/new_statistics`，再核对中心、σ、控制限和判异。保留范围表值的有效位数。检查维度后，连续值按 `rtol=1e-6, atol=1e-8`；NA 对 NaN，先对缺失掩码。R 的单对限值可按组展开，再与 Python 图级限值比较。
4. 离散索引逐项转换 `i_python = i_R - 1`，保留顺序及未知标记；R 的 NA 索引保留为 `None`。`beyond_limits` 返回先上后下；同侧链先正后负，结果次序不一定是时间排序。仅用于显示时才合并、排序和去重。
5. 能力用同一时期的个体值，单边缺侧及不可用指标保持未定义。比较比例前确认显示单位。额外 `include_cpmk=True`、Pp/Ppk 与非正态补充均独立标注。
6. 查看本仓库 `scripts/generate_*_data.R` 与 `tests/fixtures/` 的对应结果；有疑义时在本机 R 中打印函数，如 `Rscript -e "print(qcc:::limits.p)"`。只读对账可以将导出脚本的目标指向系统临时目录。

## 易出现“同参数不同结果”的位置

- `d2` 查表至 25，`d3` 至 50，`c4` 用解析计算；MVLUE 权重由常数生成。`xbar` 任一校准子组超过 25 且方法未指定时切 `RMSDF`；直接 `sd_xbar` 默认仍是 `UWAVE-R`。`R` 图 σ 限若涉及大于 50 的组可直接报错，提供 σ 也不消除此边界。
- R 图级个体图未向估计器转交非默认 `k`。复刻该情形，先用 R `sd.xbar.one(k=...)` 得到 σ，再传给 R 图级入口。Python `xbar_one(k=...)` 确实使用该跨度；窗口数按校准期计算。
- 变样本量 `np` 的中心可为校准向量并在合并序列中循环，独立校准/监控尺寸必须保存；等样本量 `p` 图中央概率限在总组数 ≥3 时会复现 R 的矩阵维度错误。改用 exact 属于另一次分析，记录差异及原因。
- Windows R 在个体图非标准置信度（如 `0.903350830078125`）上可能因 x87 与平台数学库舍入而相差末位 ULP。本仓库保留严格越限比较。连续值按既定容差；压线在本实现的精确限值上验证，跨语言边缘点用明确内外偏移（如 `1e-12`）。不要给所有规则统一加 epsilon。
- 手工限、概率限或截断限与 Nelson 1 的模型 ±3σ 可不同。概率限控制图用于能力时显式给 `nsigmas`。`mqcc` 两套启用的界限均可命中任一阶段，椭圆使用控制界。
- `"exact"` 是新分析可选模式；非默认常数、大组、部分计数离散分位数等可与 R 历史实现不同。对账保留原配置、原始错误与复核结果。

## Intentional Differences 与替代写法

| R 习惯 | Python 处理 |
|---|---|
| 可变全局 `qcc.options` | 在每次拟合上显式传模式、规则、连续长度与限值；将参数和快照一起存档 |
| `blues.colors` | 在已有 Matplotlib 轴/样式中定制可视化 |
| `cause.and.effect` | 在报告中填入 [Mermaid 5M1E 模板](./nelson-and-ocap.md)，把每条可能原因连到证据 |
| `sd.*` 透传预先算好的 σ 向量 | 传合适的已知标量或明确的估计方法；变样本量输出向量由相应模型生成 |
| R 控制台交互标点、能力图任意 `breaks`、按字符串寻找自定义统计函数 | 使用结构化快照、文本摘要、预计算能力分箱与显式 Python 规则 callable；原始调用级 `limits=` 覆盖应在拟合时指定 |
