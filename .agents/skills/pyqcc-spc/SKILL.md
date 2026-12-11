---
name: pyqcc-spc
description: >-
  Analyze manufacturing SPC data with pyqcc. Use for Shewhart xbar/R/S/xbar_one/p/np/c/u/g,
  Nelson rules, EWMA/CUSUM drift, Hotelling T² and control ellipses, overdispersion,
  Cp/Cpk/Pp/Ppk and non-normal capability, OC curves, Pareto, R qcc 2.7 migration,
  or an OCAP quality diagnosis report. 适用于合理子组、控制图判异、过程能力、质量诊断与异常反应计划。
---

# 用 pyqcc 做制造过程监控

从原始观测、采样顺序和规格来源出发，交付可追溯到批号的结论。
拟合、判异和基础绘图都调用当前仓库的 `pyqcc`。
保留用户的单位、图纸版本、校准窗口和控制计划判据。

## 交付语言

用户指定交付语言时优先采用该语言，否则跟随当前对话语言。中文使用 `zh-CN`，英文使用 `en`。在一次任务开始时确定这一值，并在每个导出、复画及纯数值命令上显式传入 `--lang`。同一批交付的 PNG、报告、异常表、数值摘要以及报告中的警示都使用这一语言。例：中文对话中用户要求英文报告时，整批传 `--lang en`。

直接在终端运行时，`--lang` 优先于调用方通过 `PYQCC_SPC_LANG` 传入的对话语言。两者均省略时默认 `zh-CN`。脚本无法从终端读取聊天记录。始终逐字保留批号、变量名、缺陷类别和用户提供的标识，JSON 字段名、规则键与阶段代码沿用原值。

## 环境与入口

从含 `pyproject.toml` 的仓库根目录运行。Python 限定 3.13，`uv.lock` 决定依赖版本。
先验证实际解释器与库版本：

```powershell
uv run --locked python -c "import sys, importlib.metadata as m; print(sys.version, m.version('pyqcc'))"
```

带图交付优先 `uv run --locked --extra plot python ...`。
只需数值时用 `uv run --locked python ...`。绘图函数按需导入 Matplotlib。
在 PowerShell 中设置路径并运行完整示例：

```powershell
$skillDir = ".agents/skills/pyqcc-spc"
$reportLang = "zh-CN"
$reportDir = Join-Path "outputs" "pyqcc-$reportLang"
uv run --locked --extra plot python "$skillDir/examples/demo_end_to_end.py" --output-dir "$reportDir" --lang $reportLang
```

命令将结果写入当前项目的 `outputs/pyqcc-zh-CN/`。将 `$reportLang` 换为 `"en"` 并重新执行后，两套导出分别保存在各自的语言目录中。
输入为[合成轴径长表](./examples/sample_xbar_r.csv)，连续批次中每批有 4 或 5 次测量。
[端到端示例](./examples/demo_end_to_end.py)同时演示基线异常、监控偏移和能力结论的限制。
换成自己的数据前，更新字段映射、单位、规格与阶段边界。

## 六个场景

| 场景与工程问题 | 计算入口 | 执行与解读 |
|---|---|---|
| A 建立单变量基线，判断当班工况是否变化 | `qcc_groups`、`R`/`S` → `xbar`；单件 `xbar_one`；计数先 `overdispersion_test` 再 `p/np/c/u`，等待计数 `g` | [数据体检](./scripts/preflight_check.py)、[选型矩阵](./references/scenario-routing.md) |
| B 连续流中检测小幅、持续偏移 | `ewma`、`cusum`，监控继续使用原模型和末态 | [参数及输出](./references/pyqcc-api-cookbook.md)、[漂移响应](./references/nelson-and-ocap.md) |
| C 相关尺寸、温压等联合监控 | `mqcc`；两变量联动 `ellipse_chart`，逐期读预测限 | [仪表板](./scripts/spc_dashboard.py)、[多变量路线](./references/scenario-routing.md) |
| D 评估规格符合性、短期能力和实际整体绩效 | `process_capability`、`overall_performance`；偏态用 `non_normal_capability` | [能力补充](./scripts/spc_extras.py)、[报告模板](./resources/report_template.md) |
| E 评估控制图对指定偏移的单次检出功效 | `oc_curves` → `plot_oc_curves`，读取 `1 − β` | [OC 输入条件与网格单位](./references/pyqcc-api-cookbook.md) |
| F 按缺陷类别确定排查优先级 | `pareto_analysis` → `plot_pareto` → 5M1E → OCAP | [Pareto 布局](./scripts/spc_dashboard.py)、[证据与响应表](./references/nelson-and-ocap.md) |

若任务涉及复刻 R 输出，先读 [R qcc 2.7 迁移清单](./references/r-qcc-migration.md)。
只读取当前路线所需的参考页；实际参数和可用字段以安装版本源码为准。

## 六步标准作业流程

### Step 1 · 接入与体检

1. 记录特性、单位、时间、批号、设备/腔位、量具、分母或检验机会。
2. 按生产时间排列。明确一次抽样内哪些观测共享同一短期工况，保留最初行号。
3. 将数据标为 Calibration / Monitoring。无阶段列时，体检会把整表当作校准段。
4. 运行体检。先处理空组、重复使用的批号、不完整配对及未知阶段标记，再考虑估计。

```powershell
uv run --locked python "$skillDir/scripts/preflight_check.py" "$skillDir/examples/sample_xbar_r.csv" --layout long --values shaft_diameter_mm --group batch --phase phase --lang $reportLang
```

长表按 `qcc_groups` 整理。宽表传同一特性的重复测量列。多变量表传同一时点的配对列。
计数表声明 `--kind`、计数列及所需的 `--size`；缺陷数可以超过受检件数，不合格品数受检验数约束。

查看 `valid_observations`、`size_distribution`、`warnings` 和建议图型。
正态性检查原始值；长/宽表 Lag-1 检查子组均值的时间顺序。独立性、采样代表性另需工程判断。

### Step 2 · 确定模式和阶段

记录目的（新分析或 R 对账）、图型、常数模式、σ 估计法、规则集及控制限参数。
明确列出 Phase I 的起止批号、Phase II 的起始批号与监控期分母。
已发布的基线使用明确版本。换线、工艺实质变更后，建立新版本并说明适用期。

样本量随批次变化时保留逐组样本量和控制限。
缺少真实规格时，继续做稳定性和 OC 分析；能力部分写明缺少图纸规格。

### Step 3 · 拟合与判异

先读散度图，再读位置图。需要两套规则时传 `rules=("qcc", "nelson")`。
同一个基线只拟合一次；用已保存 Result 生成表、摘要、图和 JSON。
核对 `std_dev_method`、`sizes`、`new_sizes`、`limits_source` 及规则名。

Phase I 的报警需要现场证据。已确认特殊原因时，记录原因、原始索引、批号与轮次，
调用 `phase1_exclude_and_refit`，核对前后中心、σ 和上下限，保存原版和修订版。
监控期保留报警记录，用已批准基线作判断。

### Step 4 · 能力或专项分析

能力表基于个体原始值，列出样本时期、规格、目标、组内 σ、整体 σ 与估计方法。
过程稳定且模型假设可接受，才可用能力指数支持结论。其余情况在顶部明确限制，并列出描述性指标。
单侧规格只报告可用侧；模型预期尾概率和实测比例分别列出，注明 PPM 换算。

微偏移、相关指标、检出功效、缺陷排序分别走场景 B、C、E、F。
极端分位数样本信息不足时在结果旁注明，不用少量尾部数据作 PPM 保证。

### Step 5 · 映射到现场并制定 OCAP

用 `format_violation_table` 按点合并规则。保留原始索引、阶段、图号、批号及统计量。
窗口规则命中末点，追溯窗口覆盖的前序批次。连续窗口可能横跨校准与监控分界。
EWMA 报告平滑值；CUSUM 报告双侧累积；T² 逐期核实对应控制限或预测限。

按[判异与 OCAP 对照](./references/nelson-and-ocap.md)列出待验证假设、遏制范围、
证据、负责人、期限和复验标准。区分规则报警、实测超规格与证实的物理根因。

### Step 6 · 交付与回查

保存 `dataclasses.asdict(result)`，用 `json_ready` 转为标准 JSON。
字符串批号按原样保存；`NaN` 等非有限值写为 `null`，解释其字段语义。
用 [localized_summary](./scripts/spc_language.py) 本地化 `format_summary(result)` 的呈现标签，按[中文报告模板](./resources/report_template.md)或[英文报告模板](./resources/report_template.en.md)写结论。单张图（含 EWMA、CUSUM、OC）使用 [plot_localized](./scripts/spc_dashboard.py)，传入同一 `lang`。

默认交付 `snapshot.json`、`summary.txt`、`violations.md`、`report.md` 及成功导出的 PNG。
图形失败时报告标明原因和安装命令，仍交付数值与文本。用异常表抽查一个监控批次能否回查原始记录。

### 在已有报告上复用结果

从同一份 JSON 再导出一张图：

```powershell
uv run --locked --extra plot python "$skillDir/scripts/spc_dashboard.py" xbar "$reportDir/snapshot.json" --image "$reportDir/replot.png" --output "$reportDir/render.json" --lang $reportLang
```

三个脚本成功时向标准输出写 JSON；`--output` 同时保存相同内容。
输入或写入错误返回退出码 2 并在标准错误中说明原因。
绘图回退的 JSON 含 `image=null`、`warning` 和数值摘要，调用方按此决定是否嵌图。

| 要复用的内容 | 从哪里读取 |
|---|---|
| 绘制均值、散度与能力 | 快照的 `results.mean`、`results.dispersion` 和可选 `results.capability` |
| 绘制 T² 与双变量轮廓 | `results.mqcc` 与可选 `results.ellipse`；各项均来自 `asdict` |
| 重现缺陷排序图 | `results.pareto`；保留原始收集时期及类别口径 |
| 查找异常所属实体 | 校准及监控标签、全局索引、实际时间和批号列的对应关系 |

### 报告发布前抽查

- 核对一条监控记录的批号、图号、时间、单位和分母。
- 核对极值所在子组的 `lcl/ucl`、实际命中规则及处置理由。
- 对能力表抽查一个单侧尾部的比例与 PPM 单位。
- 若要发布修订基线，保留原始基线快照和确认过的特殊原因记录。

## 八条工程护栏

1. **常数模式**  
   对账 R qcc 2.7 时显式传 `mode="qcc"`，保留历史表值和边界。
   新 Python 分析推荐 `mode="exact"`。涉及 `d2` 的 25、`d3` 的 50 表界时按方法核实；
   exact 计算理论常数，样本不足、无组内自由度等统计约束仍然适用。

2. **校准与监控隔离**  
   一旦有监控段，单变量入口使用 `newdata`，需要时传 `newsizes`、`newlabels`。
   校准期只用自身数据估计参数和体检；禁止将监控期拼入校准矩阵后重拟合。

3. **散度 → 均值 → 能力**  
   分组计量先查 `R`/`S`。任一阶段或图有信号时，报告顶部标注过程未受控或基线待查。
   若有规格，强制并列同一时期口径的 Cp/Cpk 与 Pp/Ppk，按需另列监控期整体绩效，暂停能力放行结论。

4. **计数门禁**  
   选 `p/np/c/u` 前用 `overdispersion_test`。显著过度离散时标明传统限偏窄、误报风险上升；
   检查分母、检验机会、聚类和混批。变暴露量按等暴露层检查，数据不足写“无法判定”。

5. **偏态与规则**  
   `g` 图优先传 `confidence_level` 并核实等待计数口径。
   在 `R/S/p/np/c/u/g` 上启用 Nelson 时，在交付物中披露偏斜与离散性会改变误报率。

6. **能力入口与假设**  
   只给 `process_capability` 传 `xbar` / `xbar_one` 的结果。上游用概率限时显式给 `nsigmas`。
   已给目标则传 `target=...` 和 `include_cpmk=True`。非正态时走 `spc_extras.py` 复核，核对模型与规格的尺度。

7. **多变量两期界限**  
   `mqcc` 默认 `parameter_mode="qcc"`。有外部总体均值和协方差且确要用 χ² 界限才用 `"known"`。
   监控期开 `pred_limits=True`。双变量保留 `limits=True` 并生成 `ellipse_chart`；
   椭圆使用控制界，Phase II 决策须回读 T² 的预测界。

8. **索引与绘图**  
   违例为合并后的 0-based 全局索引 `i`。Shewhart 的 1-based 图号为 `i+1`；
   `EwmaResult` / `CusumResult` 才有对应的 `x` 序列。`None` 表示未知位置，不能当作零号点。
   先保存数值再导图。缺少 Matplotlib 时提示 `uv sync --locked --extra plot`。若系统字体缺字，安装能覆盖原始标签的字体（中文可用 Noto Sans CJK SC）。绘图失败时交付所选语言的摘要和异常表，报告只引用成功生成的图片。
