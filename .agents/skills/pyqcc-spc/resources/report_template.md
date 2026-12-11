# SPC 工程报告 · $characteristic

> **受控状态与风险**　$status  
> **能力解释条件**　$capability_warning

| 过程 / 单位 | 范围与时期 | 风险等级 | 处置责任人 / 截止时间 |
|---|---|---|---|
| $characteristic | $scope | $risk | $owner |

| 校准 Cp / Cpk | 同期整体 Pp / Ppk | 命中规则的唯一子组数 |
|---|---|---:|
| $within_card | $overall_card | $signal_count |

## 采样、体检与图型选择

$basis

| 校准子组数 / 有效观测 | 监控子组数 | 有效组大小分布 | 常数模式 / σ 估计 |
|---|---|---|---|
| $cal_n / $observations | $mon_n | $sizes | $mode / $sigma_method |

| 体检 | 结果与行动 |
|---|---|
| 原始测量正态性 | $normality |
| 生产顺序 Lag-1 | $acf |
| 计数过度离散 | $dispersion_gate |
| 缺测、样本充分性与其他提示 | $warnings |

## 异常明细

$violation_table

先按散度、再按位置解读。同一张图的同一点列出全部命中规则。窗口报警标记末点；追溯时包括此前整个命中窗口，必要时跨阶段查批。根因列须区分待验证假设与已确认事实。

## 过程能力与整体绩效

规格和目标来自 $spec_source。下表的两套估计使用 $performance_period。规格限由工程要求给定，控制限来自校准数据。

| 指标 | 数值 | 区间或说明 |
|---|---:|---|
$capability_rows

| 实测低于 LSL / 高于 USL（PPM） | 正态模型预期低于 / 高于（PPM） |
|---|---|
| $obs_ppm | $exp_ppm |

$spec_trace

$non_normal

## 图形与数值证据

$figure

$artifacts

## 5M1E 待验证原因

现场填写每条分支的证据编号，未确认的原因保持假设状态。

~~~mermaid
flowchart LR
  A["人 · 班次、操作记录"] --> E["$effect"]
  B["机 · 维护、刀具寿命"] --> E
  C["料 · 来料批次"] --> E
  D["法 · 参数或程序版本"] --> E
  F["测 · 量具、校验、重复测量"] --> E
  G["环 · 温湿度、预热"] --> E
~~~

## OCAP 行动清单

| 触发 / 范围 | 遏制或排查 | 责任人 | 截止 | 关闭证据 / 状态 |
|---|---|---|---|---|
$actions

基线版本及特殊原因剔点记录：$baseline_revision
