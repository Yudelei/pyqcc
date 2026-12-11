# 第三方来源与署名

pyqcc 0.6.3 的 Python 移植版本采用 GNU General Public License 第 2 版或任何后续版本（`GPL-2.0-or-later`）。本文件记录 2026-12-11 首次提交中使用的上游实现和数值样例。完整许可条款随包提供。[许可证全文](LICENSE)

## qcc 2.7

单变量与多变量控制图、过程能力、过度离散检验、OC 曲线和 Pareto 分析参照 Luca Scrucca 编写的 R 包 qcc 2.7 移植。包元数据将 Greg Snow 和 Peter Bloomfield 列为贡献者，许可为 `GPL (>= 2)`。pyqcc 将这些功能改写为 Python，分别提供数值结果和绘图入口。[qcc 2.7 版本与署名](https://github.com/cran/qcc/blob/2.7/DESCRIPTION) · [该版本的 R 源码](https://github.com/cran/qcc/tree/2.7/R)

## R 数值与图形例程

下表列出 Python 移植使用的 R 4.6.2 源文件。各文件原有的版权声明随源码保留。R 的发行说明另载各组件的版权信息。[R 4.6.2 版权说明](https://svn.r-project.org/R/tags/R-4-6-2/doc/COPYRIGHTS)

| pyqcc 模块 | R 4.6.2 来源和署名 |
| --- | --- |
| `_mathlib`、`charts._chisq` | `lgamma.c`、`lgammacor.c`、`qgamma.c`、`pgamma.c`。Ross Ihaka、The R Core Team、The R Foundation、Morten Welinder。[Mathlib 源码](https://svn.r-project.org/R/tags/R-4-6-2/src/nmath/) |
| `charts._normal`、`charts._tukey` | `qnorm.c`、`qtukey.c`、`ptukey.c`、`pnorm.c`。Ross Ihaka、The R Core Team、The R Foundation。[Mathlib 源码](https://svn.r-project.org/R/tags/R-4-6-2/src/nmath/) |
| `charts._poisson` | `dpois.c`、`bd0.c`、`stirlerr.c`。Catherine Loader、Morten Welinder、The R Core Team。[Mathlib 源码](https://svn.r-project.org/R/tags/R-4-6-2/src/nmath/) |
| `charts._beta`、`charts._beta_asymptotic` | R 的不完全 Beta 函数实现源于 A. R. DiDonato 与 A. H. Morris Jr. 的 Algorithm 708（1992）。二项分布接口另参照 Ross Ihaka、The R Core Team 和 The R Foundation 的 `pbinom.c`。[toms708.c](https://svn.r-project.org/R/tags/R-4-6-2/src/nmath/toms708.c) · [pbinom.c](https://svn.r-project.org/R/tags/R-4-6-2/src/nmath/pbinom.c) |
| `charts.attributes`、`charts._poisson_quantile` | 离散分位数的边界和搜索参照 `qgeom.c`、`qpois.c` 与 `qDiscrete_search.h`。Ross Ihaka、The R Core Team、The R Foundation。[离散分位数搜索](https://svn.r-project.org/R/tags/R-4-6-2/src/nmath/qDiscrete_search.h) |
| `capability`、`ellipse`、`stats` | 分箱与坐标刻度参照 R 的 `hist.R` 和 `pretty.c`，等值线参照 `contour-common.h`，组内方差累加遵循 `cov.c`。相关源码署名 The R Core Team、The R Foundation、Robert Gentleman 和 Ross Ihaka。[R 4.6.2 源码树](https://svn.r-project.org/R/tags/R-4-6-2/src/) |

## 黄金基准使用的样例

- `pistonrings`、`orangejuice`、`circuit`、`pcmanufact` 取自 qcc 2.7。其数据帮助页注明来源为 D. C. Montgomery 的 *Introduction to Statistical Quality Control*，第 2 版（1991）。黏度样例取自 qcc 2.7 教程所引的 Montgomery 第 242 页。[数据帮助页](https://github.com/cran/qcc/tree/2.7/man) · [黏度样例](https://github.com/cran/qcc/blob/2.7/vignettes/qcc_a_quick_tour.Rmd)
- `boiler` 取自 qcc 2.7 的锅炉温度数据，原始出处为 R. L. Mason 与 J. C. Young 的 *Multivariate Statistical Process Control with Industrial Applications*（2002），第 86 页。分组 T² 样例取自该版本的 `mqcc` 帮助页，原始出处为 T. P. Ryan 的 *Statistical Methods for Quality Improvement*，第 2 版（2000），表 9.2。[boiler 数据说明](https://github.com/cran/qcc/blob/2.7/man/boiler.Rd) · [mqcc 示例](https://github.com/cran/qcc/blob/2.7/man/mqcc.Rd)
