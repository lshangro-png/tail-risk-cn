# 尾部风险：研报复现与方法检验

[English](README_en.md)

本项目复现国内外关于尾部风险识别、资产配置与预警的研究，并检验每篇研究的核心结论：
它测到的是信号，还是噪声？

整个项目只有 notebook：`00_data.ipynb` 把行情取到本地 SQLite 数据库，`01_methods.ipynb` 放全部共用方法，
每篇研究放在 `studies/` 下的独立目录，第一格用 `%run ../../01_methods.ipynb` 引入方法、从数据库读数据。
目录里的 README 按固定格式写明：原文结论 → 口径差异 → 复现结果 → 判定。

## Research note

[`paper/research_note.pdf`](paper/research_note.pdf)（英文，11 页）：*Do Tail-Risk Models Add Value Beyond Volatility and Correlation? Evidence from Multi-Asset Markets*。
把两条最强的研究线合并成一个问题：尾部风险方法能否在当前波动率和相关性之外提供增量信息。
检验一是相关强度匹配的高斯 Copula 零假设下的尾部依赖（含新增的 6 资产周度面板）：Clayton 系数的横截面排序主要由普通相关决定，但其均值相对匹配相关的高斯零假设有小幅、统计显著的超出；有独立尾部参数的模型能检测到超出相关的尾部依赖。检验二是尾部风险平价的分解（ES 与 GARCH 条件化各自的贡献，计入实际换手与交易成本）：在所研究的样本与执行规则下，ES 预算相对波动率预算没有统计显著的夏普改善（这不等于 ES 预算未达成其平衡尾部风险贡献的目标）；GARCH 条件化约 0.11 的夏普改善是点估计，置信区间包含零，计入交易成本后消失。
中文译本：[`paper/research_note_zh.pdf`](paper/research_note_zh.pdf)（《尾部风险模型能否提供波动率与相关性之外的信息？》，用 xelatex 编译）。
数字与图表（中英文两套）由 [`paper/research_note.ipynb`](paper/research_note.ipynb) 从数据库生成。这是研究笔记，未经同行评审。

[`paper/estimation_note.pdf`](paper/estimation_note.pdf)（英文，12 页）：*Structural Estimation under Distributional Misspecification: Finite-Sample and Asymptotic Properties of Relative Tail-Risk Estimators*。
由 09 篇引出：min ES 的解对目标的严格递增变换不变，ES 风险贡献份额对共同正比例缩放不变；零均值椭圆分布下 ES 之比只取决于散布矩阵的形状，高斯插件的总体尺度误差在比值中抵消，所以即使径向分布设定错误，比值估计仍可相合（有限样本偏差小是模拟结果，并非证明的严格无偏）。
比较样本协方差插件、Tyler 形状估计量与历史法三种 ES 比值估计量的概率极限、渐近分布（含四阶矩不存在时的稳定极限；Tyler 的渐近理论限于已知中心，样本均值中心化只有启发式论证）与有限样本表现，并在一个非椭圆的崩盘混合例子中说明椭圆结构不成立时的后果。
正文逐条标明哪些结论引自文献、哪些是本文推导、哪些只是模拟证据。
中文译本：[`paper/estimation_note_zh.pdf`](paper/estimation_note_zh.pdf)（《分布误设下的结构化估计：相对尾部风险估计量的有限样本与渐近性质》，用 xelatex 编译）。
图表（中英文两套）由 [`paper/estimation_note.ipynb`](paper/estimation_note.ipynb) 从 09 篇的缓存结果生成；理论附注的中文版见 09 篇目录。

## 研究进度

| 目录 | 研究 | 状态 | 判定 |
|---|---|---|---|
| [`studies/01_single_asset_tail/`](studies/01_single_asset_tail/) | 单资产肥尾的事实；六种 VaR/ES 估计方法的回测 | ✅ | **整理稿的肥尾事实成立；GARCH-EVT 最可靠，正态不可用；Z2 的 −0.70 阈值在长样本中失效，改按样本计算 p 值** |
| [`studies/02_tail_dependence/`](studies/02_tail_dependence/) | 尾部相关性：数据、PIT、Copula、噪声基准 | ✅ | 方法基础设施 |
| [`studies/03_cicc_stock_bond_warning/`](studies/03_cicc_stock_bond_warning/) | 中金（2021）股债双杀预警 | ✅ 股债 + 股债金多资产 + 延伸检验（相关系数对照、样本外、t、SJC） | **部分复现，核心证据不成立**（样本外同样不成立） |
| [`studies/04_cib_single_asset_warning/`](studies/04_cib_single_asset_warning/) | 兴业（2025）单资产尾部预警 | ✅ | **大部分可复现；效果几乎都来自单次危机；黄金信号有前视** |
| [`studies/05_tail_hierarchical_allocation/`](studies/05_tail_hierarchical_allocation/) | 基于尾部相关的分层聚类配置（源自整理稿记载的东北证券方法，未取得原文） | ✅ | **尾部相关在聚类、合成、配置上都无增量** |
| [`studies/06_gtja_kde_simulation/`](studies/06_gtja_kde_simulation/) | 国泰君安（2018）尾部风险最小化配置（KDE + Cholesky 模拟） | ✅ | **2006–2017 基本复现；递推式有缺陷但影响小；发表后明显变差** |
| [`studies/07_tail_risk_parity/`](studies/07_tail_risk_parity/) | 尾部风险平价（历史 / GARCH 条件 ETL） | ✅ | **夏普点估计略优于风险平价但不显著；点估计改进主要来自波动率调整而非 ES，且计入 25bp 以上交易成本后消失（未评价 ES 预算是否达成其风险分配目标）** |
| [`studies/08_lee_factor_crowding/`](studies/08_lee_factor_crowding/) | Lee（2025）因子拥挤度与尾部风险（美股 8 因子） | ✅ | **统计结果可复现；「拥挤预示崩盘」来自时间错位与阈值失效，控制波动率后无预测力** |
| [`studies/09_estimation_vs_decision/`](studies/09_estimation_vs_decision/) | 估计精度与决策质量：真实分布已知的模拟 + 07 篇真实数据检验（由 01、07 篇引出，非复现） | ✅ | **更准的风险估计不一定带来更好的决策：决定决策的是改变组合排序的「形状」误差；ES 平价比 min ES 需要约 2 倍的数据；条件化的净收益在 10–15bp 成本时归零，保守的部分调整比更准的估计更有用；在 07 篇的真实数据上，部分调整（换手 95%→25%）在 10bp 以上的成本下夏普最高** |

## 目录结构

```
00_data.ipynb      取数（中债官网 / AkShare / FRED / Kenneth French）→ data/tailrisk.db
01_methods.ipynb   共用方法，按节组织，末尾是回归自检：
                     0  数据库读取、质量体检
                     1  边缘分布与 PIT、单资产 ES（历史法 / GPD）
                     2  Clayton / Gumbel / Gaussian、滚动尾部相关、噪声基准
                     3  t-Copula 与高斯的似然比检验（是否有超出普通相关的尾部联动）
                     4  SJC Copula：上下尾同时估计、不对称检验、旋转（股跌债涨）
                     5  趋势、预警状态机、事件核对
                     6  日频回测、风险平价、绩效统计
                     7  距离与聚类、HRP、最小方差、最小 ES、arctan 递归合成、风险平价与尾部风险平价、滚动回测
                     8  KDE 边缘 + 三种注入相关的方法（国泰君安递推、高斯 Copula、Iman-Conover）
                     9  单资产 VaR/ES 滚动预测（历史、正态、t、GPD、GARCH-FHS、GARCH-EVT）与回测
                    10  单资产尾部预警：滚动分位、PcaScore、事件研究、安慰剂、去掉单次事件
                    11  因子拥挤度：滚动夏普、衰减曲线拟合、拥挤残差、崩盘列联表、纯随机对照
studies/           各篇复现与延伸研究，每篇一个目录（notebook + README）
paper/             Research note：LaTeX 源文件、生成表格与图的 notebook、PDF
data/tailrisk.db   本地 SQLite 数据库（不入库）
```

## 快速开始

```bash
pip install -r requirements.txt
jupyter notebook
```

1. 先运行 `00_data.ipynb`：把全部行情写入 `data/tailrisk.db`。已在库里的序列会跳过，`REFRESH = True` 时全部重新下载。
2. 再打开任一研究 notebook 从头运行。
3. 改了方法以后，直接运行 `01_methods.ipynb`，末尾的自检会跑一遍回归断言。

数据来源都**不需要账号**：中债指数直接请求中国债券信息网，A 股、ETF、港美股经 AkShare 取自新浪、腾讯、东方财富，
美国利率与波动率指数来自 FRED，美股因子来自 Kenneth French 数据库。

**数据不入库**：中债、聚宽、万得的数据都不允许再分发，仓库里只提交取数代码。

## 贯穿全项目的方法结论

1. **噪声基准必须匹配相关强度。** Clayton/Gumbel 的 λ>0 主要反映窗口内是否正相关，
   与有没有尾部相关关系不大。所以对照基准要用「相关强度相同、尾部相关为 0」的高斯 copula
   （`expected_under_gaussian`），只和独立数据比是不够的。
2. **短窗口下的单参数 Copula 测到的主要是普通相关。** 60 日窗口的 Clayton/Gumbel λ 几乎完全由窗口相关系数决定（AUC 0.95）。
   要检验「超出普通相关的尾部联动」，应该用有独立尾部参数的模型（如 t 对比高斯，`t_vs_gaussian`），并且给足样本。
   要检验上下尾是否不对称，应该在同一个模型里同时估计两尾（SJC，`asymmetry_test`），
   而不是像中金那样用 Clayton、Gumbel 各估各的。尾部相关的**水平**仍混有普通相关，要和同等相关强度的高斯基准对照
   （`gaussian_tau_baseline`）。在 10 只 ETF 上，Clayton λ_L 与相关系数的秩相关约 0.98，
   用它代替相关系数做聚类、合成组合风险或配置，都没有带来增量（见 `studies/05`）。在 6 资产周度面板中，Clayton λ_L 的横截面排序同样主要由相关决定，
   但其均值相对匹配相关的高斯零假设有小幅、统计显著的超出（0.096 对 0.082，模拟 p = 0.015；见 research note）。
3. **边缘分布只用窗口内的数据。** 全样本 PIT 有前视偏差，还会把波动率聚集误判成尾部相关。
4. **判零口径要写清楚。** 点估计判零和 LR 检验判零的结论差别很大，两种都要报告。

## 纪律

- 凡是「测出了信号」的结论，都必须对照噪声基准
- 所有滚动统计只能用截至当日的数据；信号在 t 日收盘后确定，最早在 t+1 日交易
- 不为了对上原文去调参数。原文没写清的地方，在 README 的口径差异表里列出，并做稳健性检验
- 用美国收盘后的数据给亚洲资产出信号，要滞后一天对齐，否则就是前视
