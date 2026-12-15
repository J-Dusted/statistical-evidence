---
name: statistical-evidence
description: 对科研表格或 SQLite 结果进行统计分析与结果解读。用于检查清洗口径和检验假设，比较独立组或配对样本，计算效应量、置信区间、多重校正及可追溯报告。
---

### 先执行与题意匹配的分支

先读取 /input/case.json、task.md、原文件和 SQLite 结构。列出每一个 output_contract 键及其依据。在 /app/work 写计划，最终交付 /app/output/result.json 及完整附件。脚本输出是计算证据，需要按原合同回填。对每个指标单独配置，真正重复的记录需有身份依据，连续变量不要任意分箱。逐列核对原名、别名、单位和含义，保留输入版本，按相同投影核验 SQL 行数、空值和重复次数。数据库不一致先核查来源、类型与精度。

- 分组差异沿用 analysis；相关或调整分析用 model，选定连续结局 value 和定量 predictors。以下仅为独立样本的语法示例，将字段、单位、假设换成实际定义。没有分组时可省略 group 与 analysis。类别编码、分层抽样、配对、聚类、非线性和重复测量不可直接套用独立线性模型。
- {"case_id":"demo","csv":"source.csv","value":"y","unit":"mm","numeric":["x","z"],"model":{"predictors":["x","z"],"id":"sample","independent":true,"basis":"每行一个独立试样，按预设协变量 z 调整，检查线性趋势"},"plots":true}
- 命令如下。S=/skills/weekly-skill。推荐 Python 3.12、NumPy、SciPy、Matplotlib，缺依赖时先交可验证的描述和原始图表。运行 python "$S/test_model.py" 可自检。
- 先运行 python "$S/audit.py" plan.json evidence。核查 mirror、failure.json 和独立性。按需运行 python "$S/infer.py" evidence 或 python "$S/model.py" evidence，最后运行 python "$S/plots.py" evidence。仅需描述统计时无需后面三步。
- diagnostics.csv 保留记录号、拟合、残差、杠杆和 Cook 距离。逐项解释 model.json 的原始、清洗和完整案例分母。unadjusted_associations 是同一完整队列上的边际相关，Pearson 区间用 Fisher 变换，Spearman 的 p 为渐近近似。指定单对相关时只纳入这两个字段。coefficients 是有截距 OLS，分别报告经典及 HC3 标准误与逐项区间。事先确定主口径，HC3 用近似 t，不可挑较小的 p。Pearson 和 HC3 斜率分别在本模型内作 Holm 校正。检查标准化条件数、残差、影响点与删除范围。最大 Cook 距离记录已另行删一重拟合。不要自动删除标记点。
- plots.json 绑定图与实际源表。observations 图只画纳入检验的观测，配对按单位连线。model_check 显示首个预测变量的边际散点与模型残差，不能把边际趋势写成调整后趋势。需要其他图时按题意补画，核对坐标、单位、标签字形和图注。其他模型须单独实现和复核。

## 先识别估计目标，交付可复核的结论

先把题目逐问排成表，每行记录原问题、分析单位、结局及单位、暴露或对照、目标量和方向、分母、缺失处理、假设、模型、诊断、敏感性分析、结果路径。依据真实文件选方法，不能把所有任务硬塞进两组连续量脚本。明确抽样单位和重复测量结构后再计算。对二分类结局给各组事件数/分母、风险差和区间，独立稀疏表核 Fisher，配对表核不一致对。相关或回归保留原始散点、尺度、协变量依据、残差和影响点，按聚类结构给稳健区间。生存数据核事件编码、删失、时间起点和风险人数。专用分支用当前环境可用库写可重跑脚本，记录设计矩阵、参考水平、剔除记录、版本和收敛状态，不冒用 infer.py。

连续均值对比可直接读取 comparison.json 中各对的 leave_one_out。独立组逐个单位删除，配对组同步删除整对。范围跨零时在正文指出方向敏感，定位影响最大的记录，保留主分析。这个范围不是置信区间。用另一种实现核对一个关键估计及标准误。结论按“有效样本与缺失 → 方向和绝对量级及区间 → 校正后证据 → 实际意义及限制”写出。未预设最小重要差异时不声称等效。不要把多重校正后的检验与逐项区间混作同时置信结论。


# 从研究问题到可复核的统计结论

先识别目标量与研究设计，再运行相应模块。脚本提供连续指标分析的证据和草稿，你负责按实际任务完成所有计算、解释和 result.json。禁止套用预置数据或把示例当答案。

## 1 先读实际输入

```sh
mkdir -p /app/work /app/output
cd /app/work
S=/skills/weekly-skill
python "$S/audit.py" inspect /input > inventory.txt
cat inventory.txt
cat /input/case.json /input/task.md
python -c "import numpy,scipy;print(numpy.__version__,scipy.__version__)"
```

若路径不同按实查找。inspect 仅预览，完整阅读任务、数据字典、材料、数据库模式和 output_contract。逐项列出必答问题 → 来源表列、单位、版本与行号 → 方法与分母 → JSON 键、类型、文件及验收断言。先在 /app/output/result.json 保存真实 case_id 与符合约定的部分状态。输入只读。题面优先，原始材料决定事实，不从数据集名或领域标签猜行数、列义与来源。

**分析前写明** 观察单位、相互独立的依据、配对/重复/聚类结构、主要指标与方向、组顺序、纳排标准、假设、双侧或单侧、显著性水平、比较族和实际意义阈值来源。若单位、主键、分组含义不清，先查字典和原文，仍无依据则标为待确认并只做安全部分。不能以观察到的 p 值选择分析方法。

## 2 配置与最小调用示例

适用于内存可容纳的带表头小表，脚本为本项目 Python 源码。audit.py、verify.py、check.py 只用 Python 3.9+ 标准库含 SQLite。infer.py 推荐 Python 3.12、NumPy 2.3.5、SciPy 1.16.3，安装用 `python -m pip install numpy==2.3.5 scipy==1.16.3`。已有兼容版本先用并记录实际版本，测试 test_infer.py 的交叉验证要求 SciPy ≥1.16。离线缺依赖须保留描述结果，使用现有工具复核可实现的部分，明确未完成项。

以下纯属虚构示例。把 demo.csv 和 plan.json 放在同一目录，在该目录执行命令，S 指向本 Skill 所在目录。

```csv
id,arm,y
1,A,1
2,A,2
3,A,3
4,B,3
5,B,4
6,B,5
7,B,
```
```json
{"case_id":"demo","csv":"demo.csv","value":"y","unit":"mm","group":"arm","key":["id"],"analysis":{"design":"independent","id":"id","method":"mean","order":["A","B"],"alpha":0.05,"basis":"示例假设独立测量、近似正态，目标是 B 减 A 的总体均值差。"}}
```
```sh
python "$S/audit.py" plan.json evidence
python "$S/infer.py" evidence
cat evidence/contrasts.md
```

示例结果为 7 条保留 6 条，B 的缺失值未作零。B−A 均值差 2 mm，Welch t≈2.44949，df=4，双侧 p≈0.070484，95% CI 约 [−0.267, 4.267] mm。区间兼容小幅负差及较大正差，不能断言无差异。每组仅 3 条，正态性证据有限，实际意义阈值未给定。

实际运行在 /app/work 写真实 plan.json，将两条命令中的 evidence 改为 /app/output/evidence，重定向 stdout 和 stderr 到运行日志。每次用新目录，确保报告只引用最终采用版本。多指标分目录运行。

## 3 字段、质量与分母

- csv、db 相对配置文件或用绝对路径。encoding 默认 utf-8-sig，sep 默认逗号。表头唯一，预留 __record。非 CSV、无表头、多表、单位转换或分箱先写转换脚本，保留未变原件、字段映射、换算公式、原始行定位、分箱边界与依据。核实数值型类别、日期、零、检出限和缺失码。
- value 是一个连续指标，unit 写单位或无量纲。group 为组别列，省略时仅运行 audit.py 做全体描述。numeric 为其他数值列名数组。missing 默认 [""]，按去空白后的字符串匹配。bounds 如 {"y":[0,null]}，超界默认仅标记，exclude_bounds 为 true 才剔除。key 是联合键列名列表，冲突留痕。dedup 为 true 仅保留完全相同原始行的首条，须有依据。其他规则另写明并执行。真实重复实验不得武断去重。
- raw.csv 保留输入字节，profile.json 为字段概况，clean.csv 首列从 1 起算数据记录。events.csv 给出原值或关联记录、规则、动作。分组缺失、目标缺失/非法、显式删除规则触发排除，其他非法数值留空。核实每一步净损失和各组缺失率，关注完全消失的组和选择偏差。高缺失不能假定随机，按机制和任务做敏感性分析。
- audit.json 给出哈希、版本、组 n、样本 SD、线性分位数、极值和组内 1.5 IQR 标记。主分析保留标记值，without_flags 仅作描述敏感性检查。必要时对合规替代队列重算效应与区间并列比较。summary.md 与 distribution.svg 共享统计，须端点为极值，圆点为均值。配对时此图是匹配前分布，须另绘匹配后连线或差值图。小样本加原始点，相关看散点和趋势，区间图标明零线、单位、n、区间类型。检查渲染和标签。
- SQLite 先看模式、类型、键与样本，按实际任务增加如 `"db":"study.db","queries":{"mirror":"SELECT id,arm,y FROM measures","counts":"SELECT arm,COUNT(*),COUNT(y) FROM measures GROUP BY arm"}`。只读运行，保留 .sql、query_名称.csv、参数和行数。mirror 按 CSV 列名投影，数值列转浮点，文本去空白，多重集合双向差见 diff.csv。核对 NULL、空串、连接膨胀、单位与精度。原库和清洗队列的差异要解释，不据部分列相等声称全库相同。库不可读须保留异常，不冒称完成查询。

## 4 推断决策与边界

- analysis.order 填所有实际组标签字符串，后组减前组。basis 写依据。design=independent 需要独立单位，id 若提供须全局唯一。paired 仅两组，id 必填，每组同一单位至多一次，按交集分析。核对 membership.csv、comparison.json 中 used 和 omitted_after_clean。配对描述与检验统一用匹配队列。多次随访、聚类或阻断设计另用混合模型、重复测量或设计相符方法。
- 先看分布、异常、样本量、独立性和残差。脚本在各组或配对差值上做 Shapiro-Wilk（3 至 5000），独立组做中位数中心 Levene。结合图和设计解释，未拒绝不证明正态或方差相等。单例、零方差、常量差值停止自动推断。查看 warnings.json，诊断不足应限制结论。
- method=mean 估计原单位均值差，独立组 Welch t 和 Satterthwaite df，配对差值 t 附 dz，三组及以上另给 Welch ANOVA。常规 ANOVA、η²、标准化差等按题意另算，说明分母和偏差修正。小样本严重偏斜时若仍问均值，检查合理的重采样区间或稳健敏感性分析，不能悄悄更换目标量。
- method=rank 独立组做 Mann–Whitney U，报告后组胜出概率加一半平局和组内分层百分位 bootstrap 区间（2000 次，seed 默认 4201）。三组以上另给 Kruskal–Wallis。检验针对分布，不能直接解释为中位数差。配对做双侧精确符号检验，排除零差，给非零差中正差概率及精确区间。小样本、并列或区间退化时核查精确法/置换可行性，说明适用假设和数值局限。
- alpha 默认 0.05。对单个指标全部两两比较做 Holm，区间为逐项双侧区间。区分总体检验与两两检验、原始与校正 p。跨指标共同一家族时收集原始 p 再调用 infer.holm，明确比较数。不要拿单项区间冒充同时区间。threshold 仅在有外部依据时填正的实际差值阈值。
- 若题意是分类关联、相关或回归，跳过不合适的 infer.py，复用输入审计并写针对性脚本。列联表检查期望频数与稀疏格，按设计选卡方、Fisher 或配对方法，报告风险差/比值比及区间或 Cramér V。连续关联按线性或单调关系选 Pearson/Spearman，报告完整对数、散点、系数与区间，调整模型检查混杂、共线性和残差，避免人为二分。

## 5 交付和自查

用脚本读结果文件回填报告与 /app/output/result.json，保留 case_id、全部原始 output_contract 键、类型和嵌套层级。按要求给出来源定位、运行状态、变更记录、缺失和异常、主要结果、局限与待确认事项。每项结论绑定组序和有效 n、估计及单位、置信水平和区间、统计量与 df（如适用）、原始和校正 p、实际意义及适用人群。区间描述参数估计的不确定性，不是个体范围。观察性关联不推出因果。报告中不把下溢或舍入写成 p=0。

运行 `python "$S/verify.py" /app/output/evidence /app/output/result.json`，末尾追加真实必需顶层键。它检查原始哈希、行号、组 n/均值、SVG 语法、case_id 与指定键。另检查匹配关系、效应方向、区间与检验、嵌套字段和每个文件，抽一组独立复算。交付代码、配置、日志、版本、种子及图表源数据。若要求可编辑文件，同时提供真实渲染预览。failure.json 或 inference_failure.json 表示有步骤失败，保留检查点，明确区分材料缺失、无法判断和运行错误。预算内优先完成必答项并留时间复核。
