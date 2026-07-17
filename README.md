# stock5 — A股量化交易系统

个人投资者A股量化系统：因子库 → LightGBM 排序模型 → 多策略组合（核心轮动 + 卫星策略）→
市场状态择时 → A股规则精确回测 → 每日中文邮件交易指令（手动下单）。

约束：初始资金 20–30 万，不做空，T+1，主板+创业板（不含科创板/北交所）。

## 快速开始

```bash
PY=/home/hulu/miniconda3/envs/stock5/bin      # conda env stock5 (python 3.14)
$PY/pip install -e ".[dev,fast-io,explain]"

$PY/stock5 db migrate            # 建 q5_* 表
$PY/stock5 sync --full           # Postgres → data/lake（首次约3分钟）
$PY/stock5 compute-factors       # 计算80个因子 + 前向收益标签（约25分钟）
$PY/stock5 eval-factor --all     # 因子评估 + 准入闸门 → artifacts/reports/factor_zoo.html
$PY/stock5 regime                # 市场状态序列
$PY/stock5 train                 # 月度滚动训练 + 样本外评分
$PY/stock5 backtest --strategy ensemble   # 组合回测 → artifacts/runs/<id>/report.html
```

## 每日运行（生产）

```bash
$PY/stock5 daily                 # 收盘后：同步→评分→指令→邮件（约30分钟）
$PY/stock5 confirm-fills         # 次日：确认成交回填组合
$PY/stock5 refit                 # 每月：因子重估 + 模型重训
```

### crontab 配置

```cron
# 收盘后每日任务（周一至周五 17:30）
30 17 * * 1-5  /home/hulu/miniconda3/envs/stock5/bin/stock5 daily >> /tmp/stock5_daily.log 2>&1
# 月度重训（每月第一个周六 09:00）
0 9 1-7 * 6    /home/hulu/miniconda3/envs/stock5/bin/stock5 refit >> /tmp/stock5_refit.log 2>&1
```

注意：cron 中直接使用 conda 环境的绝对路径，不要 `conda activate`。
任务失败会自动发送 `[stock5 错误]` 邮件。

## 上线流程（严格执行）

1. **回测验证**：ensemble 回测 + 滑点敏感性（0.05%/0.10%/0.20%）全部可接受
2. **模拟跟踪 ≥ 8 周**：每日跑 `daily`，收邮件、不下单，对比信号与回测行为
3. **半仓实盘 4 周**：确认成交、跟踪净值 vs 回测偏差
4. **全仓运行**

## 当前回测表现（2020-01 → 2026-07，ensemble 策略）

| 指标 | 数值 |
|---|---|
| 年化收益 | **+7.5%** |
| 超额年化（vs 沪深300） | **+5.3%** |
| 夏普比率 | 0.49 |
| 最大回撤 | -21.5% |
| 年换手率（单边） | 13.1x |
| 模型样本外 RankIC（10日） | +0.096（ICIR 0.87） |

滑点敏感性（单边）：0.05% → +8.2%；0.10% → 基准；0.20% → +2.7%（仍为正但显著受损，
实盘务必用限价单控制成交价）。

已知结论（消融实验）：模型识别"该避开的股票"能力强于"该买入的股票"（评分前半段收益
平坦）；A股动量因子为负（反转主导）；卫星策略当前实现为负贡献，已默认停用；市场状态
择时降低收益与夏普，仅作为邮件参考信息；止损有效（回撤 -33% → -23%）。

## 模型实验流程（2026-07 新增）

单次回测收益对无害的评分配置变化波动 ±3pp/年，**不能**作为模型改进的判据。实验统一走
截面配对检验：

```bash
$PY/stock5 train --experiment <name>      # configs/experiments/<name>.yaml 覆盖 model.yaml
                                          # 评分写入 data/labels/experiments/，不碰注册表与生产评分
$PY/stock5 eval-scores --scores data/labels/experiments/<name>.parquet \
    --baseline data/labels/experiments/baseline.parquet   # 配对逐日差 + Newey-West t
$PY/stock5 blend-scores --inputs A,B --weights 0.5,0.5 --out PATH   # 多评分融合
$PY/stock5 backtest --scores PATH         # 单路径回测，仅作 sanity check
```

采纳门槛（对照基线）：top-10 捕获逐日配对差 NW t ≥ 2 且 ≥ +0.08pp/10日，同时不劣化
top_sep / 分年胜率 / 换手 / RankIC。

**2026-07 筛选结论**（12 个候选全部未过门槛，生产配置维持不变）：20 日标签期
（+0.17pp/20日，t≈1.0，不显著）为最强候选；**多种子集成显著为负**（-0.12pp，t -2.2，
顶部 alpha 依赖单模型 conviction，与"旧模型平均有害"结论一致）；lambdarank/rank_xendcg
严重失败（IC 减半）；波动率缩放标签为负；top 加权虽使 top_sep 翻倍但牺牲整体 IC。
详见 `artifacts/experiments/*/eval.json`。

## 因子生命周期（2026-07-17 升级）

- **多周期准入**：10 日或 20 日 RankIC 达标即可入库（20 日门槛更高：|IC|≥0.03、
  ICIR≥0.45，抵消重叠窗口虚增）；已入库因子受"祖父条款"保护，仅通过退役机制退出
  （近 1 年 IC 连续 2 次月评低于门槛一半 → `retired`，看板 🛑/⚠️ 标注）。
- **生产特征钉板**：模型特征固定在 `configs/model.yaml features:`（21 个），
  新入选因子必须通过实验闸门才能写入钉板 —— 入库≠入模。
- **2026-07-17 新因子批次**（23 个手工因子 + 修复 express_np_yoy）：12 个入选
  （全部来自流动性/反转/波动优势风格，`amp_split_20` IC10 +0.056/ICIR 1.02 为
  历史最强单因子；基本面类即使按 20 日门槛仍全部未达标）。实验 `e7_new_factors`
  （钉板 21 + 新 12）：**IC 显著提升**（+0.0030，NW t +5.6）但 top-10 捕获仅
  +0.035pp（t 0.42）未过采纳门槛，top_sep 与换手略劣化 —— **未采纳**，与此前
  12 个模型级候选同样的"中部改善、顶部不动"结构。新因子保留在因子库中待用。

## 风险须知

- 数据库缺少大部分已退市股票 → **回测存在幸存者偏差**，主回测窗口为 2020 年至今，
  实际预期收益应在回测基础上折减 2–3 个百分点/年。
- 回测收益不代表未来收益；20%+ 年化目标是全周期平均口径，弱势年份靠仓位闸门控制回撤。
- 风控：单票≤15%，行业≤30%，卫星≤25%，回撤阶梯 8/12/18% 降仓，25% 熔断。
