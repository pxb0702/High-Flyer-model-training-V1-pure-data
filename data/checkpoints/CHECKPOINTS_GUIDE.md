# High-Flyer V1 模型权重档案与自动月度更新说明 (`checkpoints/`)

本目录同时保存 **历史样本外回测权重（`fold1`–`fold3`）**、**按年月归档的生产权重（`prod_YYYYMM`）** 以及 **最新生产别名（`prod_latest`）**，所有版本元数据自动记录在 `checkpoints_registry.json`，可在 Web 终端（`http://127.0.0.1:5004`）下拉框或命令行随时切换。

---

## 一、版本命名规范

| 权重文件名 | 简称 / 下拉值 | 含义与生命周期 |
| :--- | :---: | :--- |
| **`prod_latest_gru_attn.pt`** | `prod_latest` | **最新生产别名**：始终指向最新一版生产模型（当前指向 `prod_202612`），`:5004` 默认使用它 |
| **`prod_202612_gru_attn.pt`** | `prod_202612` | **2026年12月生产归档**：训练 `2018-01-01 ~ 2026-06-30`，验证 `2026-07-01 ~ 2026-12-01`（`RankIC +0.0750`, `Q5-Q1 +0.89%`） |
| **`prod_202701_gru_attn.pt`** *(下月自动生成)* | `prod_202701` | **月度自动归档示例**：每月最后一个周末由后台调度器自动拉取新行情重训生成，绝不覆盖旧月存档 |
| **`fold3_2025_2026_gru_attn.pt`** | `fold3` | **旧版样本外基准**：训练截至 `2024-06-30`，验证 `2024-07-01 ~ 2024-12-20`，专用于 2025–2026 严格样本外回测对照 |
| `fold2_2023_2024_gru_attn.pt` | `fold2` | 历史回测专用（训练截至 `2022-06-30`，OOS `2023 ~ 2024`） |
| `fold1_2021_2022_gru_attn.pt` | `fold1` | 历史回测专用（训练截至 `2020-09-30`，OOS `2021 ~ 2022`） |

---

## 二、自动月度滚动重训机制

- **触发时机**：只要 `:5004` 服务保持运行且界面中「月末自动重训」处于开启状态，后台调度器会在**每月最后一个周末（周六/周日 09:00 后）**自动检查本月是否已更新，每月仅执行 1 次；
- **动态防泄露切分**：每次重训以当天为基准，自动留出 10 天隔离带，以最近 ~5 个月作验证集、2018 年起至验证集前作训练集；
- **执行流程**：同步最新沪深 300 日线 → 训练并保存 `prod_YYYYMM_gru_attn.pt` → 同步覆盖 `prod_latest_gru_attn.pt` → 刷新内存模型缓存 → 微信推送新旧版本 `Val RankIC` 对比结果。

---

## 三、命令行切换与手动重训

```bash
# 1. 手动触发一次最新动态月度重训与归档
python highflyer_v1/train_and_eval.py --prod

# 2. 按版本排名或对比
python highflyer_v1/rank_current.py --ckpt prod_latest
python highflyer_v1/rank_current.py --ckpt prod_202612
python highflyer_v1/rank_current.py --ckpt fold3
python highflyer_v1/rank_current.py --compare
```
