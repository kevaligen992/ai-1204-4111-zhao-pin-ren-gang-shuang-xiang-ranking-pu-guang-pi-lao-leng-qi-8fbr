# 接口契约与数据规范（SPEC）

## 1. SQLite WAL 持久化表结构

数据库初始化时自动开启 `PRAGMA journal_mode=WAL`、`PRAGMA synchronous=NORMAL`、`PRAGMA foreign_keys=ON`。

| 表名 | 所属模块 | 主键与索引 | 核心字段 |
| --- | --- | --- | --- |
| `exposure_impressions` | M4 | `event_id` AUTOINCREMENT；联合索引 `(candidate_id, job_id, event_ts)`、`(candidate_id, employer_id, event_ts)` | `candidate_id`, `job_id`, `employer_id`, `event_type` (`impression`/`skip`/`click`/`apply`), `event_ts`, `slate_id` |
| `employer_coldstart_quotas` | M5 | `job_id` PRIMARY KEY | `employer_id`, `target_slots`, `delivered_slots`, `priority_weight`, `deadline_ts`, `active`, `updated_ts` |
| `quota_allocation_runs` | M5 | `run_id` PRIMARY KEY | `total_budget`, `allocated_sum`, `created_ts`, `allocations_json` |
| `quota_epochs` | M5 | `epoch_id` PRIMARY KEY | `parent_epoch_id`, `run_id`, `total_budget`, `created_ts`, `allocations_json` |
| `quota_epoch_snapshots` | M5 | `(epoch_id, job_id)` 联合主键 | `employer_id`, `target_slots`, `delivered_slots`, `priority_weight`, `deadline_ts`, `active` |
| `quota_epoch_bridges` | M5 | `bridge_id` AUTOINCREMENT；`(epoch_id, job_id)` UNIQUE | `parent_epoch_id`, `prior_target_slots`, `prior_delivered_slots`, `prior_over_delivered_slots`, `new_target_slots`, `booked_delivered_slots`, `over_delivered_delta`, `over_delivered_after`, `created_ts` |
| `quota_rebatch_receipts` | M5 | `request_fingerprint` PRIMARY KEY | `receipt_id`, `run_id`, `epoch_id`, `linkage_mode`, `applied`, `request_json`, `receipt_json`, `created_ts` |
| `slate_issuances` | M7 | `slate_id` PRIMARY KEY | `candidate_id`, `issued_ts`, `requested_k`, `returned_k`, `eligible_count`, `coldstart_slots_used`, `ood_flagged_count`, `metrics_json` |
| `slate_slot_audits` | M7 | `audit_id` AUTOINCREMENT；外键 `slate_id` | `rank_position`, `job_id`, `employer_id`, `bilateral_prob`, `fatigue_multiplier`, `quota_boosted`, `rrf_score` |

### 1.1 跨纪元配额衔接不变量（M5）

批次目标下调到已交付数以下时，**禁止**把 `target_slots` 抬到已交付数（会挤占同批其他新岗的权重比例），也**禁止**另立隔离纪元（会割裂跨纪元对账）。系统裁定的机制（`QuotaLinkageDecision.mode = "epoch_bridge"`）：

- 每个岗位的新纪元目标 `target_slots` 严格等于其 Hamilton 最大余数分配值，保证新批次比例守恒。
- 前一纪元的账本头通过 `parent_epoch_id` 链到新纪元；每岗写一条 bridge：`booked_delivered = min(lifetime_delivered, new_target)`，`over_delivered_after = max(0, lifetime_delivered - new_target)`。
- 存储的 `employer_coldstart_quotas.delivered_slots` 为**已计费交付**（`≤ target_slots`，永不倒挂）；超出的 `over_delivered_after` 记入 bridge，保留终身交付连续性。
- 对账恒等式为 `total_charged_delivered_slots + total_remaining_slots == total_target_slots`；`total_delivered_slots` 为终身交付（含 over），单独以 `total_over_delivered_slots` 暴露。
- `register_quotas` 直接写入 `target_slots < delivered_slots` 会被拒绝（`QuotaConservationError`），必须走批侧重分配以登记 over-delivery。
- 相同请求（`run_id + weights + job_employers + total_budget + deadline_ts` 规范化指纹）重放为幂等：返回同一 receipt/epoch，不产生新纪元；同一 `run_id` 携带不同载荷会被拒绝。

## 2. HTTP JSON API 契约

所有响应均使用 `application/json; charset=utf-8`。异常时返回 `400`（`invalid_json` / `domain_validation_error`）或 `404`（`not_found`）。

### `GET /healthz`
返回服务版本、`journal_mode`（预期为 `wal`）与 5 张核心表当前行数。

### `GET /routes`
返回全部已注册 HTTP 路由清单（方法、路径、说明）。

### `POST /api/quota`
请求体：
```json
{
  "run_id": "budget_20261204",
  "total_budget": 10,
  "weights": {"job_cs_feed_01": "3.5", "job_cs_ltr_02": "2.5", "job_cs_ads_03": "1.5"},
  "job_employers": {"job_cs_feed_01": "emp_a", "job_cs_ltr_02": "emp_b", "job_cs_ads_03": "emp_c"},
  "now_ts": 1764820800.0,
  "deadline_ts": 1764993600.0
}
```
响应体返回精确守恒的 `allocations` 与 `allocated_sum == total_budget`，并附带 `epoch_id`、`parent_epoch_id`、`linkage_mode`（`epoch_bridge`）、`over_delivered_total`、`idempotent_replay`、`linkage_decision`（裁定依据与两条被弃方案）、`reconciliation`（跨纪元对账）与 `receipt`（含逐岗 `bridges`）。相同载荷重放返回 `idempotent_replay: true` 且不新增纪元。

### `GET /api/quota`
返回冷启配额账本状态（含 `total_charged_delivered_slots`、`total_over_delivered_slots`、终身 `total_delivered_slots`），并附带 `linkage_decision`。

### `GET /api/quota/epochs`
返回可回查的批次纪元链（`epoch_id`、`parent_epoch_id`、`run_id`、`total_budget`、`allocated_sum`、`allocations`），新纪元在前。

### `GET /api/quota/history?limit=N`
返回最近 N 条重分配回执（默认 20），供审计回查。

### `GET /api/quota/reconcile-epochs`
返回 `QuotaEpochReconciliationReport`：校验每个纪元的 `allocated_sum == total_budget`、父链完整、每条 bridge 的 `booked <= new_target`（无倒挂）、`booked + over == prior_lifetime`、快照与分配一致。

### `POST /api/rerank`
请求体包含 `candidate`、`jobs`、可选 `application_history`、`reference_ts`、`top_k`（默认 5）、`commit_state`（默认 `true`）。
响应体返回：
- `slate`：排序槽位列表（含 `rank_position`、`rrf_score`、`bilateral_prob`、`fatigue_multiplier`、`quota_boosted`、`is_ood`、`channel_ranks`）、`deferred_by_diversity` 与 `metrics`
- `rejected_jobs`：被 M3 硬过滤淘汰的岗位及原因列表
- `ood_flagged_jobs`：被 M2 标记为 OOD 的岗位 ID 列表
- `leaked_history_filtered`：被 M1 过滤的未来时间戳历史投递条数
- `impressions_written`：写入 M4 的曝光条数
- `quota_slots_consumed`：在 M5 扣减的冷启岗位配额映射

### `POST /api/exposure/record`
支持单条交互对象（`candidate_id`, `job_id`, `employer_id`, `event_type`, `event_ts`）或 `{"events": [...]}` 批量写入 M4。

### `GET /api/reconcile`
返回跨模块核账报告 `ReconciliationAuditReport`：
- `consistent`：`true` 当且仅当 `discrepancies` 为空
- 校验 `SUM(slate_issuances.returned_k) == COUNT(slate_slot_audits) == COUNT(slate_linked_impressions)`
- 校验 `SUM(slate_issuances.coldstart_slots_used) == SUM(slate_slot_audits.quota_boosted) <= total_delivered_slots`
- 校验 `quota_total_charged_delivered + quota_total_remaining == quota_total_target`
- 存在 over-delivery（`total_over_delivered_slots > 0`）时追加跨纪元对账，任何不一致计入 `discrepancies`

## 3. CLI 子命令契约

入口命令：`PYTHONPATH=src python3 -m job_bilateral_rerank.cli [--db PATH] [--policy PATH] <subcommand>`

| 子命令 | 说明 |
| --- | --- |
| `demo` | 使用 `sample_data/candidates_jobs_normal.json` 运行两轮重排、曝光衰减排位变化、冷启配额扣减与核账 |
| `degraded` | 使用 `sample_data/degraded_edge_cases.json` 验证极端 logit、OOD 拒识、左闭右开边界与空集安全降级 |
| `rerank --input FILE [--top-k K] [--no-commit]` | 对指定 JSON 样本执行重排 |
| `record-exposure --candidate-id ... --job-id ... --employer-id ... --event-type ...` | 写入单条交互事件 |
| `quota-plan --input FILE [--now-ts T] [--deadline-ts T]` | 按权重重分配批次预算到桥接纪元，输出分配结果、跨纪元对账与回执 |
| `quota-status` | 输出当前冷启岗位配额余额表（含 over-delivery 与 linking 裁定） |
| `quota-epochs` | 输出可回查的批次纪元链 |
| `quota-history [--limit N]` | 输出最近的重分配回执 |
| `reconcile-epochs` | 输出批次守恒与跨纪元连续性对账 |
| `reconcile` | 输出跨模块核账结果 |
