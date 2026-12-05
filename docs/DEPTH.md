# 工程深度与模块隔离登记（DEPTH）

- 项目名称：`job_bilateral_rerank`（招聘人岗双向精排校准、重复曝光疲劳抑制与冷启岗位保量重排引擎）
- 领域：AI/ML - 搜索与推荐
- 交付形态：CLI/API（纯后端，Python 3.11 纯标准库）
- 持久化引擎：SQLite WAL（曝光疲劳表、冷启配额账本、推荐单审计表）

## 功能模块

| 编号 | 模块名 | 职责摘要 | 核心实现文件 | 独立测试文件 |
| --- | --- | --- | --- | --- |
| M1 | 技能图谱对齐 | 技能分类树相似度匹配与严格时间截断的历史 IDF 估计 | `src/job_bilateral_rerank/skill_graph_aligner/contracts.py` `src/job_bilateral_rerank/skill_graph_aligner/taxonomy_idf_engine.py` `src/job_bilateral_rerank/skill_graph_aligner/service.py` | `tests/test_skill_graph_aligner.py` |
| M2 | 双向意向校准 | 求职者投递 × 招聘方回复温度校准、稳定 log-sum-exp 与 OOD 行业/角色拒识 | `src/job_bilateral_rerank/mutual_interest_scorer/contracts.py` `src/job_bilateral_rerank/mutual_interest_scorer/calibrated_bilateral_model.py` `src/job_bilateral_rerank/mutual_interest_scorer/service.py` | `tests/test_mutual_interest_scorer.py` |
| M3 | 薪资城市硬过滤 | 左闭右开 `[low, high)` 薪资与年限区间校验及 Haversine 通勤距离过滤 | `src/job_bilateral_rerank/salary_city_guard/contracts.py` `src/job_bilateral_rerank/salary_city_guard/interval_eligibility_filter.py` `src/job_bilateral_rerank/salary_city_guard/service.py` | `tests/test_salary_city_guard.py` |
| M4 | 曝光疲劳衰减 | SQLite WAL 求职者重复曝光指数衰减、同雇主溢出惩罚、冷却窗与点击恢复 | `src/job_bilateral_rerank/exposure_fatigue_decay/contracts.py` `src/job_bilateral_rerank/exposure_fatigue_decay/cooldown_decay_tracker.py` `src/job_bilateral_rerank/exposure_fatigue_decay/service.py` | `tests/test_exposure_fatigue_decay.py` |
| M5 | 冷启配额保量 | SQLite WAL 冷启岗位曝光账本、最大余数整数配额守恒分配与紧迫度提权 | `src/job_bilateral_rerank/employer_quota_booster/contracts.py` `src/job_bilateral_rerank/employer_quota_booster/quota_conservation_ledger.py` `src/job_bilateral_rerank/employer_quota_booster/service.py` | `tests/test_employer_quota_booster.py` |
| M6 | 公平多通道重排 | 多通道加权 RRF 尺度不变融合、雇主多样性限流及空集/零正例安全评估 | `src/job_bilateral_rerank/fairness_slot_rerank/contracts.py` `src/job_bilateral_rerank/fairness_slot_rerank/multichannel_rrf_reranker.py` `src/job_bilateral_rerank/fairness_slot_rerank/service.py` | `tests/test_fairness_slot_rerank.py` |
| M7 | 推荐账本核对 | 跨模块状态传播（写 M4 曝光、扣 M5 配额、改 M6 后续排位）与 WAL 三表一致性核账 | `src/job_bilateral_rerank/match_outcome_ledger/contracts.py` `src/job_bilateral_rerank/match_outcome_ledger/reconciliation_orchestrator.py` `src/job_bilateral_rerank/match_outcome_ledger/service.py` | `tests/test_match_outcome_ledger.py` |

## 跨模块依赖与状态传播

- 依赖关系为严格有向无环图（DAG）：`M1`、`M3`、`M4`、`M5` 零同级业务模块依赖；`M2` 仅依赖 `M1.contracts`；`M6` 仅依赖 `M1/M2/M4/M5` 的 `contracts`；`M7` 经公开 `service` 与 `contracts` 编排 `M1..M6`。
- 每次提交推荐单时，`M7` 将曝光事件写入 `M4` SQLite WAL 表，并扣减 `M5` 对应冷启岗位的剩余保量配额；下一次针对同一求职者请求重排时，`M4` 返回的衰减系数与冷却标记会直接改变 `M6` 排位顺序，`M7.reconcile_ledger()` 核验推荐单槽位、曝光记录与配额消耗完全守恒。

## 深度登记表

| 陷阱编号 | 所属模块 | 工程风险与处理机制 | 处理位置 | 验证测试 |
| --- | --- | --- | --- | --- |
| TRAP-23 | M3 | 薪资区间与工作年限采用严格左闭右开 `[low, high)` 划分，消除端点重叠归属与临界值漏检 | `src/job_bilateral_rerank/salary_city_guard/interval_eligibility_filter.py:30` `src/job_bilateral_rerank/salary_city_guard/interval_eligibility_filter.py:77` | `tests/test_salary_city_guard.py::TestSalaryCityGuard::test_trap23_half_open_salary_and_experience_exact_boundary` |
| TRAP-24 | M5 | 冷启岗位批次保量预算使用 `Decimal` 最大余数法（Hamilton）与确定性字典序打破平局，保证分配整数之和严格等于总预算 | `src/job_bilateral_rerank/employer_quota_booster/quota_conservation_ledger.py:27` `src/job_bilateral_rerank/employer_quota_booster/quota_conservation_ledger.py:132` | `tests/test_employer_quota_booster.py::TestEmployerQuotaBooster::test_trap24_largest_remainder_exact_slot_conservation` `tests/test_employer_quota_booster.py::TestEmployerQuotaBooster::test_trap24_plan_and_persist_conserved_budget_in_wal` |
| TRAP-31 | M2 | 双塔原始 logit 使用平移 log-sum-exp 稳定实现 sigmoid 与 softmax，处理 ±450/±900 极端数值无溢出且无 NaN | `src/job_bilateral_rerank/mutual_interest_scorer/calibrated_bilateral_model.py:17` `src/job_bilateral_rerank/mutual_interest_scorer/calibrated_bilateral_model.py:29` | `tests/test_mutual_interest_scorer.py::TestMutualInterestScorer::test_trap31_extreme_logits_plus_minus_400_no_overflow_or_nan` |
| TRAP-42 | M1 | 历史投递技能 IDF 严格过滤 `event_ts >= reference_ts` 的未来记录，防止未来样本统计信息泄露到当前推理 | `src/job_bilateral_rerank/skill_graph_aligner/taxonomy_idf_engine.py:54` | `tests/test_skill_graph_aligner.py::TestSkillGraphAligner::test_trap42_future_applications_excluded_from_idf` |
| TRAP-43 | M6 | 空合格候选池与零正例标注场景显式返回 `empty_slate` / `zero_positive_ground_truth` 及有限 `0.0` 指标，杜绝除零与 NaN | `src/job_bilateral_rerank/fairness_slot_rerank/multichannel_rrf_reranker.py:39` | `tests/test_fairness_slot_rerank.py::TestFairnessSlotRerank::test_trap43_empty_eligible_pool_returns_safe_zero_metrics` `tests/test_fairness_slot_rerank.py::TestFairnessSlotRerank::test_trap43_zero_positive_ground_truth_returns_safe_metrics` |
| TRAP-44 | M2 | 未知行业、未知岗位族或特征 z-distance 超阈值的 OOD 样本触发保守兜底概率并写入 OOD 诊断标签，避免盲目高置信输出 | `src/job_bilateral_rerank/mutual_interest_scorer/calibrated_bilateral_model.py:75` `src/job_bilateral_rerank/mutual_interest_scorer/calibrated_bilateral_model.py:142` | `tests/test_mutual_interest_scorer.py::TestMutualInterestScorer::test_trap44_ood_unknown_industry_and_role_rejected_with_fallback` `tests/test_mutual_interest_scorer.py::TestMutualInterestScorer::test_trap44_extreme_feature_vector_triggers_z_distance_ood` |
| TRAP-50 | M6 | 多通道分数先转为竞争名次再按加权 RRF 融合，防止冷启紧迫度与双边概率量纲差异导致单一通道劫持排位 | `src/job_bilateral_rerank/fairness_slot_rerank/multichannel_rrf_reranker.py:18` `src/job_bilateral_rerank/fairness_slot_rerank/multichannel_rrf_reranker.py:121` | `tests/test_fairness_slot_rerank.py::TestFairnessSlotRerank::test_trap50_multichannel_rrf_invariant_to_raw_quota_scale_inflation` |
| TRAP-60 | M5 | 批次目标下调到已交付数以下时禁止把 `target_slots` 抬到已交付数（挤占同批其他新岗比例）或另立隔离纪元（割裂跨纪元对账）；改为「目标=精确 Hamilton 分配 + 父链 bridge 记账」：`booked_delivered=min(lifetime,new_target)`、`over_delivered=max(0,lifetime-new_target)`，恒保 `charged_delivered<=target_slots` 与终身交付连续性；直接 `register_quotas` 写入倒挂被拒；同载荷重放按请求指纹幂等并返回同一回执 | `src/job_bilateral_rerank/employer_quota_booster/quota_conservation_ledger.py:94` `src/job_bilateral_rerank/employer_quota_booster/quota_conservation_ledger.py:141` `src/job_bilateral_rerank/employer_quota_booster/quota_conservation_ledger.py:375` `src/job_bilateral_rerank/employer_quota_booster/quota_conservation_ledger.py:581` | `tests/test_employer_quota_booster.py::TestEmployerQuotaBooster::test_rebatch_below_delivered_books_over_delivery_without_inversion` `tests/test_employer_quota_booster.py::TestEmployerQuotaBooster::test_rebatch_is_idempotent_on_identical_request` `tests/test_employer_quota_booster.py::TestEmployerQuotaBooster::test_direct_target_below_delivered_upsert_is_rejected` `tests/test_employer_quota_booster.py::TestEmployerQuotaBooster::test_epoch_reconciliation_flags_a_planted_inversion_bridge` `tests/test_match_outcome_ledger.py::TestMatchOutcomeLedger::test_reconcile_survives_rebatch_over_delivery_without_inversion` |
