> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# job_bilateral_rerank

招聘人岗双向精排校准、重复曝光疲劳抑制与冷启岗位保量重排引擎（Python 3.11 纯标准库后端）。

## 核心业务对象与输出

- **主要业务对象**：求职者候选岗位双向匹配分与企业曝光账本
- **主要交付结果**：兼顾双边转化、疲劳衰减与冷启保量的职位推荐单与核账报告
- **运行形态**：纯后端（CLI + 标准库 `ThreadingHTTPServer` JSON API，零第三方依赖）

## 模块架构

项目包含 7 个物理隔离的业务子包（无循环依赖，跨模块仅通过公开 `contracts` / `service` 衔接）：

1. `skill_graph_aligner`：技能分类图谱对齐与严格时间截断的历史 IDF 权重估计
2. `mutual_interest_scorer`：求职者投递 × 招聘方回复双边概率温度校准与 OOD 行业/岗位拒识
3. `salary_city_guard`：薪资区间、经验年限（左闭右开 `[low, high)`）与城市通勤距离硬过滤
4. `exposure_fatigue_decay`：基于 SQLite WAL 的求职者重复曝光指数衰减、同雇主溢出与冷却窗追踪
5. `employer_quota_booster`：基于 SQLite WAL 的冷启岗位保量曝光账本与最大余数整数配额守恒分配
6. `fairness_slot_rerank`：多通道加权 RRF 尺度不变融合重排、雇主多样性限流与空集/零正例安全指标评估
7. `match_outcome_ledger`：端到端重排编排、推荐单签发审计与跨模块（M4/M5/M7）账本核对

## 快速运行

### 1. 运行单元测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 2. 运行 CLI 示例与退化边界场景

```bash
# 正常双边重排 + 重复曝光疲劳位移 + 冷启配额扣减 + 账本核对
PYTHONPATH=src python3 -m job_bilateral_rerank.cli demo

# 退化边界场景（±450 极端 logit、OOD 未知行业岗位、左闭右开边界、零合格集合）
PYTHONPATH=src python3 -m job_bilateral_rerank.cli degraded
```

### 3. 启动 HTTP JSON 服务

```bash
PYTHONPATH=src python3 -m job_bilateral_rerank.api --host 0.0.0.0 --port 8000
```

或使用 Docker Compose（默认映射 `${PORT:-18211}:8000`）：

```bash
docker compose up --build
```

## API 路由一览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/healthz` | 服务存活与 SQLite WAL 状态检查 |
| `GET` | `/routes` | 列出所有可用 JSON 路由 |
| `POST` | `/api/rerank` | 执行双向精排重排并可选提交疲劳与配额状态 |
| `POST` | `/api/exposure/record` | 写入单条或批量曝光/跳过/点击/投递交互事件 |
| `GET` | `/api/quota` | 查询冷启岗位保量曝光账本余额、over-delivery 与衔接裁定 |
| `POST` | `/api/quota` | 按最大余数法重分配至桥接纪元，返回配比守恒分配、跨纪元对账与幂等回执 |
| `GET` | `/api/quota/epochs` | 列出可回查的冷启批次纪元链 |
| `GET` | `/api/quota/history` | 列出最近的重分配回执（审计回查） |
| `GET` | `/api/quota/reconcile-epochs` | 核对批次守恒与跨纪元交付连续性 |
| `GET` | `/api/reconcile` | 核对推荐单审计记录、曝光表与冷启配额账本一致性 |

## 文档索引

- 工程深度与模块边界说明：[docs/DEPTH.md](docs/DEPTH.md)
- 接口契约与数据模式说明：[docs/SPEC.md](docs/SPEC.md)
- 默认策略配置文件：[configs/bilateral_policy.json](configs/bilateral_policy.json)
