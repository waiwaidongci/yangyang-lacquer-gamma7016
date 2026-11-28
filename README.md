# 雕版补漆干燥工时估算

小型传统机器学习后端。带对数链接的 Gamma 回归及按日留出。提供台账校验与导入、参数校验与同步计算、结果复核和 CSV 导出。完整业务口径见 [BUSINESS.md](BUSINESS.md)。

## 本地运行

```sh
docker compose up -d --build --wait
curl -fsS http://127.0.0.1:19344/api/health
curl -fsS http://127.0.0.1:19344/api/spec
```

API 默认监听 `127.0.0.1:19344`。接口文档在 `/api/docs`，机器可读规范在 `/api/openapi.json`。数据保存在 SQLite 具名卷中，`docker compose down` 后仍可使用。服务首次启动会装载模拟业务数据。

| 本地演示账号 | 口令 | 权限 |
|---|---|---|
| `analyst@demo.local` | `Demo-2611!` | 导入数据、运行计算、核对结果 |
| `admin@demo.local` | `Demo-2611!` | 分析员权限及结果复核 |
| `viewer@demo.local` | `Demo-2611!` | 查阅来源、已批准的结果并导出 CSV |

## API 工作流

1. `POST /api/auth/login` 接收带 `email`、`password` 的 JSON。后续业务请求通过 `Authorization: Bearer <access_token>` 鉴权。
2. `GET /api/spec` 查看 CSV 列、参数和结果口径。`GET /api/datasets` 查找演示台账，或用 `POST /api/datasets` 提交带 `name`、`csv` 的 JSON。
3. `POST /api/runs` 提交 `dataset_id`、`label` 和可选的 `settings`。响应包含运行 ID 及最终状态。`GET /api/runs/{id}` 返回业务指标、表格或失败原因。
4. 负责人调用 `POST /api/runs/{id}/review`，提交 `decision`（`approved` 或 `rejected`）和 `note`。批准后可通过 `GET /api/runs/{id}/export/{table_key}` 下载业务表。表名和字段从运行结果取得。

## 换型挑战赛

现用 Gamma 模型的替换通过固定留出的挑战赛裁决，规则与口径见 [BUSINESS.md](BUSINESS.md) 的“补漆估时换型挑战赛”。

1. 分析员 `POST /api/challenges` 建轮，建轮即冻结时序留出批、同罐隔离名单和现用模型估时；`GET /api/challenges/{id}` 在封榜前只返回候选状态，不返回任何候选误差。
2. 分析员用 `POST /api/challenges/{id}/candidates` 报名不同 `alpha` 的候选，评估在后台线程池进行；同轮不可重复报名同一 `alpha`。
3. 负责人 `POST /api/challenges/{id}/seal` 封榜：已收下但未算完的候选会被等待齐再判定。判定按配漆罐整罐翻号，每种翻法取各候选最大平均改善量做 max-T 校正概率；仅改善最多且概率达标的候选获批，并列或无人达标则照旧。超时或无就绪候选会回到开放状态，重试不更换候选或留出样本。
4. 封榜后任意登录用户可 `GET /api/challenges/{id}/export/champion` 下载裁决 CSV；读者角色只能查看已封榜轮次。

后端测试位于 `backend/tests`，在 `backend` 目录执行 `python -m pytest` 即可运行领域翻号判定与完整接口流程测试。

## 代码与配置

- `backend/src/domain` 实现数据规范、模拟样本和业务算法。
- `backend/src/services` 与 `backend/src/models` 实现台账、计算、用户权限和复核记录。
- `backend/src/routes`、`schemas` 和 `controllers` 提供 FastAPI 接口与输入输出约束。
- `backend/migrations` 和 `backend/scripts` 提供 SQLite 初始化和可重复执行的演示数据装载。

可在 `.env` 中配置 `BACKEND_PORT`、`SEED_DEMO` 和 `JWT_SECRET`。演示账号、默认签名密钥及模拟台账用于本地验证。启用演示数据也可执行 `docker compose exec -T backend python -m scripts.seed_demo`。
