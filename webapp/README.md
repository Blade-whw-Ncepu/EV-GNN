# 智充图驭调度驾驶舱

驾驶舱回放 EV2Gym 评估快照，比较充电策略，并可把同一组曲线交给华为云 MaaS 生成运维建议。FastAPI 同时提供页面和接口。部署驾驶舱只需 Python 3.10–3.12。ECharts 5.5.1 随项目提供，车站端的浏览器无需外网 CDN。

## 启动

在仓库根目录执行。Windows PowerShell 可直接使用虚拟环境内的 Python。

```powershell
cd webapp
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Linux 与 AI 开发者空间可使用以下命令。

```bash
cd webapp
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
bash run.sh 8000
```

浏览器打开 `http://127.0.0.1:8000` 查看驾驶舱，`/docs` 可试用接口。开发者空间的云端终端可直接请求 `http://127.0.0.1:8000/api/health`。首页快照、图表和本地测试可独立运行。首次调用模型需要后端的 MaaS 配置。

## 数据与操作

首页有三个策略。切换图表和表格可比较跟踪误差、服务车辆及满意度，拖动时间窗口可比较同一步的功率。点击诊断快捷按钮或输入关注点提交，页面显示模型名、缓存命中状态和存储类型。点击「查看本次保存的诊断记录」可按 ID 读取已返回的结果。服务运行设备显示当前 Web 进程探测的设备，历史评估设备可在快照元数据查看。

仓库随附 `data/eval_snapshot.json`，对应 `PublicPST.yaml` 的 25 桩场景和 `SAC_NPU_1.5k_best`。当前曲线步号为 0 至 111。快照省略 `graph`，读取时后端补出 25 桩拓扑骨架。保留这一结构即可通过加载校验。默认先读快照，其次尝试训练评估汇总；纯演示数据和只有汇总统计的示意曲线均不能触发实测诊断。

诊断输入包含当前快照三种策略的功率（MW）、电价（元/kWh）、聚合配变负载率和策略汇总，有设定值时一并传入。负载率 1.0 表示 100%。每次响应附服务器按原序列计算的峰值和步号，能直接对照图表。聚合曲线不能定位单台配变故障。

## 后端环境

将 `.env.example` 复制为 `.env` 用于本地，部署时从源码目录外的私有环境文件注入。复制模板时保留已填默认值。凭据只向后端进程提供。

| 变量 | 用途 |
|---|---|
| `MAAS_ENDPOINT` | MaaS 控制台选中已开通的文本模型，复制其完整 HTTPS 对话地址，包含 `/chat/completions`。 |
| `MAAS_MODEL`、`MAAS_API_KEY` | 对应区域调用示例的模型 ID 和密钥。凭据或模型配置缺失时接口返回 503。 |
| `MAAS_TIMEOUT_SECONDS`、`MAAS_REQUESTS_PER_MINUTE` | 默认超时 45 秒。单工作进程每分钟最多 6 次新的模型调用，缓存命中不占用此额度。 |
| `MYSQL_HOST`、`MYSQL_PORT`、`MYSQL_DB`、`MYSQL_USER`、`MYSQL_PASSWORD` | 已建业务库及其应用账号。默认库 evgnn、端口 3306。先执行 `sql/schema.sql`。 |
| `MYSQL_SSL_CA` | 服务器上的 RDS CA 文件路径。启用证书校验时使用与证书匹配的内网主机名。 |
| `REDIS_URL` | DCS 的私网连接地址。按控制台选用 `redis://` 或 `rediss://`，口令特殊字符按 URL 编码。私有 CA 可通过 redis-py 支持的 `ssl_ca_certs` URI 参数配置。 |
| `WEBAPP_CACHE_TTL_SUMMARY`、`WEBAPP_CACHE_TTL_TIMESERIES`、`WEBAPP_CACHE_TTL_DIAGNOSIS` | 默认依次为 30、60、300 秒。 |
| `WEBAPP_PORT`、`EVGNN_REPO_ROOT` | 启动脚本端口和训练产物所在目录。默认端口 8000。 |

无 MySQL 配置时诊断结果保存在 `webapp/local.db`。已配置 MySQL 时写入失败会返回 503。无 Redis 或 Redis 暂时无法访问时，响应头会标明使用进程内缓存。模型错误、限流或超时均有独立状态，前端只展示成功保存的模型回答。

## 公网部署与验收

华为云操作、CodeArts 留证和镜像同步见 [云上交付说明](../deploy/huaweicloud/README.md)。

| 接口 | 响应内容 |
|---|---|
| `GET /api/health` | 当前设备、`demo_mode`、MySQL 表读取和 Redis PING 的实际结果。Web 存活状态独立于可选服务。 |
| `GET /api/dashboard/summary`、`/api/dashboard/timeseries`、`/api/dashboard/actions` | 策略、曲线和动作回放。 |
| `POST /api/dashboard/diagnosis` | 请求体如 `{"text":"核对 GNN 峰值和配变裕度"}`。成功时返回诊断文字、模型名、曲线证据、时间和记录 ID。 |
| `GET /api/dashboard/diagnosis/{record_id}` | 按随机生成的 UUID 读取已保存的结果。 |

激活 Web 环境后，运行 `python -m unittest discover -s tests -v` 做本地回归。测试使用隔离的临时数据库和模型协议替身。云端实测使用 `scripts/verify_cloud.py`，运行方法及测量口径见云上交付说明。

ECharts 发行版及第三方授权文件位于 `frontend/vendor/`。项目保留上游 EV-GNN 的 MIT 许可证和论文引用。
