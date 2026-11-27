# 华为云部署和比赛留证

使用挂有参赛代金券的账号。先核对券的适用产品、区域、计费模式、余额和到期日。使用北京四（cn-north-4）中同一 VPC 和专用子网部署 RDS、DCS、ECS。模型按 MaaS 控制台实际开放的区域和模型选取。

## 在码道与 AI 开发者空间运行 Web

在码道打开仓库，使用实际提交版本。请智能体检查 `webapp/backend/maas.py` 中的输入组装及失败处理，运行 Web README 中的回归测试。开发者空间另开终端，按同一 README 启动服务。在截图中保留真实的版本号、工作区、构建结果和接口输出。Web 目录下的命令如下。

```bash
git rev-parse --short HEAD
python -m unittest discover -s tests -v
curl -fsS http://127.0.0.1:8000/api/health
```

## 从码道使用 Skill 开通 RDS 和 DCS

在码道的技能界面导入华为云的 `huawei-cloud-terraform-generator`。给智能体的任务可直接使用下文。

> 请检查当前项目的 deploy/huaweicloud/data-services.tf。使用团队账号查询北京四已有的应用子网、RDS MySQL 8.0 单机版和 DCS Redis 单节点的当期可用规格。使用可共同部署的可用区，根据券的适用范围比较规格费用，列出两项资源、内网访问范围、盘大小、Redis 容量与 TLS 支持。复用专用子网，先执行 terraform plan 并显示结果，等待队长确认本次费用后执行同一份计划。

模板会创建 RDS、DCS 及 RDS 安全组和 3306 内网规则。Redis 只允许应用子网并要求口令。如团队已有同用途实例，请先核对资源归属；复用已有实例时可以直接配置应用，无须购置第二套。外网访问只给 ECS 网页入口。参数 `subnet_id` 是 ECS 网卡使用的子网网络 ID。对于 RDS 和 DCS 密码，用私有终端环境或凭据管理器提供对应的 `TF_VAR_` 变量。保护 Terraform 状态及保存的计划，两者都可能包含密码。不要上传状态或私钥。

在配置和规格明确后，在此目录运行以下命令。无需账号即可做语法检查和 provider schema 校验。真实 plan 和 apply 需要具备所需权限的账号、实际变量与网络。

```bash
terraform init
terraform validate
terraform plan -out=data-services.tfplan
# 确认规格、券和费用后，由码道调用
terraform apply data-services.tfplan
```

在 RDS 中创建 `evgnn` 数据库和独立应用账号。选择该库，用管理员执行仓库的 `webapp/sql/schema.sql`。应用账号在 `evgnn.kv` 上需要 SELECT、INSERT、UPDATE 权限。记录实例内网地址，RDS 使用与 CA 证书匹配的主机名，DCS 使用控制台指定的端口、TLS 设置及白名单。控制台连接信息、账户配置和华为云网页截图均应先脱敏。

## 配置 MaaS 和 ECS 部署

进入 MaaS 的「模型推理 → 在线推理」，选择可用文本模型，从「调用说明」取得 API 地址与模型名，生成该区域的 API Key。将 Web 示例配置复制到仓库外的 `deploy.env`，填写真实配置。复制时保留模板内已有的端口和三个 TTL 默认值；auto-deploy 分析器需要这些键明确存在。RDS 和 DCS 使用内网，MaaS 凭据只注入后端。

在已安装 auto-deploy 的码道环境中，以下 Bash 命令从工程根目录执行。实际部署使用可以连接目标区的运行环境，保留预检。

```bash
APP_DIR="$(pwd)/webapp"
AUTO_DEPLOY_DIR="/path/to/auto-deploy"
DEPLOY_ENV="/private/path/deploy.env"
DEPLOY_WORK="/private/path/zhichong-ecs-state"
# TEAM_VPC_ID、TEAM_SUBNET_ID 使用已开通数据服务的真实值。
args=(--repo "$APP_DIR" --app-name zhichong-ev --region cn-north-4
      --network-mode reuse --existing-vpc-id "$TEAM_VPC_ID"
      --existing-subnet-id "$TEAM_SUBNET_ID" --app-port 8000
      --env-file "$DEPLOY_ENV" --workdir "$DEPLOY_WORK")
python3 "$AUTO_DEPLOY_DIR/scripts/auto_deploy.py" "${args[@]}" --plan-only
# 队长核对 ECS、云盘、弹性公网 IP 的计费后，在码道执行
python3 "$AUTO_DEPLOY_DIR/scripts/auto_deploy.py" "${args[@]}" --yes
```

部署目录选 `webapp`。工具会识别 FastAPI、`uvicorn main:app`、8000 端口和 `/api/health`。项目根目录还含训练依赖。SSH 限定控制端公网地址，若执行机不能自动识别地址，传入控制端的真实 `--ssh-cidr A.B.C.D/32`。公网地址以实际部署报告为准。收费服务需要与代金券有效期一起管理，保留至队伍确认演示期结束。

## 给评委演示前实测一次

在已安装 Web 依赖的环境执行以下命令。第一次验收产生一次新的 MaaS 调用。默认 20 次重复请求均需命中相同记录。

```bash
python webapp/scripts/verify_cloud.py "$PUBLIC_URL" --samples 20
# 在确认 Web 服务重启后，填入上一步的真实记录 ID，仅做数据库读取
python webapp/scripts/verify_cloud.py "$PUBLIC_URL" --record-id "$RECORD_ID"
```

保留输出的 UTC 时间、样本数和毫秒中位数。Redis 指标测 ECS 内应用执行一次 GET 的时间；MySQL 指标含建立连接、执行查询及关闭连接。两项均取自服务端，浏览器至 ECS 的往返和模型推理耗时另计。这些数值只有在团队的真实云实例上完成测试后才可回填收集表。

## 截图与视频

| 留存画面 | 画面上可核查的内容 |
|---|---|
| 码道与开发者空间 | 实际分支与提交号、智能体对本项目的操作、回归或构建通过。 |
| RDS 和 DCS | Skill 计划、执行结果、实例区域、Web 健康状态和业务读写。 |
| MaaS | 同一次诊断的模型名、曲线峰值和步号、从 RDS 读回的记录。 |
| 公网 | auto-deploy 验证报告、浏览器的公网地址、实际验收脚本输出。 |

2 分 20 秒录制顺序建议。0–25 秒展示同一回放中的 AFAP 和 SAC 曲线及满意度。25–55 秒展示昇腾原始验证记录与规模对照，交代哪些来自历史实验。55–100 秒在公网驾驶舱提交诊断，将返回的峰值与曲线上同一步核对。100–125 秒展示重复诊断命中、已保存记录和实测延迟。最后 15 秒展示码道记录、部署报告和开源提交号。录屏中的账户、Token 和密码应提前遮盖。

三仓发布使用同一个验证过的 `main` 提交，在各仓库核对 HEAD 的完整 SHA。保留根目录 MIT 授权、论文引用及 `frontend/vendor/` 中的第三方授权。向终版收集表回填公网地址、云端实测结果、CodeArts 截图和视频链接。

## 终版收集表回填底稿

| 字段 | 当前可填写内容或取值位置 |
|---|---|
| 项目与开源仓 | 智充图驭，https://gitee.com/Blade-whw-Ncepu/ev-gnn 。发布后补三仓共用的 main 提交号。 |
| 昇腾评估 | 随仓快照记录 Ascend 910、SAC_NPU_1.5k_best、25 桩。曲线 112 步，三种策略，汇总 5 回合。 |
| 可复核结果 | SAC 跟踪误差 88411.46，即插即充 91469.99。单回放峰值分别为 135.0 kW、136.3 kW。 |
| 公网演示地址 | 待部署。填 auto-deploy 实际返回并经外网访问的 URL。 |
| DCS 读取中位数 | 待实测。填脚本的 `redis_get_median_ms`，写明样本数和测试时间。 |
| RDS 读取中位数 | 待实测。填 `mysql_read_with_connection_median_ms`，标明包含建立连接。 |
| 码道构建、Skill 开通和部署证据 | 待在参赛账号留存。填去除凭据的截图文件名及对应操作。 |
| MaaS 诊断与公网视频 | 待实测及录制。填实际模型名、记录 ID、2～3 分钟公开视频地址。 |

[华为云码道技能文档](https://support.huaweicloud.com/usermanual-codeartsagent/codeartsagent_ug_0024.html) · [华为云 Terraform 生成技能](https://github.com/huaweicloud/huaweicloud-skills/tree/master/skills/devtools/terraform/huawei-cloud-terraform-generator) · [MaaS 调用指南](https://support.huaweicloud.com/qs-maas/qs-maas-0001.html) · [auto-deploy 案例](https://gitcode.com/weixin_43883336/auto-deploy/blob/main/auto-deploy-case-study.md)
