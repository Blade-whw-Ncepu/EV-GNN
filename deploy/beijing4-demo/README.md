# 智充图驭 · 北京四数据服务预检

团队在 AI Shell 盘点时，北京四当前项目可见的 VPC、子网、RDS 和 DCS 均为 0。本配置为该项目创建专用网络，并复用提交 `a97cf614` 的数据服务模块。两个目录须保持同级。

| 用途 | 待确认的按需部署方案 |
| --- | --- |
| 内网 | VPC `zhichong-demo-vpc`，网段 `10.42.0.0/16`。应用子网 `zhichong-demo-app`，网段 `10.42.1.0/24`，网关 `10.42.1.1`。如需对接校园网或其他 VPC，先核对网段。 |
| RDS | 北京四可用区 7（`cn-north-4g`），MySQL 8.0 单机，`rds.mysql.n1.large.2`，2 vCPU / 4 GB，40 GB CLOUDSSD，开启 SSL。 |
| DCS | 同可用区，Redis 5.0 单机，`redis.single.xu1.large.1`，1 GB，内网访问，开启密码和应用子网白名单，客户端使用非 TLS 的 Redis 连接。 |
| 后续 ECS | 实际部署成功后，输出 `vpc_id` 和 `subnet_id` 可供 ECS 复用。数据库、缓存均通过内网连接。ECS 和公网 IP 在后续部署。 |

## 在华为云 AI Shell 校验配置

上传 `zhichong-beijing4.zip` 到 `/workspace` 后，在命令行依次执行。以下操作只解压、安装配置所需插件并检查配置，无需输入数据库密码。

```bash
cd /workspace
python3 -m zipfile -e zhichong-beijing4.zip .
cd zhichong-beijing4/beijing4-demo
terraform fmt -check -recursive .
terraform -chdir=../huaweicloud fmt -check
terraform init -backend=false -input=false -lockfile=readonly
terraform validate -no-color
```

如北京四 AI Shell 使用 Linux ARM64 且内置镜像缺少 1.101.0，将离线补丁 `zhichong-arm64-fix.zip` 上传到 `/workspace`，在同一终端执行：

```bash
cd /workspace
python3 -m zipfile -e zhichong-arm64-fix.zip .
bash zhichong-arm64-fix/validate-arm64.sh /workspace/zhichong-beijing4/beijing4-demo
```

补丁附带发行方的原始 ZIP，脚本先按原锁文件和固定 SHA-256 验证该 ZIP，再从项目专用镜像补充 ARM64 内容校验值。已有 AMD64 校验值保留。脚本随后用只读锁文件初始化，并运行静态校验。留存排错材料时，可以同时保留旧镜像报错和修复后的校验日志。

保存最后的校验结果或首条完整错误，记录 Terraform 和华为云 provider 版本。配置声明 6 个托管资源，即 VPC、子网、RDS 安全组、MySQL 入站规则、RDS 实例和 DCS 实例。另有一个子网查询。最终变更清单要以账号里的 `terraform plan` 为准。

## 确认费用后再部署

在[华为云价格计算器](https://www.huaweicloud.com/pricing/calculator.html)按上述区域、单机规格和存储报价，分列 RDS 实例、RDS 存储及 DCS 的每小时价格。按需运行 24 小时的初步估算为三项每小时价格之和乘以 24。其他可选服务按实际选用情况单列。在费用中心打开「优惠折扣 → 代金券」，核对可用余额、有效期、适用产品、区域和按需计费限制。代金券收支流水和可用余额是两个字段。

本轮停在静态校验。正式创建时在团队私有的持久环境保存 Terraform 状态。体验空间会释放，状态文件可能包含密码，请勿将它随日志、截图或代码公开。给评委的截图保留区域、规格和校验结果，裁掉浏览器地址栏中的登录票据。
