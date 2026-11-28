#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 ]]; then
    echo "用法: bash validate-arm64.sh <beijing4-demo 项目目录>" >&2
    exit 2
fi
if [[ "$(uname -s)" != Linux || "$(uname -m)" != aarch64 && "$(uname -m)" != arm64 ]]; then
    echo "当前插件适用于 Linux ARM64，请在团队的华为云 AI Shell 中执行。" >&2
    exit 2
fi

kit_dir=$(cd -- "$(dirname -- "$0")" && pwd -P)
mirror="$kit_dir/mirror"
provider_dir="$mirror/registry.terraform.io/huaweicloud/huaweicloud"
provider_name=terraform-provider-huaweicloud_1.101.0_linux_arm64.zip
expected=539854e591ed8ae9c2612be5a985e52f023e739d61f92026b9f2cda312c88f9a

cd -- "$1"
if [[ ! -f main.tf || ! -f ../huaweicloud/data-services.tf || ! -f .terraform.lock.hcl ]]; then
    echo "此目录缺少智充图驭数据服务配置或原锁文件，请检查传入的路径。" >&2
    exit 2
fi
if ! grep -Fq "\"zh:$expected\"" .terraform.lock.hcl; then
    echo "现有锁文件没有记录预期的官方压缩包 SHA-256，请核对项目版本。" >&2
    exit 2
fi

(
    cd -- "$provider_dir"
    printf '%s  %s\n' "$expected" "$provider_name" | sha256sum --check -
)
export CHECKPOINT_DISABLE=1
terraform version
terraform fmt -check -recursive ..
# 注册相邻目录中的模块，使 providers lock 可以从干净工作目录运行。
terraform get -no-color
terraform providers lock -no-color -fs-mirror="$mirror" -platform=linux_arm64
terraform init -no-color -plugin-dir="$mirror" -backend=false -input=false -lockfile=readonly
terraform validate -no-color
