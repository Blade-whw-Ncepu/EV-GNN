terraform {
  required_version = ">= 1.3, < 2.0"
  required_providers {
    huaweicloud = {
      source  = "huaweicloud/huaweicloud"
      version = "= 1.101.0"
    }
  }
}

provider "huaweicloud" {
  region = "cn-north-4"
}

variable "subnet_id" {
  description = "Network ID of the Beijing 4 application subnet, also reused by auto-deploy."
  type        = string
}
variable "availability_zone" {
  description = "A Beijing 4 AZ where the selected RDS and DCS flavors are both available."
  type        = string
}
variable "mysql_flavor" {
  description = "Available single-instance MySQL 8.0 flavor in the selected AZ."
  type        = string
}
variable "mysql_volume" {
  description = "Storage type and size in GiB, supported by the selected RDS flavor."
  type        = object({ type = string, size = number })
}
variable "redis_spec" {
  description = "Available single-node DCS flavor, matching Redis version, capacity in GB and TLS support."
  type        = object({ flavor = string, version = string, capacity = number, tls = bool })
}
variable "mysql_admin_password" {
  type      = string
  sensitive = true
}
variable "redis_password" {
  type      = string
  sensitive = true
}

data "huaweicloud_vpc_subnet" "app" {
  id = var.subnet_id
}

resource "huaweicloud_networking_secgroup" "mysql" {
  name        = "zhichong-rds"
  description = "Access to the charging dashboard database from the application subnet."
}
resource "huaweicloud_networking_secgroup_rule" "mysql" {
  direction         = "ingress"
  ethertype         = "IPv4"
  protocol          = "tcp"
  port_range_min    = 3306
  port_range_max    = 3306
  remote_ip_prefix  = data.huaweicloud_vpc_subnet.app.cidr
  security_group_id = huaweicloud_networking_secgroup.mysql.id
}

resource "huaweicloud_rds_instance" "mysql" {
  name              = "zhichong-mysql"
  flavor            = var.mysql_flavor
  vpc_id            = data.huaweicloud_vpc_subnet.app.vpc_id
  subnet_id         = data.huaweicloud_vpc_subnet.app.id
  availability_zone = [var.availability_zone]
  security_group_id = huaweicloud_networking_secgroup.mysql.id
  charging_mode     = "postPaid"
  ssl_enable        = true
  db {
    type     = "MySQL"
    version  = "8.0"
    port     = 3306
    password = var.mysql_admin_password
  }
  volume {
    type = var.mysql_volume.type
    size = var.mysql_volume.size
  }
}
resource "huaweicloud_dcs_instance" "redis" {
  name               = "zhichong-redis"
  engine             = "Redis"
  engine_version     = var.redis_spec.version
  capacity           = var.redis_spec.capacity
  flavor             = var.redis_spec.flavor
  availability_zones = [var.availability_zone]
  vpc_id             = data.huaweicloud_vpc_subnet.app.vpc_id
  subnet_id          = data.huaweicloud_vpc_subnet.app.id
  password           = var.redis_password
  ssl_enable         = var.redis_spec.tls
  charging_mode      = "postPaid"
  whitelist_enable   = true
  whitelists {
    group_name = "app-subnet"
    ip_address = [data.huaweicloud_vpc_subnet.app.cidr]
  }
}

output "vpc_id" {
  value = data.huaweicloud_vpc_subnet.app.vpc_id
}
output "subnet_id" {
  value = data.huaweicloud_vpc_subnet.app.id
}
output "mysql_hosts" {
  value = huaweicloud_rds_instance.mysql.private_dns_names
}
output "redis_host" {
  value = huaweicloud_dcs_instance.redis.domain_name
}
output "redis_port" {
  value = huaweicloud_dcs_instance.redis.port
}
