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

variable "mysql_admin_password" {
  type      = string
  sensitive = true
  nullable  = false
}

variable "redis_password" {
  type      = string
  sensitive = true
  nullable  = false
}

resource "huaweicloud_vpc" "demo" {
  name = "zhichong-demo-vpc"
  cidr = "10.42.0.0/16"
}

locals {
  app_subnet_cidr = cidrsubnet(huaweicloud_vpc.demo.cidr, 8, 1)
}

resource "huaweicloud_vpc_subnet" "app" {
  name          = "zhichong-demo-app"
  vpc_id        = huaweicloud_vpc.demo.id
  cidr          = local.app_subnet_cidr
  gateway_ip    = cidrhost(local.app_subnet_cidr, 1)
  primary_dns   = "100.125.1.250"
  secondary_dns = "100.125.129.250"
}

module "data_services" {
  source            = "../huaweicloud"
  subnet_id         = huaweicloud_vpc_subnet.app.id
  availability_zone = "cn-north-4g"
  mysql_flavor      = "rds.mysql.n1.large.2"
  mysql_volume = {
    type = "CLOUDSSD"
    size = 40
  }
  redis_spec = {
    flavor   = "redis.single.xu1.large.1"
    version  = "5.0"
    capacity = 1
    tls      = false
  }
  mysql_admin_password = var.mysql_admin_password
  redis_password       = var.redis_password
}

output "vpc_id" {
  description = "VPC to reuse for the ECS deployment."
  value       = huaweicloud_vpc.demo.id
}

output "subnet_id" {
  description = "Network ID to pass to auto-deploy for the ECS network interface."
  value       = huaweicloud_vpc_subnet.app.id
}

output "mysql_hosts" {
  value = module.data_services.mysql_hosts
}

output "redis_host" {
  value = module.data_services.redis_host
}

output "redis_port" {
  value = module.data_services.redis_port
}
