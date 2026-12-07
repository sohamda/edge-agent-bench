#!/usr/bin/env bash
# Create a GPU EC2 instance on AWS for the bench. Needs: AWS CLI configured (aws configure) and
# G-family vCPU quota in the region (Service Quotas > EC2 > "Running On-Demand G and VT instances";
# new accounts start at 0 — request at least the instance type's vCPU count).
# Everything is overridable via environment variables.
set -euo pipefail

REGION="${REGION:-us-west-2}"   # needs a default VPC (us-east-1 in this account has none)
NAME="${NAME:-edge-bench}"
# 1x L40S 48 GB. Alternatives:
#   g5.xlarge   1x A10G 24 GB (small or quantized models; about half the price)
#   g6.xlarge   1x L4 24 GB (cheapest)
INSTANCE_TYPE="${INSTANCE_TYPE:-g6e.xlarge}"
KEY_NAME="${KEY_NAME:-edge-bench-aws}"
KEY_FILE="${KEY_FILE:-$HOME/.ssh/edge-bench-aws.pem}"
DISK_GB="${DISK_GB:-256}"
SHUTDOWN_UTC="${SHUTDOWN_UTC:-1900}"           # daily auto-stop (UTC, HHMM) to cap cost
MY_IP="${MY_IP:-$(curl -fsS https://api.ipify.org)}"
HERE="$(cd "$(dirname "$0")" && pwd)"
AWS=(aws --region "$REGION" --output text)
# Org guardrails deny creating resources without owner/environment/product tags
# ("DenyEc2BaseCreateMissing..."), so tag everything on create.
OWNER="${OWNER:-$("${AWS[@]}" sts get-caller-identity --query Arn | awk -F/ '{print $NF}')}"
# The org's tag policy allows only approved values (aws organizations describe-effective-policy
# --policy-type TAG_POLICY lists them). "internal" + "dev" fit the bench.
ENVIRONMENT="${ENVIRONMENT:-dev}"
PRODUCT="${PRODUCT:-internal}"
TAGS="Tags=[{Key=Name,Value=$NAME},{Key=owner,Value=$OWNER},{Key=environment,Value=$ENVIRONMENT},{Key=product,Value=$PRODUCT}]"

# AWS Deep Learning Base AMI (Ubuntu 22.04): NVIDIA driver and Docker preinstalled.
AMI_ID="$("${AWS[@]}" ssm get-parameter \
  --name /aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id \
  --query Parameter.Value)"

# The instance needs a VPC and a public subnet; use the region's default VPC unless overridden.
VPC_ID="${VPC_ID:-$("${AWS[@]}" ec2 describe-vpcs --filters Name=is-default,Values=true --query 'Vpcs[0].VpcId')}"
if [ -z "$VPC_ID" ] || [ "$VPC_ID" = "None" ]; then
  echo "No default VPC in $REGION. Set VPC_ID and SUBNET_ID to an existing public one." >&2
  exit 1
fi
# All public subnets (one per AZ): GPU capacity varies by zone, so launching tries each in turn.
SUBNETS="${SUBNET_ID:-$("${AWS[@]}" ec2 describe-subnets \
  --filters "Name=vpc-id,Values=$VPC_ID" Name=map-public-ip-on-launch,Values=true \
  --query 'Subnets[].SubnetId')}"
if [ -z "$SUBNETS" ] || [ "$SUBNETS" = "None" ]; then
  echo "No public subnet in $VPC_ID. Set SUBNET_ID." >&2
  exit 1
fi

# Key pairs are per-region: create one, or import the local key's public half into this region.
if ! "${AWS[@]}" ec2 describe-key-pairs --key-names "$KEY_NAME" >/dev/null 2>&1; then
  if [ -f "$KEY_FILE" ]; then
    echo "Importing $KEY_FILE as key pair $KEY_NAME in $REGION ..."
    PUB="$(mktemp)"
    ssh-keygen -y -f "$KEY_FILE" > "$PUB"
    "${AWS[@]}" ec2 import-key-pair --key-name "$KEY_NAME" --public-key-material "fileb://$PUB" > /dev/null
    rm -f "$PUB"
  else
    echo "Creating key pair $KEY_NAME -> $KEY_FILE ..."
    "${AWS[@]}" ec2 create-key-pair --key-name "$KEY_NAME" --query KeyMaterial > "$KEY_FILE"
    chmod 600 "$KEY_FILE"
  fi
fi

SG_ID="$("${AWS[@]}" ec2 describe-security-groups \
  --filters "Name=group-name,Values=$NAME-sg" "Name=vpc-id,Values=$VPC_ID" \
  --query 'SecurityGroups[0].GroupId' 2>/dev/null || true)"
if [ -z "$SG_ID" ] || [ "$SG_ID" = "None" ]; then
  echo "Creating security group $NAME-sg (SSH from $MY_IP only) ..."
  SG_ID="$("${AWS[@]}" ec2 create-security-group --group-name "$NAME-sg" --vpc-id "$VPC_ID" \
    --description "edge bench: SSH only" \
    --tag-specifications "ResourceType=security-group,$TAGS" --query GroupId)"
  "${AWS[@]}" ec2 authorize-security-group-ingress --group-id "$SG_ID" \
    --protocol tcp --port 22 --cidr "$MY_IP/32" > /dev/null
fi

USER_DATA="$(mktemp)"
trap 'rm -f "$USER_DATA"' EXIT
sed -e "s/__SHUTDOWN_HH__/${SHUTDOWN_UTC:0:2}/" -e "s/__SHUTDOWN_MM__/${SHUTDOWN_UTC:2:2}/" \
  "$HERE/user-data.yaml" > "$USER_DATA"

ID=""
ERR="$(mktemp)"
for SUBNET in $SUBNETS; do
  echo "Creating instance $NAME ($INSTANCE_TYPE, $AMI_ID) in $SUBNET ..."
  if ID="$("${AWS[@]}" ec2 run-instances --image-id "$AMI_ID" --instance-type "$INSTANCE_TYPE" \
    --key-name "$KEY_NAME" --security-group-ids "$SG_ID" --subnet-id "$SUBNET" \
    --instance-initiated-shutdown-behavior stop \
    --block-device-mappings "DeviceName=/dev/sda1,Ebs={VolumeSize=$DISK_GB,VolumeType=gp3}" \
    --tag-specifications "ResourceType=instance,$TAGS" "ResourceType=volume,$TAGS" \
    --user-data "file://$USER_DATA" \
    --query 'Instances[0].InstanceId' 2>"$ERR")"; then
    break
  fi
  if grep -q InsufficientInstanceCapacity "$ERR"; then
    echo "No $INSTANCE_TYPE capacity in that zone; trying the next ..."
    ID=""
    continue
  fi
  cat "$ERR" >&2; rm -f "$ERR"; exit 1
done
rm -f "$ERR"
if [ -z "$ID" ]; then
  echo "No $INSTANCE_TYPE capacity in any zone of $VPC_ID right now. Try again later," >&2
  echo "or another region/type (REGION=... INSTANCE_TYPE=...)." >&2
  exit 1
fi

echo "Waiting for $ID to start ..."
"${AWS[@]}" ec2 wait instance-running --instance-ids "$ID"
IP="$("${AWS[@]}" ec2 describe-instances --instance-ids "$ID" \
  --query 'Reservations[0].Instances[0].PublicIpAddress')"

cat <<MSG

Instance ready: $ID at $IP   (daily auto-stop at $SHUTDOWN_UTC UTC)
  Copy the repo:   rsync -az --exclude .venv --exclude results -e "ssh -i $KEY_FILE" ./ ubuntu@$IP:~/edge-agent-bench/
  Connect:         ssh -i $KEY_FILE ubuntu@$IP
  Set up:          cd ~/edge-agent-bench && bash infra/vm/setup.sh
  Agent Server:    ssh -i $KEY_FILE -L 8123:localhost:8123 ubuntu@$IP   (then http://localhost:8123/docs)
  Stop paying:     aws --region $REGION ec2 stop-instances --instance-ids $ID
  Start again:     aws --region $REGION ec2 start-instances --instance-ids $ID   (the public IP changes)
  Delete all:      bash infra/aws/delete_vm.sh
MSG
