#!/usr/bin/env bash
# GPU capacity for single-GPU instance types comes and goes; a stopped instance can
# refuse to start with InsufficientInstanceCapacity for hours. This retries the start
# every 2 minutes until it lands, then prints the new public IP.
#   INSTANCE_ID=i-xxxxxxxx [REGION=us-west-2] bash infra/aws/retry_start.sh
# Credentials come from the usual AWS env (AWS_PROFILE etc.).
set -u
: "${INSTANCE_ID:?set INSTANCE_ID=i-...}"
REGION="${REGION:-us-west-2}"
for i in $(seq 1 120); do
  out=$(aws --region "$REGION" ec2 start-instances --instance-ids "$INSTANCE_ID" 2>&1)
  if [ $? -eq 0 ]; then
    echo "[$(date -u +%H:%M:%S)] start accepted on attempt $i"
    aws --region "$REGION" ec2 wait instance-running --instance-ids "$INSTANCE_ID"
    ip=$(aws --region "$REGION" ec2 describe-instances --instance-ids "$INSTANCE_ID" \
      --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
    echo "RUNNING ip=$ip"
    exit 0
  fi
  case "$out" in
    *InsufficientInstanceCapacity*) echo "[$(date -u +%H:%M:%S)] attempt $i: no capacity" ;;
    *) echo "[$(date -u +%H:%M:%S)] attempt $i: $out"; exit 2 ;;
  esac
  sleep 120
done
echo "gave up after 120 attempts (~4h)"
exit 1
