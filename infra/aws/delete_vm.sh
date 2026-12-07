#!/usr/bin/env bash
# Remove everything create_vm.sh made: the instance (and its disk), the security group and the key pair.
set -euo pipefail

REGION="${REGION:-us-west-2}"
NAME="${NAME:-edge-bench}"
KEY_NAME="${KEY_NAME:-edge-bench-aws}"
KEY_FILE="${KEY_FILE:-$HOME/.ssh/edge-bench-aws.pem}"
AWS=(aws --region "$REGION" --output text)

IDS="$("${AWS[@]}" ec2 describe-instances \
  --filters "Name=tag:Name,Values=$NAME" "Name=instance-state-name,Values=pending,running,stopping,stopped" \
  --query 'Reservations[].Instances[].InstanceId')"
if [ -n "$IDS" ]; then
  echo "Terminating $IDS ..."
  # shellcheck disable=SC2086  # IDS is a space-separated list
  "${AWS[@]}" ec2 terminate-instances --instance-ids $IDS > /dev/null
  "${AWS[@]}" ec2 wait instance-terminated --instance-ids $IDS
fi

SG_ID="$("${AWS[@]}" ec2 describe-security-groups --filters "Name=group-name,Values=$NAME-sg" \
  --query 'SecurityGroups[0].GroupId' 2>/dev/null || true)"
if [ -n "$SG_ID" ] && [ "$SG_ID" != "None" ]; then
  "${AWS[@]}" ec2 delete-security-group --group-id "$SG_ID"
fi
"${AWS[@]}" ec2 delete-key-pair --key-name "$KEY_NAME" > /dev/null || true
echo "Done. The local key file ($KEY_FILE) is yours to delete."
