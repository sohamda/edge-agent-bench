# Running experiments on the AWS GPU instance

Operational steps and the gotchas we hit, for running the eval experiments on a
g6e (L40S 48 GB) instance. Replace `$INSTANCE_ID`, `$IP` and key paths with yours.

## Start the instance

```bash
aws sso login --profile <your-profile>          # if your org uses SSO
aws ec2 start-instances --instance-ids $INSTANCE_ID
aws ec2 describe-instances --instance-ids $INSTANCE_ID \
  --query 'Reservations[0].Instances[0].PublicIpAddress' --output text   # IP changes per start
```

- **No capacity?** `InsufficientInstanceCapacity` on a stopped instance is common for
  single-GPU types. `bash infra/aws/retry_start.sh` retries every 2 minutes; empirically
  capacity appears during the US night. Check prospects with spot placement scores
  (`aws ec2 get-spot-placement-scores`, 1–10; they track the same pools) before trying
  other regions.
- **Other regions:** the instance type may not exist in a region at all (`Unsupported`
  from RunInstances — check `describe-instance-type-offerings` per availability zone),
  and `create_vm.sh` picks the AZ through the subnet, so pin `SUBNET_ID` to a zone that
  offers the type. One size up (e.g. `INSTANCE_TYPE=g6e.2xlarge`, same GPU) draws from
  a different capacity pool and often works when xlarge is dry.

## Sync code and credentials

```bash
rsync -av -e "ssh -i $KEY" --exclude .venv --exclude results --exclude .git --exclude .env \
  ./ ubuntu@$IP:~/edge-agent-bench/
scp -i $KEY .env ubuntu@$IP:~/edge-agent-bench/.env   # first time only
```

- Keep **one** directory on the instance. The experiment dies with LangSmith 401s if
  rsync creates a second copy of the repo without the `.env`.
- Verify credentials before a long run (prints `True`):
  `uv run python -c "from dotenv import load_dotenv; load_dotenv(override=True); from langsmith import Client; print(Client().has_dataset(dataset_name='<dataset>'))"`
- A stale `LANGSMITH_API_KEY` exported in the shell shadows the `.env` one and causes
  401 "Invalid token"; `load_dotenv(override=True)` or `env -u LANGSMITH_API_KEY` fixes it.

## Configure Ollama for big models

```bash
sudo mkdir -p /etc/systemd/system/ollama.service.d
printf '[Service]\nEnvironment="OLLAMA_NUM_PARALLEL=1"\n' | \
  sudo tee /etc/systemd/system/ollama.service.d/parallel.conf
sudo systemctl daemon-reload && sudo systemctl restart ollama
```

8 parallel slots at 32k context consume ~43 GB of KV cache with an 8B model; a
30B-class model will not fit on a 48 GB card without `OLLAMA_NUM_PARALLEL=1`.

## Run

```bash
cd ~/edge-agent-bench
nohup bash scripts/run_scaling_sweep.sh > sweep.log 2>&1 < /dev/null &
```

- The ssh session may hang after launching a nohup job even with full redirects;
  the launch succeeded — kill the terminal and reconnect.
- Python stdout is block-buffered under nohup: the log stays quiet until each
  experiment finishes. Watch progress in LangSmith instead (root runs appear live).
- Each experiment prints a stability report (incl. truncated-run counts) and writes
  JSON to `results/`.

## Stop paying

```bash
aws ec2 stop-instances --instance-ids $INSTANCE_ID
```

Copy `results/*.json` off first. A cron on the instance (see `user-data.yaml`) stops
it at 06:00 UTC as a safety net. A stopped instance still bills for its EBS volume.
