# AWS deployment (testing phase, manual)

Cheapest-fit deployment of `dragha_engine` (`genai_perf_server`) on AWS for extended
testing. This is **not production-ready**: single instance, manual deploys, no
app authentication. Read the cost and security sections before launching
anything.

## What this is

- **Runtime:** one EC2 GPU instance running the OpenAI-compatible server
  (`/v1/chat/completions`, `/health`, `/metrics`, `/dashboard`) on port 8000.
- **Weights:** official `Qwen/Qwen4-35B-A3B-FP8` safetensors in **S3** (source of
  truth), synced to the instance at first boot. Hugging Face download is only a
  first-run bootstrap if the bucket is empty — download once, sync back to S3.
- **Profile:** `DRAGHAENGINE_PROFILE=perf` — unmodified FP8+BF16 weights.
- **Region:** no affinity. Use the **cheapest region where the instance below is
  available**; keep S3, VPC, and EC2 in that one region.

## Why this instance

Official FP8 `perf` needs ~37–40 GiB GPU weights + KV cache on GPU, with the
PLE n-gram table (~19.1 GiB) in host RAM. The cheapest EC2 type that fits is:

| | |
|---|---|
| Instance | `g6e.xlarge` — 1× NVIDIA L40S, 48 GiB, `sm_89` |
| System RAM | 32 GiB (tight: PLE 19.1 GiB + OS + build — see mitigations) |
| Price reference | ~$1.86/hr On-Demand (us-east-1 list; confirm in selected region) |
| Upsize path | `g6e.2xlarge` (same GPU, 64 GiB RAM) if host RAM OOMs |

Rejected on cost: 8-GPU `p4de.24xlarge` / `p5.48xlarge` (~$27–55/hr for GPUs a
single-GPU server cannot use), 24 GiB cards (force quantized `low-vram`, change
what is being tested). B200/P6 is out of scope for this engine.

Honest caveats: L40S is `sm_89` (Ada kernels), not the `sm_120a` fast paths the
Colab G4 benchmarks used — expect correct-but-slower results. 48 GiB holds only
modest KV next to 40 GiB weights, so testing starts at `--max-model-len 131072`;
raise it only by measurement. Full 1M-token context needs a ≥80 GiB card.

## Step 0 — pick region + confirm quota (blocking)

```bash
# For each candidate region, check instance availability and price:
aws ec2 describe-instance-types --region <region> \
  --instance-types g6e.xlarge g6e.2xlarge \
  --query 'InstanceTypes[].{Type:InstanceType,GPU:GPuInfo.Gpus[].Name,Mem:MemoryInfo.SizeInMiB}'

aws ec2 describe-account-attributes --region <region> # quota is per-region
```

Select the cheapest region with `g6e.xlarge` available and On-Demand quota
approved. Record region + hourly price before spending anything. Set it once:

```bash
export AWS_REGION=<selected-region>
export MODEL_BUCKET=dragha_engine-models-$AWS_REGION
```

## Step 1 — S3 bucket for weights

```bash
aws s3api create-bucket --bucket "$MODEL_BUCKET" --region "$AWS_REGION" \
  --create-bucket-configuration LocationConstraint="$AWS_REGION"
aws s3api put-bucket-versioning --bucket "$MODEL_BUCKET" \
  --versioning-configuration Status=Enabled
aws s3api put-public-access-block --bucket "$MODEL_BUCKET" \
  --public-access-block-configuration BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
# First run only: download from HF and upload (subsequent boots are S3-only)
huggingface-cli download Qwen/Qwen4-35B-A3B-FP8 --local-dir ./Qwen4-35B-A3B-FP8
aws s3 sync ./Qwen4-35B-A3B-FP8 "s3://$MODEL_BUCKET/Qwen4-35B-A3B-FP8/"
aws s3 ls --recursive "s3://$MODEL_BUCKET/Qwen4-35B-A3B-FP8/" | head
```

Optional: build the NF4 PLE pack locally once
(`python3 scripts/convert_ple_nf4.py …`) and sync it alongside as
`Qwen4-35B-A3B-FP8-ple-nf4/` — use it if host RAM OOMs (10.7 GiB vs 19.1 GiB).

## Step 2 — IAM role (least privilege, no keys on disk)

```bash
aws iam create-role --role-name dragha_engine-ec2-${AWS_REGION} --assume-role-policy-document '{
  "Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}'
aws iam put-role-policy --role-name dragha_engine-ec2-${AWS_REGION} --policy-name dragha_engine-s3 --policy-document "{
  \"Version\":\"2012-10-17\",\"Statement\":[{\"Effect\":\"Allow\",\"Action\":[\"s3:ListBucket\",\"s3:GetObject\"],\"Resource\":[\"arn:aws:s3:::${MODEL_BUCKET}\",\"arn:aws:s3:::${MODEL_BUCKET}/*\"]}]}"
aws iam create-instance-profile --instance-profile-name dragha_engine-ec2-${AWS_REGION}
aws iam add-role-to-instance-profile --instance-profile-name dragha_engine-ec2-${AWS_REGION} --role-name dragha_engine-ec2-${AWS_REGION}
```

Grants read-only access to the model bucket only (plus CloudWatch Logs via the
agent/`awslogs` — attach `CloudWatchLogsFullAccess` only if you ship logs and
prefer the managed policy; otherwise scope `logs:CreateLogStream/PutLogEvents`
to the log group).

## Step 3 — instance + network

- **AMI:** Deep Learning AMI (Ubuntu, CUDA 12.8+/13.x driver preinstalled).
- **Type:** `g6e.xlarge` (or `g6e.2xlarge` per Step 0/RAM mitigation).
- **Storage:** gp3 EBS ≥500 GiB, encrypted (checkpoint ~40 GiB + Rust/CUDA build
  cache + logs). Instance store (if present) is scratch only.
- **IAM:** instance profile from Step 2. **IMDSv2 required** (hop limit 1).
- **Security group — the server has no authentication, so the SG is the auth
  boundary:**
  - `22/tcp` ← your `/32` only (or use SSM Session Manager and close 22 entirely).
  - `8000/tcp` ← your `/32` or VPN CIDR **only. Never `0.0.0.0/0`.**
- **Tags:** `Name=dragha_engine-test`, `Project=dragha_engine`, `Env=test` (makes the
  Budgets alert below attributable).

## Step 4 — build + validation gate (on the instance)

```bash
sudo apt-get update && sudo apt-get install -y git build-essential pkg-config
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh   # Rust 1.85+
git clone <repo> /opt/dragha_engine && cd /opt/dragha_engine
DRAGHAENGINE_CUDA_ARCHS=auto bash scripts/build_cuda_shims.sh      # L40S -> sm_89
cargo build --release --features cuda --example genai_perf_server
cargo test --release --features cuda --test qwen4_cuda_math -- --test-threads=1
cargo test --test qwen4_golden_parity --test qwen4_engine_coverage -- --test-threads=1
```

Sync weights from S3, then a reduced-context smoke run to validate fit on
48 GiB before handing it to systemd:

```bash
mkdir -p /opt/dragha_engine/models
aws s3 sync "s3://$MODEL_BUCKET/Qwen4-35B-A3B-FP8/" /opt/dragha_engine/models/Qwen4-35B-A3B-FP8/
cd /opt/dragha_engine
DRAGHAENGINE_PROFILE=perf DRAGHAENGINE_ENABLE_PREFIX_CACHE=1 \
  ./target/release/examples/genai_perf_server \
  --model-path /opt/dragha_engine/models/Qwen4-35B-A3B-FP8 \
  --load-format cuda --max-model-len 131072 --chunked-prefill \
  --max-num-batched-tokens 8192 --max-num-seqs 16 \
  --gpu-memory-utilization 0.90 --port 8000
```

Record baseline tok/s + TTFT from `/metrics` on this `sm_89` host — do not
compare directly against Colab G4 `sm_120a` numbers. If loading OOMs host RAM
on the PLE table: first try the NF4 pack (`DRAGHAENGINE_PLE_DTYPE=nf4` + path to
the `-ple-nf4` dir), then upsize to `g6e.2xlarge`.

## Step 5 — run as a service

Create a `systemd` unit at `/etc/systemd/system/genai_perf_server.service` pointing to
`./target/release/examples/genai_perf_server` with `DRAGHAENGINE_PROFILE=perf` and
`DRAGHAENGINE_CUDA_SHIM_DIR`, then enable it:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now genai_perf_server
sudo journalctl -u genai_perf_server -f
```

## Step 6 — verify

```bash
curl -s http://127.0.0.1:8000/health          # 503 while loading, then 200
curl -s http://127.0.0.1:8000/v1/models
curl -s http://127.0.0.1:8000/metrics | head -50
curl -sN http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model":"qwen4-v4-flash-rust",
  "messages":[{"role":"user","content":"Write a haiku about GPUs."}],
  "stream":true}'
```

## Step 7 — cost guardrails (do not skip)

- **AWS Budgets:** create a monthly budget alert at your testing cap (derive it
  from the confirmed hourly rate × expected hours; e.g. ~$1.86/hr ≈ $45/day
  running 24×7 — stop discipline matters more than the alert).
- **Stop when idle:** `aws ec2 stop-instances --instance-ids <id>` (stopped
  EBS still bills; `terminate` if the test is done). Never leave a GPU instance
  running unattended overnight without an alarm.
- No Savings Plans / Reserved Instances until production sizing is proven.

## Security notes

- **No app auth** in `genai_perf_server` — network allow-list only (Step 3).
  Before any wider exposure: put an authenticated proxy / ALB with auth in
  front, or add an API-key check. Production gate, not testing scope.
- S3: versioning + SSE + Block Public Access; EBS encrypted; IMDSv2 enforced;
  prompts/responses in logs are sensitive — keep CloudWatch retention ≤30 days
  for testing.
- Host: key-based SSH only, DLAMI patch cadence, pin driver/CUDA versions after
  the Step 4 validation in your runbook notes.

## Monitoring & maintenance

- `/health` polling (sustained 503 → alarm), `/metrics` (tok/s, TTFT, cache
  hit rate, VRAM, host load) shipped to CloudWatch/Prometheus; logs via
  journald → CloudWatch Logs Insights.
- Alarms: instance down, GPU memory saturation, EBS <15% free, spend > budget.
- Manual redeploy: `git pull` → rebuild shims only if arch changed → restart
  unit → Step 6 smoke test. Checkpoint change = new S3 prefix + unit env edit
  + restart.
- Kernel/precision changes stay gated by `scripts/quality_ab.py` and
  `scripts/perf_gate.py` before promotion.

## Rollback

Restart with overrides — no rebuild needed:

```bash
# BF16 KV (rollback FP8 KV) or low-vram quantized profile:
sudo systemctl edit genai_perf_server
#   [Service]
#   Environment=DRAGHAENGINE_KV_CACHE_DTYPE=bf16
sudo systemctl restart genai_perf_server
```

## Production exit criteria (out of scope for this runbook)

Authenticated front door (no open port 8000), ALB/ASG or ECS decision, CI/CD
from `master`, IaC (Terraform/CDK) capturing these manual steps, load/soak
test at target concurrency, ≥80 GiB GPU if 1M-token context is required.
