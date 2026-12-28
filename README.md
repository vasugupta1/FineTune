# FineTune

An end-to-end, polyglot **LLM Supervised Fine-Tuning (SFT) and Evaluation Pipeline** built for local GPU execution (**AMD ROCm** + **4-bit QLoRA**), orchestrated with **.NET Aspire**, **WolverineFx**, and **PostgreSQL**.

---

## Overview

Fine-tuning small language models (such as `google/gemma-4-E4B-it`, `gemma-2-2b-it`, `Phi-3.5`, `Qwen`, or `Llama`) repeatedly across experiments often suffers from three pain points:
1. **Prompt template drift across models:** Every model family expects different control tokens and Jinja2 `chat_template` structures (`<|turn>`, `<start_of_turn>`, `<|im_start|>`, `<|start_header_id|>`), forcing teams to duplicate dataset `.jsonl` files per model and risking mismatches between training and evaluation prompts.
2. **Lost jobs & GPU OOM collisions:** Running overlapping training or evaluation jobs on a single GPU crashes with VRAM exhaustion, while ad-hoc scripts lose state if a process crashes.
3. **Disconnected training and evaluation:** Manually kicking off evaluation scripts after a multi-hour fine-tune slows iteration and makes comparing runs error-prone.

**FineTune** solves this by storing **model-agnostic canonical datasets** in PostgreSQL, automatically resolving and snapshotting **model-specific chat templates** from Hugging Face Hub per job, executing QLoRA runs one at a time inside **isolated GPU subprocesses**, and handing completed adapters directly into an **automated evaluation pipeline** via Wolverine's PostgreSQL transactional outbox.

---

## Pipeline Architecture

```mermaid
flowchart LR
    Client["Client / CLI"]
    HF["Hugging Face Hub"]

    subgraph Aspire[".NET Aspire AppHost"]
        Orch["FineTune.Orchestrator (.NET 11 + WolverineFx)"]
        Migrator["FineTune.Migrator (Go + dbmate)"]
        PG[("PostgreSQL + pgAdmin 4")]
        Worker["FineTune.Worker (Python + ROCm QLoRA)"]
        Eval["FineTune.Evaluator (Test Split Scoring)"]
        Grafana["Grafana Container (Planned Metrics Dashboards)"]
    end

    Shared[("Shared Artifacts Volume")]

    Client -->|"POST /datasets, /templates, /jobs"| Orch
    Migrator -->|"Apply SQL migrations on startup"| PG
    Orch -->|"Fetch chat_template.jinja & tokenizer_config.json"| HF
    Orch -->|"Cache templates, store datasets & queue jobs"| PG
    Worker -->|"Poll queued jobs (FOR UPDATE SKIP LOCKED) & stream metrics"| PG
    Worker -->|"Save LoRA best-adapter"| Shared
    Worker -->|"Completion / failure webhook"| Orch
    Orch -->|"Wolverine transactional outbox trigger"| Eval
    Eval -->|"Load test split + stored template"| PG
    Eval -->|"Load trained LoRA adapter"| Shared
    Orch -.->|"Publish pipeline & queue telemetry"| Grafana
    Worker -.->|"Publish loss curves & ROCm GPU metrics"| Grafana
    Eval -.->|"Publish benchmark & accuracy scores"| Grafana
```

### How a Run Flows End-to-End

1. **Ingest Canonical Datasets (`/datasets`):**
   - Upload `train`, `validation`, and `test` splits once into PostgreSQL as canonical `messages` (`system`, `user`, `assistant`) alongside structured evaluation `metadata` (expected statuses, reason codes, archetypes) — with zero model-specific tokens baked into the data.
2. **Submit a Fine-Tune Job (`POST /jobs`):**
   - Pass a Hugging Face `baseModel`, `datasetId`, and hyperparameters (`epochs`, `learningRate`).
   - `FineTune.Orchestrator` checks `model_templates` in PostgreSQL; on a cache miss, it pulls `chat_template.jinja` and `tokenizer_config.json` directly from Hugging Face Hub, stores the template snapshot in PostgreSQL, and inserts a `'queued'` job linked to both `dataset_id` and `template_id`.
3. **Claim & Train in an Isolated ROCm Subprocess (`FineTune.Worker`):**
   - When the GPU is free, the Python worker atomically claims the oldest `'queued'` job from PostgreSQL using `FOR UPDATE SKIP LOCKED`.
   - A lightweight supervisor spawns an isolated child process (`multiprocessing` `spawn`) that imports PyTorch/ROCm, materializes the job's `train` and `validation` JSONL splits, attaches the stored `chat_template` from PostgreSQL to the tokenizer, and runs 4-bit `nf4` QLoRA fine-tuning (`TRL` `SFTTrainer` + `PEFT` + `bitsandbytes`).
   - Step-by-step `train_loss`, `eval_loss`, learning rate, and worker heartbeats stream back to PostgreSQL. When the child process exits, the OS reclaims **100% of ROCm GPU VRAM** before the next job begins.
4. **Orchestrated Evaluation Handoff (`WolverineFx` → `FineTune.Evaluator`):**
   - On exit, the worker notifies `FineTune.Orchestrator`, which uses Wolverine's PostgreSQL transactional outbox to transition the job to evaluation.
   - `FineTune.Evaluator` loads the saved LoRA adapter and evaluates it against the held-out `test` split in PostgreSQL using the **exact same `template_id`** used during training, guaranteeing zero train/eval prompt skew.

---

## Repository Structure

| Component | Stack | Responsibility |
| :--- | :--- | :--- |
| [`src/FineTune.Aspire`](src/FineTune.Aspire) | .NET 10 / Aspire 13.6 | Local distributed orchestrator starting PostgreSQL, **pgAdmin 4**, schema migrations, `FineTune.Orchestrator`, and Python workers with unified logging, tracing, and `HF_TOKEN` secret injection. |
| [`src/FineTune.Migrator`](src/FineTune.Migrator) | Go 1.24 / `dbmate` | Embedded SQL migration runner that waits for PostgreSQL readiness and applies versioned schema migrations before services start. |
| [`src/FineTune.Orchestrator`](src/FineTune.Orchestrator) | .NET 11 / `WolverineFx` 7.4 / `Npgsql` | HTTP control plane (`Wolverine.Http`) and durable workflow/outbox coordinator (`WolverineFx.Postgresql`), including Hugging Face Hub template resolution and caching. |
| [`src/FineTune.Worker`](src/FineTune.Worker) | Python 3.12 / `uv` / PyTorch ROCm 7.2 / `TRL` / `PEFT` / `bitsandbytes` | GPU worker that polls PostgreSQL for queued jobs, runs 4-bit QLoRA SFT in isolated subprocesses, persists step metrics, and writes trained LoRA adapters. |
| [`src/FineTune.Evaluator`](src/FineTune.Evaluator) | Python / Evaluation Harness | Automated post-training evaluation service scoring trained LoRA adapters against held-out test splits and structured ground-truth metadata. |

---

## PostgreSQL Data Model

| Table | Purpose |
| :--- | :--- |
| `datasets` | Versioned dataset registry (`name`, `version`, `description`). |
| `dataset_examples` | Split-partitioned (`train`, `validation`, `test`) canonical `messages` (`JSONB`) and evaluation ground-truth `metadata` (`JSONB`) with deterministic `ordinal` ordering. |
| `model_templates` | Cached Hugging Face (or custom override) Jinja2 `chat_template` strings, source commit revisions, and normalized `tokenizer_config` special tokens keyed by `base_model`. |
| `finetune_jobs` | Job state machine (`queued` → `running` → `ready_for_eval` → `evaluating` → `completed` / `failed`), foreign keys to `datasets` & `model_templates`, hyperparameters, latest metrics, adapter output path, and worker heartbeat timestamps. |
| `finetune_job_metrics` | Append-only time-series log of `(job_id, step, epoch, train_loss, eval_loss, learning_rate)` for full loss curves. |
| `wolverine.*` | Wolverine durable message queues and PostgreSQL transactional outbox/inbox tables. |

---

## Getting Started

### Prerequisites

- **.NET SDK** (`.NET 10` + `.NET 11` preview) and **.NET Aspire** workload/CLI
- **Go** `1.24+` (for `FineTune.Migrator`)
- **Python** `3.10–3.12` and **[uv](https://docs.astral.sh/uv/)** (configured with the `pytorch-rocm` 7.2 wheel index in [`pyproject.toml`](pyproject.toml))
- **Docker** or **Podman** (for PostgreSQL and pgAdmin 4 containers managed by Aspire)
- **Hugging Face Access Token (`HF_TOKEN`)** with read access (and accepted license terms on Hugging Face for gated models such as `google/gemma-4-E4B-it`)

### 1. Configure `HF_TOKEN`

Export `HF_TOKEN` in your shell/session environment so `.NET Aspire` automatically injects it as a masked secret (`HFSettings__Token` in `FineTune.Orchestrator` and `HF_TOKEN` in `FineTune.Worker`):

```bash
export HF_TOKEN="hf_your_token_here"
```

### 2. Install Python Dependencies

```bash
uv sync
```

### 3. Run the Stack with .NET Aspire

```bash
dotnet run --project src/FineTune.Aspire/FineTune.Aspire.AppHost/FineTune.Aspire.AppHost.csproj
```

Once running, the **Aspire Dashboard** provides:
- Live container & process logs for `postgres`, `migrator`, `orchestrator`, and workers
- A pre-connected **`postgres-pgadmin`** (**pgAdmin 4**) web UI to inspect `finetune` tables and `wolverine` queues
- Distributed OpenTelemetry traces across API endpoints and Wolverine pipeline handlers

---

## Future Iterations

- **Centralized Grafana Metrics Container (in `.NET Aspire`):**
  - Spin up a managed **Grafana** observability stack inside `FineTune.Aspire` where all services publish live metrics (via OpenTelemetry / Prometheus / PostgreSQL data sources).
  - Track side-by-side fine-tuning curves (`train_loss`, `eval_loss`, learning rate schedules, tokens/sec), AMD ROCm GPU VRAM & compute utilization, Wolverine queue throughput/latencies, and `FineTune.Evaluator` benchmark accuracy comparisons across models and runs.
