# Docker Setup

Services defined in `docker-compose.yml`. All commands assume you are on the **host** in this directory unless noted otherwise.

## Services

| Service | Image | Mounts | Use case |
|---|---|---|---|
| `dev` | `Dockerfile` (CPU) | cadenza repo → `/app` | Lightweight CPU dev / unit tests |
| `test` | `Dockerfile` (CPU) | cadenza repo → `/app` | One-shot `pytest` run, exits after |
| `dev-gpu` | `Dockerfile.gpu` | cadenza repo → `/app` | GPU dev, cadenza only |
| `dev-gpu-sembench` | `Dockerfile.gpu` (az-cli pre-installed) | cadenza repo → `/app`, sembench repo → `/root/sembench`, named volume `sembench-conda` → `/root/miniconda3`, named volume `sembench-azure` → `/root/.azure` | GPU dev with SemBench benchmark repo + persistent miniconda env + persistent Azure login |

## `dev-gpu-sembench` — full SemBench + Cadenza workflow

This is the service used for running benchmarks (Movie, Ecomm, ...). Cadenza source is live-edited via bind mount; sembench source likewise; the conda env (`sembench`, ~10 GB) survives container recreation thanks to the named volume.

### One-time setup (first container ever)

Host directory layout expected by default:

```
/mnt/md0/jhha/
├── cadenza/      # cadenza repo (git clone https://github.com/postechdblab/CADENZA.git)
└── sembench/     # sembench repo (git clone https://github.com/rntlqvnf/SemBench-CADENZA.git)
```

Override the sembench path with `SEMBENCH_PATH=/other/path` if different.

```bash
# 1. Start the container (first run creates the sembench-conda and sembench-azure volumes).
cd /mnt/md0/jhha/cadenza/docker
docker compose up -d dev-gpu-sembench

# 2. Run the one-shot setup script inside the container.
#    It auto-bootstraps miniconda into /root/miniconda3 if missing, auto-accepts conda ToS,
#    and installs torch cu121 + lotus-ai + palimpzest + thalamusdb + docetl + cadenza editable
#    from /app. Takes ~10 min. Idempotent — safe to re-run.
docker exec -it cadenza-dev-gpu-sembench bash /root/sembench/scripts/setup_from_lock.sh

# 3. Azure login (az-cli is pre-installed in the image; token persisted in sembench-azure
#    named volume and survives container recreation).
docker exec -it cadenza-dev-gpu-sembench az login

# (optional) Verify
docker exec -it cadenza-dev-gpu-sembench bash -lc '
  source /root/miniconda3/etc/profile.d/conda.sh && conda activate sembench && \
  python -c "import cadenza, lotus, palimpzest; from tdb.data.relational import Database; print(\"OK\")"
'
```

### Daily use (after setup)

```bash
# Start container
cd /mnt/md0/jhha/cadenza/docker
docker compose up -d dev-gpu-sembench
docker exec -it cadenza-dev-gpu-sembench bash

# Inside the container — activate env immediately
source /root/miniconda3/etc/profile.d/conda.sh && conda activate sembench
cd /root/sembench/src
```

Stop / restart does **not** wipe the conda env — it lives on the `sembench-conda` named volume.

### Wiping the env (redo setup from scratch)

```bash
docker compose down dev-gpu-sembench
docker volume rm cadenza_sembench-conda    # prefix is compose project name, run `docker volume ls` to confirm
# Also wipe Azure login if you want a truly clean slate:
# docker volume rm cadenza_sembench-azure
docker compose up -d dev-gpu-sembench
# then re-run steps 2–3 above (setup_from_lock.sh will re-bootstrap miniconda)
```

### Running Azure-authenticated workloads

SemBench uses Azure OpenAI via `DefaultAzureCredential` (Azure CLI login). `az-cli` is baked into `Dockerfile.gpu`, and the `sembench-azure` named volume mounts `/root/.azure`, so one `az login` inside the container persists across container recreation. Only re-run `az login` when the Azure AD token actually expires.

## `dev-gpu` — cadenza only (no SemBench)

```bash
cd /mnt/md0/jhha/cadenza/docker
docker compose up -d dev-gpu
docker exec -it cadenza-dev-gpu bash
# cadenza is installed via the image's `uv pip install --system -e .`, no extra setup needed
```

## `dev` / `test` — CPU, unit tests

```bash
# Interactive shell
docker compose up -d dev
docker exec -it cadenza-dev bash

# One-shot pytest
docker compose run --rm test
```

## Notes for future agents

- **Cadenza editable install**: lives in two places in `dev-gpu-sembench` — the image layer (`uv pip --system`) for the base python, and the sembench conda env (`pip install -e /app` via `setup_from_lock.sh` step 4). When modifying cadenza code, both pick it up via bind mount — no reinstall needed.
- **Log location**: benchmark runs write metrics to `/root/sembench/files/{scenario}/metrics/runs/{date}_sf{sf}_{model}/` — persisted via sembench bind mount, safe across container recreation.
- **Ecomm data**: the 24 GB fashion dataset lives under `/root/sembench/files/ecomm/source_data/` (bind-mounted). Downloading once via `python /root/sembench/src/scenario/ecomm/download.py` (or letting the runner trigger setup) makes it available for every future container.
- **Disk caveat**: avoid writing bulk data to `/root/` or `/tmp/` unless you confirm free space with `df -h /`; the container writable layer is the host's root filesystem. Prefer `/app/` (cadenza bind mount) or `/root/sembench/files/` (sembench bind mount) for anything large.
