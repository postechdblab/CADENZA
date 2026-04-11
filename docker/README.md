# Docker Setup

Services defined in `docker-compose.yml`. All commands assume you are on the **host** in this directory unless noted otherwise.

## Services

| Service | Image | Mounts | Use case |
|---|---|---|---|
| `dev` | `Dockerfile` (CPU) | cadenza repo → `/app` | Lightweight CPU dev / unit tests |
| `test` | `Dockerfile` (CPU) | cadenza repo → `/app` | One-shot `pytest` run, exits after |
| `dev-gpu` | `Dockerfile.gpu` | cadenza repo → `/app` | GPU dev, cadenza only |
| `dev-gpu-sembench` | `Dockerfile.gpu` | cadenza repo → `/app`, sembench repo → `/root/sembench`, named volume `sembench-conda` → `/root/miniconda3` | GPU dev with SemBench benchmark repo + persistent miniconda env |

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
# 1. Start the container (first run creates the named volume sembench-conda)
cd /mnt/md0/jhha/cadenza/docker
docker compose up -d dev-gpu-sembench

# 2. Enter the container
docker exec -it cadenza-dev-gpu-sembench bash

# 3. Inside the container — install miniconda into /root/miniconda3 (persisted in named volume)
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh
bash /tmp/miniconda.sh -b -p /root/miniconda3
rm /tmp/miniconda.sh

# 4. Inside the container — install sembench conda env from lockfile
#    Installs: torch cu121, lotus-ai, palimpzest, thalamusdb, docetl, cadenza editable, ...
bash /root/sembench/scripts/setup_from_lock.sh

# 5. Verify
source /root/miniconda3/etc/profile.d/conda.sh
conda activate sembench
python -c "import cadenza, lotus, palimpzest; print('OK')"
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
docker compose up -d dev-gpu-sembench
# then re-run steps 2–5 above
```

### Running Azure-authenticated workloads

SemBench uses Azure OpenAI via `DefaultAzureCredential` (Azure CLI login). The existing compose does **not** mount `~/.azure`; if you get auth errors, either:

- Run `az login` inside the container (token will live in writable layer, lost on recreate), or
- Add `- ${HOME}/.azure:/root/.azure` to the `volumes:` list of `dev-gpu-sembench` to persist host Azure login.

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
