# Deployment modes

How gBench runs today (the CLI and Web UI) and the deployment modes on the roadmap.

[Back to the README](../README.md)

## Deployment modes

### CLI mode (local workstation)
Run directly from terminal for local development or remote endpoint testing.

### Container mode (Docker): client-only CLI image
[deploy/Dockerfile.cli](../deploy/Dockerfile.cli) packages a lightweight, CPU-buildable gBench CLI
image for `--remote-endpoint` workflows (no bundled vLLM, PyTorch, or CUDA stack). The
Dockerfiles under `docker/` and `gbench/docker/` remain separate per-suite sandboxes and the
quality pillar's `gbench-quality` image.

Build the core CLI image (or opt into `[evals]`):

```bash
docker build -f deploy/Dockerfile.cli -t gbench:cli .

# Optional: include extra eval-suite dependencies
docker build -f deploy/Dockerfile.cli \
  --build-arg EXTRAS=evals \
  -t gbench:cli-evals .
```

Run against a remote OpenAI-compatible endpoint:

```bash
docker run --rm -v ./results:/results \
  -e OPENAI_API_KEY \
  gbench:cli \
  --models google/gemma-4-E4B-it \
  --remote-endpoint http://host.docker.internal:8000/v1 \
  --evals mmlu \
  --max-output-tokens 1024 \
  --results-dir /results
```

Notes:
- **Local GPU serving** (running vLLM inside the CLI container) is not bundled; install gBench on
  the host (see [Installation](installation.md)) or point `--remote-endpoint` at a host/remote
  vLLM server.
- **Containerized evals and the quality pillar** spawn sibling containers via Docker-out-of-Docker
  (DooD) and require mounting `/var/run/docker.sock` plus identity-mounting host workdirs; run
  those directly on the Docker host unless your container has daemon access.

### Kubernetes mode (`BenchmarkJob` CRD): roadmap, not implemented
> **Not shipped.** There is no `gbench.io/v1` controller in this repository and no CRD is
> installed by any manifest here. The schema below is a design sketch for a future
> operator; applying it today does nothing. Use the CLI.

Intended shape:

```yaml
apiVersion: gbench.io/v1
kind: BenchmarkJob
spec:
  models: ["google/gemma-4-E4B-it"]
  remoteEndpoint: "http://vllm-service.default.svc.cluster.local:8000/v1"
  evaluations: ["gpqa", "mmlu"]
  goldenOnly: true
  output:
    type: gcs
    bucket: gs://gbench-results
```

### Web dashboard and Cloud Run deployment
`gbench-web` ships with the `[web]` optional extra (`pip install -e ".[web]"`) for local loopback use (`gbench-web --results-dir ./results`), and [deploy/Dockerfile](../deploy/Dockerfile) packages it for Cloud Run deployment using either built-in hosted token mode (`GBENCH_WEB_AUTH_TOKEN` + `GBENCH_WEB_ALLOWED_HOSTS`) or an external authentication plugin (`GBENCH_WEB_PLUGIN`). See [gBench Web UI](web-ui.md) and [Deploying on Cloud Run](cloud-run.md).
