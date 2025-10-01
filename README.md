# Decision Service (Nx4 ML Inference API)

The goal of this project is to select the node to deloy task, and can be applied to Kubernetes. The repo implement the idea of [this work](https://arxiv.org/abs/2506.04456).

It wraps a PyTorch model into a REST API using **FastAPI** and **Uvicorn**.  
The model takes **N×4 node features** as input (N = number of candidate nodes, 4 = features per node) and returns the **candidate nodes** to scale, plus node scores.

---

## Features

- `POST /predict` → Given a list of nodes, returns the chosen node and scores.
- `GET /healthz` → Liveness check.
- `GET /ready` → Readiness check (verifies the model is loaded).
- Supports both:
  - full model files saved with `torch.save(model, path)`
  - weights-only `state_dict` files saved with `torch.save(model.state_dict(), path)`

---

## Project Structure

```
decision-service/
  app/
    main.py        # FastAPI entrypoint
    inference.py   # model loading, preprocessing, postprocessing
    schemas.py     # request/response schemas
  models/
    model.pt       # your PyTorch model (full or state_dict)
  requirements.txt
  Dockerfile
  README.md
```

---

## Run Locally

```bash
# 1) Install dependencies
pip install -r requirements.txt

# 2) Start the API server
export MODEL_PATH=models/model.ts
python -m uvicorn app.main:app --host 0.0.0.0 --port 8080 --reload
```

Health check:

```bash
curl http://127.0.0.1:8080/healthz
```

Prediction:

```bash
curl -X POST http://127.0.0.1:8080/predict   -H "Content-Type: application/json"   -d '{
    "nodes": [
      {"cpu": 2, "mem": 4096, "bw": 100, "latency": 5},
      {"cpu": 4, "mem": 8192, "bw": 80, "latency": 7},
      {"cpu": 1, "mem": 2048, "bw": 150, "latency": 3}
    ]
  }'
```

Example response:

```json
{
  "chosen_index": 1,
  "chosen_node": { "cpu": 4.0, "mem": 8192.0, "bw": 80.0, "latency": 7.0 },
  "scores": [0.12, 0.75, 0.13]
}
```

---

## Run with Docker

```bash
# Build the image
docker build -t decision-svc:local .

# Run the container
docker run --rm -p 8080:8080   -e MODEL_PATH=/app/models/model.pt   decision-svc:local
```

Mount a local model file:

```bash
docker run --rm -p 8080:8080   -e MODEL_PATH=/app/models/model.pt   -v /ABSOLUTE/PATH/your_model.pt:/app/models/model.pt   decision-svc:local
```

---


## Next Steps

- Add request logging and inference latency metrics (Prometheus).
- Add `/version` endpoint with model metadata (hash/training date).
- Add CI/CD (GitHub Actions) to build & push Docker image.
- Deploy on Kubernetes with health probes and autoscaling.
