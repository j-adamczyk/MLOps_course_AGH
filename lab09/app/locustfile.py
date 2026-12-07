"""Load test for the search API.

Run with the web UI: `locust -f app/locustfile.py --host http://<alb-dns-name>`, or headless:
`locust -f app/locustfile.py --host http://<alb-dns-name> --headless -u 20 -r 1 -t 10m`.
"""

import random

from locust import HttpUser, between, task

QUERIES = [
    "speculative decoding for faster LLM inference",
    "small language models on mobile devices",
    "evaluating retrieval augmented generation",
    "quantization of large language models to 4 bits",
    "data drift detection in production",
    "mixture of experts routing",
    "reinforcement learning from human feedback",
    "graph neural networks for molecules",
    "vision language models for document understanding",
    "hallucination detection",
    "federated learning with differential privacy",
    "time series forecasting with transformers",
]
CATEGORIES = [None, None, "cs.CL", "cs.LG", "cs.AI"]


class SearchUser(HttpUser):
    # each simulated user waits 0.5-1.5 s between requests, like a person typing queries
    wait_time = between(0.5, 1.5)

    @task
    def search(self) -> None:
        params = {"q": random.choice(QUERIES), "k": 5}
        category = random.choice(CATEGORIES)
        if category:
            params["category"] = category
        # one name for all queries, so Locust reports them as a single endpoint
        self.client.get("/search", params=params, name="/search")
