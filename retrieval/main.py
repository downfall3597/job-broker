"""Live entrypoint for the retrieval service: python -m retrieval.main

Runs on its own port (separate process from the Job Broker's own server
in broker.main) since the two are independent services sharing a repo,
not one application.
"""
from __future__ import annotations

import os

import uvicorn

from retrieval.api import create_app
from retrieval.retriever import FailureLogRetriever


def main() -> None:
    port = int(os.environ.get("RETRIEVAL_PORT", "8001"))
    retriever = FailureLogRetriever()
    app = create_app(retriever)
    uvicorn.run(app, host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()
