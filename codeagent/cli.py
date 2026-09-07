#!/usr/bin/env python3
"""
CLI entry point for CodeAgent.

Usage:
    python -m codeagent.cli --reindex   # force rebuild vector index
    python -m codeagent.cli "your question here"
"""

from __future__ import annotations

import argparse
import json
import sys

from codeagent.config import get_settings
from codeagent.graph.build_graph import run_query
from codeagent.rag.vectorstore import VectorStore


def main() -> None:
    parser = argparse.ArgumentParser(description="CodeAgent CLI")
    parser.add_argument("question", nargs="?", help="Question to ask about FounderOS")
    parser.add_argument("--reindex", action="store_true", help="Force rebuild of the vector index")
    args = parser.parse_args()

    settings = get_settings()
    vs = VectorStore(settings)

    if args.reindex:
        count = vs.reindex()
        print(f"Reindexed {count} document chunks into {settings.chroma_path}")
        if not args.question:
            return

    if not args.question:
        parser.print_help()
        sys.exit(1)

    result = run_query(args.question, settings=settings, vectorstore=vs)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
