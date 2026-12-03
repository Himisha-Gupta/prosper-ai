"""Run Prosper AI with a text request and an optional receipt image."""

import argparse
import asyncio
from pathlib import Path
from uuid import uuid4

from .schemas import ReflexionState


async def run(args):
    from .runtime import open_runtime

    goal = args.goal
    if args.receipt:
        goal += "\nA receipt image was supplied through the CLI. Use the receipt perception tool."
    async with open_runtime() as runtime:
        graph = runtime.workflow(
            f"cli:{args.user}",
            improved=args.variant == "improved",
            receipt_path=str(args.receipt.resolve()) if args.receipt else None,
        )
        result = await graph.ainvoke(
            ReflexionState(goal=goal).model_dump(),
            config={"configurable": {"thread_id": uuid4().hex}, "recursion_limit": 50},
        )
    print(result["final_output"])
    if result["status"] != "completed":
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("goal")
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--user", default="local", help="Local memory identity")
    parser.add_argument(
        "--variant", choices=("baseline", "improved"), default="improved"
    )
    args = parser.parse_args()
    if args.receipt and not args.receipt.is_file():
        parser.error("--receipt must point to an existing image file")
    try:
        asyncio.run(run(args))
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
