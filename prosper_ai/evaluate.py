"""Run or summarize the 12-case offline evaluation."""

import argparse
import asyncio
import json
from pathlib import Path
from statistics import mean
from uuid import uuid4

from .cases import TEST_CASES


def save_results(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def summarize(data):
    results = data["results"].values()
    scores = [
        record["evaluation"]["score"]
        for record in results
        if record["status"] == "scored"
    ]
    print(f"Scored cases: {len(scores)}/{len(TEST_CASES)}")
    if scores:
        print(f"Mean judge score: {mean(scores):.2f}/10")
    failures = [
        str(record["id"])
        for record in results
        if record.get("application_status") == "failed"
    ]
    if failures:
        print("Cases with failed graph execution: " + ", ".join(failures))


async def run_cases(args, path, data):
    from .judge import build_output_evaluator
    from .runtime import open_runtime
    from .schemas import ReflexionState

    cases = {case["id"]: case for case in TEST_CASES}
    async with open_runtime() as runtime:
        evaluate = build_output_evaluator(runtime.judge)
        for case_id in args.cases or cases:
            case = cases[case_id]
            key = str(case_id)
            record = data["results"].get(key, {})
            if record.get("status") == "scored":
                continue
            dependency = case.get("depends_on_test_id")
            if dependency and not data["results"].get(str(dependency), {}).get(
                "system_output"
            ):
                raise ValueError(f"Run case {dependency} before case {case_id}.")
            if (
                record
                and "system_output" not in record
                and not args.retry_application_errors
            ):
                raise ValueError(
                    f"Case {case_id} has no saved output. Inspect its record before retrying with --retry-application-errors."
                )

            record.update(id=case_id, category=case["category"], goal=case["goal"])
            data["results"][key] = record
            if "system_output" not in record:
                group = case.get("memory_group", f"case_{case_id}")
                try:
                    graph = runtime.workflow(
                        f"eval:{args.variant}:{data['run_id']}:{group}",
                        improved=args.variant == "improved",
                    )
                    result = await graph.ainvoke(
                        ReflexionState(goal=case["goal"]).model_dump(),
                        config={
                            "configurable": {"thread_id": uuid4().hex},
                            "recursion_limit": 50,
                        },
                    )
                    output = result.get("final_output")
                    if not isinstance(output, str) or not output.strip():
                        raise ValueError("No final response returned.")
                    record.update(
                        system_output=output,
                        status="output_saved",
                        application_status=result["status"],
                        memory_actions=result.get("memory_actions", []),
                        reflexion_log=result.get("reflexion_log", []),
                    )
                    record.pop("error", None)
                    save_results(path, data)
                except Exception as exc:
                    record.update(
                        status="application_error", error=f"{type(exc).__name__}: {exc}"
                    )
                    save_results(path, data)
                    print(
                        f"Case {case_id}: application_error. Details saved to {path}."
                    )
                    return 1

            reference = ""
            if dependency:
                reference = (
                    "Earlier user statement from the linked memory case:\n"
                    + cases[dependency]["goal"]
                )
            try:
                record["evaluation"] = await evaluate(
                    case["goal"], record["system_output"], reference
                )
                record["status"] = "scored"
                record.pop("error", None)
            except Exception as exc:
                record.update(
                    status="judge_error", error=f"{type(exc).__name__}: {exc}"
                )
                save_results(path, data)
                print(f"Case {case_id}: judge_error. The application output was saved.")
                return 1
            save_results(path, data)
            print(
                f"Case {case_id}: {record['evaluation']['score']}/10 (graph: {record['application_status']})"
            )
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("baseline", "improved"), required=True)
    parser.add_argument(
        "--cases", nargs="+", type=int, choices=[case["id"] for case in TEST_CASES]
    )
    parser.add_argument("--results-dir", type=Path, default=Path(".prosper/evaluation"))
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--retry-application-errors", action="store_true")
    args = parser.parse_args()
    path = args.results_dir / f"{args.variant}_results.json"
    data = (
        json.loads(path.read_text(encoding="utf-8"))
        if path.exists()
        else {
            "run_id": uuid4().hex,
            "results": {},
        }
    )
    exit_code = 0
    if not args.summary:
        try:
            exit_code = asyncio.run(run_cases(args, path, data))
        except ValueError as exc:
            parser.exit(1, f"{exc}\n")
    summarize(data)
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
