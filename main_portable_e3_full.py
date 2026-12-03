"""Direct Llama 3.2 E3 FULL server phases; no work on import."""

import argparse
import os
from pathlib import Path


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", required=True, choices=("llama32_3b",))
    p.add_argument("--e1", default="runs/llama32_3b/e1/run_002")
    p.add_argument("--e2", default="runs/llama32_3b/e2/run_006")
    p.add_argument("--output", default="runs/llama32_3b/e3/full/run_001")
    p.add_argument("--mode", required=True,
        choices=("all", "train", "evaluate", "arc-c", "paraphrase", "report"))
    return p


def _mark_blocked(state, name, error):
    from klrd_rs.io import write_json
    path = state["out"] / name / "blocked.json"
    status = "BLOCKED_API" if name == "paraphrase1024" else "BLOCKED"
    write_json(path, {"identity": state["identity"], "status": status,
        "error_type": type(error).__name__, "reason": str(error)})


def run(mode, state):
    from klrd_rs.portable import e3
    if mode == "train":
        return e3.train(state)
    if mode == "evaluate":
        return e3.evaluate(state)
    if mode == "arc-c":
        try:
            return e3.arc_c(state)
        except Exception as exc:
            _mark_blocked(state, "arc_c", exc)
            raise
    if mode == "paraphrase":
        try:
            return e3.paraphrase(state)
        except Exception as exc:
            _mark_blocked(state, "paraphrase1024", exc)
            raise
    if mode == "report":
        return e3.report(state)
    if mode == "all":
        e3.train(state)
        e3.evaluate(state)
        try:
            e3.arc_c(state)
        except Exception as exc:
            _mark_blocked(state, "arc_c", exc)
            print("E3 ARC-Challenge status: BLOCKED — " + str(exc), flush=True)
        if os.environ.get("KLRD_LLAMA_E3_ENABLE_PAID_PARAPHRASE") == "1":
            try:
                e3.paraphrase(state)
            except Exception as exc:
                _mark_blocked(state, "paraphrase1024", exc)
                print("E3 paraphrase status: BLOCKED — " + str(exc), flush=True)
        else:
            from klrd_rs.io import write_json
            write_json(state["out"] / "paraphrase1024" / "provenance" / "complete.json", {
                "identity": state["identity"], "status": "NOT_RUN",
                "reason": "Paid API requires KLRD_LLAMA_E3_ENABLE_PAID_PARAPHRASE=1"})
        return e3.report(state)
    raise ValueError("Unknown E3 phase")


def main(argv=None):
    args = parser().parse_args(argv)
    root = Path(__file__).resolve().parent
    from klrd_rs.portable.e3 import initialize
    state = initialize(root, args.e1, args.e2, args.output, args.mode)
    from filelock import FileLock, Timeout
    try:
        with FileLock(str(state["out"] / "run.lock"), timeout=0):
            result = run(args.mode, state)
    except Timeout:
        raise SystemExit("Another Llama E3 phase already owns this run; retry after it exits.") from None
    if isinstance(result, dict):
        print("E3 phase status: " + str(result.get("status", "COMPLETE")), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
