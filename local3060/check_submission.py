"""Validate generated result files against the official input IDs and schema."""
from __future__ import annotations

import argparse
import copy
import math

from .common import ROOT, project_path, read_json, sha256, validate_target, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--sample-compat", action="store_true", help="Allow only the three known official debug IDs")
    parser.add_argument("--require-performance-complete", action="store_true")
    args = parser.parse_args()
    from jsonschema import Draft202012Validator
    from participant.run_inference import read_jsonl
    from .evaluate import unique_rows

    inputs, results = project_path(args.inputs), project_path(args.results)
    samples = read_jsonl(inputs)
    predictions = unique_rows(results / "submission.jsonl")
    expected_ids = [sample["id"] for sample in samples]
    schema = read_json(ROOT / "participant/templates/submission_schema.json")
    normal = Draft202012Validator(schema)
    relaxed_schema = copy.deepcopy(schema)
    relaxed_schema["properties"]["id"].pop("pattern")
    relaxed = Draft202012Validator(relaxed_schema)
    debug_ids = {"test1_000001_t5", "test1_000001_t7", "test1_000002_t5"}
    errors, warnings = [], []
    if set(expected_ids) != predictions.keys():
        errors.append("Prediction IDs differ from input IDs")
    if expected_ids != list(predictions):
        errors.append("Prediction order differs from input order")
    for identifier, row in predictions.items():
        validator = normal
        if args.sample_compat and identifier in debug_ids:
            validator = relaxed
            warnings.append(f"Known debug ID/schema mismatch: {identifier}")
        for error in validator.iter_errors(row):
            errors.append(f"{identifier}: {error.message}")
        try:
            validate_target({name: value for name, value in row.items() if name != "id"})
        except (ValueError, KeyError, TypeError) as error:
            errors.append(f"{identifier}: {error}")
    report = read_json(results / "performance_report.json")
    rounds = min(100, len(samples))
    if report.get("samples") != len(samples):
        errors.append("Performance sample count does not match the input")
    if report.get("required_rounds") != 100 or report.get("rounds") != rounds:
        errors.append("Performance rounds must use the official first-100 convention")
    if report.get("complete") is not (len(samples) >= 100):
        errors.append("Incorrect performance complete flag")
    if args.require_performance_complete and report.get("complete") is not True:
        errors.append("Performance measurement has fewer than 100 samples")
    if report.get("test_file_sha256") != sha256(inputs):
        errors.append("Performance input hash mismatch")
    if report.get("submission_sha256") != sha256(results / "submission.jsonl"):
        errors.append("Performance submission hash mismatch")
    latency_values = report.get("latencies_ms")
    if not isinstance(latency_values, list) or len(latency_values) != rounds:
        errors.append("Incomplete per-sample latencies")
    elif not all(isinstance(value, (int, float)) and math.isfinite(value) and value >= 0 for value in latency_values):
        errors.append("Invalid latency values")
    failure_ids = report.get("parse_failure_ids", [])
    if report.get("parse_failure_count") != len(failure_ids) or not set(failure_ids) <= set(expected_ids):
        errors.append("Invalid parse failure summary")
    if report.get("parse_failure_count", 0):
        errors.append("One or more generated responses failed JSON parsing")
    label = report.get("hardware_label", "")
    if not isinstance(label, str) or not label.strip() or "fill-in" in label:
        errors.append("Fill in the actual hardware label")
    summary = {"passed": not errors, "samples": len(samples), "errors": errors, "warnings": warnings}
    write_json(results / "submission_check.json", summary)
    for warning in warnings:
        print(f"WARNING {warning}")
    if errors:
        for error in errors:
            print(f"ERROR {error}")
        raise SystemExit(1)
    print(f"RESULT_STRUCTURE_OK ({len(samples)} samples)")


if __name__ == "__main__":
    main()
