# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
#
# Copied from TestOpsHarness/utils/predictions.py at 02b68ca.

from __future__ import annotations

import ast
import json
import re
from datetime import datetime, timedelta, timezone
from typing import Any


OPENRCA_PREDICTION_FIELDS = [
    "root cause occurrence datetime",
    "root cause component",
    "root cause reason",
]
PLACEHOLDER_VALUES = {
    "YYYY-MM-DD HH:MM:SS",
    "component_name",
    "most_likely_component_name",
    "most_likely_canonical_component_name",
    "most_likely_component_or_node_or_pod",
    "second_candidate_if_supported",
    "third_candidate_if_supported",
    "fourth_candidate_if_supported",
    "fifth_candidate_if_supported",
    "reason",
    "fault type phrase",
    "one_reason_from_the_list",
    "cpu|delay|disk|loss|mem|socket",
}
MAX_ROOT_CAUSE_CANDIDATES = 5
OPENRCA_FIELD_ALIASES = {
    "root cause occurrence datetime": (
        "root cause occurrence datetime",
        "root cause datetime",
        "root cause time",
        "root_cause_occurrence_datetime",
        "root_cause_datetime",
        "root_cause_time",
        "datetime",
        "time",
    ),
    "root cause component": (
        "root cause component",
        "root_cause_component",
        "component",
        "root component",
        "cause component",
        "location",
    ),
    "root cause reason": (
        "root cause reason",
        "root_cause_reason",
        "reason",
        "fault type",
        "cause reason",
        "anomaly type",
    ),
}

AIOPS_LOCATION_ALIASES = (
    "location",
    "root cause location",
    "root_cause_location",
    "root cause component",
    "root_cause_component",
    "component",
    "instance",
    "service",
    "node",
    "pod",
)
AIOPS_ANOMALY_TYPE_ALIASES = (
    "anomaly type",
    "anomaly_type",
    "fault type",
    "fault_type",
    "root cause reason",
    "root_cause_reason",
    "reason",
    "failure type",
    "failure_type",
)
UTC8 = timezone(timedelta(hours=8))
RCAEval_COMPONENT_ALIASES = (
    "component",
    "root cause component",
    "root_cause_component",
    "root component",
    "cause component",
    "service",
    "service name",
    "location",
    "root cause location",
    "root_cause_location",
)
RCAEval_REASON_ALIASES = (
    "reason",
    "root cause reason",
    "root_cause_reason",
    "fault type",
    "fault_type",
    "anomaly type",
    "anomaly_type",
    "cause reason",
    "failure type",
    "failure_type",
)
RCAEval_TIME_ALIASES = (
    "fault_time_readable",
    "fault time readable",
    "fault readable time",
    "fault_time",
    "fault time",
    "root cause occurrence datetime",
    "root cause datetime",
    "root cause time",
    "datetime",
    "time",
    "timestamp",
)
RCAEval_REASON_LABELS = ("cpu", "delay", "disk", "loss", "mem", "socket")
RCABench_COMPONENT_ALIASES = (
    "component",
    "components",
    "root cause component",
    "root_cause_component",
    "root components",
    "root_components",
    "service",
    "services",
    "root cause service",
    "root_cause_service",
    "location",
    "locations",
    "root cause location",
    "root_cause_location",
)
RCABench_ROOT_CAUSE_ALIASES = (
    "root cause",
    "root_cause",
    "root causes",
    "root_causes",
    "root_cause_components",
)
RCABench_REASON_ALIASES = (
    "reason",
    "root cause reason",
    "root_cause_reason",
    "fault type",
    "fault_type",
    "fault",
    "anomaly type",
    "anomaly_type",
    "cause reason",
    "failure type",
    "failure_type",
)
RCABench_REASON_LABELS = (
    "container-kill",
    "cpu-stress",
    "dns",
    "exception",
    "latency",
    "memory-stress",
    "mysql-latency",
    "network-bandwidth",
    "network-corrupt",
    "network-delay",
    "network-loss",
    "network-partition",
    "pod-failure",
    "pod-kill",
    "request-abort",
    "request-delay",
    "request-replace-method",
    "request-replace-path",
    "response-abort",
    "response-delay",
    "response-patch-body",
    "response-replace-body",
    "response-replace-code",
    "return",
    "time",
)


def normalized_key(key: str) -> str:
    key = re.sub(r"[*_`]+", " ", str(key))
    key = key.replace("-", " ")
    key = re.sub(r"\s+", " ", key)
    return key.strip().lower()


def is_placeholder_value(value: Any) -> bool:
    text = str(value or "").strip()
    if not text:
        return False
    placeholders = {normalized_key(item) for item in PLACEHOLDER_VALUES}
    return text in PLACEHOLDER_VALUES or normalized_key(text) in placeholders


def clean_prediction_text(value: Any) -> str:
    text = str(value or "").strip()
    return "" if is_placeholder_value(text) else text


def mapping_get(mapping: dict[str, Any], aliases: tuple[str, ...]) -> str:
    normalized = {normalized_key(key): value for key, value in mapping.items()}
    for alias in aliases:
        value = normalized.get(normalized_key(alias))
        if value is not None:
            return str(value or "")
    return ""


def mapping_get_raw(mapping: dict[str, Any], aliases: tuple[str, ...]) -> Any:
    normalized = {normalized_key(key): value for key, value in mapping.items()}
    for alias in aliases:
        key = normalized_key(alias)
        if key in normalized:
            return normalized[key]
    return None


def root_cause_mappings(parsed: dict[str, Any]) -> list[dict[str, Any]]:
    raw = mapping_get_raw(parsed, ("root causes", "root_causes"))
    if raw is None:
        raw = mapping_get_raw(parsed, ("root cause", "root_cause"))

    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, dict)]
    if isinstance(raw, dict):
        if any(str(key).isdigit() for key in raw):
            return numbered_mapping_values(raw)
        return [raw]
    return []


def numbered_mapping_values(parsed: dict[str, Any]) -> list[dict[str, Any]]:
    def sort_key(value: Any) -> tuple[int, Any]:
        text = str(value)
        return (0, int(text)) if text.isdigit() else (1, text)

    return [
        value
        for key, value in sorted(parsed.items(), key=lambda item: sort_key(item[0]))
        if str(key).isdigit() and isinstance(value, dict)
    ]


def numbered_values(parsed: dict[str, Any]) -> list[Any]:
    def sort_key(value: Any) -> tuple[int, Any]:
        text = str(value)
        return (0, int(text)) if text.isdigit() else (1, text)

    return [
        value
        for key, value in sorted(parsed.items(), key=lambda item: sort_key(item[0]))
        if str(key).isdigit()
    ]


def standard_root_from_fields(
    *,
    time_value: Any = "",
    component: Any = "",
    reason: Any = "",
) -> dict[str, Any]:
    return {
        "root cause occurrence datetime": time_value or "",
        "root cause component": component or "",
        "root cause reason": reason or "",
    }


def numbered_standard_roots(roots: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        str(index): root
        for index, root in enumerate(roots[:MAX_ROOT_CAUSE_CANDIDATES], 1)
    }


def normalize_openrca_root_mapping(root_cause: dict[str, Any]) -> dict[str, str]:
    return {
        field: clean_prediction_text(mapping_get(root_cause, OPENRCA_FIELD_ALIASES[field]))
        for field in OPENRCA_PREDICTION_FIELDS
    }


def extract_balanced_object(text: str, start_index: int) -> str | None:
    depth = 0
    quote: str | None = None
    escape = False

    for index in range(start_index, len(text)):
        char = text[index]
        if escape:
            escape = False
            continue
        if char == "\\":
            escape = True
            continue
        if quote:
            if char == quote:
                quote = None
            continue
        if char in {"'", '"'}:
            quote = char
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start_index : index + 1]
    return None


def parse_candidate(candidate: str) -> dict[str, Any]:
    if not candidate:
        return {}
    cleaned = candidate.strip()
    if cleaned.startswith("json"):
        cleaned = cleaned[4:].strip()
    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(cleaned)
        except Exception:
            continue
        if isinstance(parsed, dict):
            return parsed
    return {}


def iter_mapping_candidates(text: str) -> list[dict[str, Any]]:
    candidates = []
    if "```" in text:
        parts = text.split("```")
        candidates.extend(part.strip() for part in parts if "{" in part)

    for start in [index for index, char in enumerate(text) if char == "{"]:
        block = extract_balanced_object(text, start)
        if block:
            candidates.append(block)

    return [
        parsed
        for candidate in reversed(candidates)
        if (parsed := parse_candidate(candidate))
    ]


def normalize_openrca_prediction_mapping(parsed: dict[str, Any]) -> dict[str, Any]:
    if isinstance(parsed.get("diagnosis_conclusion"), dict):
        parsed = parsed["diagnosis_conclusion"]
    elif isinstance(parsed.get("root_cause"), dict):
        parsed = parsed["root_cause"]

    root_causes = root_cause_mappings(parsed)
    if root_causes:
        return {
            str(index): normalize_openrca_root_mapping(root_cause)
            for index, root_cause in enumerate(
                root_causes[:MAX_ROOT_CAUSE_CANDIDATES], 1
            )
        }

    if any(mapping_get(parsed, aliases) for aliases in OPENRCA_FIELD_ALIASES.values()):
        parsed = {"1": parsed}

    prediction: dict[str, Any] = {}
    for key, value in parsed.items():
        if not isinstance(value, dict):
            continue
        prediction[str(key)] = normalize_openrca_root_mapping(value)
    return prediction


def openrca_meaningful_value_count(prediction: dict[str, Any]) -> int:
    return sum(
        bool(str(value).strip()) and not is_placeholder_value(value)
        for fields in prediction.values()
        if isinstance(fields, dict)
        for value in fields.values()
    )


def openrca_prediction_score(
    parsed: dict[str, Any],
    prediction: dict[str, Any],
) -> tuple[int, int, int]:
    candidate = parsed.get("diagnosis_conclusion", parsed)
    if isinstance(candidate, dict) and isinstance(candidate.get("root_cause"), dict):
        candidate = candidate["root_cause"]
    has_numbered_entries = any(
        str(key).isdigit() and isinstance(value, dict)
        for key, value in getattr(candidate, "items", lambda: [])()
    )
    has_root_cause_entries = bool(
        isinstance(candidate, dict) and root_cause_mappings(candidate)
    )
    has_direct_root_cause_fields = isinstance(candidate, dict) and any(
        mapping_get(candidate, aliases) for aliases in OPENRCA_FIELD_ALIASES.values()
    )
    root_cause_shape = int(
        has_numbered_entries
        or has_root_cause_entries
        or has_direct_root_cause_fields
    )
    return (
        root_cause_shape,
        openrca_meaningful_value_count(prediction),
        len(prediction),
    )


def is_openrca_placeholder_prediction(prediction: dict[str, Any]) -> bool:
    values = [
        value
        for fields in prediction.values()
        if isinstance(fields, dict)
        for value in fields.values()
    ]
    return bool(values) and all(
        not str(value).strip() or is_placeholder_value(value)
        for value in values
    )


def is_openrca_prediction_meaningful(raw_prediction: str) -> bool:
    parsed = parse_candidate(raw_prediction)
    if not parsed:
        return False

    prediction = normalize_openrca_prediction_mapping(parsed)
    return bool(
        prediction
        and openrca_meaningful_value_count(prediction)
        and not is_openrca_placeholder_prediction(prediction)
    )


def extract_openrca_report_prediction(raw_output: str) -> dict[str, Any]:
    fields = {
        "root cause occurrence datetime": [
            r"\**\s*Root Cause Time\s*\**\s*:\s*(.+)",
            r"\**\s*Root Cause Occurrence Datetime\s*\**\s*:\s*(.+)",
            r"\**\s*Root Cause Datetime\s*\**\s*:\s*(.+)",
        ],
        "root cause component": [
            r"\**\s*Root Cause Component\s*\**\s*:\s*(.+)",
            r"\**\s*Root Cause Entity\s*\**\s*:\s*(.+)",
            r"\**\s*Component\s*\**\s*:\s*(.+)",
        ],
        "root cause reason": [
            r"\**\s*Root Cause Reason\s*\**\s*:\s*(.+)",
            r"\**\s*Root Cause Type\s*\**\s*:\s*(.+)",
            r"\**\s*Fault Type\s*\**\s*:\s*(.+)",
            r"\**\s*Reason\s*\**\s*:\s*(.+)",
        ],
    }

    extracted: dict[str, str] = {}
    for field, patterns in fields.items():
        for pattern in patterns:
            match = re.search(pattern, raw_output, flags=re.IGNORECASE)
            if match:
                value = match.group(1).strip()
                value = re.split(r"\n|\r", value, maxsplit=1)[0].strip()
                value = re.sub(r"^[*`\s]+|[*`\s]+$", "", value)
                extracted[field] = value
                break

    if not any(extracted.values()):
        return {}
    return {"1": {field: extracted.get(field, "") for field in OPENRCA_PREDICTION_FIELDS}}


def normalize_openrca_prediction(raw_output: str) -> str:
    best_prediction: dict[str, Any] = {}
    best_score = (0, 0, 0)
    for parsed in iter_mapping_candidates(raw_output):
        prediction = normalize_openrca_prediction_mapping(parsed)
        if (
            not prediction
            or not openrca_meaningful_value_count(prediction)
            or is_openrca_placeholder_prediction(prediction)
        ):
            continue

        score = openrca_prediction_score(parsed, prediction)
        if score > best_score:
            best_prediction = prediction
            best_score = score

    if not best_prediction:
        best_prediction = extract_openrca_report_prediction(raw_output)

    if (
        best_prediction
        and openrca_meaningful_value_count(best_prediction)
        and not is_openrca_placeholder_prediction(best_prediction)
    ):
        return json.dumps(best_prediction, ensure_ascii=False)
    return ""


def normalize_reasoning_trace(value: Any) -> list[dict[str, str]]:
    if isinstance(value, str):
        text = value.strip()
        return [{"action": "analysis", "observation": text}] if text else []
    if not isinstance(value, list):
        return []

    trace = []
    for item in value:
        if isinstance(item, dict):
            trace.append(
                {
                    "action": str(item.get("action", "")),
                    "observation": str(item.get("observation", "")),
                }
            )
        elif str(item).strip():
            trace.append({"action": "analysis", "observation": str(item)})
    return trace


def normalize_root_cause_entries(value: Any, parsed: dict[str, Any]) -> list[dict[str, str]]:
    locations: list[str] = []
    if isinstance(value, list):
        for item in value:
            if isinstance(item, dict):
                location = clean_prediction_text(mapping_get(item, AIOPS_LOCATION_ALIASES))
                if location:
                    locations.append(location)
            elif str(item).strip():
                locations.append(clean_prediction_text(item))
    elif isinstance(value, dict):
        if any(str(key).isdigit() for key in value):
            for item in numbered_values(value):
                if isinstance(item, dict):
                    location = clean_prediction_text(mapping_get(item, AIOPS_LOCATION_ALIASES))
                    if location:
                        locations.append(location)
                elif str(item).strip():
                    locations.append(clean_prediction_text(item))
        else:
            location = clean_prediction_text(mapping_get(value, AIOPS_LOCATION_ALIASES))
            if location:
                locations.append(location)
    elif isinstance(value, str) and value.strip():
        locations.append(clean_prediction_text(value))

    if not locations:
        direct_location = clean_prediction_text(mapping_get(parsed, AIOPS_LOCATION_ALIASES))
        if direct_location:
            locations.append(direct_location)

    deduped = []
    seen = set()
    for location in locations:
        cleaned = str(location).strip().lower()
        if cleaned and cleaned not in seen and not is_placeholder_value(cleaned):
            seen.add(cleaned)
            deduped.append({"location": cleaned})
    return deduped


def aiops2025_candidate_mappings(parsed: dict[str, Any]) -> list[dict[str, Any]]:
    candidate = parsed
    if isinstance(candidate.get("diagnosis_conclusion"), dict):
        candidate = candidate["diagnosis_conclusion"]

    root_causes = root_cause_mappings(candidate)
    if root_causes:
        return root_causes[:MAX_ROOT_CAUSE_CANDIDATES]

    numbered = numbered_mapping_values(candidate)
    if numbered:
        return numbered[:MAX_ROOT_CAUSE_CANDIDATES]

    return [candidate]


def normalize_aiops2025_candidate_mapping(
    candidate: dict[str, Any],
    fallback: dict[str, Any] | None = None,
) -> dict[str, Any]:
    fallback = fallback or {}

    root_cause_raw = mapping_get_raw(
        candidate,
        ("root cause", "root_cause", "root causes", "root_causes"),
    )
    root_causes = normalize_root_cause_entries(root_cause_raw, candidate)
    if not root_causes:
        root_cause_raw = mapping_get_raw(
            fallback,
            ("root cause", "root_cause", "root causes", "root_causes"),
        )
        root_causes = normalize_root_cause_entries(root_cause_raw, fallback)

    anomaly_type = clean_prediction_text(
        mapping_get(candidate, AIOPS_ANOMALY_TYPE_ALIASES)
    ).lower()
    if not anomaly_type:
        anomaly_type = clean_prediction_text(
            mapping_get(fallback, AIOPS_ANOMALY_TYPE_ALIASES)
        ).lower()
    if not anomaly_type:
        for root_cause in root_cause_mappings(candidate):
            anomaly_type = clean_prediction_text(
                mapping_get(root_cause, AIOPS_ANOMALY_TYPE_ALIASES)
            ).lower()
            if anomaly_type:
                break

    try:
        path_length = int(
            mapping_get(candidate, ("path length", "path_length"))
            or mapping_get(fallback, ("path length", "path_length"))
            or 0
        )
    except ValueError:
        path_length = 0

    reasoning_trace = normalize_reasoning_trace(
        mapping_get_raw(candidate, ("reasoning trace", "reasoning_trace", "trace"))
        or mapping_get_raw(fallback, ("reasoning trace", "reasoning_trace", "trace"))
    )
    return {
        "root cause": root_causes,
        "anomaly type": anomaly_type,
        "path length": path_length,
        "reasoning trace": reasoning_trace,
    }


def normalize_aiops2025_prediction_candidates(parsed: dict[str, Any]) -> list[dict[str, Any]]:
    mappings = aiops2025_candidate_mappings(parsed)
    candidates = [
        prediction
        for mapping in mappings
        if (
            prediction := normalize_aiops2025_candidate_mapping(
                mapping,
                fallback=parsed,
            )
        )
        and is_aiops2025_prediction_obj_meaningful(prediction)
    ]
    return candidates[:MAX_ROOT_CAUSE_CANDIDATES]


def normalize_aiops2025_prediction_mapping(parsed: dict[str, Any]) -> dict[str, Any]:
    candidates = normalize_aiops2025_prediction_candidates(parsed)
    if not candidates:
        return normalize_aiops2025_candidate_mapping(parsed)
    if len(candidates) == 1:
        return candidates[0]

    locations = []
    seen = set()
    for candidate in candidates:
        for item in candidate.get("root cause", []):
            if not isinstance(item, dict):
                continue
            location = str(item.get("location", "")).strip()
            if location and location not in seen:
                seen.add(location)
                locations.append({"location": location})
    return {
        "root cause": locations,
        "anomaly type": candidates[0].get("anomaly type", ""),
        "path length": candidates[0].get("path length", 0),
        "reasoning trace": candidates[0].get("reasoning trace", []),
    }


def is_aiops2025_prediction_obj_meaningful(prediction: dict[str, Any]) -> bool:
    root_causes = prediction.get("root cause", [])
    anomaly_type = str(prediction.get("anomaly type", "")).strip()
    return bool(
        anomaly_type
        and not is_placeholder_value(anomaly_type)
        and isinstance(root_causes, list)
        and any(
            str(item.get("location", "")).strip()
            and not is_placeholder_value(item.get("location"))
            for item in root_causes
            if isinstance(item, dict)
        )
    )


def normalize_aiops2025_prediction(raw_output: str) -> str:
    best_candidates: list[dict[str, Any]] = []
    for parsed in iter_mapping_candidates(raw_output):
        candidates = normalize_aiops2025_prediction_candidates(parsed)
        if len(candidates) > len(best_candidates):
            best_candidates = candidates

    if not best_candidates:
        return ""
    if len(best_candidates) == 1:
        return json.dumps(best_candidates[0], ensure_ascii=False)

    roots = []
    for candidate in best_candidates:
        locations = [
            item.get("location")
            for item in candidate.get("root cause", [])
            if isinstance(item, dict) and item.get("location")
        ]
        roots.append(
            standard_root_from_fields(
                component=locations[0] if len(locations) == 1 else locations,
                reason=candidate.get("anomaly type", ""),
            )
        )
    return json.dumps(numbered_standard_roots(roots), ensure_ascii=False)


def is_aiops2025_prediction_meaningful(raw_prediction: str) -> bool:
    parsed = parse_candidate(raw_prediction)
    if not parsed:
        return False
    return bool(normalize_aiops2025_prediction_candidates(parsed))


def normalize_rcaeval_reason(value: str) -> str:
    if is_placeholder_value(value):
        return ""
    text = normalized_key(value)
    if not text:
        return ""
    if text in RCAEval_REASON_LABELS:
        return text
    if "cpu" in text:
        return "cpu"
    if "packet loss" in text or text == "loss" or "network loss" in text:
        return "loss"
    if "latency" in text or "delay" in text:
        return "delay"
    if "disk" in text or re.search(r"\b(?:i[/ ]?o|iops|iowait|iostat)\b", text):
        return "disk"
    if "memory" in text or text == "mem" or "oom" in text:
        return "mem"
    if "socket" in text:
        return "socket"
    return ""


def normalize_rcaeval_time(value: str) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    if is_placeholder_value(text):
        return ""
    if re.fullmatch(r"\d{10}(?:\.\d+)?", text):
        timestamp = int(float(text))
        return datetime.fromtimestamp(timestamp, tz=UTC8).strftime("%Y-%m-%d %H:%M:%S")
    return text


def rcaeval_candidate_mappings(parsed: dict[str, Any]) -> list[dict[str, Any]]:
    candidate = parsed
    if isinstance(candidate.get("diagnosis_conclusion"), dict):
        candidate = candidate["diagnosis_conclusion"]
    root_causes = root_cause_mappings(candidate)
    if root_causes:
        return root_causes[:MAX_ROOT_CAUSE_CANDIDATES]
    if isinstance(candidate.get("root_cause"), dict):
        candidate = candidate["root_cause"]
    elif isinstance(candidate.get("root cause"), dict):
        candidate = candidate["root cause"]

    if any(
        mapping_get(candidate, aliases)
        for aliases in (
            RCAEval_COMPONENT_ALIASES,
            RCAEval_REASON_ALIASES,
            RCAEval_TIME_ALIASES,
        )
    ):
        return [candidate]

    numbered = numbered_mapping_values(candidate)
    if numbered:
        return numbered[:MAX_ROOT_CAUSE_CANDIDATES]
    return [candidate]


def unwrap_rcaeval_prediction_mapping(parsed: dict[str, Any]) -> dict[str, Any]:
    candidates = rcaeval_candidate_mappings(parsed)
    return candidates[0] if candidates else parsed


def normalize_rcaeval_candidate_mapping(
    candidate: dict[str, Any],
    fallback: dict[str, Any] | None = None,
) -> dict[str, Any]:
    fallback = fallback or {}
    component = clean_prediction_text(
        mapping_get(candidate, RCAEval_COMPONENT_ALIASES)
    ).lower()
    reason = normalize_rcaeval_reason(mapping_get(candidate, RCAEval_REASON_ALIASES))
    fault_time_readable = normalize_rcaeval_time(
        mapping_get(candidate, RCAEval_TIME_ALIASES)
    )

    if not reason:
        reason = normalize_rcaeval_reason(mapping_get(fallback, RCAEval_REASON_ALIASES))
    if not fault_time_readable:
        fault_time_readable = normalize_rcaeval_time(
            mapping_get(fallback, RCAEval_TIME_ALIASES)
        )
    if not component:
        root_cause_raw = mapping_get_raw(
            fallback, ("root cause", "root_cause", "root causes", "root_causes")
        )
        entries = normalize_root_cause_entries(root_cause_raw, fallback)
        if entries:
            component = entries[0]["location"]

    return {
        "component": component,
        "reason": reason,
        "fault_time_readable": fault_time_readable,
    }


def normalize_rcaeval_prediction_candidates(parsed: dict[str, Any]) -> list[dict[str, Any]]:
    mappings = rcaeval_candidate_mappings(parsed)
    fallback = parsed if len(mappings) <= 1 else {}
    # A candidate with an unknown reason still occupies its submitted rank.
    return [
        normalize_rcaeval_candidate_mapping(mapping, fallback=fallback)
        for mapping in mappings
    ]


def normalize_rcaeval_prediction_mapping(parsed: dict[str, Any]) -> dict[str, Any]:
    candidates = normalize_rcaeval_prediction_candidates(parsed)
    return candidates[0] if candidates else normalize_rcaeval_candidate_mapping(parsed)


def is_rcaeval_prediction_obj_meaningful(prediction: dict[str, Any]) -> bool:
    return bool(
        str(prediction.get("component", "")).strip()
        and str(prediction.get("reason", "")).strip() in RCAEval_REASON_LABELS
    )


def normalize_rcaeval_prediction(raw_output: str) -> str:
    best_candidates: list[dict[str, Any]] = []
    best_score = (0, 0)
    for parsed in iter_mapping_candidates(raw_output):
        candidates = normalize_rcaeval_prediction_candidates(parsed)
        recognized = sum(is_rcaeval_prediction_obj_meaningful(c) for c in candidates)
        if not recognized and not numbered_mapping_values(parsed):
            continue
        # Prefer a meaningful answer block, then its full ranking over a nested root.
        score = (recognized, len(candidates))
        if score > best_score:
            best_score = score
            best_candidates = candidates

    if not best_candidates:
        return ""
    if len(best_candidates) == 1:
        return json.dumps(best_candidates[0], ensure_ascii=False)
    return json.dumps(
        numbered_standard_roots(
            [
                standard_root_from_fields(
                    time_value=candidate.get("fault_time_readable", ""),
                    component=candidate.get("component", ""),
                    reason=candidate.get("reason", ""),
                )
                for candidate in best_candidates
            ]
        ),
        ensure_ascii=False,
    )


def is_rcaeval_prediction_meaningful(raw_prediction: str) -> bool:
    parsed = parse_candidate(raw_prediction)
    if not parsed:
        return False
    return any(
        is_rcaeval_prediction_obj_meaningful(candidate)
        for candidate in normalize_rcaeval_prediction_candidates(parsed)
    )


def split_component_string(value: str) -> list[str]:
    text = str(value or "").strip()
    if not text:
        return []
    pieces = re.split(r"\s*(?:,|;|\band\b|\+|/)\s*", text)
    return [piece.strip() for piece in pieces if piece.strip()]


def normalize_rcabench_component_entries(
    value: Any,
    parsed: dict[str, Any],
) -> list[str]:
    components: list[str] = []
    if isinstance(value, list):
        for item in value:
            if isinstance(item, dict):
                component = mapping_get(item, RCABench_COMPONENT_ALIASES)
                if component:
                    components.extend(split_component_string(component))
            elif str(item).strip():
                components.extend(split_component_string(str(item)))
    elif isinstance(value, dict):
        if any(str(key).isdigit() for key in value):
            for item in numbered_values(value):
                if isinstance(item, dict):
                    component = mapping_get(item, RCABench_COMPONENT_ALIASES)
                    if component:
                        components.extend(split_component_string(component))
                elif str(item).strip():
                    components.extend(split_component_string(str(item)))
        else:
            component = mapping_get(value, RCABench_COMPONENT_ALIASES)
            if component:
                components.extend(split_component_string(component))
    elif isinstance(value, str) and value.strip():
        components.extend(split_component_string(value))

    if not components:
        direct_component = mapping_get_raw(parsed, RCABench_COMPONENT_ALIASES)
        if direct_component is not None and direct_component is not value:
            components.extend(normalize_rcabench_component_entries(direct_component, {}))

    deduped = []
    seen = set()
    for component in components:
        cleaned = str(component).strip().lower()
        if cleaned and cleaned not in seen and not is_placeholder_value(cleaned):
            seen.add(cleaned)
            deduped.append(cleaned)
    return deduped


def normalize_rcabench_reason(value: str) -> str:
    if is_placeholder_value(value):
        return ""
    text = normalized_key(value)
    if not text:
        return ""

    by_normalized = {normalized_key(label): label for label in RCABench_REASON_LABELS}
    if text in by_normalized:
        return by_normalized[text]

    if "pod" in text and "kill" in text:
        return "pod-kill"
    if "pod" in text and ("failure" in text or "fail" in text):
        return "pod-failure"
    if "container" in text and "kill" in text:
        return "container-kill"
    if "request" in text and "abort" in text:
        return "request-abort"
    if "response" in text and "abort" in text:
        return "response-abort"
    if "request" in text and "delay" in text:
        return "request-delay"
    if "response" in text and "delay" in text:
        return "response-delay"
    if "request" in text and "replace" in text and "method" in text:
        return "request-replace-method"
    if "request" in text and "replace" in text and "path" in text:
        return "request-replace-path"
    if "response" in text and "patch" in text and "body" in text:
        return "response-patch-body"
    if "response" in text and "replace" in text and "body" in text:
        return "response-replace-body"
    if "response" in text and "replace" in text and "code" in text:
        return "response-replace-code"
    if "mysql" in text or "sql latency" in text or "database latency" in text:
        return "mysql-latency"
    if "cpu" in text:
        return "cpu-stress"
    if "memory" in text or "mem" in text or "oom" in text:
        return "memory-stress"
    if "dns" in text:
        return "dns"
    if "exception" in text:
        return "exception"
    if "return" in text:
        return "return"
    if "time" in text:
        return "time"
    if text == "delay":
        return "network-delay"
    if text == "loss":
        return "network-loss"
    if text == "corrupt":
        return "network-corrupt"
    if text == "bandwidth":
        return "network-bandwidth"
    if text == "partition":
        return "network-partition"
    if text == "stress":
        return "cpu-stress"
    if "bandwidth" in text:
        return "network-bandwidth"
    if "corrupt" in text:
        return "network-corrupt"
    if "loss" in text:
        return "network-loss"
    if "partition" in text:
        return "network-partition"
    if "network" in text and ("delay" in text or "latency" in text):
        return "network-delay"
    if "latency" in text:
        return "latency"
    return ""


def rcabench_candidate_mappings(parsed: dict[str, Any]) -> list[dict[str, Any]]:
    candidate = parsed
    if isinstance(candidate.get("diagnosis_conclusion"), dict):
        candidate = candidate["diagnosis_conclusion"]
    root_causes = root_cause_mappings(candidate)
    if root_causes:
        return root_causes[:MAX_ROOT_CAUSE_CANDIDATES]
    if isinstance(candidate.get("root_cause"), dict):
        candidate = candidate["root_cause"]
    elif isinstance(candidate.get("root cause"), dict):
        candidate = candidate["root cause"]

    if any(
        mapping_get(candidate, aliases)
        for aliases in (
            RCABench_COMPONENT_ALIASES,
            RCABench_REASON_ALIASES,
        )
    ):
        return [candidate]

    numbered = numbered_mapping_values(candidate)
    if numbered:
        return numbered[:MAX_ROOT_CAUSE_CANDIDATES]
    return [candidate]


def unwrap_rcabench_prediction_mapping(parsed: dict[str, Any]) -> dict[str, Any]:
    candidates = rcabench_candidate_mappings(parsed)
    return candidates[0] if candidates else parsed


def normalize_rcabench_candidate_mapping(
    candidate: dict[str, Any],
    fallback: dict[str, Any] | None = None,
) -> dict[str, Any]:
    fallback = fallback or {}
    root_cause_raw = mapping_get_raw(candidate, RCABench_ROOT_CAUSE_ALIASES)
    components = normalize_rcabench_component_entries(root_cause_raw, candidate)
    if not components:
        root_cause_raw = mapping_get_raw(fallback, RCABench_ROOT_CAUSE_ALIASES)
        components = normalize_rcabench_component_entries(root_cause_raw, fallback)

    reason = normalize_rcabench_reason(mapping_get(candidate, RCABench_REASON_ALIASES))
    if not reason:
        reason = normalize_rcabench_reason(mapping_get(fallback, RCABench_REASON_ALIASES))

    return {
        "component": components,
        "reason": reason,
    }


def normalize_rcabench_prediction_candidates(parsed: dict[str, Any]) -> list[dict[str, Any]]:
    mappings = rcabench_candidate_mappings(parsed)
    fallback = parsed if len(mappings) <= 1 else {}
    candidates = [
        prediction
        for mapping in mappings
        if (
            prediction := normalize_rcabench_candidate_mapping(
                mapping,
                fallback=fallback,
            )
        )
        and is_rcabench_prediction_obj_meaningful(prediction)
    ]
    return candidates[:MAX_ROOT_CAUSE_CANDIDATES]


def normalize_rcabench_prediction_mapping(parsed: dict[str, Any]) -> dict[str, Any]:
    candidates = normalize_rcabench_prediction_candidates(parsed)
    return candidates[0] if candidates else normalize_rcabench_candidate_mapping(parsed)


def is_rcabench_prediction_obj_meaningful(prediction: dict[str, Any]) -> bool:
    components = prediction.get("component", [])
    return bool(
        isinstance(components, list)
        and any(str(component).strip() for component in components)
        and str(prediction.get("reason", "")).strip() in RCABench_REASON_LABELS
    )


def normalize_rcabench_prediction(raw_output: str) -> str:
    best_candidates: list[dict[str, Any]] = []
    for parsed in iter_mapping_candidates(raw_output):
        candidates = normalize_rcabench_prediction_candidates(parsed)
        if len(candidates) > len(best_candidates):
            best_candidates = candidates

    if not best_candidates:
        return ""
    if len(best_candidates) == 1:
        return json.dumps(best_candidates[0], ensure_ascii=False)
    return json.dumps(
        numbered_standard_roots(
            [
                standard_root_from_fields(
                    component=candidate.get("component", []),
                    reason=candidate.get("reason", ""),
                )
                for candidate in best_candidates
            ]
        ),
        ensure_ascii=False,
    )


def is_rcabench_prediction_meaningful(raw_prediction: str) -> bool:
    parsed = parse_candidate(raw_prediction)
    if not parsed:
        return False
    return bool(normalize_rcabench_prediction_candidates(parsed))
