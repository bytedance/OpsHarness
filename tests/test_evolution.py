# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

import json

import unittest

from pathlib import Path

from tempfile import TemporaryDirectory

from unittest.mock import patch

from evolve import evaluate as ev

from evolve import proposals, stage, verification

from evolve.mining import mine, trace_steps

DS = "rcaeval-ob"

def call(cmd, output="ok", error=False):
    return {"kind": "tool_call", "input": {"command": cmd}, "output": output, "is_error": error}

def make_traj(idx, task, roots, events=()):
    return {
        "skill": "diagnose",
        "trajectory_id": idx,
        "session_id": "session-" + idx,
        "command_args": task,
        "stats": {"input_tokens": 900, "output_tokens": 100},
        "events": list(events),
        "final_text": json.dumps(
            {
                str(i + 1): {"root cause component": component, "root cause reason": reason}
                for i, (component, reason) in enumerate(roots)
            }
        ),
    }

GOOD = ("private-component", "cpu")

BAD = ("other", "memory")

TRUTH = dict(component=GOOD[0], reason=GOOD[1])

CMD = "python3 -c 'import pandas as pd; df=pd.read_csv(metrics); print(df.groupby(service).quantile(.9))'"

class MiningTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.paths = []

    def row(self, idx, day, roots, events=(), truth=TRUTH, full=None):
        path = self.dir / (idx + ".json")
        t = make_traj(idx, f"2024-02-{day:02d} 10:00 to 10:15 latency", roots, events)
        path.write_text(json.dumps(t))
        ev.write_label(path, ev.build_label(t, truth, dataset=DS, full_truth=full))
        self.paths.append(path)

    def test_ranking_recall_joint_multi_and_ungraded(self):
        self.row("rank", 1, [BAD, GOOD])
        self.row("missing", 2, [BAD])
        self.row("split", 3, [(GOOD[0], BAD[1]), (BAD[0], GOOD[1])])
        self.row("two", 4, [GOOD, BAD], truth=[TRUTH, dict(component=BAD[0], reason=BAD[1])])
        self.row("hidden", 5, [(BAD[0], GOOD[1])], truth=dict(reason=GOOD[1]), full=TRUTH)
        report = mine(DS, self.paths)
        by_id = {r["id"]: r for r in report["sources"]}
        self.assertEqual(
            [r["route"] for r in report["sources"]],
            ["ranking", "recall", "binding", "multi", "top1"],
        )
        self.assertEqual(by_id["rank"]["split"], "D+")
        self.assertEqual(by_id["rank"]["depth"], 2)
        self.assertEqual(by_id["missing"]["missing"], ["component", "reason"])
        self.assertEqual(by_id["hidden"]["full_only_misses"], ["component"])
        self.assertNotIn(GOOD[0], json.dumps(report))

    def test_multi_distinguishes_joint_recall_rank_binding_and_collisions(self):
        from evolve.mining import classify

        truth = [TRUTH, dict(component=BAD[0], reason="mem")]

        def review(roots, gt=truth):
            t = make_traj("test", "multi", roots)
            label = ev.build_label(t, gt, dataset=DS)
            return classify(label)["multi"]

        self.assertEqual(review([BAD, GOOD])["state"], "complete")
        rank = review([("extra", "delay"), GOOD, BAD])
        self.assertEqual(rank["state"], "ranking")
        self.assertEqual(rank["depth"], 3)
        self.assertEqual([r["ranks"] for r in rank["roots"]], [[2], [3]])
        missing = review([GOOD, ("someone", "delay")])
        self.assertEqual(missing["state"], "recall")
        self.assertEqual(missing["roots"][1]["missing"], ["component", "reason"])
        self.assertNotIn(GOOD[0], json.dumps(missing))
        split = review([(GOOD[0], BAD[1]), (BAD[0], GOOD[1])])
        self.assertEqual(split["state"], "binding")
        collision = review([GOOD], [dict(component=GOOD[0]), dict(reason=GOOD[1])])
        self.assertEqual(collision["state"], "collision")
        self.assertEqual([r["ranks"] for r in collision["roots"]], [[1], [1]])

    def test_multi_feedback_keeps_top1_separate_and_shows_the_loss_of_an_episode(self):
        from evolve.feedback import inspect_pair, render, source_markdown, source_pair

        before = make_traj("a", "multi", [GOOD, BAD])
        after = make_traj("b", "multi", [BAD])
        truth = [TRUTH, dict(component=BAD[0], reason="mem")]
        a, b = (ev.build_label(t, truth, dataset=DS) for t in (before, after))
        pair = source_pair(0, after, before, b, a)
        self.assertEqual(pair["state"], "miss_both")
        self.assertEqual(pair["control"], "baseline")
        self.assertIn("多故障", source_markdown([pair]))
        row = inspect_pair("held", before, after, a, b)
        self.assertEqual(row["outcome"], "miss")
        gate = ev.compare_batches(
            dict(top1_accuracy=0, mean_total_tokens=1000),
            dict(top1_accuracy=0, mean_total_tokens=1000),
        )
        text = render(1, [row], gate)
        self.assertIn("前 2 项完整", text)
        self.assertIn("召回", text)
        self.assertNotIn(GOOD[0], text)

    def test_repeated_localization_mixes_late_and_unlisted_components(self):
        from evolve.brief import _summary

        metrics = """python3 -c 'import json; print(json.load(open("metrics.json")))'"""
        traces = """python3 -c 'import pandas as pd; print(pd.read_csv("traces.csv"))'"""
        target = GOOD[0]
        calls = [
            call("cat tools/card.md", target),
            call(metrics, target + "_workload"),
            call(traces, target + "-extra"),
            call(traces, target, True),
            dict(call(traces, target), is_sidechain=True),
        ]
        self.row("lost", 1, [("a", "cpu")], calls)
        self.row("duplicate", 1, [("c", "cpu")], calls)
        self.row("other_reason", 2, [BAD], calls)
        self.row("place_only", 3, [("b", "cpu")], calls, truth=dict(component=target))
        self.assertFalse(mine(DS, self.paths)["repeated_localization"])
        self.row("late", 4, [("b", "cpu"), GOOD], calls + [call(traces, target + " GET")])
        report = mine(DS, self.paths)
        by_id = {s["id"]: s for s in report["sources"]}
        self.assertIsNone(by_id["lost"]["localization"]["first_rank"])
        self.assertEqual(by_id["lost"]["localization"]["events"], {"metrics": [2]})
        self.assertEqual(
            by_id["late"]["localization"], dict(first_rank=2, events=dict(metrics=[2], traces=[6]))
        )
        self.assertEqual(report["repeated_localization"][0]["incidents"], 2)
        self.assertNotIn(target, json.dumps(report))
        t = ev.load_trajectory(self.paths[-1])
        self.assertEqual(
            _summary(t, ev.load_label(self.paths[-1]))["localization"],
            by_id["late"]["localization"],
        )

    def test_location_never_inferred_from_a_full_only_truth_or_unrelated_command(self):
        self.row(
            "ungraded",
            1,
            [("rival", "cpu")],
            [call("echo private-component", GOOD[0])],
            truth=dict(reason="cpu"),
            full=TRUTH,
        )
        self.row("miss", 2, [("other", "cpu")], [call("ls metrics.json", GOOD[0])])
        a, b = mine(DS, self.paths)["sources"]
        self.assertNotIn("localization", a)
        self.assertEqual(b["localization"]["events"], {})

    def test_localization_review_separates_unseen_descendants_from_unlinked_spans(self):
        trace = """python3 -c 'import pandas as pd; t=pd.read_csv("traces.csv"); print(t)'"""
        link = """python3 -c 'import pandas as pd; t=pd.read_csv("traces.csv"); print(t.merge(t,left_on=["traceID","parentSpanID"],right_on=["traceID","spanID"]))'"""
        pair_card = call(
            "cat tools/featurization/endpoint_contrast/README.md",
            "# endpoint_contrast — compare endpoints",
        )
        self.row(
            "upstream", 1, [("a", "cpu")], [call(link, "child-a 720ms"), call(trace, GOOD[0], True)]
        )
        self.row("client", 2, [("b", "cpu"), GOOD], [call(trace, GOOD[0] + " find")])
        self.row("viewed", 3, [("d", "cpu")], [pair_card, call(link, GOOD[0] + " GET")])
        self.row("no_trace", 4, [("e", "cpu")], [call(CMD, "only metrics")])
        self.row("control", 5, [GOOD], [call(link, GOOD[0])])
        self.row(
            "other",
            6,
            [("host", "disk")],
            [call(trace, "host")],
            truth=dict(component="host", reason="disk"),
        )
        report = mine(DS, self.paths)["repeated_localization"][0]
        review = report["trace_review"]
        self.assertEqual(review["upstream"]["check"], "follow_children")
        self.assertEqual(review["upstream"]["link_hints"], [1])
        self.assertEqual(review["upstream"]["mentions"], [])
        self.assertEqual(review["client"]["check"], "pair_endpoints")
        self.assertEqual(review["client"]["mentions"], [1])
        self.assertEqual(review["viewed"]["check"], "audit_pairs")
        self.assertEqual(review["viewed"]["card_events"], [1])
        self.assertNotIn("no_trace", review)
        self.assertEqual(report["trace_controls"], ["control"])
        self.assertNotIn(GOOD[0], json.dumps(report))

    def test_trace_controls_need_graded_location_and_same_reason_in_another_incident(self):
        trace = """python3 -c 'import pandas as pd; print(pd.read_csv("traces.csv"))'"""
        for i in (1, 2):
            self.row("miss" + str(i), i, [("other", "cpu")], [call(trace, "peer")])
        self.row("rerun", 1, [GOOD], [call(trace, "ok")])
        self.row("reason", 3, [GOOD], [call(trace, "ok")], truth=dict(reason="cpu"))
        self.row("no_trace", 4, [GOOD], [call(trace, "bad", True)])
        self.row("success", 5, [GOOD], [call(trace, "ok")])
        self.row("same_incident", 5, [GOOD], [call(trace, "ok")])
        report = mine(DS, self.paths)["repeated_localization"][0]
        self.assertEqual(report["trace_controls"], ["success"])
        self.assertEqual(report["trace_review"]["miss1"]["check"], "check_coverage")

    def test_match_only_graded_fields_and_show_uncovered_dimension(self):
        self.row("location", 1, [GOOD], [call(CMD)], truth={"component": GOOD[0]})
        self.row("cause", 2, [GOOD], [call(CMD)], truth={"reason": GOOD[1]})
        self.row("miss", 3, [(GOOD[0], BAD[1])], truth=TRUTH)
        report = mine(DS, self.paths)
        contrast = report["contrasts"][0]
        self.assertEqual(contrast["control"], "cause")
        self.assertEqual(contrast["unverified_by_control"], [])
        self.assertEqual(
            report["tool_candidates"][0]["field_support"], {"component": 1, "reason": 1}
        )
        only = mine(DS, [self.paths[0], self.paths[2]])
        self.assertEqual(only["contrasts"][0]["unverified_by_control"], ["reason"])

    def test_find_controls_for_both_directions_without_leaking_ranked_reasons(self):
        other = (GOOD[0], "socket")
        right = (GOOD[0], "cpu")
        card = call("cat tools/peer/README.md", "# peer — contrast")
        self.row("miss", 1, [other, right], truth=dict(reason=right[1]))
        self.row("success", 2, [right, other], [card], truth=dict(reason=right[1]))
        self.row("again", 2, [right, other], [card], truth=dict(reason=right[1]))
        self.row("protect", 3, [other, right], [card], truth=dict(reason=other[1]))
        self.row("unknown", 4, [other, right], truth=dict(component=GOOD[0]))
        self.row("same", 1, [right, other], truth=dict(reason=right[1]))
        report = mine(DS, self.paths)
        pair = report["contrasts"][0]["reason_controls"]
        self.assertEqual(len(pair["target_first"]), 1)
        self.assertEqual(pair["target_first"][0]["extra_card_events"], {"peer": 1})
        self.assertEqual([c["id"] for c in pair["rival_first"]], ["protect"])
        self.assertEqual(pair["rival_first"][0]["opposite_depth"], 2)
        self.assertNotIn("socket", json.dumps(report))
        self.assertNotIn("cpu", json.dumps(report))

    def test_no_reason_controls_for_mixed_miss_or_indistinct_candidates(self):
        self.row("both", 1, [BAD, GOOD])
        self.row("correct", 2, [GOOD, BAD])
        self.row("component", 3, [(BAD[0], GOOD[1]), GOOD])
        self.assertTrue(
            all(x["reason_controls"] is None for x in mine(DS, self.paths)["contrasts"])
        )

    def test_missing_reason_gets_two_sided_controls_without_synthesizing_candidates(self):
        mistaken = (GOOD[0], "socket")
        self.row("sparse", 1, [mistaken])
        self.row("protected", 2, [mistaken], truth=dict(reason=mistaken[1]))
        self.row("recalled", 3, [GOOD])
        self.row("same", 1, [GOOD])
        self.row("ambiguous-a", 4, [mistaken], truth=dict(reason=mistaken[1]))
        self.row("ambiguous-b", 4, [GOOD])
        report = mine(DS, self.paths)
        source = report["sources"][0]
        self.assertEqual(source["route"], "recall")
        self.assertIsNone(source["depth"])
        pair = report["contrasts"][0]["reason_controls"]
        self.assertEqual([v["id"] for v in pair["target_first"]], ["recalled"])
        self.assertEqual([v["id"] for v in pair["rival_first"]], ["protected"])
        self.assertIsNone(pair["rival_first"][0]["opposite_depth"])
        self.assertNotIn("socket", json.dumps(report))
        self.assertNotIn("cpu", json.dumps(report))

    def test_no_target_control_is_explicit_when_only_the_rival_had_other_successes(self):
        self.row("omit", 1, [(GOOD[0], "delay")], truth=dict(reason="loss"))
        self.row("rival", 2, [(GOOD[0], "delay")], truth=dict(reason="delay"))
        self.row("hidden", 3, [(GOOD[0], "loss")], truth=dict(component=GOOD[0]))
        pair = mine(DS, self.paths)["contrasts"][0]["reason_controls"]
        self.assertEqual(pair["target_first"], [])
        self.assertEqual([v["id"] for v in pair["rival_first"]], ["rival"])

    def test_source_id_and_replay_window_never_count_twice(self):
        self.row("original", 1, [GOOD], [call(CMD)])
        self.row("replay", 1, [GOOD], [call(CMD)])
        source = json.loads(self.paths[0].read_text())
        self.paths[0].write_text(json.dumps(dict(source, incident_id="private-ticket")))
        for paths in (self.paths, self.paths[::-1]):
            result = mine(DS, paths)
            self.assertEqual(result["recurring"], [])
            self.assertEqual(result["tool_candidates"], [])
        self.row("new", 2, [GOOD], [call(CMD)])
        report = mine(DS, self.paths)
        self.assertEqual(report["tool_candidates"][0]["support"], 2)
        self.assertNotIn("private-ticket", json.dumps(report))

    def _tool_source(self, name, task):
        path = self.dir / (name + ".json")
        traj = make_traj(name, task, [GOOD], [call(CMD)])
        traj["incident_id"] = "event-" + name
        path.write_text(json.dumps(traj))
        ev.write_label(path, ev.build_label(traj, TRUTH, dataset=DS))
        return path

    def test_same_instant_is_not_independent_tool_support(self):
        for name, task in [
            ("a", "2025-01-15  10:00 to 10:30 UTC latency"),
            ("b", "Jan 15, 2025 10:00 UTC to 10:30 UTC CPU"),
            ("c", "2025-01-15 18:00+08:00 to 18:30+08:00 memory"),
            ("d", "2025-01-15 10:00+08:00 to 10:30+08:00 delay"),
        ]:
            self.paths.append(self._tool_source(name, task))
        for paths in (self.paths, self.paths[::-1]):
            self.assertEqual(mine(DS, paths)["tool_candidates"][0]["support"], 2)
        result = mine(DS, self.paths[:3])
        self.assertEqual(result["recurring"], [])
        self.assertEqual(result["tool_candidates"], [])

    def test_dashed_ranges_do_not_add_tool_support(self):
        ref = self._tool_source("a", "2025-01-15 10:00 to 10:30 UTC latency")
        other = self._tool_source("c", "2025-01-15 11:00 to 11:30 UTC memory")
        for sep in (" - ", "–", "-"):
            same = self._tool_source("b", f"2025-01-15 10:00{sep}10:30 UTC CPU")
            for pair in ([ref, same], [same, ref]):
                self.assertEqual(mine(DS, pair)["tool_candidates"], [], sep)
                candidates = mine(DS, pair + [other])["tool_candidates"]
                self.assertEqual([row["support"] for row in candidates], [2], sep)

    def test_cross_window_incident_alias_is_transitive(self):
        for name, day in (("a", 1), ("b", 2), ("c", 2), ("d", 1)):
            self.row(name, day, [GOOD], [call(CMD)])
        for path in self.paths[:2]:
            t = json.loads(path.read_text())
            path.write_text(json.dumps(dict(t, incident_id="long-outage")))
        self.assertEqual(mine(DS, self.paths[::-1])["recurring"], [])

    def test_failed_calls_point_to_later_observations_without_counting_as_support(self):
        bad = """python3 -c 't=pd.read_csv("secret/traces.csv"); t.merge(x,on=k,left_on=a,right_on=b)'"""
        cmd = bad.replace("on=k,", "")
        error = "Traceback (most recent call last):\npandas.errors.MergeError: secret column"
        work = [
            call(bad, error, True),
            call(cmd.replace("traces.csv", "other_traces.csv")),
            call("""python3 -c 'print(pd.read_csv("secret/traces.csv").shape)'"""),
            call(cmd, ""),
            call(cmd),
        ]
        self.row("a", 1, [GOOD], work)
        self.row("b", 1, [GOOD], work)
        self.assertEqual(mine(DS, self.paths)["recurring_retries"], [])
        both = [
            call(bad.replace("t.merge", "t.join(y);t.merge"), error, True),
            *work[1:-1],
            call(cmd.replace("t.merge", "t.join(y);t.merge")),
        ]
        self.row("c", 2, [GOOD], both)
        report = mine(DS, self.paths)
        hint = report["recurring_retries"][0]
        self.assertEqual(hint["exception"], "MergeError")
        self.assertEqual(hint["refs"], [["a", 1, 5], ["c", 1, 5]])
        self.assertEqual(hint["operations"], ["merge"])
        self.assertEqual(hint["streams"], ["traces"])
        self.assertEqual(report["sources"][0]["steps"][0]["operations"], [])
        self.assertEqual(report["sources"][0]["steps"][0]["reads"], [])
        self.assertNotIn("secret", json.dumps(report))

    def test_failed_calls_without_shared_operation_or_unknown_error_are_not_retries(self):
        cmd = """python3 -c 'd=pd.read_csv("traces.csv"); d.merge(x)'"""
        attempts = [
            call(cmd, "MergeError: failed", True),
            call(cmd.replace("d.merge(x)", "d.groupby(k)")),
            call(cmd, "MadeUpError: failed", True),
        ]
        for i in (1, 2):
            self.row(str(i), i, [GOOD], attempts)
        self.assertEqual(mine(DS, self.paths)["recurring_retries"], [])

    def test_unfinished_read_is_a_pointer_never_a_success_or_clock_verdict(self):
        cmd = """python3 -c 'd=pd.read_csv("secret/traces.csv"); pd.concat([]); d.groupby(k)'"""
        error = "Traceback (most recent call last):\nValueError: No objects to concatenate"
        self.row(
            "late",
            1,
            [BAD],
            [
                call(cmd, error, True),
                call(cmd.replace("traces.csv", "other_traces.csv")),
                call(cmd, ""),
                call("echo secret", error, True),
            ],
        )
        row = mine(DS, self.paths)["sources"][0]
        step = row["steps"][0]
        self.assertEqual(
            step["failed_read"],
            dict(
                streams=["traces"],
                exception="ValueError",
                empty_concat=True,
                next_output=None,
            ),
        )
        self.assertFalse(step["streams"] or step["reads"] or step["operations"])
        self.assertNotIn("failed_read", row["steps"][-1])
        self.assertNotIn("secret", json.dumps(row))

    def test_next_output_is_not_necessarily_a_retry_of_the_measurement(self):
        cmd = """python3 -c 'd=pd.read_csv("logs.csv"); d.groupby(k)'"""
        self.row(
            "earlier",
            2,
            [GOOD],
            [
                call(cmd, "IndexError: first", True),
                call(cmd.replace("d.groupby(k)", "print(d.shape)")),
                call(cmd, "recovered"),
            ],
        )
        steps = mine(DS, self.paths)["sources"][0]["steps"]
        self.assertEqual(
            steps[0]["failed_read"],
            dict(
                streams=["logs"],
                exception="IndexError",
                empty_concat=False,
                next_output=2,
            ),
        )
        self.assertNotIn("possible_retries", steps[1])
        self.assertEqual(steps[2]["possible_retries"][0]["event"], 1)

    def test_repeat_window_is_contrast_not_support(self):
        self.row("p1", 1, [GOOD], [call(CMD), call(CMD)])
        self.row("p2", 1, [GOOD], [call(CMD)])
        self.row("n1", 1, [BAD], [call("cat tools/MENU.md")])
        small = mine(DS, self.paths)
        self.assertEqual(small["recurring"], [])
        self.assertEqual(small["contrasts"][0]["pairing"], "same_task")
        self.assertIn("groupby", small["contrasts"][0]["check_skipped"])
        self.row("p3", 2, [GOOD], [call(CMD)])
        self.row("n2", 3, [BAD], [call(CMD)])
        result = mine(DS, self.paths)
        move = next(r for r in result["recurring"] if r["move"] == "groupby")
        self.assertEqual(move["positive_incidents"], 2)
        self.assertEqual(move["negative_incidents"], 1)
        self.assertEqual(move["positive_refs"][0], ["p1", 1])

    def test_menu_and_failed_commands_are_not_executed_evidence(self):
        t = make_traj(
            "probe",
            "unused",
            [GOOD],
            [
                call("cat tools/MENU.md", "groupby df.quantile()"),
                call("cat tools/foo/README.md", "# robust_scale — robust"),
                call(CMD, "no", True),
                call(CMD, "N" * 4096),
            ],
        )
        steps = trace_steps(t)
        self.assertFalse(steps[0]["moves"])
        self.assertEqual(steps[1]["cards"], ["robust_scale"])
        self.assertFalse(steps[2]["moves"])
        self.assertTrue(steps[2]["error"])
        self.assertEqual(steps[3]["chars"], 4096)
        self.assertNotIn("NNNN", json.dumps(steps))

    def test_require_labeled_unique_diagnosis_from_dataset(self):
        self.row("one", 1, [GOOD])
        with self.assertRaises(ValueError):
            mine("other", self.paths)
        with self.assertRaises(ValueError):
            mine(DS, self.paths * 2)
        with self.assertRaises(ValueError):
            mine(DS, [ev.label_path_for(self.paths[0])])
        ev.label_path_for(self.paths[0]).unlink()
        with self.assertRaises(ValueError):
            mine(DS, self.paths)

CARD = """# device_check — compare peer activity
## Trigger
A single device slows down.
## Inputs
Read per-device latency and queue length with units.
## Method
Use adjacent healthy samples and align by host.
## Check
Require queue growth and compare unaffected devices.
## Fallback
Abstain when no peer or recovery is visible.
## Budget
One bounded pass.
"""

class StageFixture(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = self.root / "configs" / DS
        self.live = self.config / "knowledge"
        (self.live / "L2").mkdir(parents=True)
        (self.live / "L2/rules.md").write_text("old rule\n")
        self.private = self.config / "evolve"
        self.info = stage.create_stage(self.root, DS)
        self.sr = Path(self.info["stage_root"])
        self.stage_k = self.sr / "configs" / DS / "knowledge"

    def edit(
        self,
        name="p1",
        kind="TOOL",
        action="add",
        target="L2/tools/device_check.md",
        before="",
        after=CARD,
    ):
        parent = self.private / "proposals" / name
        parent.mkdir(parents=True, exist_ok=True)
        (parent / "proposal.md").write_text("private rationale")
        (parent / "edit.json").write_text(
            json.dumps(dict(kind=kind, action=action, target=target, before=before, after=after))
        )
        return name

    def apply(self, *ids):
        return proposals.apply(self.root, self.sr, ids)

class EditTests(StageFixture):
    def test_card_and_refinement_restore_base(self):
        self.apply(self.edit())
        card = self.stage_k / "L2/tools/device_check.md"
        self.assertEqual(card.read_text(), CARD)
        self.assertFalse((self.live / "L2/tools/device_check.md").exists())
        self.assertNotIn("private rationale", (self.sr / "applied_proposals.json").read_text())
        self.apply(self.edit("p2", "RULE", "update", "L2/rules.md", "old rule", "narrow rule"))
        self.assertFalse(card.exists())
        self.assertEqual((self.stage_k / "L2/rules.md").read_text(), "narrow rule\n")
        self.assertTrue(proposals.audit(self.root, self.sr))
        (self.stage_k / "L2/rules.md").write_text("stray")
        with self.assertRaises(ValueError):
            proposals.audit(self.root, self.sr)

    def test_validate_whole_plan_before_writing(self):
        for invalid in (
            {"target": "../../AGENTS.md"},
            {"target": "L1/doc.md"},
            {"kind": "SKEL"},
            {"after": "no check"},
            {"after": CARD + "\nfor 2026-02-01 12:00"},
            {"action": "update", "before": "not present"},
        ):
            with self.assertRaises(ValueError):
                self.apply(
                    self.edit("good", "OP", "add", "L2/operations/align.md", "", "Align clocks."),
                    self.edit("bad", **invalid),
                )
            self.assertFalse((self.stage_k / "L2/operations/align.md").exists())

    def test_removal_and_no_op(self):
        self.apply(self.edit("del", "RULE", "delete", "L2/rules.md", "old rule\n", ""))
        self.assertFalse((self.stage_k / "L2/rules.md").exists())
        with self.assertRaises(ValueError):
            self.apply(self.edit("same", "RULE", "update", "L2/rules.md", "old", "old"))

    def test_symlink_cannot_redirect_edit(self):
        (self.stage_k / "L2/tools").symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(ValueError):
            self.apply(self.edit())
        self.assertFalse((self.root / "device_check.md").exists())

class MeasurementTests(StageFixture):
    def cli_events(self):
        return [
            dict(type="thread.started", thread_id="tid"),
            dict(
                type="item.completed",
                item=dict(
                    type="command_execution",
                    id="c",
                    command=CMD,
                    aggregated_output="ok",
                    exit_code=0,
                ),
            ),
            dict(
                type="item.completed",
                item=dict(type="agent_message", phase="commentary", text="working"),
            ),
            dict(
                type="item.completed",
                item=dict(
                    type="agent_message",
                    phase="final_answer",
                    text=make_traj("a", "t", [GOOD])["final_text"],
                ),
            ),
            dict(
                type="turn.completed",
                usage=dict(input_tokens=100, cached_input_tokens=70, output_tokens=10),
            ),
        ]

    def test_codex_commands_and_token_count(self):
        from evolve.measurement import codex_trajectory

        t = codex_trajectory(self.cli_events(), "example", "example-model", 1234)
        self.assertEqual(t["session_id"], "tid")
        self.assertEqual(t["events"][0]["input"]["cmd"], CMD)
        self.assertEqual(ev.cost_of(t)["total_tokens"], 110)
        self.assertEqual(t["duration_ms"], 1234)
        self.assertTrue(ev.build_label(t, TRUTH, dataset=DS)["score"]["Top1Correct"])

    def test_reject_truncated_failed_or_missing_measurement(self):
        from evolve.measurement import codex_trajectory

        es = self.cli_events()
        for bad in (
            es[:-1],
            es[:-2] + es[-1:],
            es + [{"type": "turn.failed"}],
            es + es,
            es[:-1] + [dict(type="turn.completed", usage={"input_tokens": 0, "output_tokens": 0})],
        ):
            with self.assertRaises(ValueError):
                codex_trajectory(bad, "example", "example-model", 1234)

    def test_real_runner_contract(self):
        from subprocess import CompletedProcess

        payload = "\n".join(map(json.dumps, self.cli_events()))
        with patch(
            "evolve.stage.subprocess.run", return_value=CompletedProcess([], 0, payload, "")
        ) as cli:
            summary = stage.run_cases(
                self.root,
                str(self.sr),
                [dict(case_id="q", task="example")],
                tag="source",
                agent_cli="codex",
                model="example-model",
                effort="medium",
            )
        self.assertIn("--json", cli.call_args.args[0])
        self.assertEqual(summary["n_failed"], 0)
        self.assertEqual(summary["results"][0]["session_id"], "tid")
        traj = json.loads((self.sr / ".runs/source/trajectories/q.json").read_text())
        self.assertEqual(traj["command_args"], "example")
        self.assertEqual(traj["stats"]["input_tokens"], 100)

    def test_rollout_cumulative_counts_include_untracked_turns_once(self):
        from observability.codex_backend import segment_blocks

        def turn(s):
            return dict(type="event_msg", payload=dict(type="user_message", message=s))

        def total(n):
            return dict(
                type="event_msg",
                payload=dict(
                    type="token_count",
                    info=dict(total_token_usage=dict(input_tokens=10 * n, output_tokens=n)),
                ),
            )

        blocks = segment_blocks(
            [
                turn("$diagnose first"),
                total(4),
                total(4),
                turn("other"),
                total(6),
                turn("$diagnose second"),
                total(8),
                turn("$diagnose partial"),
            ]
        )
        self.assertEqual(
            [b.get("usage") for b in blocks],
            [
                {"input_tokens": 40, "output_tokens": 4},
                {"input_tokens": 20, "output_tokens": 2},
                None,
            ],
        )

class GateTests(StageFixture):
    def setUp(self):
        super().setUp()
        self.private.mkdir(exist_ok=True)
        self.bed = self.private / "test_batch.json"
        self.bcases = [
            dict(
                case_id=f"private-{i}",
                incident_id=f"incident-{i}",
                task=f"2024-02-{i:02d} 10:00 to 10:15 delay",
                truth=TRUTH,
                baseline={"any": "insufficient"},
            )
            for i in (1, 2, 3)
        ]
        self.write_bed()
        self.sources = []
        for i in (4, 5):
            t = make_traj(f"d{i}", f"2024-02-{i:02d} 10:00 to 10:15 latency", [BAD])
            path = self.root / (t["trajectory_id"] + ".json")
            path.write_text(json.dumps(t))
            ev.write_label(path, ev.build_label(t, TRUTH, dataset=DS))
            self.sources.append(
                dict(
                    case_id=f"s{i}",
                    incident_id=f"incident-{i}",
                    task=t["command_args"],
                    trajectory=str(path),
                )
            )
        self.answers = {}
        self.costs = {}
        self.calls = []
        self.mock = patch("evolve.verification.diagnose", side_effect=self.diagnose)
        self.mock.start()
        self.addCleanup(self.mock.stop)

    def write_bed(self):
        self.bed.write_text(json.dumps(dict(dataset=DS, cases=self.bcases)))

    def diagnose(self, sr, case, folder, settings):
        self.assertEqual(set(case), {"case_id", "task"})
        self.assertFalse((sr / "configs" / DS / "evolve").exists())
        self.calls.append(case["task"])
        k = case["task"][8:10]
        t = make_traj(
            str(len(self.calls)), case["task"], [self.answers.get(k, BAD if k == "04" else GOOD)]
        )
        t.update(model=settings["model"], agent=settings["agent_cli"])
        t["stats"]["input_tokens"] = self.costs.get(k, 1000) - 100
        return t

    def prepare(self):
        return verification.prepare(self.root, self.sr, self.sources, "codex", "example-model", "medium")

    def replay(self, phase):
        return verification.replay(self.root, self.sr, phase)

    def start(self):
        self.prepare()
        self.replay("baseline")
        self.assertEqual(len(self.calls), 5)
        self.apply(self.edit())
        self.answers["04"] = GOOD

    def promote(self):
        return stage.promote_stage(self.root, str(self.sr))

    def test_stage_review_is_source_only_and_rechecks_unchanged_pairs(self):
        self.prepare()
        with self.assertRaises(ValueError):
            verification.review(self.root, self.sr, self.sources)
        self.replay("baseline")
        self.bed.rename(self.root / "held")
        (self.private / "verification").rename(self.root / "unavailable")
        result = verification.review(self.root, self.sr, self.sources[::-1])
        self.assertEqual(len(self.calls), 5)
        self.assertEqual([r["state"] for r in result["cases"]], ["miss_both", "original_only"])
        self.assertEqual(result["cases"][0]["shared_misses"], ["component", "reason"])
        self.assertEqual(result["cases"][1]["shared_misses"], [])
        self.assertEqual(result["cases"][1]["baseline_tokens"], 1000)
        self.assertNotIn("delta", json.dumps(result))
        self.assertNotIn("gate", json.dumps(result))
        self.assertNotIn("private", json.dumps(result))
        path = self.sr / "source_review.md"
        self.assertIn("两次未命中", path.read_text())
        self.assertNotIn(BAD[0], path.read_text())
        self.assertEqual(json.loads((self.sr / "source_review.json").read_text()), result)

    def test_author_sees_unresolved_measurement_but_old_packet_is_unchanged(self):
        from evolve import brief

        path = Path(self.sources[0]["trajectory"])
        t = json.loads(path.read_text())
        cmd = """python3 -c 'd=pd.read_csv("traces.csv"); pd.concat([])'"""
        t["events"] = [call(cmd, "ValueError: No objects to concatenate", True)]
        path.write_text(json.dumps(t))
        self.prepare()
        self.replay("baseline")
        result = verification.review(self.root, self.sr, self.sources, brief=True)
        folder = Path(result["directory"])
        index = json.loads((folder / "index.json").read_text())
        step = index["queries"][0]["original"]["steps"][0]
        self.assertTrue(step["failed_read"]["empty_concat"])
        self.assertIn("未见同一输入的后续输出", (folder / "review.md").read_text())
        self.assertIn("q0000 / original", (folder / "review.md").read_text())
        label = ev.load_label(path)
        row = verification._case(self.sources[0], DS, True)
        legacy, _ = brief.evidence(row, "q0000", t, t, label, label)
        self.assertNotIn("failed_read", legacy["original"]["steps"][0])

    def test_pristine_review_detects_substituted_original_even_if_still_wrong(self):
        self.prepare()
        self.replay("baseline")
        original = Path(self.sources[0]["trajectory"])
        changed = json.loads(original.read_text())
        changed["events"].append(call("another scan"))
        original.write_text(json.dumps(changed))
        with self.assertRaises(ValueError):
            verification.review(self.root, self.sr, self.sources)

    def test_author_can_locate_independent_control_for_omitted_reason(self):
        p = Path(self.sources[0]["trajectory"])
        t = make_traj("d4", self.sources[0]["task"], [(GOOD[0], "socket")])
        p.write_text(json.dumps(t))
        ev.write_label(p, ev.build_label(t, TRUTH, dataset=DS))
        self.prepare()
        self.replay("baseline")
        folder = Path(
            verification.review(self.root, self.sr, self.sources, brief=True)["directory"]
        )
        index = json.loads((folder / "index.json").read_text())
        comparisons = index["reason_controls"]
        self.assertEqual(list(comparisons), ["q0000/original"])
        self.assertEqual(comparisons["q0000/original"]["target_first"][0]["id"], "q0001/baseline")
        self.assertEqual(comparisons["q0000/original"]["rival_first"], [])
        self.assertNotIn("socket", json.dumps(comparisons))
        self.assertIn("q0001/baseline", (folder / "review.md").read_text())

    def test_source_replay_cannot_reuse_the_original_session(self):
        self.prepare()

        def reused(sr, case, folder, settings):
            return dict(self.diagnose(sr, case, folder, settings), session_id="session-d4")

        with (
            patch("evolve.verification.diagnose", side_effect=reused),
            self.assertRaises(ValueError),
        ):
            self.replay("baseline")
        self.assertEqual(len(self.calls), 1)

    def test_prior_correct_answer_is_a_control_only_when_pristine_also_hit(self):
        from evolve.feedback import change_history

        correct = dict(route="top1", first_fields={"time": True})
        missed = dict(route="recall", first_fields={"time": False})
        other = dict(route="ranking", first_fields={"component": False})
        invalid = dict(route="invalid_output", first_fields={"time": False})
        self.assertEqual(change_history(correct, correct, missed)["pattern"], "control_loss")
        self.assertEqual(change_history(correct, missed, correct)["pattern"], "mixed_gain")
        self.assertEqual(change_history(other, missed, correct)["pattern"], "different_fix")
        for attempts in [(invalid, missed, correct), (correct, correct, invalid)]:
            self.assertEqual(change_history(*attempts)["pattern"], "invalid")
        self.assertIsNone(change_history(correct, correct, correct))
        self.assertIsNone(change_history(None, correct, missed))
        self.assertIsNone(change_history(missed, dict(route="multi"), dict(route="multi")))

    def test_stage_review_refuses_changed_sources_and_uses_checked_measurements(self):
        self.prepare()
        self.replay("baseline")
        for rows in (
            self.sources[:-1],
            self.sources * 2,
            [dict(x, incident_id="changed") for x in self.sources],
        ):
            with self.assertRaises(ValueError):
                verification.review(self.root, self.sr, rows)
        wave = next((self.private / "source_reviews").glob("*/baseline/source"))
        (wave / "evaluated/q0000.json").write_text("{}")
        self.assertEqual(
            verification.review(self.root, self.sr, self.sources)["cases"][0]["state"], "miss_both"
        )
        path = wave / "q0000.measurement.json"
        record = json.loads(path.read_text())
        record["trajectory"]["stats"]["output_tokens"] = 1
        path.write_text(json.dumps(record))
        with self.assertRaises(ValueError):
            verification.review(self.root, self.sr, self.sources)

    def test_cli_stage_review_keeps_diagnosis_and_roles_separate(self):
        import io
        from contextlib import redirect_stdout

        from evolve import run

        self.prepare()
        self.replay("baseline")
        catalog = self.root / "catalog.json"
        catalog.write_text(json.dumps({"cases": self.sources}))
        output = io.StringIO()
        with patch.object(run, "_PROJECT_ROOT", self.root), redirect_stdout(output):
            rc = run.main(
                [
                    "--dataset",
                    DS,
                    "stage",
                    "review",
                    "--stage",
                    self.sr.name,
                    "--source-manifest",
                    str(catalog),
                ]
            )
        self.assertEqual(rc, 0)
        summary = (
            output.getvalue()
            .split("===OPSHARNESS_EVOLVE_SUMMARY===")[1]
            .split("===END_SUMMARY===")[0]
        )
        self.assertEqual(json.loads(summary)["counts"]["original_only"], 1)
        self.assertEqual(stage._read_manifest(self.sr)["rounds"], dict(evolver=0, verifier=0))

    def test_isolated_brief_joins_only_scored_source_and_clean_replay(self):
        original = Path(self.sources[0]["trajectory"])
        data = json.loads(original.read_text())
        data["events"] = [
            call(CMD, "control evidence"),
            dict(kind="text", text="Watch the next transition"),
            call(CMD, "next evidence"),
            dict(call(CMD, "side result"), is_sidechain=True),
            dict(kind="metadata", text="private meta"),
        ]
        data["session_id_note"] = "extra field"
        original.write_text(json.dumps(data))
        self.prepare()
        self.replay("baseline")
        self.bed.rename(self.root / "hidden")
        (self.private / "verification").rename(self.root / "separate")
        dest = verification.review(self.root, self.sr, self.sources, brief=True)
        self.assertNotIn(GOOD[0], json.dumps(dest))
        folder = Path(dest["directory"])
        self.assertTrue(folder.is_relative_to(self.private / "source_reviews"))
        self.assertEqual(
            dest, verification.review(self.root, self.sr, self.sources[::-1], brief=True)
        )
        index = json.loads((folder / "index.json").read_text())
        self.assertEqual(len(index["queries"]), 2)
        self.assertEqual(index["queries"][0]["original"]["steps"][0]["event"], 1)
        self.assertEqual(index["queries"][0]["baseline"]["route"], "recall")
        rows = json.loads((folder / "q0000.json").read_text())
        self.assertEqual(rows["original"][0]["output"], "control evidence")
        self.assertEqual(rows["original"][0]["input"]["command"], CMD)
        self.assertIn("Watch the next transition", (folder / "review.md").read_text())
        self.assertNotIn("side result", (folder / "review.md").read_text())
        for excluded in (
            "private-1",
            "private-2",
            "private-3",
            "private meta",
            "side result",
            "extra field",
            "session-d4",
            "incident-4",
        ):
            self.assertNotIn(excluded, json.dumps(index) + json.dumps(rows))
        self.assertEqual(len(self.calls), 5)
        self.assertFalse((self.sr / "index.json").exists())

    def test_refine_rebuilds_verified_pairs_without_b_or_extra_replay(self):
        self.start()
        self.answers["04"] = BAD
        self.answers["05"] = BAD
        with self.assertRaises(ValueError):
            verification.refinement(self.root, self.sr)
        self.replay("source")
        self.bed.rename(self.root / "held")
        (self.private / "verification").rename(self.root / "unavailable")
        (self.sr / "evolver_selftest_r1.json").write_text('{"fake":"ignore forged report"}')
        result = verification.refinement(self.root, self.sr)
        self.assertEqual(result["round"], 1)
        self.assertEqual(len(self.calls), 7)
        folder = Path(result["directory"])
        data = json.loads((folder / "index.json").read_text())
        self.assertEqual(data["review"]["cases"][1]["outcome"], "loss")
        self.assertEqual(data["review"]["edits"][0]["after"], CARD)
        self.assertEqual(data["queries"][1]["baseline"]["route"], "top1")
        self.assertNotEqual(data["queries"][1]["candidate"]["route"], "top1")
        self.assertEqual(
            set(json.loads((folder / "q0001.json").read_text())), {"baseline", "candidate"}
        )
        all_text = "".join(p.read_text() for p in folder.iterdir())
        for term in ("ignore forged report", "private rationale", self.bcases[0]["task"]):
            self.assertNotIn(term, all_text)
        self.assertIn("回退", (folder / "review.md").read_text())
        self.assertEqual(verification.refinement(self.root, self.sr), result)
        self.assertEqual(stage._read_manifest(self.sr)["rounds"]["evolver"], 1)
        self.apply(self.edit("p2", after=CARD + "Check peers again."))
        with self.assertRaises(ValueError):
            verification.refinement(self.root, self.sr)

    def test_imported_agent_draft_requires_matching_references_without_live_edit(self):
        from evolve import authorship

        self.start()
        self.answers["04"] = BAD

        def run_with_output(sr, case, folder, settings):
            t = self.diagnose(sr, case, folder, settings)
            t["events"] = [call(CMD, "direct measurement")]
            return t

        with patch("evolve.verification.diagnose", side_effect=run_with_output):
            self.replay("source")
        before = stage.knowledge_fingerprint(self.sr, DS)
        packet = verification.refinement(self.root, self.sr)
        response = dict(
            decision="propose",
            rationale="重新比较两次生效的测量",
            references=[
                dict(query=q, side="candidate", event=1, role="support") for q in ("q0000", "q0001")
            ],
            edit=dict(
                kind="OP",
                action="add",
                target="L2/operations/recheck.md",
                before="",
                after="Check recovery and peer changes before ranking.",
            ),
        )
        response_file = self.root / "response.json"
        response_file.write_text(json.dumps(response))

        def draft(name, digest):
            return authorship.draft(self.root, self.sr, name, response_file, digest)

        with self.assertRaises(ValueError):
            draft("proposed", "wrong")
        with self.assertRaises(ValueError):
            draft("../../unsafe", packet["digest"])
        self.assertFalse((self.private / "proposals/proposed").exists())
        self.bed.rename(self.root / "held")
        (self.private / "verification").rename(self.root / "not-for-author")
        record = draft("proposed", packet["digest"])
        self.assertEqual(record["support"], 2)
        self.assertEqual(record["decision"], "propose")
        self.assertNotIn(response["rationale"], json.dumps(record))
        content = self.private / "proposals/proposed"
        self.assertEqual(json.loads((content / "edit.json").read_text()), response["edit"])
        self.assertIn("q0000", (content / "proposal.md").read_text())
        self.assertEqual(stage.knowledge_fingerprint(self.sr, DS), before)
        with self.assertRaises(ValueError):
            draft("proposed", packet["digest"])
        self.apply("proposed")
        self.assertEqual(proposals.audit(self.root, self.sr)[0]["sha256"], record["sha256"])
        self.assertFalse((self.live / "L2/operations/recheck.md").exists())

    def test_abstain_cli_keeps_both_knowledge_and_proposal_inventory_unchanged(self):
        import io
        from contextlib import redirect_stdout

        from evolve import run

        self.prepare()
        self.replay("baseline")
        packet = verification.review(self.root, self.sr, self.sources, brief=True)
        src = self.root / "src.json"
        src.write_text(json.dumps(dict(cases=self.sources)))
        path = self.root / "decision.json"
        path.write_text(
            json.dumps(
                dict(
                    decision="abstain",
                    rationale="private rationale",
                    references=[],
                    edit=dict(kind="", action="", target="", before="", after=""),
                )
            )
        )
        output = io.StringIO()
        with patch.object(run, "_PROJECT_ROOT", self.root), redirect_stdout(output):
            run.main(
                [
                    "--dataset",
                    DS,
                    "stage",
                    "draft",
                    "--stage",
                    self.sr.name,
                    "--proposal",
                    "p1",
                    "--response",
                    str(path),
                    "--source-manifest",
                    str(src),
                    "--brief-digest",
                    packet["digest"],
                ]
            )
        self.assertIn("abstain", output.getvalue())
        self.assertNotIn("private rationale", output.getvalue())
        self.assertFalse((self.private / "proposals/p1").exists())
        self.assertEqual(len(self.calls), 5)

    def test_refine_cli_and_source_integrity(self):
        import io
        from contextlib import redirect_stdout

        from evolve import run

        self.start()
        self.answers["04"] = BAD
        self.replay("source")
        output = io.StringIO()
        with patch.object(run, "_PROJECT_ROOT", self.root), redirect_stdout(output):
            run.main(["--dataset", DS, "stage", "refine", "--stage", self.sr.name])
        self.assertIn("directory", output.getvalue())
        self.assertNotIn("private rationale", output.getvalue())
        wave = self.private / "source_reviews" / self.sr.name / "evolver-1" / "source"
        (wave / "q0000.measurement.json").write_text("{}")
        with self.assertRaises((KeyError, ValueError)):
            verification.refinement(self.root, self.sr)

    def test_isolated_brief_rejects_tampered_workspace_before_reuse(self):
        self.prepare()
        self.replay("baseline")
        out = verification.review(self.root, self.sr, self.sources, brief=True)
        folder = Path(out["directory"])
        (folder / "q0000.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "changed"):
            verification.review(self.root, self.sr, self.sources, brief=True)

    def test_review_follows_successful_path_and_reports_hidden_misses(self):
        from evolve.feedback import source_pair

        ok = make_traj(
            "a",
            "task",
            [GOOD],
            [call("cat tools/peer/README.md", "# peer — investigate"), call(CMD)],
        )
        bad = make_traj("b", "task", [BAD])
        a = ev.build_label(ok, TRUTH, dataset=DS)
        b = ev.build_label(bad, TRUTH, dataset=DS)
        x = source_pair(0, ok, bad, a, b)
        y = source_pair(0, bad, ok, b, a)
        self.assertEqual((x["state"], x["control"]), ("baseline_only", "original"))
        self.assertEqual((y["state"], y["control"]), ("original_only", "baseline"))
        self.assertEqual(x["first_difference"], y["first_difference"])
        self.assertEqual(x["control_only_cards"], {"peer": 1})
        self.assertEqual(y["control_only_cards"], {"peer": 1})
        hidden = ev.build_label(
            bad, dict(reason="mem"), dataset=DS, full_truth=dict(component=GOOD[0], reason="mem")
        )
        both = source_pair(1, bad, bad, hidden, hidden)
        self.assertEqual(both["state"], "hit_both")
        self.assertEqual(both["full_only_misses"], ["component"])

    def test_no_evidence_even_with_baselines_is_blocked(self):
        self.apply(self.edit())
        with (
            patch.dict("os.environ", {"OPSHARNESS_EXPLORATORY_PROMOTE": "1"}),
            self.assertRaises(ValueError),
        ):
            self.promote()

    def test_source_replay_counts_visible_changes_without_exposing_them_to_b(self):
        self.start()

        def observed(*args):
            t = self.diagnose(*args)
            if t["command_args"][8:10] == "04":
                t["events"] = [call("cat knowledge/L2/tools/device_check.md", CARD)]
            else:
                t["events"] = [call("rg --files knowledge", "knowledge/L2/tools/device_check.md")]
            return t

        with patch("evolve.verification.diagnose", side_effect=observed):
            report = self.replay("source")
        self.assertEqual(
            [x["visibility"][0]["status"] for x in report["cases"]], ["content", "path"]
        )
        md = (self.sr / "evolver_selftest_r1.md").read_text()
        self.assertIn("p1", md)
        self.assertIn("1/2", md)
        self.assertNotIn("compare peer activity", md)
        self.assertNotIn("private rationale", json.dumps(report))
        self.assertNotIn("visibility", self.replay("verify"))

    def test_reject_refine_retry_promote(self):
        self.start()
        inner = self.replay("source")
        self.assertTrue(inner["gate"]["strictly_better"])
        self.assertEqual(inner["gains"], ["s4"])
        self.answers["01"] = BAD
        outer = self.replay("verify")
        self.assertFalse(outer["non_regression"])
        self.assertNotIn("private", json.dumps(outer))
        self.assertNotIn(GOOD[0], json.dumps(outer))
        self.assertFalse((self.sr / ".runs").exists())
        with self.assertRaises(ValueError):
            self.promote()
        self.assertFalse((self.live / "L2/tools/device_check.md").exists())
        self.apply(self.edit("p2", after=CARD + "Compare only healthy peers.\n"))
        self.answers["01"] = GOOD
        self.replay("source")
        self.assertTrue(self.replay("verify")["non_regression"])
        self.assertEqual(self.calls[7:10], self.calls[12:15])
        self.assertEqual(len(self.calls), 15)
        promoted = self.promote()
        self.assertEqual(promoted["added"], ["L2/tools/device_check.md"])
        applied = Path(promoted["applied_dir"])
        backup = applied / "_backup_originals"
        self.assertEqual((backup / "L2/rules.md").read_text(), "old rule\n")
        self.assertFalse((backup / "L2/tools/device_check.md").exists())
        self.assertEqual(json.loads((applied / "promotion.json").read_text()), promoted)
        self.assertEqual(json.loads((self.sr / "stage.json").read_text())["status"], "promoted")
        diff = stage.diff_stage(self.root, str(self.sr))
        for kind in ("added", "modified", "deleted"):
            self.assertEqual(diff[kind], [])
        self.assertTrue((self.live / "L2/tools/device_check.md").exists())

    def test_candidate_alias_cannot_buy_a_fresh_diagnosis(self):
        self.start()
        self.replay("source")
        self.replay("source")
        self.assertEqual(len(self.calls), 7)
        self.apply(self.edit("alias"))
        with self.assertRaisesRegex(ValueError, "already measured"):
            self.replay("source")
        self.assertEqual(len(self.calls), 7)
        self.assertEqual(stage._read_manifest(self.sr)["rounds"]["evolver"], 1)

    def test_round_snapshots_retain_prior_proposals_and_block_cycle(self):
        self.start()
        self.replay("source")
        self.apply(self.edit("p2", after=CARD + "Narrower condition."))
        self.replay("source")
        self.apply("p1")
        with self.assertRaisesRegex(ValueError, "already measured"):
            self.replay("source")
        self.assertEqual(len(self.calls), 9)
        receipts = [
            r for r in stage._read_manifest(self.sr)["history"] if r["event"] == "source_candidate"
        ]
        self.assertEqual([r["proposals"][0]["proposal"] for r in receipts], ["p1", "p2"])
        self.assertEqual(len({r["knowledge"] for r in receipts}), 2)
        self.assertNotIn("private rationale", json.dumps(receipts))

    def test_verification_accepts_exact_token_limit_on_promotion(self):
        self.costs["01"] = 1020  # 3,020 tokens across the three verification cases
        self.start()
        self.replay("source")
        self.costs["01"] = 1171  # 3,171 tokens (+5%), with unchanged Top-1
        verdict = self.replay("verify")
        self.assertTrue(verdict["non_regression"])
        self.assertNotIn("total_tokens", verdict)
        path = self.sr / "verifier_gate_r1.json"
        self.assertEqual(verification.read_public_verdict(path, 1), verdict)
        self.assertEqual(self.promote()["verification"], verdict)

    def test_noop_cost_and_measurement_failures(self):
        self.start()
        self.answers["04"] = BAD
        self.assertFalse(self.replay("source")["gate"]["strictly_better"])
        with self.assertRaises(ValueError):
            self.replay("verify")
        self.apply(self.edit("p2", after=CARD + "Short.\n"))
        self.answers["04"] = GOOD
        self.costs["04"] = 1101
        self.assertFalse(self.replay("source")["gate"]["cost_not_increased"])
        self.apply(self.edit("p3", after=CARD + "Shorter.\n"))
        self.costs["04"] = 0
        with self.assertRaises(ValueError):
            self.replay("source")
        with self.assertRaises(ValueError):
            self.promote()

    def test_acceptance_bound_to_knowledge_and_bed(self):
        self.start()
        self.replay("source")
        self.replay("verify")
        self.bcases[1]["task"] += " changed"
        self.write_bed()
        with self.assertRaises(ValueError):
            self.promote()
        self.bcases[1]["task"] = self.bcases[1]["task"].removesuffix(" changed")
        self.write_bed()
        self.apply(self.edit("p2", after=CARD + "Changed.\n"))
        with self.assertRaises(ValueError):
            self.promote()

    def test_exclude_source_incident_and_same_window_and_small_bed(self):
        for key, val in (
            ("incident_id", "incident-4"),
            ("task", self.sources[0]["task"].replace("latency", "delay")),
        ):
            old = self.bcases[0][key]
            self.bcases[0][key] = val
            self.write_bed()
            with self.assertRaises(ValueError):
                self.prepare()
            self.bcases[0][key] = old
        self.bcases.pop()
        self.write_bed()
        with self.assertRaises(ValueError):
            self.prepare()

    def _window_pair(self, left, right):
        src = self.sources[0]
        src["task"] = left + " latency"
        path = Path(src["trajectory"])
        traj = make_traj("d4", src["task"], [BAD])
        path.write_text(json.dumps(traj))
        ev.write_label(path, ev.build_label(traj, TRUTH, dataset=DS))
        self.bcases[0]["task"] = right + " CPU"
        self.write_bed()
        return path

    def _reject_pair(self, left, right):
        self._window_pair(left, right)
        with self.assertRaisesRegex(ValueError, "source and B overlap"):
            self.prepare()
        self.assertEqual(self.calls, [])

    def test_readme_range_cannot_also_enter_bed(self):
        self._reject_pair("2025-01-15 10:00 to 10:30 UTC", "2025-01-15 18:00+08:00 to 18:30+08:00")

    def test_dashed_ranges_cannot_also_enter_bed(self):
        ref = "2025-01-15 10:00 to 10:30 UTC"
        for sep in (" - ", "–", "-"):
            dashed = f"2025-01-15 10:00{sep}10:30 UTC"
            self._reject_pair(ref, dashed)
            self._reject_pair(dashed, ref)

    def test_same_window_with_extra_whitespace(self):
        self._reject_pair("2025-01-15  10:00 to 10:30 UTC", "2025-01-15 18:00+08:00 to 18:30+08:00")

    def test_same_window_with_english_month(self):
        named = "Jan 15, 2025 10:00 UTC to 10:30 UTC"
        self._reject_pair(named, named)

    def test_same_window_with_explicit_seconds(self):
        self._reject_pair("2025-01-15 10:00 to 10:30", "2025-01-15 10:00:00 to 10:30:00")

    def test_different_instants_preserve_source_display_and_id(self):
        local = "2025-01-15T10:00+08:00 to 2025-01-15T10:30+08:00"
        path = self._window_pair(local, "2025-01-15T10:00Z to 2025-01-15T10:30Z")
        self.assertEqual(self.prepare()["verification_queries"], 3)
        source = verification._plan(self.root, self.sr, source_only=False)[-1]["source"][0]
        self.assertEqual(source["window"], ev.load_label(path)["task"]["time_range"])
        self.assertEqual(source["incident_id"], self.sources[0]["incident_id"])

    def test_recheck_disjointness_of_an_older_plan(self):
        self.bcases[0]["task"] = "2024-02-04 10:00:00 to 10:15:00 delay"
        self.write_bed()

        def legacy(task):
            return ev.task_window({"command_args": task})

        with patch.object(ev, "incident_window", legacy, create=True):
            self.prepare()
        with self.assertRaisesRegex(ValueError, "source and B overlap"):
            self.replay("baseline")
        self.assertEqual(self.calls, [])

    def _recheck_dashed_source(self, sep):
        dashed = f"2025-01-15 10:00{sep}10:30 UTC"
        self._window_pair(dashed, "2025-01-15 10:00 to 10:30 UTC")
        current = ev.incident_window

        def legacy(task):
            if task.startswith(dashed):
                return None if sep == "-" else ("2025-01-15 10:00", "2025-01-15 10:30Z")
            return current(task)

        with patch.object(ev, "incident_window", legacy):
            self.prepare()
        with self.assertRaisesRegex(ValueError, "source and B overlap"):
            self.replay("baseline")
        self.assertEqual(self.calls, [])

    def test_frozen_spaced_hyphen_range(self):
        self._recheck_dashed_source(" - ")

    def test_frozen_en_dash_range(self):
        self._recheck_dashed_source("–")

    def test_frozen_compact_hyphen_range(self):
        self._recheck_dashed_source("-")

    def test_ordinary_misses_are_still_counted(self):
        from evolve.measurement import terminal_error

        self.assertTrue(terminal_error({"final_text": '{"status":"failed"}'}))
        for t in (
            make_traj("bad", "symptom", [BAD]),
            {"final_text": "not JSON"},
            {"final_text": '{"1":{"root cause reason":"error"}}'},
        ):
            self.assertFalse(terminal_error(t))

    def test_terminal_error_cannot_buy_cost_only_gain(self):
        self.start()
        self.answers["04"] = BAD

        def failed(sr, case, folder, settings):
            t = self.diagnose(sr, case, folder, settings)
            t["final_text"] = json.dumps({"error": "unavailable"})
            t["stats"].update(input_tokens=5, output_tokens=5)
            return t

        with (
            patch("evolve.verification.diagnose", side_effect=failed),
            self.assertRaises(ValueError),
        ):
            self.replay("source")
        self.assertTrue(
            list(self.private.glob("source_reviews/*/evolver-1/source/incomplete/*.json"))
        )
        self.assertFalse(
            list(self.private.glob("source_reviews/*/evolver-1/source/*.measurement.json"))
        )
        self.assertFalse(self.replay("source")["gate"]["strictly_better"])

    def test_resume_after_partial_wave_and_stale_diagnosis(self):
        self.start()
        self.costs["05"] = 0
        with self.assertRaises(ValueError):
            self.replay("source")
        self.costs["05"] = 1000
        self.replay("source")
        self.assertEqual(len(self.calls), 8)
        self.assertEqual(stage._read_manifest(self.sr)["rounds"]["evolver"], 1)
        self.replay("verify")
        (self.sr / "AGENTS.md").write_text("changed instructions")
        with self.assertRaises(ValueError):
            self.promote()

    def test_reject_tampered_measurement_and_wrong_task(self):
        self.sources[0]["task"] = "latency"
        with self.assertRaises(ValueError):
            self.prepare()
        self.sources[0]["task"] = "2024-02-04 10:00 to 10:15 latency"
        self.start()
        self.replay("source")
        self.replay("verify")
        f = next(self.private.glob("verification/*/verifier-1/bed/*.measurement.json"))
        data = json.loads(f.read_text())
        data["trajectory"]["stats"]["input_tokens"] = 1
        f.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            self.promote()

    def test_cost_only_and_round_ceiling(self):
        self.start()
        self.answers["04"] = BAD
        self.costs["04"] = 999
        self.assertTrue(self.replay("source")["gate"]["strictly_better"])
        for n in (2, 3, 4):
            self.apply(self.edit(f"try{n}", after=CARD + "-" * n))
            if n < 4:
                self.replay("source")
            else:
                with self.assertRaises(ValueError):
                    self.replay("source")

    def test_live_tree_unchanged_after_publication_error(self):
        self.start()
        self.replay("source")
        self.replay("verify")
        with (
            patch("evolve.stage._write_manifest", side_effect=OSError("disk unavailable")),
            self.assertRaises(OSError),
        ):
            self.promote()
        self.assertEqual(stage.knowledge_fingerprint(self.root, DS), self.info["base_fingerprint"])
        self.assertEqual(self.promote()["added"], ["L2/tools/device_check.md"])

    def test_evolver_runs_without_any_access_to_private_verification(self):
        self.start()
        verifier = self.private / "verification"
        verifier.rename(self.root / "hidden")
        self.bed.rename(self.root / "hidden-batch")
        try:
            self.assertTrue(self.replay("source")["gate"]["strictly_better"])
            share = self.private / "source_reviews" / self.sr.name
            public_plan = json.loads((share / "plan.json").read_text())
            self.assertNotIn("bed", public_plan)
            self.assertTrue((share / "evolver-1/source/evaluated/q0000.label.json").is_file())
            for f in share.rglob("*.json"):
                self.assertNotIn("private-1", f.read_text())
                self.assertNotIn("incident-1", f.read_text())
                self.assertNotIn("2024-02-01", f.read_text())
            with self.assertRaises(ValueError):
                self.replay("verify")
        finally:
            (self.root / "hidden").rename(verifier)
            (self.root / "hidden-batch").rename(self.bed)
        self.assertTrue(self.replay("verify")["non_regression"])

    def test_cli_through_codex_json_without_trusted_gate_summaries(self):
        import io
        from contextlib import redirect_stdout
        from subprocess import CompletedProcess

        from evolve import run

        self.mock.stop()
        catalog = self.root / "sources.json"
        catalog.write_text(json.dumps(dict(cases=self.sources)))
        count = 0

        def provider(cmd, **kwargs):
            nonlocal count
            count += 1
            self.assertNotIn(GOOD[0], cmd[-1])
            self.assertNotIn("private-", cmd[-1])
            self.assertFalse((Path(kwargs["cwd"]) / "stage.json").exists())
            events = MeasurementTests.cli_events(self)
            events[0]["thread_id"] = str(count)
            if count == 1:
                events[-2]["item"]["text"] = make_traj("no", "unused", [BAD])["final_text"]
            return CompletedProcess(cmd, 0, "\n".join(map(json.dumps, events)), "")

        def go(action, *args):
            with redirect_stdout(io.StringIO()):
                result = run.main(
                    ["--dataset", DS, "stage", action, "--stage", self.sr.name, *args]
                )
            self.assertEqual(result, 0)

        with (
            patch.object(run, "_PROJECT_ROOT", self.root),
            patch("evolve.stage.subprocess.run", side_effect=provider),
        ):
            go(
                "plan",
                "--source-manifest",
                str(catalog),
                "--agent-cli",
                "codex",
                "--model",
                "example-model",
                "--effort",
                "medium",
            )
            go("replay", "--phase", "baseline")
            go("apply", "--proposal", self.edit())
            go("replay", "--phase", "source")
            go("audit")
            go("replay", "--phase", "verify")
            (self.sr / "verifier_gate_r1.json").write_text("{}")
            go("promote")
        self.assertEqual(count, 10)

class FeedbackTests(unittest.TestCase):
    def test_baseline_scope_keeps_skipped_checks_and_failures_in_the_original_group(self):
        from evolve.feedback import baseline_scope, scope_notes

        def item(before, after, delta, outcome, invalid=False):
            events = {"traces": dict(before=before, after=after)} if before or after else {}
            return dict(
                outcome=outcome,
                stream_events=events,
                token_delta=delta,
                before="top1",
                after="invalid_output" if invalid else "top1",
                case_id="private",
                baseline_tokens=1000,
            )

        cases = [
            item([1, 2, 3], [7, 9], 800, "held"),
            item([1], [], -650, "loss", invalid=True),
            item([], [5], 100, "gain"),
            item([], [], -900, "held"),
        ]
        result = baseline_scope(cases)
        self.assertEqual(set(result), {"traces"})
        used, other = result["traces"]["used"], result["traces"]["other"]
        self.assertEqual((used["n"], used["before"], used["after"]), (2, 4, 2))
        self.assertEqual(
            (used["delta"], used["losses"], used["invalid"], used["removed"]), (150, 1, 1, 1)
        )
        self.assertEqual(
            (other["n"], other["delta"], other["gains"], other["added"]), (2, -800, 1, 1)
        )
        notes = " ".join(scope_notes(result))
        self.assertIn("调用链", notes)
        self.assertIn("+7.50%", notes)
        self.assertIn("-40.00%", notes)
        self.assertNotIn("private", notes + json.dumps(result))
        self.assertEqual(baseline_scope([item([], [], 0, "held")]), {})

    def test_scope_renders_single_group_and_uses_token_totals(self):
        from evolve.feedback import baseline_scope, inspect_pair, render

        cmd = """python3 -c 'import pandas as pd;print(pd.read_csv("traces.csv"))'"""
        a = make_traj("a", "s", [GOOD], [call(cmd), call(cmd)])
        b = make_traj("b", "s", [GOOD], [call(cmd)])
        b["stats"]["input_tokens"] -= 50
        left, right = ev.build_label(a, TRUTH, dataset=DS), ev.build_label(b, TRUTH, dataset=DS)
        row = inspect_pair("item", a, b, left, right)
        info = baseline_scope([row])["traces"]
        self.assertEqual(info["used"]["baseline_tokens"], 1000)
        self.assertEqual(info["other"]["n"], 0)
        gate = ev.compare_batches(
            dict(top1_accuracy=1, mean_total_tokens=1000),
            dict(top1_accuracy=1, mean_total_tokens=950),
        )
        self.assertIn("-5.00%", render(1, [row], gate))

    def test_visibility_requires_successful_public_output(self):
        from evolve.feedback import visibility

        edit = dict(proposal="p", target="L2/playbook.md", after=CARD)
        traj = make_traj(
            "z",
            "t",
            [GOOD],
            [
                dict(kind="text", text=CARD),
                call("cat", CARD, True),
                dict(call("cat", CARD), is_sidechain=True),
                call("cat L2/playbook.md", CARD.splitlines()[0]),
                call("echo " + CARD, "ok"),
            ],
        )
        self.assertEqual(visibility(traj, [edit])[0]["status"], "unseen")
        traj["events"].extend(
            [
                dict(call("ls", "L2/playbook.md"), index=20),
                dict(call("cat", " ".join(CARD.split())), index=25),
            ]
        )
        self.assertEqual(
            visibility(traj, [edit]),
            [dict(proposal="p", status="content", event=25, path_event=20)],
        )
        self.assertEqual(visibility(traj, [dict(edit, after="")])[0]["status"], "unmeasurable")

    def test_rank_loss_is_first_even_if_net_source_gate_passes(self):
        from evolve.feedback import inspect_pair, render

        before = make_traj("a", "s", [GOOD], [call(CMD)])
        after = make_traj(
            "b",
            "s",
            [BAD, GOOD],
            [
                call("cat tools/thing/README.md", "# device_check — device"),
                call(CMD, "error", True),
            ],
        )
        left = ev.build_label(before, TRUTH, dataset=DS)
        right = ev.build_label(after, TRUTH, dataset=DS)
        row = inspect_pair("control", before, after, left, right)
        self.assertEqual(row["outcome"], "loss")
        self.assertEqual(row["after"], "ranking")
        self.assertEqual(row["errors_after"], [2])
        self.assertIn("groupby", row["removed_moves"])
        self.assertEqual(row["new_card_headings"], ["device_check"])
        gain = inspect_pair("target", after, before, right, left)
        report = render(
            1,
            [gain, row],
            ev.compare_batches(
                dict(top1_accuracy=0.4, mean_total_tokens=1000),
                dict(top1_accuracy=0.6, mean_total_tokens=1000),
            ),
        )
        self.assertLess(report.index("control"), report.index("target"))
        self.assertIn("排序", report)
        self.assertNotIn(GOOD[0], report)
        self.assertNotIn(CMD, report)

    def test_visible_advice_can_leave_three_separate_trace_reads(self):
        from evolve.feedback import inspect_pair, render

        cmd = """python3 -c 'import pandas as pd; x=pd.read_csv("private/traces.csv"); y=pd.read_csv("private/span.csv")'"""
        changes = [
            dict(
                proposal="p3",
                target="L2/playbook.md",
                after="Combine onset and distribution measurements.",
            )
        ]
        before = make_traj("a", "s", [GOOD], [call(cmd), call(cmd), call(cmd)])
        after = make_traj(
            "b",
            "s",
            [GOOD],
            [
                call("cat L2/playbook.md", changes[0]["after"]),
                call(cmd),
                call(cmd, "error", True),
                call(cmd),
                call(cmd),
                call(cmd, ""),
                dict(call(cmd), is_sidechain=True),
                call("""python3 -c 'open("metrics.json")'"""),
            ],
        )
        after["stats"]["input_tokens"] = 800
        row = inspect_pair(
            "kept",
            before,
            after,
            ev.build_label(before, TRUTH, dataset=DS),
            ev.build_label(after, TRUTH, dataset=DS),
            changes,
        )
        self.assertEqual(
            row["stream_events"],
            dict(
                traces=dict(before=[1, 2, 3], after=[2, 4, 5]), metrics=dict(before=[], after=[8])
            ),
        )
        gate = ev.compare_batches(
            dict(top1_accuracy=1, mean_total_tokens=1000),
            dict(top1_accuracy=1, mean_total_tokens=900),
        )
        report = render(1, [row], gate)
        self.assertIn("调用链 3 → 3", report)
        self.assertIn("2/4/5", report)
        self.assertIn("指标 0 → 1", report)
        self.assertNotIn("private/", report)

    def test_parseable_but_missing_time_is_distinct_from_a_wrong_time(self):
        from evolve import feedback
        from evolve.mining import classify

        truth = {"root cause occurrence datetime": "2024-02-11 10:04:03"}

        def prediction(name, times):
            t = make_traj(name, "question", [GOOD])
            t["final_text"] = json.dumps(
                {
                    str(i): {
                        "root cause component": GOOD[0],
                        "root cause occurrence datetime": value,
                    }
                    for i, value in enumerate(times, 1)
                }
            )
            return t, ev.build_label(t, [truth], dataset="openrca-bank-telemetry")

        a, left = prediction("a", ["2024-02-11 10:04:03"])
        b, right = prediction("b", [""])
        self.assertTrue(right["prediction"]["parsed"])
        self.assertEqual(classify(right)["unanswered"], ["time"])
        self.assertEqual(classify(right)["route"], "recall")
        self.assertNotIn("unanswered", classify(prediction("c", ["", "2024-02-11 10:10:00"])[1]))
        self.assertNotIn("unanswered", classify(prediction("d", [])[1]))
        pair = feedback.inspect_pair("a", a, b, left, right)
        self.assertEqual(pair["unanswered"], dict(before=[], after=["time"]))
        self.assertEqual(pair["outcome"], "loss")
        self.assertEqual(feedback.parsed_outcomes([pair])["n"], 1)
        self.assertIn("时间", pair["check"])
        self.assertNotIn("时间", feedback.inspect_pair("c", a, a, left, left)["check"])

    def test_group_unanswered_queries_once_and_include_actual_cost(self):
        from evolve import feedback

        cases = [
            dict(unanswered=dict(before=[], after=["reason", "time"]), token_delta=-55),
            dict(unanswered=dict(before=["component"], after=[]), token_delta=14),
            dict(unanswered=dict(before=["time"], after=["time"]), token_delta=21),
            dict(token_delta=12),
        ]
        group = feedback.unanswered_cost(cases)
        self.assertEqual(group, dict(before=2, after=2, n=3, delta=-20, others=12))
        self.assertIsNone(feedback.unanswered_cost([cases[-1]]))
        self.assertIn("解析", feedback.unanswered_note(group))

    def test_invalid_flow_counts_affected_pairs_once_and_checks_which_side_read_data(self):
        from evolve import feedback

        def pair(before, after, read_left=False, read_right=False):
            return dict(
                before=before,
                after=after,
                outcome=feedback.outcome(before == "top1", after == "top1"),
                stream_events=dict(
                    metrics=dict(before=[1] if read_left else [], after=[2] if read_right else [])
                ),
            )

        bad = "invalid_output"
        items = [
            pair(bad, "top1", False, True),
            pair("top1", bad, True, False),
            pair(bad, bad, True, False),
            pair("recall", bad, True, True),
            pair("top1", "top1", True, True),
        ]
        s = feedback.invalid_flow(items)
        self.assertEqual((s["n"], s["gains"], s["losses"], s["both"]), (4, 1, 1, 1))
        self.assertEqual(s["before"], dict(invalid=2, no_stream=1))
        self.assertEqual(s["after"], dict(invalid=3, no_stream=2))
        self.assertIn("所有首位变化", feedback.invalid_note(s))
        s = feedback.invalid_flow(items + [pair("ranking", "top1")])
        self.assertNotIn("所有首位变化", feedback.invalid_note(s))
        self.assertEqual(s["parsed_changes"], 1)
        self.assertIsNone(feedback.invalid_flow([pair("ranking", "top1")]))
        self.assertNotIn(
            "所有首位变化", feedback.invalid_note(feedback.invalid_flow([pair(bad, bad)]))
        )

    def test_recovered_cases_can_mask_losses_in_a_passing_cost_gate(self):
        from evolve.feedback import cost_by_outcome, cost_note, outcome

        rows = []
        for was, now, delta in [(0, 1, 90), (1, 0, -131), (1, 1, -10), (1, 1, 5), (0, 0, 30)]:
            rows.append(dict(outcome=outcome(bool(was), bool(now)), token_delta=delta))
        groups = cost_by_outcome(rows)
        self.assertEqual(groups["held"], dict(n=2, delta=-5))
        self.assertEqual(sum(g["delta"] for g in groups.values()), -16)
        note = cost_note(groups)
        self.assertIn("回退 1 题 -131", note)
        self.assertIn("其余 4 题 +115", note)
        self.assertIn("改善 1 题 +90", note)
        self.assertEqual(cost_note(cost_by_outcome([])), "")

    def test_invalid_output_is_not_credited_as_read_savings(self):
        from evolve.feedback import inspect_pair, render

        valid = make_traj("a", "s", [GOOD], [call(CMD)])
        invalid = dict(
            valid,
            final_text="{}",
            events=[call("ls traces.csv")],
            stats=dict(input_tokens=30, output_tokens=1),
        )
        old = ev.build_label(valid, TRUTH, dataset=DS)
        new = ev.build_label(invalid, TRUTH, dataset=DS)
        rows = [
            inspect_pair("loss", valid, invalid, old, new),
            inspect_pair("held", valid, valid, old, old),
        ]
        gate = ev.compare_batches(
            dict(top1_accuracy=1, mean_total_tokens=1000),
            dict(top1_accuracy=0.5, mean_total_tokens=515.5),
        )
        description = render(1, rows, gate)
        self.assertIn("双方均可解析的 1/2 题合计 token 变化 +0", description)
        self.assertIn("其余 1 题合计 -969", description)
        self.assertIn("首位 100.00% → 50.00%", description)
        self.assertFalse(gate["strictly_better"])
        self.assertIn("均可解析的 0/1", render(1, rows[:1], gate))

    def test_no_claims_about_unobserved_streams(self):
        from evolve.feedback import inspect_pair

        traj = make_traj("a", "s", [GOOD], [call("ls traces.csv"), call("cat README.md")])
        label = ev.build_label(traj, TRUTH, dataset=DS)
        row = inspect_pair("unchanged", traj, traj, label, label)
        self.assertEqual(row["stream_events"], {})

    def test_expensive_preserved_control_flags_repeated_pass(self):
        from evolve.feedback import inspect_pair

        before = make_traj("a", "s", [GOOD], [call(CMD)])
        after = make_traj("b", "s", [GOOD], [call(CMD), call(CMD)])
        after["stats"]["input_tokens"] = 1100
        row = inspect_pair(
            "kept",
            before,
            after,
            ev.build_label(before, TRUTH, dataset=DS),
            ev.build_label(after, TRUTH, dataset=DS),
        )
        self.assertEqual(row["outcome"], "held")
        self.assertEqual(row["token_delta"], 200)
        self.assertIn("groupby", row["repeated_moves"])
        self.assertIn("重复", row["check"])

class PatternTests(unittest.TestCase):
    def test_shell_wrappers_and_code_strings(self):
        import shlex

        from evolve.patterns import operations

        code = """data=pd.read_csv(path,usecols=cols)
data['clock']=pd.to_datetime(data.ts)
print(data.groupby(keys).quantile(.75).nlargest(5))
"""
        expected = ["read_csv", "to_datetime", "groupby", "quantile", "nlargest"]
        cmd = "python3 -c " + shlex.quote(code)
        for text in (
            cmd,
            "/bin/zsh -lc " + shlex.quote(cmd),
            "python - <<'PY'\n" + code + "PY",
            "const r=await tools.exec_command({cmd:" + json.dumps(cmd) + "})",
        ):
            self.assertEqual(operations(text), expected)
        for text in (
            "cat tools/MENU.md",
            "echo 'python -c ...'",
            "python -c 'print(\".groupby().quantile().nlargest()\")'",
            "python -c 'bad syntax'",
            "python3 -c 'def unused(): return x.groupby().quantile().nlargest()'",
        ):
            self.assertEqual(operations(text), [])

    def test_recurring_calculation_requires_independent_success_and_retains_failures(self):
        from evolve.patterns import candidates

        def row(i, route):
            return dict(
                id=str(i),
                route=route,
                split="D+" if route != "recall" else "D-",
                full_only_misses=[],
                steps=[dict(event=1, operations=["read_csv", "groupby", "quantile", "nlargest"])],
            )

        rows = [row(1, "top1"), row(2, "top1"), row(3, "ranking"), row(4, "recall")]
        ids = {"1": "x", "2": "x", "3": "y", "4": "z"}
        self.assertEqual(candidates(rows, ids), [])
        ids["2"] = "q"
        found = candidates(rows, ids)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["support"], 2)
        self.assertEqual(found[0]["controls"], 2)
        self.assertEqual(found[0]["counter_refs"], [["3", 1], ["4", 1]])
        self.assertEqual(found[0]["operations"], ["read_csv", "groupby", "quantile", "nlargest"])

class BindingTests(unittest.TestCase):
    def test_pipeline_environment_change_requires_fresh_baseline(self):
        from evolve.verification import pipeline_identity

        with patch.dict(
            "os.environ", {"OPSHARNESS_CODEX": "/usr/bin/false", "OPSHARNESS_REPLAY_SYSTEM": "bank"}
        ):
            first = pipeline_identity("codex")
            with patch.dict("os.environ", {"OPSHARNESS_REPLAY_SYSTEM": "ob"}):
                self.assertNotEqual(first, pipeline_identity("codex"))
            with patch.dict("os.environ", {"OPSHARNESS_CODEX": "/another"}):
                self.assertNotEqual(first, pipeline_identity("codex"))

class DivergenceTests(unittest.TestCase):
    def test_equal_sets_can_hide_order_or_insertion(self):
        from evolve.patterns import first_difference

        control = [
            {"event": 2, "operations": ["read_csv", "to_datetime"]},
            {"event": 7, "operations": ["groupby", "quantile"]},
            {"event": 9, "operations": ["nlargest"]},
        ]
        reordered = [control[0], control[2], control[1]]
        result = first_difference(control, reordered)
        self.assertEqual(result["kind"], "order")
        self.assertEqual([result["control_event"], result["source_event"]], [7, 9])
        self.assertEqual(first_difference(control, control[:1] + control[2:])["kind"], "skipped")
        self.assertEqual(first_difference(control[:2], control)["kind"], "extra")
        self.assertEqual(first_difference(control, control[1:])["anchor"], None)
        self.assertIsNone(first_difference(control, control))

    def test_match_across_different_command_boundaries_and_unobserved(self):
        from evolve.patterns import first_difference

        a = [{"event": 4, "operations": ["groupby", "quantile"]}]
        b = [{"event": 2, "operations": ["groupby"]}, {"event": 7, "operations": ["quantile"]}]
        self.assertIsNone(first_difference(a, b))
        self.assertIsNone(first_difference(a, [dict(event=3, operations=[], moves=[])]))
        d = first_difference(a, [dict(event=3, operations=["groupby", "median"])])
        self.assertEqual(d["kind"], "changed")
        self.assertEqual(d["anchor"], [4, 3])
        self.assertEqual(d["control_move"], "quantile")
        self.assertEqual(d["source_move"], "median")

class ReuseTests(unittest.TestCase):
    def test_literal_inner_script_detects_repeated_trace_passes(self):
        import shlex

        from evolve.mining import reuse_groups

        scan = "for chunk in pd.read_csv(p, chunksize=100):\n print(chunk.groupby(k).median())"
        script = 'p = "private/traces.csv"; exec(' + repr(scan) + ")"
        cmd = "python3 -c " + shlex.quote(script)
        steps = trace_steps(
            make_traj(
                "local",
                "t",
                [GOOD],
                [
                    call(cmd),
                    call(cmd, "x", True),
                    call("""python3 -c 'pd.read_csv("private/traces.csv")'"""),
                ],
            )
        )
        self.assertEqual(steps[0]["operations"], ["read_csv", "groupby", "median"])
        self.assertEqual(steps[0]["streams"], ["traces"])
        self.assertEqual(reuse_groups(steps), [dict(events=[1, 3], same_code=[])])
        self.assertNotIn("private", json.dumps(steps))

    def test_ignore_dynamic_text_and_nested_literals(self):
        import shlex

        from evolve.patterns import operations

        for script in (
            "print('pd.read_csv(\"traces.csv\")')",
            "exec(other + code)",
            'obj.exec("df.groupby(k)")',
            "exec('exec(\"df.groupby(k)\")')",
            'exec("if:"); print(1)',
        ):
            self.assertEqual(operations("python -c " + shlex.quote(script)), [])
        self.assertEqual(operations("python -c " + shlex.quote('df.mean();exec("if:")')), ["mean"])

    def test_literal_or_variable_path_and_normalized_repetition(self):
        from evolve.mining import reuse_groups

        query1 = "python3 -c 'p=\"private-host/metrics.json\"; print(json.load(open(p)))'"
        query2 = 'python3 -c \'print(json.load(open("private-host/metrics.json"))["cpu"])\''
        query3 = 'python3 -c \'print(json.load(open("other-host/metrics.json"))["cpu"])\''
        t = make_traj(
            "reuse",
            "t",
            [GOOD],
            [
                call(query1),
                call(query2),
                call(query3),
                call(query2.replace("print(", "print( ")),
                call(query1, "failed", True),
            ],
        )
        steps = trace_steps(t)
        self.assertEqual(reuse_groups(steps), [dict(events=[1, 2, 4], same_code=[[2, 4]])])
        self.assertNotIn("private-host", json.dumps(steps))

    def test_no_false_reuse_on_write_or_dynamic_path(self):
        from evolve.mining import reuse_groups

        cmd = 'python3 -c \'open("file","w"); pd.read_csv(dynamic); print(1)\''
        t = make_traj("write", "t", [GOOD], [call(cmd), call(cmd)])
        self.assertEqual(reuse_groups(trace_steps(t)), [])

class ManifestTests(unittest.TestCase):
    def test_generate_task_rows_and_keep_queries(self):
        from evolve.verification import source_manifest

        with TemporaryDirectory() as tmp:
            inputs = []
            for i, q in enumerate(["latency", "latency", "component"]):
                path = Path(tmp) / f"{i}.json"
                original = "2025-04-01 12:05 to 12:30 " + q
                wrapper = "$diagnose " + json.dumps(
                    original
                    + "\n\nOpsHarness dataset binding:\nactive...\nExample 2025-04-06 12:00"
                )
                t = make_traj(str(i), wrapper, [GOOD if i != 0 else BAD])
                path.write_text(json.dumps(t))
                ev.write_label(path, ev.build_label(t, TRUTH, dataset=DS))
                inputs.append(path)
            result = source_manifest(DS, inputs)
            self.assertEqual(len(result), 2)
            self.assertEqual(result[0]["trajectory"], str(inputs[0]))
            self.assertEqual(result[0]["task"], "2025-04-01 12:05 to 12:30 latency")
            self.assertEqual(result[0]["incident_id"], result[1]["incident_id"])
            ev.write_label(
                inputs[1],
                ev.build_label(
                    json.loads(inputs[1].read_text()), dict(reason="memory"), dataset=DS
                ),
            )
            with self.assertRaises(ValueError):
                source_manifest(DS, inputs)

    def _window(self, task):
        row = dict(case_id="b", incident_id="ref", task=task, truth=TRUTH)
        return verification._membership([verification._case(row, DS, False)])["window"]

    def test_window_identity_across_dates_and_offsets(self):
        utc = "2024-02-29T23:50Z to 2024-03-01T00:10Z"
        key = self._window(utc)
        self.assertTrue(key)
        for task in (
            "2024-02-29 23:50 to 00:10 UTC",
            "Feb. 29, 2024 23:50 to 00:10 UTC",
            "February 29 2024 23:50Z to Mar 1, 2024 00:10Z",
            "2024-03-01 07:50+08:00 to 08:10+08:00",
            "2024-03-01 07:50 UTC+8 to 08:10 UTC+8",
            "2024-02-29 23:50+00:00 to 00:10+00:00",
            utc.replace(" to ", "-"),
        ):
            self.assertEqual(self._window(task), key, task)
        plain = self._window(utc.replace("Z", ""))
        self.assertTrue(plain)
        self.assertEqual(self._window("2024-02-29 23:50 to 00:10"), plain)
        self.assertNotEqual(self._window("Feb 29, 2024 23:50 to 00:10"), key)

    def test_whitespace_is_folded_after_stripping_bindings(self):
        key = self._window("2025-01-16T07:50+08:00 to 08:10+08:00")
        self.assertTrue(key)
        for gap in ("  ", "\t", "\n"):
            self.assertEqual(self._window(f"2025-01-15{gap}23:50 to 00:10 UTC"), key)
            self.assertEqual(self._window(f"2025-01-15 23:50 to 00:10{gap}UTC"), key)
        self.assertFalse(self._window("2025-01-15 23:50\nOpsHarness dataset binding: 00:10 UTC"))

    def test_only_shared_date_ranges_inherit_trailing_utc(self):
        key = self._window("2025-01-15T10:00Z to 2025-01-15T10:30Z")
        self.assertTrue(key)
        self.assertEqual(self._window("2025-01-15 18:00+08:00 to 10:30 UTC"), key)
        for text in ("10:00+08:00 to 10:30 UTC", "10:00 to 10:30", "10:00 alert at 10:30 UTC",
                     "10:00 to 10:30 UTC +08:00", "10:00 to 2025-01-15 10:30 UTC",
                     "10:10 UTC to 10:40 UTC", "10:00 UTC to 10:25 UTC"):
            other = self._window("2025-01-15 " + text)
            self.assertTrue(other, text)
            self.assertNotEqual(other, key, text)

    def test_dashed_ranges_share_utc_across_midnight(self):
        key = self._window("2025-01-15T23:50Z to 2025-01-16T00:10Z")
        self.assertTrue(key)
        for sep in (" - ", "–", "-"):
            self.assertEqual(self._window(f"2025-01-15 23:50{sep}00:10 UTC"), key, sep)

    def test_dashed_ranges_preserve_explicit_start_offsets(self):
        key = self._window("2025-01-15 10:00 to 10:30 UTC")
        self.assertTrue(key)
        for start in ("18:00+08:00", "05:00-05:00"):
            self.assertEqual(self._window(f"2025-01-15 {start}-10:30 UTC"), key, start)

    def test_negative_offset_is_not_a_second_clock(self):
        for task in ("2025-01-15T10:00-05:00", "2025-01-15 10:00-10:30"):
            self.assertFalse(self._window(task), task)
            with self.assertRaisesRegex(ValueError, "incident_id required"):
                verification._case(dict(case_id="b", task=task, truth=TRUTH), DS, False)
        task = "2025-01-15 10:00-05:00 to 10:30-05:00"
        shifted = self._window(task)
        self.assertTrue(shifted)
        self.assertEqual(shifted, self._window("2025-01-15 15:00 to 15:30 UTC"))
        self.assertEqual(shifted, self._window(task + " UTC conversion"))
        dated = "2025-01-15 10:00-05:00 UTC to 2025-01-15 10:30-05:00"
        self.assertEqual(shifted, self._window(dated))
        self.assertNotEqual(shifted, self._window("2025-01-15 10:00 to 10:30 UTC"))

    def test_compact_range_does_not_consume_incomplete_offset(self):
        self.assertFalse(self._window("2025-01-15 10:00-10:30 UTC+ 08:00"))

    def test_unsupported_offset_does_not_fall_back_to_utc(self):
        for suffix in ("UTC+530", "UTC+08:5", "UTC+8.5", "UTC+08:60", "UTC+", "UTC-", "UTC+ 08:00"):
            self.assertFalse(self._window("2025-01-15 10:00 to 10:30 " + suffix), suffix)

    def test_subseconds_survive_utc_conversion(self):
        utc = "2024-02-29 23:55:00.125 to 00:05 UTC"
        key = self._window(utc)
        self.assertTrue(key)
        self.assertEqual(self._window("2024-03-01 07:55:00.1250+08:00 to 08:05+08:00"), key)
        self.assertNotEqual(self._window(utc.replace("125", "125000001")), key)

    def test_implicit_id_keeps_lossless_display_only(self):
        def case(task, **extra):
            row = dict(case_id="b", task=task, truth=TRUTH, **extra)
            return verification._case(row, DS, False)

        task = "2025-01-15 10:00 to 10:30 UTC"
        plain = case(task.removesuffix(" UTC"))
        self.assertEqual(plain["incident_id"], " ".join(plain["window"]))
        self.assertEqual(case(task)["window"], plain["window"])
        self.assertEqual(case(task, incident_id="given")["incident_id"], "given")
        local = case("2025-01-15 18:00+08:00 to 18:30+08:00")
        self.assertEqual(case(task)["incident_id"], local["incident_id"])
        utc = case("2025-01-15T10:00Z to 2025-01-15T10:30Z")
        shifted = case("2025-01-15T10:00+08:00 to 2025-01-15T10:30+08:00")
        self.assertEqual(utc["window"], shifted["window"])
        self.assertNotEqual(utc["incident_id"], shifted["incident_id"])
        with self.assertRaisesRegex(ValueError, "incident_id required"):
            case("2024-02-04T10:00:00+08:00")
        self.assertIsNone(case("2024-02-04T10:00:00+08:00", incident_id="mapped")["window"])

    def test_ambiguous_identity_needs_explicit_mapping(self):
        from evolve.verification import source_manifest

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "untimed.json"
            t = make_traj("unknown", "look at this service", [GOOD])
            path.write_text(json.dumps(t))
            ev.write_label(path, ev.build_label(t, TRUTH, dataset=DS))
            with self.assertRaises(ValueError):
                source_manifest(DS, [path])
            t["incident_id"] = "resolved-42"
            path.write_text(json.dumps(t))
            self.assertEqual(source_manifest(DS, [path])[0]["incident_id"], "resolved-42")

class StreamEvidenceTests(unittest.TestCase):
    def test_file_loop_hints_do_not_count_failed_join_or_card(self):
        from evolve.patterns import stream_difference

        overview = call("""python3 -c 'p="private/"
for file in ["metric_app.csv","metric_container.csv"]:
 print(pd.read_csv(p+file).head())'""")
        metric = call("""python3 -c 'print(pd.read_csv("private/metric_container.csv"))'""")
        trace = call("""python3 -c 'print(pd.read_csv("private/trace_span.csv"))'""")
        card = call("cat tools/trace/README.md", "trace_span.csv")
        failed = call(trace["input"]["command"], "failure", True)
        left = trace_steps(make_traj("c", "t", [GOOD], [overview, metric, card, failed, trace]))
        right = trace_steps(make_traj("s", "t", [BAD], [overview, metric, metric]))
        self.assertEqual(left[0]["streams"], ["metrics"])
        self.assertEqual(left[2]["streams"], [])
        self.assertEqual(left[3]["streams"], [])
        result = stream_difference(left, right)
        self.assertEqual(result["control_only"], {"traces": 5})
        self.assertEqual(result["source_only"], {})
        self.assertNotIn("private", json.dumps(result))

    def test_unknown_name_and_literal_text_do_not_create_coverage(self):
        cmd = """python3 -c 'print("trace.csv"); pd.read_csv("unclassified.tsv")'"""
        self.assertEqual(trace_steps(make_traj("z", "task", [GOOD], [call(cmd)]))[0]["streams"], [])

class SemanticMatchTests(unittest.TestCase):
    def test_string_join_and_path_join_are_not_table_joins(self):
        from evolve.patterns import operations

        cmd = """python -c 'df=pd.read_csv(p); x=df.groupby(k); print(" ".join(names),os.path.join(d,f)); x.join(y)'"""
        self.assertEqual(operations(cmd), ["read_csv", "groupby", "join"])

    def test_join_hints_skip_formatting_but_keep_sql_and_tables(self):
        from evolve.mining import trace_steps

        cmds = [
            """python3 -c 's=" ";print(s.join(names))'""",
            """python3 -c 'print(" ".join(names),os.path.join(d,f))'""",
            """python3 -c 'print(x.join(y))'""",
            """duckdb -c 'select * from t inner join b using(k)'""",
        ]
        rows = trace_steps(make_traj("q", "task", [GOOD], [call(cmd) for cmd in cmds]))
        self.assertEqual(["join" in s["moves"] for s in rows], [False, False, True, True])

    def test_different_streams_do_not_share_support(self):
        from evolve.patterns import candidates

        def row(i, source):
            return dict(
                id=i,
                route="top1",
                split="D+",
                full_only_misses=[],
                steps=[
                    dict(event=1, operations=["read_csv", "groupby", "median"], streams=[source])
                ],
            )

        rows = [row("a", "metrics"), row("b", "traces")]
        ids = {"a": "first", "b": "second", "c": "third"}
        self.assertEqual(candidates(rows, ids), [])
        found = candidates(rows + [row("c", "metrics")], ids)
        self.assertEqual(found[0]["streams"], ["metrics"])
        self.assertEqual(found[0]["support"], 2)

    def test_ansi_quoted_python_is_visible_without_executing_any_code(self):
        import shlex

        cmd = r"""OPENBLAS_NUM_THREADS=1 python3 -c $'import pandas as pd\np="folder/"\nx=pd.read_csv(p+"metric_app.csv")\nprint(x.groupby("k").mean())'"""
        cmd = "/bin/zsh -lc " + shlex.quote(cmd)
        step = trace_steps(make_traj("q", "t", [GOOD], [call(cmd)]))[0]
        self.assertEqual(step["streams"], ["metrics"])
        self.assertEqual(step["operations"], ["read_csv", "groupby", "mean"])
        from evolve.patterns import operations

        self.assertEqual(operations(r"""python3 -c $'pd.read_csv(p)'$(echo hello)"""), [])

class ReplayFailureTests(unittest.TestCase):
    def test_empty_routing_turn_is_retained_before_retry_and_never_scored(self):
        from subprocess import CompletedProcess

        reason = "workspace routing discovery timed out"
        lost = [
            dict(type="thread.started", thread_id="lost"),
            dict(type="turn.started"),
            dict(type="error", message=reason),
            dict(type="turn.failed", error=dict(message=reason)),
        ]
        answered = [
            dict(type="thread.started", thread_id="new"),
            dict(type="turn.started"),
            dict(type="item.completed", item=dict(type="agent_message", text="{}")),
            dict(type="turn.completed", usage=dict(input_tokens=111, output_tokens=7)),
        ]
        results = [
            CompletedProcess([], rc, "\n".join(map(json.dumps, events)), "")
            for rc, events in [(1, lost), (0, answered)]
        ]
        with (
            TemporaryDirectory() as temp,
            patch("evolve.stage.subprocess.run", side_effect=results),
            patch("evolve.stage.time.sleep") as sleep,
            patch.dict("os.environ", {"OPSHARNESS_HEADLESS_RETRIES": "1"}),
        ):
            root = Path(temp)
            log = stage._run_one_case(
                root, dict(task="sensitive", case_id="q0000"), root, 300, "fixed", "codex", []
            )
            self.assertEqual(log.get("session_id"), "new")
            self.assertEqual(log["recovered_after_retries"], 1)
            self.assertEqual(log["result_tail"], "{}")
            self.assertEqual(sleep.call_count, 1)
            [archive] = (root / "incomplete").glob("*.jsonl")
            self.assertEqual([json.loads(s) for s in archive.read_text().splitlines()], lost)
            self.assertNotIn("sensitive", archive.read_text())
            self.assertEqual(
                json.loads((root / "trajectories/q0000.json").read_text())["session_id"], "new"
            )

    def test_routing_text_after_a_command_or_message_cannot_enable_retry(self):
        from evolve.measurement import routing_session

        reason = "workspace routing discovery failed"
        start = [dict(type="thread.started", thread_id="t"), dict(type="turn.started")]
        end = [dict(type="turn.failed", error=dict(message=reason))]

        def check(rows):
            return routing_session(map(json.dumps, rows))

        self.assertEqual(check(start + end), "t")
        self.assertIsNone(routing_session(["not JSON"]))
        for item in [
            dict(type="turn.completed"),
            dict(type="item.started"),
            dict(type="item.completed", item=dict(type="agent_message", text=reason)),
            dict(type="item.completed", item=dict(type="command_execution")),
            dict(type="error", message="other"),
        ]:
            self.assertIsNone(check([*start, item, *end]))

    def test_local_stop_after_real_overload_is_not_a_recovery(self):
        from subprocess import CompletedProcess

        failures = [
            CompletedProcess([], 1, "", "HTTP/2 529"),
            CompletedProcess([], 1, "", "RuntimeError: Low disk space"),
        ]
        with (
            TemporaryDirectory() as temp,
            patch("evolve.stage.subprocess.run", side_effect=failures),
            patch("evolve.stage.time.sleep") as sleep,
            patch.dict("os.environ", {"OPSHARNESS_HEADLESS_RETRIES": "2"}),
        ):
            log = stage._run_one_case(
                Path(temp),
                dict(task="task", case_id="q0000"),
                Path(temp),
                300,
                "fixed",
                "codex",
                [],
            )
            sleep.assert_called_once()
            self.assertEqual(log["error_kind"], "low_disk")
            self.assertNotIn("recovered_after_retries", log)

    def test_resource_values_are_not_http_errors(self):
        for text in (
            "Waiting for resources {'load1': 4.04296875}\nRuntimeError: Low disk space",
            "cpu 52.529%, swap free = 429.00M",
            "2026-12-13T16:24:06.529+00:00",
            '{"input_tokens":429,"output_tokens":529}',
            "error id: req_529001",
        ):
            self.assertIsNone(stage._classify_failure(text), text)

    def test_actual_http_failures_still_retry(self):
        for text in (
            "429",
            "HTTP/2 429",
            "unexpected status 429",
            '{"status_code":429}',
            "API error: 429",
            "quota exceeded",
            "rate_limit_exceeded",
        ):
            self.assertEqual(stage._classify_failure(text), "limit", text)
        for text in (
            "529",
            "HTTP/1.1 529",
            "status code: 529",
            '{"code": "529"}',
            "503 service unavailable",
            "network error",
        ):
            self.assertEqual(stage._classify_failure(text), "transient", text)

    def test_prelaunch_disk_stop_does_not_sleep_or_publish_stderr(self):
        from subprocess import CompletedProcess

        failure = CompletedProcess(
            [], 1, "", "private-marker load1=4.04296875\nRuntimeError: Low disk space\n"
        )
        with (
            TemporaryDirectory() as temp,
            patch("evolve.stage.subprocess.run", return_value=failure) as run,
            patch("evolve.stage.time.sleep") as sleep,
            patch("evolve.stage.copy_harness"),
            patch("evolve.prompting.build_diagnose_prompt", return_value="instruction"),
            patch.dict("os.environ", {"OPSHARNESS_HEADLESS_RETRIES": "2"}),
        ):
            settings = dict(dataset=DS, model="fixed", agent_cli="codex", effort="medium")
            with self.assertRaisesRegex(ValueError, "disk space") as caught:
                verification.diagnose(
                    Path(temp), dict(task="task", case_id="q0000"), Path(temp), settings
                )
            self.assertNotIn("private-marker", str(caught.exception))
            run.assert_called_once()
            sleep.assert_not_called()
            log = json.loads((Path(temp) / "q0000.json").read_text())
            self.assertEqual(log["error_kind"], "low_disk")
            self.assertFalse((Path(temp) / "q0000.measurement.json").exists())
            self.assertFalse((Path(temp) / "trajectories").exists())

class ReplayMaterialTests(StageFixture):
    def test_native_diagnosis_excludes_round_reports_and_other_datasets(self):
        for name in (
            "evolver_selftest_r1.md",
            "evolver_selftest_r1.json",
            "notes.md",
            "stage.json.tmp",
            "outcome.csv",
            "verifier_gate_r1.json",
        ):
            (self.sr / name).write_text("private")
        for name in ("configs/other", "configs/" + DS + "/evolve"):
            (self.sr / name).mkdir()
            (self.sr / name / "notes.json").write_text("private")
        (self.sr / "AGENTS.md").write_text("ok")
        (self.sr / "skills" / "evolve").mkdir(parents=True)
        (self.sr / "skills" / "evolve" / "SKILL.md").write_text("ok")

        def runner(clean, case, folder, *rest):
            visible = {p.relative_to(clean).as_posix() for p in clean.rglob("*") if p.is_file()}
            self.assertEqual(
                visible,
                {
                    "AGENTS.md",
                    "skills/evolve/SKILL.md",
                    "configs/" + DS + "/knowledge/L2/rules.md",
                    "tools/_active.json",
                },
            )
            (folder / "trajectories").mkdir()
            (folder / "trajectories/q.json").write_text("{}")
            return dict(returncode=0)

        with patch("evolve.stage._run_one_case", side_effect=runner):
            verification.diagnose(
                self.sr,
                dict(case_id="q"),
                self.root,
                dict(dataset=DS, model="example-model", agent_cli="codex", effort="medium"),
            )
        self.assertTrue((self.sr / "evolver_selftest_r1.md").exists())
