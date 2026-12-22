"""Descriptive statistics for the frozen experiment and exploratory controls."""

from itertools import combinations, product
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from ..inference.questions import flip
from ..statistics import GroupedBootstrap, components
from .archive import KINDS, MAIN, MODELS, SEEDS, VIEWS, Row, Trial, TrialIndex

Tables = dict[str, list[Row]]
Scores = NDArray[np.int8]


class Arm(NamedTuple):
    run: str
    view: str
    swapped: bool = False

    @property
    def label(self) -> str:
        return f"{self.run}.{self.view}" + (".swap" if self.swapped else "")


def reverse_pairs(items: list[Row]) -> list[tuple[int, int]]:
    """Match reversed object roles without using labels or model outputs."""
    pairs = []
    for i, j in combinations(range(len(items)), 2):
        a, b = items[i], items[j]
        if (
            a["type"] == b["type"] == "relation"
            and a["image_id"] == b["image_id"]
            and a["target"] != a["reference"]
            and (a["target"], a["reference"]) == (b["reference"], b["target"])
        ):
            pairs.append((i, j))
    return pairs


def _describe(questions: list[Row], trials: list[Trial]) -> Row:
    n = len(trials)
    labels = {q["id"]: q["answer"] for q in questions}
    calls = np.array([t.call_s for t in trials])
    invalid = sum(t.prediction is None for t in trials)
    correct = sum(t.content == labels[t.id] for t in trials)
    counts = {
        f"correct_{seed}": sum(
            t.content == labels[t.id] for t in trials if t.seed == seed
        )
        for seed in SEEDS
    }
    return dict(
        n=n,
        correct=correct,
        accuracy=correct / n,
        invalid=invalid,
        invalid_rate=invalid / n,
        predicted_A=sum(t.prediction == "A" for t in trials),
        predicted_B=sum(t.prediction == "B" for t in trials),
        gold_B=sum(
            (flip(labels[t.id]) if t.swapped else labels[t.id]) == "B" for t in trials
        ),
        content_B=sum(t.content == "B" for t in trials),
        **counts,
        answer_s=float(calls.mean()),
        median_s=float(np.median(calls)),
        p95_s=float(np.quantile(calls, 0.95)),
        calls_per_s=float(n / calls.sum()),
        generated_tokens_per_s=float(sum(t.tokens for t in trials) / calls.sum()),
        peak_memory_gb=max(t.memory_gb for t in trials),
    )


def _coverage(questions: list[Row], view: str) -> Row:
    area = 0.0
    retained = fallbacks = 0
    for q in questions:
        x1, y1, x2, y2 = q["crops"][view]
        width, height = q["size"]
        area += (x2 - x1) * (y2 - y1) / (width * height)
        if None in q["boxes"].values():
            fallbacks += 1
            continue
        a, b, c, d = q["boxes"]["reference"]
        inside = max(0, min(c, x2) - max(a, x1)) * max(0, min(d, y2) - max(b, y1))
        retained += int(inside / ((c - a) * (d - b)) >= 0.999)
    return {
        "view": view,
        "mean_area_fraction": area / len(questions),
        "full_predicted_reference": retained,
        "fallbacks": fallbacks,
    }


def _swap_metrics(
    question_set: list[Row], before: list[Trial], after: list[Trial]
) -> Row:
    left, right = _describe(question_set, before), _describe(question_set, after)
    labels = {q["id"]: q["answer"] for q in question_set}
    same = letter = both = 0
    for a, b in zip(before, after, strict=True):
        if (
            (a.id, a.seed, a.run, a.view) != (b.id, b.seed, b.run, b.view)
            or a.swapped
            or not b.swapped
        ):
            raise ValueError("Mismatched before/after trial")
        same += int(a.content is not None and a.content == b.content)
        letter += int(a.prediction is not None and a.prediction == b.prediction)
        both += int(a.content == b.content == labels[a.id])
    n = len(before)
    return {
        "n": n,
        "accuracy": left["accuracy"],
        "swapped_accuracy": right["accuracy"],
        "both_orders": both / n,
        "consistency": same / n,
        "same_letter": letter / n,
        "both_correct": both,
        "original_only": left["correct"] - both,
        "swapped_only": right["correct"] - both,
        "neither_correct": n - left["correct"] - right["correct"] + both,
        "consistent_wrong": same - both,
        "original_B": left["predicted_B"],
        "swapped_B": right["predicted_B"],
        "original_gold_B": left["gold_B"],
        "swapped_gold_B": right["gold_B"],
        "invalid": left["invalid"] + right["invalid"],
        "original_s": left["answer_s"],
        "swapped_s": right["answer_s"],
    }


def _reverse(
    items: list[Row], index: TrialIndex, arms: list[Arm]
) -> tuple[list[Row], list[Row]]:
    pairs = reverse_pairs(items)
    output = []
    details = []
    for arm in arms:
        both = opposite = 0
        for (i, j), seed in product(pairs, SEEDS):
            a, b = items[i], items[j]
            if a["answer"] == b["answer"]:
                raise ValueError("Reverse pair with non-opposite labels")
            x = index[*arm, a["id"], seed].content
            y = index[*arm, b["id"], seed].content
            accurate = x == a["answer"] and y == b["answer"]
            consistent = x is not None and y is not None and x != y
            both += int(accurate)
            opposite += int(consistent)
            details.append(
                {
                    "arm": arm.label,
                    "seed": seed,
                    "first": a["source_id"],
                    "second": b["source_id"],
                    "first_content": x,
                    "second_content": y,
                    "first_gold": a["answer"],
                    "second_gold": b["answer"],
                    "both_correct": int(accurate),
                    "opposite_answers": int(consistent),
                }
            )
        n = len(pairs) * len(SEEDS)
        output.append(
            {
                "arm": arm.label,
                "pairs": len(pairs),
                "n": n,
                "both_correct": both,
                "accuracy": both / n,
                "opposite_answers": opposite,
                "consistency": opposite / n,
            }
        )
    return output, details


def _contrasts(bootstrap: GroupedBootstrap, scores: dict[str, Scores]) -> list[Row]:
    records = []

    def compare(scope: str, first: str, second: str, metric: str = "accuracy") -> None:
        left, right = scores[first], scores[second]
        diff = bootstrap.paired(left, right)
        records.append(
            {
                "scope": scope,
                "metric": metric,
                "first": first,
                "second": second,
                "difference_pp": 100 * diff.estimate,
                "low_pp": 100 * diff.low,
                "high_pp": 100 * diff.high,
                "helped": int(np.sum(left > right)),
                "harmed": int(np.sum(left < right)),
                "groups": bootstrap.groups,
                "draws": bootstrap.draws,
                "seed": bootstrap.seed,
            }
        )

    for view in MAIN[1:]:
        compare("main", "main." + view, "main.direct")
    for other in ("expanded", "area_matched"):
        compare("main", "main.pair", "main." + other)
    for view in ("target", "expanded", "pair"):
        compare("main", "main." + view + "_shift", "main." + view)
    for model in MODELS[:3]:
        for first, second in [
            ("duplicate", "direct"),
            ("pair", "duplicate"),
            ("pair", "direct"),
        ]:
            compare("view", model + "." + first, model + "." + second)
        for view in VIEWS:
            key = model + "." + view
            compare("order", key + ".swap", key)
    for view in VIEWS:
        for first, second in (
            ("fixed", "frozen"),
            ("shuffled", "frozen"),
            ("shuffled", "fixed"),
            ("fixed", "fixed_lr1e-4"),
            ("shuffled", "shuffled_lr1e-4"),
        ):
            for suffix, metric in (
                ("", "accuracy"),
                (".swap", "accuracy"),
                (".both", "both_orders"),
                (".consistent", "consistency"),
            ):
                compare(
                    "adapter",
                    f"{first}.{view}{suffix}",
                    f"{second}.{view}{suffix}",
                    metric,
                )
    return records


def _failure_cases(items: list[Row], scores: dict[str, Scores]) -> list[Row]:
    output = []
    for i, q in enumerate(items):
        results: Row = {
            "id": q["id"],
            "source_id": q["source_id"],
            "image": q["image_id"],
            "type": q["type"],
            "answer": q["answer"],
        }
        for model in MODELS[:3]:
            key = model + ".direct"
            results[model + "_both"] = int(scores[key + ".both"][i].sum())
            results[model + "_consistent"] = int(scores[key + ".consistent"][i].sum())
            results[model + "_correct"] = sum(
                int(scores[model + "." + view + order][i].sum())
                for view, order in product(VIEWS, ("", ".swap"))
            )
        output.append(results)
    return output


def analyze(
    items: list[Row], index: TrialIndex, training: Row, *, draws: int, seed: int
) -> Tables:
    groups = components([(q["source_id"], q["image_id"]) for q in items])
    bootstrap = GroupedBootstrap(groups, draws=draws, seed=seed)
    arms = [Arm("main", v) for v in MAIN] + [
        Arm(*x) for x in product(MODELS, VIEWS, (False, True))
    ]
    by_arm = {
        arm: [index[*arm, q["id"], s] for q, s in product(items, SEEDS)] for arm in arms
    }
    shape = (len(items), len(SEEDS))
    labels = {q["id"]: q["answer"] for q in items}
    kinds = {q["id"]: q["type"] for q in items}
    scores: dict[str, Scores] = {}
    main = []
    categories = []
    sessions = []
    for arm, trials in by_arm.items():
        accuracy = np.array(
            [t.content == labels[t.id] for t in trials], dtype=np.int8
        ).reshape(shape)
        scores[arm.label] = accuracy
        interval = bootstrap.estimate(accuracy)
        desc = dict(**_describe(items, trials), low=interval.low, high=interval.high)
        sessions.append(dict(arm=arm.label, **desc))
        if arm.run == "main":
            overhead = sum(
                q["localization_s"] + q["crop_s"][arm.view]
                for q in items
                if arm.view in q["crop_s"]
            ) / len(items)
            main.append(
                dict(view=arm.view, **desc, serial_s=desc["answer_s"] + overhead)
            )
        for kind in KINDS:
            subset = [t for t in trials if kinds[t.id] == kind]
            categories.append(
                dict(arm=arm.label, type=kind, **_describe(items, subset))
            )

    robustness = []
    subsets = []
    for model, view in product(MODELS, VIEWS):
        original = Arm(model, view)
        before = by_arm[original]
        after = by_arm[Arm(model, view, True)]
        key = original.label
        scores[key + ".both"] = scores[key] * scores[key + ".swap"]
        scores[key + ".consistent"] = np.array(
            [
                a.content is not None and a.content == b.content
                for a, b in zip(before, after, strict=True)
            ],
            dtype=np.int8,
        ).reshape(shape)
        interval = bootstrap.estimate(scores[key + ".both"])
        robustness.append(
            dict(
                model=model,
                view=view,
                **_swap_metrics(items, before, after),
                both_low=interval.low,
                both_high=interval.high,
            )
        )
        for kind in KINDS:
            matching = [t for t in before if kinds[t.id] == kind]
            switched = [t for t in after if kinds[t.id] == kind]
            subsets.append(
                dict(
                    model=model,
                    view=view,
                    type=kind,
                    **_swap_metrics(items, matching, switched),
                )
            )
    runs = []
    for row in training["runs"]:
        runs.append(
            dict(
                **row,
                examples_per_s=row["train_rows"] * row["epochs"] / row["wall_s"],
                trainer_trainable_pct=100
                * row["trainable_params"]
                / row["trainer_total_params"],
            )
        )
    reverse, details = _reverse(items, index, arms)
    return {
        "main": main,
        "sessions": sessions,
        "by_type": categories,
        "robustness": robustness,
        "swap_by_type": subsets,
        "coverage": [_coverage(items, v) for v in MAIN[2:]],
        "paired": _contrasts(bootstrap, scores),
        "reverse": reverse,
        "reverse_trials": details,
        "cases": _failure_cases(items, scores),
        "training": runs,
        "losses": training["losses"],
        "synthetic_checks": training["checks"],
    }
