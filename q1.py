"""Paired Plain–Residual analysis from notebook logs and optional result bundles."""
from contextlib import ExitStack
from itertools import product
from pathlib import Path, PurePosixPath
from statistics import mean
import hashlib
import json
import math
from zipfile import ZipFile

import numpy as np
import pandas as pd

from error_analysis import check_heldout_predictions

from analysis import sample_stats


DEPTHS = (10, 18, 34)
SEEDS = (17, 29, 43)
Q1_MODELS = tuple(f"{prefix}{depth}" for depth in DEPTHS for prefix in ("P", "R"))


def digest(value):
    contents = json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(contents).hexdigest()


def observed_pairs(history, tables):
    expected = pd.MultiIndex.from_product(
        [history["model"].unique(), SEEDS, range(1, 41)], names=["model", "seed", "epoch"]
    )
    missing = expected.difference(pd.MultiIndex.from_frame(history[["model", "seed", "epoch"]]))
    missing.to_frame(index=False).to_csv(tables / "epoch_logs_missing.csv", index=False)
    selection = history.loc[history.model.isin(Q1_MODELS) & history.epoch.isin([10, 20, 40])]
    pivot = selection.pivot(index=["seed", "epoch"], columns="model", values="probe_acc")
    rows = []
    for depth, epoch in product(DEPTHS, (10, 20, 40)):
        pair = pivot.xs(epoch, level="epoch")[[f"P{depth}", f"R{depth}"]].dropna()
        plain = pair[f"P{depth}"]
        residual = pair[f"R{depth}"]
        rows.append(dict(depth=depth, epoch=epoch, plain_probe_top1_mean=plain.mean(),
                         residual_probe_top1_mean=residual.mean(), **sample_stats(residual - plain)))
    result = pd.DataFrame(rows)
    result.to_csv(tables / "q1_probe_top1_paired.csv", index=False, float_format="%.6f")
    return result, len(missing)


def first_observed_probe_threshold(history, tables, threshold=80):
    qualifying = history.loc[
        history.model.isin(Q1_MODELS) & history.probe_acc.ge(threshold)
    ]
    epochs = qualifying.groupby(["seed", "model"]).epoch.min().unstack()
    epochs = epochs.reindex(index=SEEDS, columns=Q1_MODELS)
    rows = []
    for depth in DEPTHS:
        plain = epochs[f"P{depth}"]
        residual = epochs[f"R{depth}"]
        paired = (plain - residual).dropna()
        rows.append({
            "depth": depth,
            "threshold_pct": threshold,
            "paired_seeds": len(paired),
            "plain_mean_epoch": plain.loc[paired.index].mean(),
            "residual_mean_epoch": residual.loc[paired.index].mean(),
            "residual_earlier_epochs": paired.mean(),
        })
    result = pd.DataFrame(rows)
    result.to_csv(tables / "q1_probe_first_observed_epoch.csv", index=False, float_format="%.6f")
    epochs.to_csv(tables / "q1_probe_first_observed_epoch_by_seed.csv", float_format="%.6f")
    return result


def bundle_sources(paths, handles):
    for path in map(Path, paths):
        if path.is_dir():
            for manifest in sorted(path.rglob("protocol.json")):
                root = manifest.parent
                members = {item.relative_to(root).as_posix() for item in root.rglob("*")
                           if item.is_file()}
                yield str(root), lambda name: (root / name).read_bytes(), members
        elif path.is_file():
            archive = handles.enter_context(ZipFile(path))
            for protocol in archive.namelist():
                if PurePosixPath(protocol).name != "protocol.json":
                    continue
                prefix = protocol[:-len("protocol.json")]
                members = {name[len(prefix):] for name in archive.namelist()
                           if name.startswith(prefix)}
                yield str(path), lambda name: archive.read(prefix + name), members
        else:
            raise FileNotFoundError(path)


def native_data(paths, evidence):
    """Validate original metrics, histories and A_REG heldout predictions."""
    from io import BytesIO

    expected = {(row["model"], row["seed"]): row["top1"] for row in evidence["runs"]}
    profile = evidence["config"]
    accepted_protocol = None
    results = {}
    histories = {}
    predictions = {}
    labels = []
    with ExitStack() as handles:
        for source, read, members in bundle_sources(paths, handles):
            protocol = json.loads(read("protocol.json"))
            manifest = json.loads(read("split_manifest.json"))
            if digest(manifest) != protocol["split_hash"]:
                raise ValueError(f"Split manifest bị sai checksum trong {source}")
            if protocol["config"] != profile or (accepted_protocol and protocol != accepted_protocol):
                raise ValueError(f"Protocol khác bộ thực nghiệm trong {source}")
            accepted_protocol = protocol
            experiments = {item["name"]: item for item in protocol["experiments"]}
            for model, seed in product((*Q1_MODELS, "A_REG"), SEEDS):
                folder = f"runs/{model}_seed{seed}"
                name = f"{folder}/result.json"
                if name not in members:
                    continue
                key = (model, seed)
                row = json.loads(read(name))
                signature = digest({"protocol": protocol, "experiment": experiments[model], "seed": seed})
                if (
                    (row["name"], row["seed"], row["epochs"], row["n_train"], row["n_dev"], row["n_heldout"])
                    != (model, seed, 40, 90000, 10000, 10000)
                    or row["signature"] != signature
                    or not math.isclose(row["heldout_top1"], expected[key], abs_tol=0.00500001)
                ):
                    raise ValueError(f"Không đối chiếu được số liệu của {name} trong {source}")
                if model == "A_REG":
                    prediction_name = f"{folder}/heldout_predictions.npz"
                    if prediction_name in members:
                        labels = protocol["classes"]
                        matrix = check_heldout_predictions(
                            read(prediction_name), manifest, labels, row["heldout_top1"]
                        )
                        if key in predictions and not np.array_equal(predictions[key], matrix):
                            raise ValueError(f"Dự đoán khác nhau cho {model}/seed {seed}")
                        predictions[key] = matrix
                    continue
                val = row["last_train_ce"]
                if not math.isfinite(val) or val < 0:
                    raise ValueError(f"CE không hợp lệ trong {source}/{name}")
                if key in results and results[key] != val:
                    raise ValueError(f"CE khác nhau cho {model}/seed {seed}")
                results[key] = val
                history_name = f"{folder}/history.csv"
                if history_name in members:
                    history = pd.read_csv(BytesIO(read(history_name)))
                    if history.epoch.tolist() != list(range(1, 41)):
                        raise ValueError(f"History thiếu epoch trong {source}/{history_name}")
                    history = history.assign(model=model, seed=seed)
                    if key in histories and not history.equals(histories[key]):
                        raise ValueError(f"History khác nhau cho {model}/seed {seed}")
                    histories[key] = history
    if paths and accepted_protocol is None:
        raise ValueError("Các gói đã chọn thiếu protocol.json.")
    return results, histories, predictions, labels


def final_train_ce(results, histories, tables):
    rows = []
    summary = []
    for depth in DEPTHS:
        paired_plain = []
        paired_residual = []
        pairs = []
        for seed in SEEDS:
            plain = results.get((f"P{depth}", seed))
            residual = results.get((f"R{depth}", seed))
            complete = plain is not None and residual is not None
            delta = plain - residual if complete else None
            rows.append(dict(depth=depth, seed=seed, plain_ce=plain, residual_ce=residual,
                             plain_minus_residual_ce=delta, pair_available=complete))
            if complete:
                paired_plain.append(plain)
                paired_residual.append(residual)
                pairs.append(delta)
        stats = sample_stats(pairs) if len(pairs) > 1 else {
            "n": len(pairs), "mean": pairs[0] if pairs else None,
            "sd": None, "ci_low": None, "ci_high": None
        }
        summary.append(dict(
            depth=depth,
            plain_ce_mean=mean(paired_plain) if pairs else None,
            residual_ce_mean=mean(paired_residual) if pairs else None,
            **stats,
            all_seeds_available=len(pairs) == len(SEEDS),
        ))

    evidence_by_seed = pd.DataFrame(rows)
    paired_summary = pd.DataFrame(summary)
    evidence_by_seed.to_csv(tables / "q1_final_train_ce_by_seed.csv", index=False)
    paired_summary.to_csv(tables / "q1_final_train_ce.csv", index=False)
    if histories:
        pd.concat(histories.values(), ignore_index=True).to_csv(tables / "q1_native_history.csv", index=False)
    return evidence_by_seed, paired_summary
