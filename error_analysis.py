"""Annotations for the fixed-order A_REG, seed 17 error panel."""
import numpy as np
import pandas as pd


def error_tables(runs, tables):
    subset = runs.loc[(runs.seed == 17) & runs.model.isin(["R18", "A_REG"]),
                      ["model", "seed", "top1"]].copy()
    subset["images"] = 10_000
    subset["correct"] = (subset.images * subset.top1 / 100).round().astype(int)
    subset["wrong"] = subset.images - subset.correct

    samples = pd.DataFrame([
        [1, 3, "grasshopper", "cockroach", 25.0,
         "Thân côn trùng có màu sẫm, nằm dọc mép lá. Đặc điểm phân biệt ở chân và thân khó thấy."],
        [2, 1, "banana", "guacamole", 8.6,
         "Ảnh cận cảnh cho thấy bề mặt có đốm, chỉ giữ lại một phần đường viền đặc trưng của quả."],
        [2, 3, "king penguin", "snorkel", 39.0,
         "Màu xanh và bối cảnh dưới nước nổi bật. Hình dáng chim thiếu chi tiết rõ ở độ phân giải 64 × 64."],
    ], columns=["panel_row", "panel_col", "true_label", "predicted_label",
                "predicted_class_confidence_pct", "observation"])
    samples.insert(0, "seed", 17)
    samples.insert(0, "model", "A_REG")
    class_recall = pd.DataFrame([
        ["plunger", 9, 50], ["syringe", 11, 50], ["wooden spoon", 11, 50]
    ], columns=["true_label", "correct", "images"])
    class_recall.insert(0, "seed", 17)
    class_recall.insert(0, "model", "A_REG")
    class_recall["recall_pct"] = 100 * class_recall.correct / class_recall.images

    for filename, frame in [
        ("errors_seed17_baseline_vs_combined.csv", subset),
        ("error_examples_a_reg_seed17.csv", samples),
        ("low_recall_classes_a_reg_seed17.csv", class_recall),
    ]:
        frame.to_csv(tables / filename, index=False, encoding="utf-8-sig")
    return subset, samples, class_recall


def rank_confusions(matrix, labels):
    """Rank directed off-diagonal cells by count, then alphabetically."""
    rows = [
        (labels[i], labels[j], int(matrix[i, j]))
        for i, j in zip(*np.nonzero(matrix))
        if i != j
    ]
    return pd.DataFrame(rows, columns=["true_label", "predicted_label", "count"]).sort_values(
        ["count", "true_label", "predicted_label"], ascending=[False, True, True], ignore_index=True
    )


def submatrix_confusions(figure_path, tables):
    """Recover integer cell counts from the original saved confusion-matrix PNG."""
    import hashlib

    from matplotlib import colormaps
    from PIL import Image

    labels = (
        "plunger", "syringe", "wooden spoon", "pop bottle", "pole", "swimming trunks",
        "standard poodle", "bow tie", "reel", "umbrella", "oboe", "bucket", "bannister",
        "hog", "dumbbell",
    )
    sha256 = "d25401603ee8c18a2bca6c9efbe5e247a86d57d41c375d410a46a493f35ee71b"
    expected_diagonal = [9, 11, 11, 12, 13, 14, 15, 15, 15, 16, 16, 17, 17, 18, 18]
    if hashlib.sha256(figure_path.read_bytes()).hexdigest() != sha256:
        raise ValueError("Hình không khớp ma trận nguồn đã đối chiếu.")
    with Image.open(figure_path) as figure:
        rgb = np.asarray(figure.convert("RGB"))

    # Coordinates of cell interiors in this saved 2004 × 803 PNG.
    x = np.rint(1394 + (np.arange(15) + 0.5) * 33).astype(int)
    y = np.rint(115 + (np.arange(15) + 0.5) * 33).astype(int)
    centers = rgb[y[:, None], x]
    for dx, dy in ((-3, -3), (-3, 3), (3, -3), (3, 3)):
        if not np.array_equal(centers, rgb[y[:, None] + dy, x + dx]):
            raise ValueError("Màu ô không đồng nhất ở các điểm lấy mẫu.")

    # Original imshow uses Blues and normalization from zero to 18 counts.
    palette = colormaps["Blues"](np.arange(19) / 18, bytes=True)[:, :3]
    color_to_count = {tuple(color): count for count, color in enumerate(palette)}
    matrix = np.array([[color_to_count[tuple(color)] for color in row] for row in centers])
    if np.diag(matrix).tolist() != expected_diagonal:
        raise ValueError("Đường chéo không khớp số ảnh đúng đối chiếu từ biểu đồ recall.")

    pd.DataFrame(matrix, index=labels, columns=labels).rename_axis("true_label").to_csv(
        tables / "confusion_submatrix_15_a_reg_seed17.csv", encoding="utf-8-sig"
    )
    ranking = rank_confusions(matrix, labels)
    ranking["pct_of_true_class"] = 100 * ranking["count"] / 50
    ranking["model"] = "A_REG"
    ranking["seed"] = 17
    ranking.to_csv(tables / "confusions_submatrix_15_a_reg_seed17_ranked.csv",
                   index=False, encoding="utf-8-sig")
    return ranking


def check_heldout_predictions(contents, manifest, labels, recorded_top1):
    """Check data ordering, class balance and confusion counts against the source."""
    from io import BytesIO

    n_classes = len(labels)
    if n_classes != 200 or len(set(labels)) != n_classes or manifest["classes"] != labels:
        raise ValueError("Thứ tự 200 lớp không khớp split manifest.")
    expected_y = np.array([target for _, target in manifest["final"]])
    if expected_y.shape != (10_000,) or not np.issubdtype(expected_y.dtype, np.integer):
        raise ValueError("Danh sách nhãn heldout không hợp lệ.")
    with np.load(BytesIO(contents), allow_pickle=False) as predictions:
        truth = predictions["y_true"]
        guess = predictions["y_pred"]
        matrix = predictions["confusion"]
    if (
        not np.array_equal(truth, expected_y)
        or guess.shape != truth.shape
        or not np.issubdtype(truth.dtype, np.integer)
        or not np.issubdtype(guess.dtype, np.integer)
        or np.any((truth < 0) | (truth >= n_classes))
        or np.any((guess < 0) | (guess >= n_classes))
        or not np.all(np.bincount(truth, minlength=n_classes) == 50)
    ):
        raise ValueError("Nhãn dự đoán hoặc thứ tự heldout không hợp lệ.")
    computed = np.bincount(truth * n_classes + guess, minlength=n_classes**2)
    if not np.array_equal(matrix, computed.reshape(n_classes, n_classes)):
        raise ValueError("Ma trận nhầm lẫn không khớp 10.000 ảnh dự đoán.")
    if not np.isclose(100 * np.mean(truth == guess), recorded_top1, rtol=0, atol=1e-7):
        raise ValueError("Top-1 của NPZ không khớp result.json.")
    return matrix


def full_confusion_tables(predictions, labels, tables):
    columns = ["model", "seed", "true_label", "predicted_label", "count"]
    by_seed = []
    for (model, seed), matrix in sorted(predictions.items()):
        ranking = rank_confusions(matrix, labels).head(5)
        by_seed.append(ranking.assign(model=model, seed=seed)[columns])
    ranked_by_seed = pd.concat(by_seed, ignore_index=True) if by_seed else pd.DataFrame(columns=columns)
    ranked_by_seed.to_csv(tables / "top5_confusions_full200_by_seed.csv", index=False, encoding="utf-8-sig")

    columns = ["model", "seed_count", "true_label", "predicted_label",
               "count", "mean_count_per_seed", "pct_of_true_class"]
    aggregate = pd.DataFrame(columns=columns)
    if predictions:
        seed_count = len(predictions)
        aggregate = rank_confusions(np.sum(list(predictions.values()), axis=0), labels).head(5)
        aggregate = aggregate.assign(
            model="A_REG",
            seed_count=seed_count,
            mean_count_per_seed=aggregate["count"] / seed_count,
            pct_of_true_class=100 * aggregate["count"] / (50 * seed_count),
        )[columns]
    aggregate.to_csv(tables / "top5_confusions_full200_pooled.csv", index=False, encoding="utf-8-sig")
    return ranked_by_seed, aggregate
