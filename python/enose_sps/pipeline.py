from pathlib import Path
import re
import numpy as np
import pandas as pd
import h5py
from scipy import signal
from sklearn.model_selection import LeaveOneOut, LeaveOneGroupOut, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import Ridge
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, r2_score, mean_squared_error, silhouette_samples, silhouette_score

from .dsp import response_features, savgol_filter, hampel_filter
from .loaders import audit_calibration_file, read_calibration_records


def channel_features(x):
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    values = []
    for column in range(x.shape[1]):
        channel = x[:, column]
        channel = channel[np.isfinite(channel)]
        if len(channel) == 0:
            values.extend([0.0] * 5)
            continue
        slope = np.diff(channel) if len(channel) > 1 else np.array([0.0])
        values.extend([
            float(np.mean(channel)), float(np.min(channel)), float(np.max(channel)),
            float(np.max(slope)), float(np.sum(channel)),
        ])
    return np.asarray(values)


def classify_with_groups(X, y, groups, method="lda"):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    groups = np.asarray(groups)
    unique_groups = np.unique(groups)
    if len(unique_groups) < 2:
        return np.nan, np.nan
    classifier = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto") if method == "lda" else KNeighborsClassifier(n_neighbors=min(3, len(unique_groups)-1))
    pipe = Pipeline([("scale", StandardScaler()), ("model", classifier)])
    cv = LeaveOneGroupOut()
    scores = cross_val_score(pipe, X, y, groups=groups, cv=cv, scoring="accuracy")
    return float(np.mean(scores)), float(np.std(scores))


def chance_accuracy(y):
    proportions = pd.Series(np.asarray(y)).value_counts(normalize=True).to_numpy()
    return float(np.sum(proportions ** 2)) if len(proportions) else np.nan


def stratified_model(X, y, method="lda", folds=5):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    counts = pd.Series(y).value_counts()
    if counts.min() < 2:
        return np.nan, np.nan
    classifier = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto") if method == "lda" else KNeighborsClassifier(n_neighbors=3)
    pipe = Pipeline([("scale", StandardScaler()), ("model", classifier)])
    cv = StratifiedKFold(n_splits=min(folds, int(counts.min())), shuffle=True, random_state=42)
    scores = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")
    return float(np.mean(scores)), float(np.std(scores))


def ridge_leave_one_out(X, y):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(X) < 3:
        return np.nan, np.nan
    model = Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=1.0))])
    predictions = np.zeros(len(y))
    loo = LeaveOneOut()
    for train, test in loo.split(X):
        model.fit(X[train], y[train])
        predictions[test] = model.predict(X[test])
    rmse = float(np.sqrt(np.mean((predictions-y)**2)))
    r2 = float(r2_score(y, predictions))
    return r2, rmse


def beef_analysis(root):
    path = Path(root) / "Dataset for electronic nose from various beef cuts" / "e-nose_dataset_12_beef_cuts.xlsx"
    frames = pd.read_excel(path, sheet_name=None)
    X, y, groups = [], [], []
    for cut_name, frame in frames.items():
        sensor_columns = [c for c in frame.select_dtypes(include=[np.number]).columns if c not in ("Minute", "TVC", "Label")]
        values = frame[sensor_columns].to_numpy(dtype=float)
        labels = frame["Label"].to_numpy(dtype=int)
        valid = np.isfinite(values).all(axis=1) & np.isfinite(labels)
        X.extend(values[valid])
        y.extend(labels[valid].tolist())
        groups.extend([cut_name] * int(valid.sum()))
    results = []
    for method in ("knn", "lda"):
        mean, std = classify_with_groups(X, y, groups, method)
        results.append({"dataset":"beef", "model":method, "accuracy_mean":mean, "accuracy_std":std, "chance_accuracy":chance_accuracy(y), "features":"raw", "validation":"leave-one-cut-out"})
    return results, np.asarray(X), np.asarray(y), np.asarray(groups)


def pork_analysis(root):
    folder = Path(root) / "The dataset for pork adulteration from electronic nose system" / "Data_Pork_Adulteration"
    X, y, groups = [], [], []
    for path in sorted(folder.glob("*.csv")):
        frame = pd.read_csv(path, header=None)
        data = frame.to_numpy(dtype=float)
        if data.shape[1] < 8:
            continue
        composition = path.stem.split("_")[0]
        repeat = path.stem.split("_")[-1]
        X.append(channel_features(data[:, :8]))
        y.append(composition)
        groups.append(repeat)
    X, y, groups = np.asarray(X), np.asarray(y), np.asarray(groups)
    results = []
    for method in ("knn", "lda"):
        mean, std = classify_with_groups(X, y, groups, method)
        results.append({"dataset":"pork", "model":method, "accuracy_mean":mean, "accuracy_std":std, "chance_accuracy":chance_accuracy(y), "features":"raw", "validation":"leave-one-repeat-out"})
    return results, X, y, groups


def nh3h2_analysis(root):
    path = Path(root) / "NH3H2 Gas mixture dataset for Electronic Nose system" / "Private Dataset mix NH3H2.csv"
    frame = pd.read_csv(path)
    X, y = [], []
    for label, group in frame.groupby("Label"):
        features = group[[c for c in group.columns if c.startswith("feature")]].to_numpy(dtype=float)
        vector = []
        for channel in features.T:
            baseline = float(np.median(channel[:max(1, len(channel) // 10)]))
            response = np.maximum(channel - baseline, 0.0)
            peak = float(np.max(response))
            area = float(np.trapezoid(response))
            vector.extend([np.log1p(peak), area])
        X.append(vector)
        y.append(float(group[["Gas A", "Gas B"]].mean(axis=1).iloc[0]))
    X = np.asarray(X)
    y = np.asarray(y)
    r2, rmse = ridge_leave_one_out(X, y)
    return [{
        "dataset":"nh3h2", "model":"ridge-log-peak-area", "r2":r2, "rmse":rmse,
        "validation":"leave-one-mixture-out", "features":"log1p(peak-baseline), positive response area",
    }], X, y


def explosives_analysis(root):
    folder = Path(root) / "Mixed explosives dataset" / "mixed_explosives_dataset"
    with h5py.File(folder / "sensors_data_augmented.h5", "r") as handle:
        data = handle["dataset_1"][()]
    labels = (folder / "binary_labels_augmented.txt").read_text().strip().splitlines()
    y = np.asarray(labels)
    time_features = []
    dft_features = []
    for record in data:
        record = np.asarray(record, dtype=float)
        time_vector = []
        dft_vector = []
        for channel in record:
            slope = np.diff(channel)
            time_vector.extend([
                float(np.mean(channel)), float(np.min(channel)),
                float(np.max(channel)), float(np.max(np.abs(slope))),
            ])
            magnitude = np.abs(np.fft.rfft(channel - np.mean(channel)))
            dft_vector.extend(magnitude[1:9])
        time_features.append(time_vector)
        dft_features.append(dft_vector)

    results = []
    for representation, X in (("time-4-per-channel", time_features), ("dft-8-bin-per-channel", dft_features)):
        for method in ("knn", "lda"):
            mean, std = stratified_model(X, y, method)
            results.append({
                "dataset":"explosives", "model":method, "features":representation,
                "accuracy_mean":mean, "accuracy_std":std, "chance_accuracy":chance_accuracy(y),
                "validation":"stratified-5fold",
            })
    return results, np.asarray(time_features), y


def ob_analysis(root):
    folder = Path(root) / "Staircase thermal modulation artificial OB dataset"
    raw = pd.read_excel(folder / "data.xlsx").to_numpy(dtype=float)
    y = pd.read_excel(folder / "label.xlsx").to_numpy(dtype=float).ravel()
    X = raw.reshape(len(raw), 30, 15)
    derivative = np.apply_along_axis(
        lambda trace: savgol_filter(trace, 5, 2, deriv=1, delta=0.2),
        -1,
        X,
    ).reshape(len(raw), -1)
    results = []
    for representation, features in (("raw-450", raw), ("SG-derivative-per-volt", derivative)):
        for method in ("knn", "lda"):
            mean, std = stratified_model(features, y, method)
            results.append({
                "dataset":"ob", "model":method, "features":representation,
                "accuracy_mean":mean, "accuracy_std":std, "chance_accuracy":chance_accuracy(y),
                "validation":"stratified-5fold",
            })
    return results, X.reshape(len(raw), -1), y


def fruit_analysis(root):
    folder = Path(root) / "MOS-Based Gas and NIR Spectral Sensors Data for Quality Analysis of Fruits and Vegetables" / "Dataset"
    records = {}
    for path in folder.rglob("*.csv"):
        frame = pd.read_csv(path)
        if "value" not in frame or "label" not in frame:
            continue
        commodity = re.search(r"-(apple|banana|mango|orange|strawberry|bellpepper|carrot|cucumber|potato|tomato)\.csv$", path.name)
        commodity = commodity.group(1) if commodity else path.stem
        sensor = path.stem
        for _, row in frame.iterrows():
            session = str(row["feed_id"]) if pd.notna(row["feed_id"]) else str(row["id"])
            key = (commodity, session)
            values = []
            if isinstance(row["value"], str):
                values = [float(v) for v in re.findall(r"[-+]?[0-9]*\.?[0-9]+", row["value"])]
            records.setdefault(key, {"sensors":{}, "label":row["label"]})["sensors"][sensor] = values
    X, y, groups = [], [], []
    for (commodity, session), record in records.items():
        vector = []
        for sensor in sorted(record["sensors"]):
            values = np.asarray(record["sensors"][sensor], dtype=float)
            vector.extend([float(np.mean(values)) if len(values) else 0.0, float(np.min(values)) if len(values) else 0.0, float(np.max(values)) if len(values) else 0.0])
        if vector:
            X.append(vector)
            y.append(record["label"])
            groups.append(commodity)
    X, y, groups = np.asarray(X), np.asarray(y), np.asarray(groups)
    results = []
    for method in ("knn", "lda"):
        mean, std = classify_with_groups(X, y, groups, "lda" if method == "lda" else "knn")
        results.append({
            "dataset":"fruit", "model":method, "accuracy_mean":mean, "accuracy_std":std,
            "chance_accuracy":chance_accuracy(y), "features":"MOS+NIR summary",
            "validation":"leave-one-commodity-out",
        })
    return results, X, y, groups


def calibration_analysis(root):
    folder = Path(root) / "Calibration chemicals selection for electronic noses based on Silhouette coefficient" / "data" / "dataset"
    batch_data = {"batch1": [], "batch2": []}
    batch_labels = {"batch1": [], "batch2": []}
    invalid_files = []
    files_audited = 0
    files_parsed = 0
    saturation_values = 0
    numeric_values = 0
    saturation_threshold = 0.01

    for batch_folder, batch_name in (("jiaozhun", "batch1"), ("jiaozhdf", "batch2")):
        for path in sorted((folder / batch_folder).glob("*.txt")):
            match = re.match(r"(20\d{6})-(.+)-(\d+)-?ppm-(\d+)\.txt", path.name)
            if not match:
                continue
            files_audited += 1
            audit = audit_calibration_file(path, saturation_threshold)
            saturation_values += audit["saturation_values"]
            numeric_values += audit["numeric_values"]
            if audit["numeric_values"]:
                files_parsed += 1
            if audit["invalid"]:
                invalid_files.append({
                    "path": str(path.relative_to(folder)),
                    "saturation_values": audit["saturation_values"],
                    "numeric_values": audit["numeric_values"],
                    "saturation_fraction": audit["saturation_fraction"],
                })
                continue

            chemical = match.group(2)
            rows = [values for _, values in read_calibration_records(path, sensors=("P13",))]
            if not rows:
                continue
            data = np.asarray(rows, dtype=float)

            data = np.where(data == -5000, np.nan, data)
            cleaned = data.copy()
            for column in range(cleaned.shape[1]):
                channel = cleaned[:, column]
                finite = np.isfinite(channel)
                if finite.sum() < 5:
                    continue
                channel = hampel_filter(channel[finite], width=9, nsigma=3.0)
                channel = savgol_filter(channel, window_length=11, polyorder=2)
                cleaned[np.flatnonzero(finite), column] = channel

            finite_mask = np.isfinite(cleaned).all(axis=1)
            cleaned = cleaned[finite_mask]
            if len(cleaned) == 0:
                continue
            step = max(1, len(cleaned) // 20)
            feature_rows = cleaned[::step]
            feature_vector = []
            for row in feature_rows[:20]:
                feature_vector.extend(row[:46])
            if len(feature_vector) < 920:
                feature_vector.extend([0.0] * (920-len(feature_vector)))
            batch_data[batch_name].append(np.asarray(feature_vector[:920], dtype=float))
            batch_labels[batch_name].append(chemical)

    train_X = np.asarray(batch_data["batch1"])
    train_y = np.asarray(batch_labels["batch1"])
    test_X = np.asarray(batch_data["batch2"])
    test_y = np.asarray(batch_labels["batch2"])

    model = Pipeline([("scale", StandardScaler()), ("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))])
    if len(train_X) and len(test_X) and len(np.unique(train_y)) > 1:
        common = sorted(set(train_y) & set(test_y))
        train_mask = np.isin(train_y, common)
        test_mask = np.isin(test_y, common)
        model.fit(train_X[train_mask], train_y[train_mask])
        predictions = model.predict(test_X[test_mask])
        accuracy = float(np.mean(predictions == test_y[test_mask]))
    else:
        accuracy = np.nan

    all_X = np.vstack([train_X, test_X]) if len(train_X) and len(test_X) else np.asarray([])
    all_y = np.asarray(train_y.tolist() + test_y.tolist())
    finite = np.isfinite(all_X).all(axis=1) if all_X.size else np.array([], dtype=bool)
    if all_X.size and finite.sum() >= 3 and len(np.unique(all_y[finite])) >= 2:
        silhouette = float(silhouette_score(StandardScaler().fit_transform(all_X[finite]), all_y[finite]))
        per_chemical = {}
        samples = silhouette_samples(StandardScaler().fit_transform(all_X[finite]), all_y[finite])
        for chemical in np.unique(all_y[finite]):
            per_chemical[chemical] = float(np.mean(samples[all_y[finite] == chemical]))
    else:
        silhouette = np.nan
        per_chemical = {}

    result = {"dataset":"calibration", "model":"lda-hampel-sg", "accuracy_mean":accuracy,
              "accuracy_std":0.0, "validation":"train-batch1-test-batch2",
              "chance_accuracy":chance_accuracy(test_y),
              "features":"Hampel+SG",
              "silhouette_mean":silhouette, "silhouette_per_chemical":per_chemical,
              "invalid_files":invalid_files, "invalid_file_count":len(invalid_files),
              "saturation_threshold":saturation_threshold,
              "files_audited":files_audited, "files_parsed":files_parsed,
              "numeric_values_audited":numeric_values,
              "saturation_values_audited":saturation_values}
    return [result], all_X, all_y


def pca_2d(X, title):
    X = np.asarray(X, dtype=float)
    if X.shape[0] < 2:
        return np.empty((0, 2))
    widths = np.max(X, axis=0) - np.min(X, axis=0)
    X = X[:, widths > 1e-12]
    if X.shape[1] == 0:
        return np.empty((0, 2))
    return PCA(n_components=2).fit_transform(StandardScaler().fit_transform(X))
