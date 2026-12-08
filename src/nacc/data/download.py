"""Download and extract the five benchmark gene-expression datasets in pure Python."""

from __future__ import annotations

import csv
import io
import re
import tarfile
from collections import Counter
from pathlib import Path
from typing import Tuple

import numpy as np
import rdata
import requests

from nacc.config import RAW_DATA_DIR

LUNG_URL = "https://file.biolab.si/biolab/supp/bi-cancer/projections/_datasets/lung.tab"


def _fetch_bytes(url: str, timeout: int = 120) -> bytes:
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    return resp.content


def _resolve_cran_tarball_url(package: str) -> str:
    index_url = f"https://cran.r-project.org/web/packages/{package}/index.html"
    html = requests.get(index_url, timeout=60).text
    match = re.search(rf"({re.escape(package)}_[\d.\-]+\.tar\.gz)", html)
    if not match:
        raise RuntimeError(f"Could not find CRAN tarball link for {package}")
    return f"https://cran.r-project.org/src/contrib/{match.group(1)}"


def _resolve_bioc_tarball_url(package: str) -> str:
    index_url = f"https://bioconductor.org/packages/release/data/experiment/html/{package}.html"
    html = requests.get(index_url, timeout=60).text
    match = re.search(rf"({re.escape(package)}_[\d.\-]+\.tar\.gz)", html)
    if not match:
        raise RuntimeError(f"Could not find Bioconductor tarball link for {package}")
    return f"https://bioconductor.org/packages/release/data/experiment/src/contrib/{match.group(1)}"


def _patch_rdata_prom() -> None:
    """Allow rdata to skip R PROM (promise) objects inside Bioconductor ExpressionSets."""
    from rdata.conversion._conversion import SimpleConverter
    from rdata.parser import RObjectType

    if getattr(SimpleConverter._convert_next, "_nacc_patched", False):
        return
    orig = SimpleConverter._convert_next

    def _safe_convert_next(self, r_obj, *args, **kwargs):
        if getattr(r_obj, "info", None) and r_obj.info.type == RObjectType.PROM:
            return None
        return orig(self, r_obj, *args, **kwargs)

    _safe_convert_next._nacc_patched = True  # type: ignore[attr-defined]
    SimpleConverter._convert_next = _safe_convert_next  # type: ignore[method-assign]


def _read_rda_from_tarball(tarball_bytes: bytes, data_filename_hint: str) -> dict:
    _patch_rdata_prom()
    with tarfile.open(fileobj=io.BytesIO(tarball_bytes), mode="r:gz") as tf:
        for member in tf.getmembers():
            lname = member.name.lower()
            if member.isfile() and lname.endswith((".rda", ".rdata")) and data_filename_hint.lower() in lname:
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                return rdata.read_rda(io.BytesIO(fobj.read()))
    raise FileNotFoundError(f"Could not find {data_filename_hint} in package tarball")


def _make_unique_ids(ids: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out: list[str] = []
    for raw in ids:
        s = str(raw)
        if s not in seen:
            seen[s] = 0
            out.append(s)
        else:
            seen[s] += 1
            out.append(f"{s}.{seen[s]}")
    return out


def _export_dataset(
    name: str,
    X: np.ndarray,
    y: np.ndarray | list,
    feature_names: list[str] | None = None,
    sample_ids: list[str] | None = None,
    output_root: Path = RAW_DATA_DIR,
) -> Path:
    out_dir = output_root / name
    out_dir.mkdir(parents=True, exist_ok=True)

    X_arr = np.asarray(X, dtype=float)
    y_arr = [str(v).strip() for v in y]
    if X_arr.shape[0] != len(y_arr):
        raise ValueError(f"{name}: X rows ({X_arr.shape[0]}) != y length ({len(y_arr)})")

    if feature_names is None:
        feature_names = [f"feature_{i + 1}" for i in range(X_arr.shape[1])]
    else:
        feature_names = [str(c).strip() for c in feature_names]

    if sample_ids is None:
        sample_ids = [f"sample_{i + 1}" for i in range(X_arr.shape[0])]
    sample_ids = _make_unique_ids(sample_ids)

    with open(out_dir / "X.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id"] + feature_names)
        for sid, row in zip(sample_ids, X_arr):
            writer.writerow([sid] + row.tolist())

    with open(out_dir / "y.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id", "label"])
        for sid, lbl in zip(sample_ids, y_arr):
            writer.writerow([sid, lbl])

    missing = int(np.isnan(X_arr).sum())
    counts = Counter(y_arr)
    counts_str = "\n".join(f"  {k}: {v}" for k, v in sorted(counts.items()))
    (out_dir / "metadata.txt").write_text(
        f"Dataset: {name}\n"
        f"Samples: {X_arr.shape[0]}\n"
        f"Features: {X_arr.shape[1]}\n"
        f"Missing feature values: {missing}\n"
        f"Class distribution:\n{counts_str}\n",
        encoding="utf-8",
    )
    return out_dir


def _extract_expressionset(eset) -> Tuple[np.ndarray, list[str], list[str], dict]:
    """Extract (X [samples x features], sample_ids, feature_names, pheno_dict) from an rdata-parsed ExpressionSet."""
    from collections.abc import Mapping

    assay_data = eset["assayData"] if isinstance(eset, Mapping) else eset.assayData
    exprs_xr = assay_data["exprs"]

    if hasattr(exprs_xr, "coords"):
        dims = list(exprs_xr.dims)
        feature_names = [str(v) for v in exprs_xr.coords[dims[0]].values]
        sample_ids = [str(v) for v in exprs_xr.coords[dims[1]].values]
        X = np.asarray(exprs_xr.values, dtype=float).T
    else:
        arr = np.asarray(exprs_xr, dtype=float)
        X = arr.T
        feature_names = [f"feature_{i + 1}" for i in range(X.shape[1])]
        sample_ids = [f"sample_{i + 1}" for i in range(X.shape[0])]

    pheno = eset["phenoData"] if isinstance(eset, Mapping) else eset.phenoData
    pheno_data = pheno["data"] if isinstance(pheno, Mapping) else pheno.data
    return X, sample_ids, feature_names, pheno_data


def download_prostate(output_root: Path = RAW_DATA_DIR) -> Path:
    url = _resolve_cran_tarball_url("sda")
    parsed = _read_rda_from_tarball(_fetch_bytes(url), "singh2002")
    obj = parsed["singh2002"]
    x_xr = obj["x"]
    X = np.asarray(x_xr.values if hasattr(x_xr, "values") else x_xr, dtype=float)
    sample_ids = None
    feature_names = None
    if hasattr(x_xr, "coords"):
        dims = list(x_xr.dims)
        sample_ids = [str(v) for v in x_xr.coords[dims[0]].values]
        feature_names = [str(v) for v in x_xr.coords[dims[1]].values]
    y = obj["y"]
    return _export_dataset("prostate", X, y, feature_names, sample_ids, output_root)


def download_srbct(output_root: Path = RAW_DATA_DIR) -> Path:
    url = _resolve_cran_tarball_url("plsgenomics")
    parsed = _read_rda_from_tarball(_fetch_bytes(url), "SRBCT")
    obj = parsed["SRBCT"]
    x_xr = obj["X"]
    X = np.asarray(x_xr.values if hasattr(x_xr, "values") else x_xr, dtype=float)
    sample_ids = None
    feature_names = None
    if hasattr(x_xr, "coords"):
        dims = list(x_xr.dims)
        sample_ids = [str(v) for v in x_xr.coords[dims[0]].values]
        feature_names = [str(v) for v in x_xr.coords[dims[1]].values]
    y = obj["Y"]
    return _export_dataset("srbct", X, y, feature_names, sample_ids, output_root)


def download_leukemia(output_root: Path = RAW_DATA_DIR) -> Path:
    url = _resolve_bioc_tarball_url("golubEsets")
    parsed = _read_rda_from_tarball(_fetch_bytes(url), "Golub_Merge")
    X, sample_ids, feature_names, pheno_data = _extract_expressionset(parsed["Golub_Merge"])
    y = list(pheno_data["ALL.AML"])
    return _export_dataset("leukemia", X, y, feature_names, sample_ids, output_root)


def download_colon(output_root: Path = RAW_DATA_DIR) -> Path:
    url = _resolve_cran_tarball_url("plsgenomics")
    parsed = _read_rda_from_tarball(_fetch_bytes(url), "Colon")
    obj = parsed["Colon"]
    x_xr = obj["X"]
    X = np.asarray(x_xr.values if hasattr(x_xr, "values") else x_xr, dtype=float)
    sample_ids = None
    feature_names = None
    if hasattr(x_xr, "coords"):
        dims = list(x_xr.dims)
        sample_ids = [str(v) for v in x_xr.coords[dims[0]].values]
        feature_names = [str(v) for v in x_xr.coords[dims[1]].values]
    y = obj["Y"]
    return _export_dataset("colon", X, y, feature_names, sample_ids, output_root)


def download_lung(output_root: Path = RAW_DATA_DIR) -> Path:
    out_dir = output_root / "lung"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_bytes = _fetch_bytes(LUNG_URL)
    tab_path = out_dir / "lung.tab"
    tab_path.write_bytes(raw_bytes)

    text = raw_bytes.decode("utf-8-sig")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    header = [c.strip() for c in lines[0].split("\t")]
    # Remove trailing empty header columns if any
    while header and header[-1] == "":
        header.pop()

    class_idx = header.index("class")
    feature_names = [h for i, h in enumerate(header) if i != class_idx]

    rows = []
    labels = []
    for ln in lines[3:]:
        parts = ln.split("\t")[: len(header)]
        if len(parts) < len(header):
            continue
        labels.append(parts[class_idx].strip())
        rows.append([float(parts[i]) for i in range(len(header)) if i != class_idx])

    X = np.asarray(rows, dtype=float)
    return _export_dataset("lung", X, labels, feature_names, None, output_root)


DOWNLOADERS = {
    "prostate": download_prostate,
    "leukemia": download_leukemia,
    "colon": download_colon,
    "srbct": download_srbct,
    "lung": download_lung,
}


def download_all(datasets: list[str] | None = None, output_root: Path = RAW_DATA_DIR) -> dict[str, Path]:
    targets = datasets or list(DOWNLOADERS.keys())
    results: dict[str, Path] = {}
    for name in targets:
        if name not in DOWNLOADERS:
            raise ValueError(f"Unknown dataset: {name}")
        results[name] = DOWNLOADERS[name](output_root=output_root)
    return results
