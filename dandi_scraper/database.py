"""Merge per-dandiset analysis CSVs into the final database (`all_new.csv`).

Includes imputation, scaling, UMAP/PCA embedding, flat and two-tier GMM
clustering, and per-cell status tracking written to `all_new.errors.csv`.
"""
from __future__ import annotations

import glob
import logging
import os
from typing import Optional

import h5py
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import umap
from dandi.dandiapi import DandiAPIClient
from sklearn.decomposition import PCA
from sklearn.impute import KNNImputer
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import MinMaxScaler, RobustScaler
from ot import da
import ot
from . import config
from .analysis import get_dandi_metadata, nwb_species, quick_qc, scale_features
from .clustering import hierarchical_gmm, hierarchical_aggo
from .logging_utils import configure_logging
from .metadata_table import apply_table

logger = logging.getLogger("dandi_scraper.database")


def _drop_duplicate_cells(dfs: pd.DataFrame, feature_cols, cell_status: dict) -> pd.DataFrame:
    """Drop cells that are another cell's recording analysed a second time.

    The same recording is often published in several dandisets (e.g. Allen's
    000636 re-releases 000109/000142/000209/000570, 001455 re-releases 000020),
    or saved twice within one dandiset under different session names. Two cells
    are copies if their features match exactly, or if their NWB files share a
    name: DANDI names files ``sub-<id>_ses-<id>[_obj-<object id>]_icephys.nwb``,
    so a re-released file keeps its name. Re-released copies can differ at
    float32 precision (~1e-7 relative), which breaks the exact feature match,
    so the file name catches copies the feature match misses. Keep the copy from
    the highest dandiset id (the newest release) and record the other copies'
    dandisets in ``also_in``.
    """
    keys = {
        "same features as": lambda df: pd.util.hash_pandas_object(df[feature_cols], index=False).values,
        "same NWB file as": lambda df: df["specimen_id"].astype(str).str.rsplit("/", n=1).str[-1].values,
    }
    dfs = dfs.copy()
    dfs["also_in"] = ""
    for reason, key_fn in keys.items():
        order = pd.DataFrame({"key": key_fn(dfs), "label": dfs["dandiset label"]}, index=dfs.index).sort_values(
            "label", ascending=False, kind="stable"
        )

        is_dup = order.duplicated("key", keep="first")
        kept_by_key = pd.Series(order.index[~is_dup], index=order.loc[~is_dup, "key"])
        dup_idx = order.index[is_dup]
        kept_idx = kept_by_key.loc[order.loc[is_dup, "key"]].values

        for d, k in zip(dup_idx, kept_idx):
            cell_status[dfs.at[d, "id_full"]] = ("dropped_duplicate", f"{reason} {dfs.at[k, 'id_full']}")
            dfs.at[k, "also_in"] = ";".join(
                filter(None, [dfs.at[k, "also_in"], dfs.at[d, "also_in"], dfs.at[d, "dandiset label"]])
            )
        logger.info(
            "de-duplication (%s) dropped %d cells (%d kept cells had copies)",
            reason, len(dup_idx), len(set(kept_idx)),
        )
        dfs = dfs.drop(index=dup_idx)
    return dfs


def _read_sampling_rate(path: str) -> float:
    """Median sampling rate (kHz) of a file's current clamp series, NaN if unreadable."""
    try:
        with h5py.File(path, "r") as h:
            series = list(h["acquisition"].values())
            cc = [g for g in series if g.attrs.get("neurodata_type") in ("CurrentClampSeries", b"CurrentClampSeries")]
            rates = []
            for g in cc or series:
                st = g.get("starting_time")
                if st is not None and "rate" in st.attrs:
                    rates.append(float(st.attrs["rate"]))
                elif "timestamps" in g and len(g["timestamps"]) > 1:
                    rates.append(1.0 / float(np.diff(g["timestamps"][:2])[0]))
            return float(np.median(rates)) / 1000 if rates else np.nan
    except Exception as e:  # missing or unreadable file
        logger.warning("could not read sampling rate from %s: %s", path, e)
        return np.nan


def _sampling_rates(specimen_ids: pd.Series, cache_dir: str, rates_csv: str) -> pd.Series:
    """Per-cell sampling rate (kHz), read from the raw NWBs once and cached in ``rates_csv``.

    Spike upstroke and width track it across datasets, though it is confounded with lab and
    region, so it is kept as a column to colour the explorer by rather than corrected for.
    """
    cached = (pd.read_csv(rates_csv, index_col=0)["sampling_rate_khz"]
              if os.path.exists(rates_csv) else pd.Series(dtype=float, name="sampling_rate_khz"))
    todo = sorted(set(specimen_ids) - set(cached.dropna().index))
    if todo:
        logger.info("reading sampling rate from %d NWB files", len(todo))
        rates = joblib.Parallel(n_jobs=8)(
            joblib.delayed(_read_sampling_rate)(os.path.join(cache_dir, sid)) for sid in todo)
        cached = pd.concat([cached.drop(index=todo, errors="ignore"),
                            pd.Series(rates, index=todo, name="sampling_rate_khz")])
        cached.rename_axis("specimen_id").to_csv(rates_csv)
    return specimen_ids.map(cached)


def patch_otda_by_region(X: pd.DataFrame, dandisets: pd.Series, regions: pd.Series) -> pd.DataFrame:
    """Align dandisets with optimal transport, using brain region as the supervised label.

    Each dandiset is transported only onto a reference dandiset of its own region
    (``config.OTDA_REFERENCE_DANDISETS``, else the region's largest), so between-lab
    offsets are removed while differences between regions are kept. A region with a single
    dandiset has nothing to align against and is left as is. Dandisets whose region is
    ``config.OTDA_UNLABELED_REGION`` are aligned onto the ``config.OTDA_UNLABELED_TARGET`` reference.

    Labels are enforced by grouping rather than through JCPOT's ``ys``: POT's JCPOT
    assumes every source domain contains every class, and here each dandiset has exactly one region.
    """
    adapted = X.copy()
    counts = pd.crosstab(dandisets, regions)
    region_of = counts.idxmax(axis=1)
    if (counts > 0).sum(axis=1).max() > 1:
        logger.warning("PatchOTDA: some dandisets span several regions; using each one's majority region")

    references = {}
    for region in region_of.unique():
        members = region_of.index[region_of == region]
        ref = config.OTDA_REFERENCE_DANDISETS.get(region)
        if ref not in members:
            ref = counts.loc[members].sum(axis=1).idxmax()
        references[region] = ref

    unlabeled = config.OTDA_UNLABELED_REGION
    for region in region_of.unique():
        if region == unlabeled:
            target_region = config.OTDA_UNLABELED_TARGET if config.OTDA_UNLABELED_TARGET in references else unlabeled
        else:
            target_region = region
        ref = references[target_region]
        sources = [d for d in region_of.index[region_of == region] if d != ref]
        if not sources:
            logger.info("PatchOTDA: %s has a single dandiset (%s); left unaligned", region, ref)
            continue
        logger.info("PatchOTDA: aligning %d %s dandisets onto %s (%s)",
                    len(sources), region, ref, target_region)
        Xs = [X.loc[(dandisets == d).values].values for d in sources]
        Xt = X.loc[(dandisets == ref).values].values
        transport = da.JCPOTTransport(log=True, verbose=False)
        moved = transport.fit_transform(Xs=Xs, ys=[np.zeros(len(x)) for x in Xs], Xt=Xt)
        for d, x in zip(sources, moved):
            adapted.loc[(dandisets == d).values, :] = np.asarray(x)
    return adapted


def _fetch_asset_links(client, dandiset_id, specimen_id, dandisets):
    """(meta_data_link, file_link) of one cell's NWB asset on DANDI, ("", "") if it cannot be found.

    Tries the draft version first (what most of the cached links point at), then the default
    version, each with the asset path after the first and after the second path component
    (specimen ids carry the dandiset code once or twice). ``dandisets`` caches the
    RemoteDandiset objects across calls.
    """
    code = str(int(dandiset_id)).zfill(6)
    parts = specimen_id.split("/")
    paths = list(dict.fromkeys("/".join(parts[k:]) for k in (1, 2) if len(parts) > k))
    last_error = None
    for version in ("draft", None):
        key = (code, version)
        try:
            if key not in dandisets:
                dandisets[key] = client.get_dandiset(code, version) if version else client.get_dandiset(code)
            ds = dandisets[key]
        except Exception as e:
            last_error = e
            continue
        for path in paths:
            try:
                asset = ds.get_asset_by_path(path)
                return asset.api_url, asset.get_content_url(follow_redirects=1, strip_query=True)
            except Exception as e:
                last_error = e
    logger.warning("failed to retrieve asset for %s/%s: %s", dandiset_id, specimen_id, last_error)
    return "", ""


def run_merge_dandiset(
    cache_dir: Optional[str] = None,
    output_dir: Optional[str] = None,
    use_cached_metadata: bool = True,
) -> None:
    """Merge every per-dandiset CSV in ``cache_dir`` into the final database
    written under ``output_dir``."""
    configure_logging()
    # The merge only saves figures. With the interactive TkAgg backend, Tk objects
    # can be garbage-collected on a worker thread, which aborts the process with
    # "Tcl_AsyncDelete: async handler deleted by the wrong thread".
    plt.switch_backend("Agg")
    cache_dir = cache_dir or config.CONFIG.cache_dir
    output_dir = output_dir or config.CONFIG.output_dir
    os.makedirs(output_dir, exist_ok=True)

    merged_csv = os.path.join(output_dir, "all_new.csv")
    merged_errors_csv = os.path.join(output_dir, "all_new.errors.csv")
    dataset_numeric_pkl = os.path.join(output_dir, "dataset_numeric.pkl")
    dataset_numeric_norm_pkl = os.path.join(output_dir, "dataset_numeric_norm.pkl")
    sampling_rates_csv = os.path.join(output_dir, "sampling_rates.csv")
    species_csv = os.path.join(output_dir, "nwb_species.csv")

    # cell_status tracks each id_full through the pipeline; terminal status is
    # written to all_new.errors.csv at the end so every missing cell can be
    # traced back to a specific drop site.
    cell_status: dict = {}

    def _mark(ids, status, detail=""):
        for _id in ids:
            cell_status[_id] = (status, detail)

    csv_files = glob.glob(os.path.join(cache_dir, "*.csv"))
    csv_codes = [os.path.splitext(os.path.basename(x))[0] for x in csv_files]
    dfs = []
    for code in csv_codes:
        if code == "all":
            continue
        if ".errors" in code: #debugging: skip error logs from previous runs
            continue
        temp_df = pd.read_csv(os.path.join(cache_dir, f"{code}.csv"), index_col=0)
        temp_df.rename(columns={"dandiset": "dandiset label", "species label": "species"}, inplace=True)
        logger.info("loaded dandiset csv %s: %d rows", code, len(temp_df))
        dfs.append(temp_df)

    df_old = pd.read_csv(merged_csv, index_col=0) if os.path.exists(merged_csv) else None

    dfs = pd.concat(dfs)
    dfs["dandiset label"] = dfs["dandiset label"].apply(
        lambda x: "000000"[: 6 - len(str(x))] + str(x)
    )
    # dfs["dandiset_id"]=dfs["dandiset label"]

    # Remap the indexes to "<6-digit dandiset>/<asset path>", independent of
    # where the cache lives. (Splitting on "00" broke when the cache path
    # itself contained "00", collapsing thousands of cells onto one key and
    # blowing up the metadata join below.)
    dfs.index = dfs.index.str.extract(r"/(\d{6}/.+)$", expand=False)
    if dfs.index.isna().any() or dfs.index.has_duplicates:
        raise ValueError(
            f"index remap produced {dfs.index.isna().sum()} unparsed and "
            f"{dfs.index.duplicated().sum()} duplicate ids"
        )
    logger.debug("first indexes after remap: %s", list(dfs.index[:5]))
    dfs["specimen_id"] = dfs.index
    dfs["id_full"] = dfs["dandiset label"].astype(str) + "/" + dfs["specimen_id"].astype(str)

    # Carry gigaseal analysis-stage failures into the merge log.
    if "error_stage" in dfs.columns:
        fail_mask = dfs["error_stage"].notna() & (dfs["error_stage"] != "")
        for _id, stage, msg in zip(
            dfs.loc[fail_mask, "id_full"],
            dfs.loc[fail_mask, "error_stage"],
            dfs.get("error_message", pd.Series(index=dfs.index, dtype=object)).loc[fail_mask],
        ):
            cell_status[_id] = (
                f"analysis_failed:{stage}",
                str(msg) if pd.notna(msg) else "",
            )
        logger.info("analysis-stage failures carried into merge: %d", int(fail_mask.sum()))
    _mark([i for i in dfs["id_full"] if i not in cell_status], "loaded")

    pre_qc_ids = set(dfs["id_full"])
    dfs, qc_drops = quick_qc(dfs, return_drops=True)
    post_qc_ids = set(dfs["id_full"])
    dropped_by_qc = pre_qc_ids - post_qc_ids
    if not qc_drops.empty:
        reason_by_id = qc_drops.groupby("id_full")["feature"].apply(
            lambda s: ",".join(sorted(set(s)))
        ).to_dict()
    else:
        reason_by_id = {}
    for _id in dropped_by_qc:
        cell_status[_id] = ("dropped_quick_qc", reason_by_id.get(_id, "unknown feature"))
    logger.info("quick_qc dropped %d cells", len(dropped_by_qc))

    # Drop rows missing >50% of the COLS_TO_KEEP features, since imputation is
    # less likely to be successful and these may be low-quality cells. Density
    # is measured on COLS_TO_KEEP only: counting every column penalized cells
    # that lack the higher-amplitude *_N_long_square sweeps (e.g. datasets with
    # coarse current steps), even though those columns are never used.
    present_keep = [c for c in config.COLS_TO_KEEP if c in dfs.columns]
    sparse_mask = dfs[present_keep].notna().sum(axis=1) < int(len(present_keep) * 0.5)
    for _id in dfs.loc[sparse_mask, "id_full"]:
        if cell_status.get(_id, ("loaded",))[0] == "loaded":
            cell_status[_id] = ("dropped_sparse_row", "<50% of COLS_TO_KEEP present")
    logger.info("sparse-row filter dropped %d cells", int(sparse_mask.sum()))
    dfs = dfs.loc[~sparse_mask]

    before_cols = set(dfs.columns)
    dfs = dfs.dropna(axis=1, thresh=int(len(dfs) * 0.5))
    dropped_cols = before_cols - set(dfs.columns)
    if dropped_cols:
        logger.warning(
            "dropped %d columns failing <50%% density: %s",
            len(dropped_cols), sorted(dropped_cols),
        )

    dfs = _drop_duplicate_cells(dfs, [c for c in present_keep if c in dfs.columns], cell_status)

    missing_cols_per_dandiset: dict = {}
    idxs = []
    meta_data = []
    dataset_numeric = []
    for code in dfs["dandiset label"].unique():
        temp_df = dfs.loc[dfs["dandiset label"] == code]
        logger.info("merging dandiset %s (%d rows)", code, len(temp_df))
        missing_here = [c for c in config.COLS_TO_KEEP if c not in temp_df.columns]
        if missing_here:
            missing_cols_per_dandiset[code] = missing_here
            logger.warning(
                "dandiset %s missing %d cols_to_keep: %s",
                code, len(missing_here), missing_here,
            )
        meta_ = None
        if use_cached_metadata and df_old is not None:
            meta_ = df_old.loc[
                df_old["dandiset_id"] == int(float(code)),
                ["dandiset_id", "age", "subject_id", "cell_id",
                 "brain_region", "species", "filepath", "contributor"],
            ]
            if meta_.empty:
                logger.info("dandiset %s not in cached metadata, fetching from DANDI", code)
                meta_ = None
            else:
                # Cells new to a cached dandiset (e.g. after re-extraction) aren't in the cache;
                # fetch just those assets rather than leave their age/subject/cell blank.
                missing = temp_df.index.difference(meta_.index)
                if len(missing):
                    logger.info("dandiset %s: %d cells not in cached metadata, fetching them from DANDI",
                                code, len(missing))
                    fresh = get_dandi_metadata(code, paths=["/".join(i.split("/")[1:]) for i in missing])
                    meta_ = pd.concat([meta_, fresh.reindex(columns=meta_.columns)])
        if meta_ is None:
            meta_ = get_dandi_metadata(code)
        meta_data.append(meta_)

        data_num = temp_df.select_dtypes(include=np.number).dropna(axis=1, how="all")
        assert len(data_num) == len(temp_df)
        temp_data_num = data_num.copy()
        if data_num.empty or len(data_num.columns) < 3:
            for _id in temp_df["id_full"]:
                cell_status[_id] = ("dropped_empty_numeric", f"numeric cols={len(data_num.columns)}")
            logger.warning(
                "dandiset %s: skipping (numeric cols=%d)", code, len(data_num.columns),
            )
            continue

        idxs.append(data_num.index.values)
        logger.info("dandiset %s: %d cells entering imputation", code, len(data_num))
        data_num = np.nan_to_num(data_num, nan=np.nan, posinf=np.nan, neginf=np.nan)
        impute = KNNImputer(keep_empty_features=True)
        data_num = impute.fit_transform(data_num)
        logger.debug(
            "dandiset %s: imputed shape=(%d, %d)", code, len(data_num), len(data_num[0])
        )
        for i in range(data_num.shape[1]):
            col = data_num[:, i]
            lower_bound = np.nanpercentile(col, 0.5)
            upper_bound = np.nanpercentile(col, 99.5)
            data_num[:, i] = np.clip(col, lower_bound, upper_bound)

        data_num = pd.DataFrame(data_num, columns=temp_data_num.columns, index=temp_data_num.index)
        assert len(data_num) == len(temp_df)
        dataset_numeric.append(data_num)

    meta_data = pd.concat(meta_data, axis=0)
    logger.info("meta data shape: %s", meta_data.shape)

    dfs = dfs.join(meta_data, how="left", rsuffix="_meta")
    # Region/species come from dandiset_metadata.csv keyed on the dandiset label,
    # so cells missing from the cached metadata still get them.
    dfs = apply_table(dfs, id_col="dandiset label")
    logger.info("dfs shape after joining meta data: %s", dfs.shape)

    #dfs = dfs.loc[np.hstack(idxs)]
    logger.info("dfs shape after index filter: %s", dfs.shape)

    concat_num = pd.concat(dataset_numeric, axis=0)
    missing_final = [c for c in config.COLS_TO_KEEP if c not in concat_num.columns]
    if missing_final:
        logger.error(
            "cols_to_keep missing from concatenated numeric frame: %s — "
            "cells in dandisets that lacked these will be dropped by final "
            "dropna(any). Per-dandiset missing map: %s",
            missing_final, missing_cols_per_dandiset,
        )
    dataset_numeric = concat_num[config.COLS_TO_KEEP]
    logger.info("dataset_numeric shape after concatenation: %s", dataset_numeric.shape)
    dataset_numeric = scale_features(dataset_numeric) #not a standardizing scaler but a scale for individual features eg log scale ISIs

    # Final KNN impute on the numeric feature matrix.
    impute = KNNImputer(keep_empty_features=True)
    dataset_numeric.loc[:, :] = impute.fit_transform(dataset_numeric.values)

    dataset_numeric = dataset_numeric.dropna(axis=1, how="any")
    logger.info("dataset_numeric shape after dropping columns: %s", dataset_numeric.shape)

    pre_align_dfs_ids = set(dfs["id_full"])
    dfs = dfs.loc[dataset_numeric.index]
    post_align_ids = set(dfs["id_full"])
    for _id in (pre_align_dfs_ids - post_align_ids):
        if _id not in cell_status or cell_status[_id][0] == "loaded":
            cell_status[_id] = ("dropped_final_align", "row missing after final dropna/align")

    # Recording-setup columns to colour the explorer by: they shape the features but are
    # not corrected for (see figures/umap_workup/REPORT.md).
    window = dfs["analyzed_window"].str.split("-", expand=True).astype(float)
    dfs["step duration (s)"] = (window[1] - window[0]).round(2)
    dfs["sampling rate (kHz)"] = _sampling_rates(dfs["specimen_id"], cache_dir, sampling_rates_csv).round(1)
    # The NWB file's own species wins; cells whose file has none keep the dandiset's.
    dfs["species"] = nwb_species(dfs["specimen_id"], cache_dir, species_csv).fillna(dfs["species"])

    logger.info("Dumping dataset_numeric to %s", dataset_numeric_pkl)
    joblib.dump(dataset_numeric, dataset_numeric_pkl)

    #logger info about scaling
    logger.info("Scaling dataset_numeric with RobustScaler")
    scaler = RobustScaler()
    dataset_numeric.loc[:, :] = np.clip(scaler.fit_transform(dataset_numeric.values),
                                        -config.ROBUST_CLIP, config.ROBUST_CLIP)

    logger.info("creating umap from dataset_numeric")
    # reducer = umap.UMAP(densmap=False, min_dist=0.3, spread=10, metric="cosine",
    #                     n_neighbors=500, verbose=True)
    # reducer.fit_transform(dataset_numeric)
    # repulsion_strength=1 (the UMAP default) mixes same-lab datasets better than 5 did
    # (figures/umap_workup/REPORT.md, variant D).
    reducer2 = umap.UMAP(n_neighbors=150, min_dist=0.1, spread=2,
                        repulsion_strength=1, metric="euclidean")
    reducer2.fit(dataset_numeric)

    dfs["umap X"] = reducer2.embedding_[:, 0]
    dfs["umap Y"] = reducer2.embedding_[:, 1]
    plt.scatter(dfs["umap X"], dfs["umap Y"], s=0.1)
    plt.savefig(os.path.join(output_dir, "umap_scatter.png"))
    plt.close()
    pca = PCA(n_components=2)
    embedding = pca.fit_transform(dataset_numeric.fillna(0))
    dfs["pca X"] = embedding[:, 0]
    dfs["pca Y"] = embedding[:, 1]

    gmm = GaussianMixture(n_components=20)
    gmm.fit(dataset_numeric)
    dfs["GMM cluster label"] = gmm.predict(dataset_numeric)

    clusters = hierarchical_aggo(dataset_numeric, metric="euclidean")
    dfs["coarse cluster"] = clusters.coarse
    dfs["fine cluster"] = clusters.fine

    reducer3 = umap.UMAP(densmap=False, target_weight=0.1, n_neighbors=50, verbose=True)
    reducer3.fit(dataset_numeric, y=dfs["GMM cluster label"]) + reducer2
    dfs["supervised umap X"] = reducer3.embedding_[:, 0]
    dfs["supervised umap Y"] = reducer3.embedding_[:, 1]

    # Per-dandiset min-max normalization, then UMAP again.
    dataset_numeric_norm = dataset_numeric.copy()
    for code in dfs["dandiset label"].unique():
        temp_df = dataset_numeric.loc[dfs["dandiset label"] == code]
        if len(temp_df) < 4:
            continue
        scaler = RobustScaler()
        dataset_numeric_norm.loc[temp_df.index, :] = scaler.fit_transform(temp_df.values)
    reducer4 = umap.UMAP(densmap=False, metric="euclidean",
                         n_neighbors=100, verbose=True)
    embedding = reducer4.fit_transform(dataset_numeric_norm)
    dfs["norm umap X"] = embedding[:, 0]
    dfs["norm umap Y"] = embedding[:, 1]

    # PatchOTDA, supervised by brain region (aligns only within region; single-dandiset
    # regions are left as is). Disabled in favour of the unlabeled version below.
    # dataset_adapted_norm = patch_otda_by_region(dataset_numeric, dfs["dandiset label"], dfs["brain_region"])

    #patchOTDA
    #pick a ref? 00020
    Xt = dataset_numeric[dfs["dandiset label"] == "000020"]
    da_ = da.JCPOTTransport( log=True, verbose=True)
    dataset_adapted = {}
    dataset_adapted_norm = dataset_numeric.copy()
    for code in dfs["dandiset label"].unique():
        if code == "000020":
            continue
        Xs = dataset_numeric[dfs["dandiset label"] == code]

        dataset_adapted[code] = np.array(Xs.values).copy()

    adapted = da_.fit_transform(Xs=list(dataset_adapted.values()), ys=[-1*np.ones(len(Xs)) for Xs in dataset_adapted.values()], Xt=np.array(Xt.values))

    #put back in order
    for i, code in enumerate(dataset_adapted.keys()):
        dataset_adapted[code] = adapted[i]

    for i, code in enumerate(dataset_adapted.keys()):
        dataset_adapted_norm.loc[dfs["dandiset label"] == code, :] = dataset_adapted[code]

    reducer5 = umap.UMAP(densmap=False, metric="euclidean",
                         n_neighbors=100, verbose=True)
    embedding = reducer5.fit_transform(dataset_adapted_norm)
    dfs["PATCHOTDA umap X"] = embedding[:, 0]
    dfs["PATCHOTDA umap Y"] = embedding[:, 1]

    plt.scatter(dfs["PATCHOTDA umap X"], dfs["PATCHOTDA umap Y"], s=0.1, c=dfs["dandiset label"].astype("category").cat.codes)
    plt.savefig(os.path.join(output_dir, "patchOTDA_scatter.png"))
    plt.close()

    joblib.dump(dataset_numeric_norm, dataset_numeric_norm_pkl)

    plt.scatter(dfs["norm umap X"], dfs["norm umap Y"], s=0.1, c=dfs["dandiset label"].astype("category").cat.codes)
    plt.savefig(os.path.join(output_dir, "norm_umap_scatter.png"))
    plt.close()
    dfs["dandiset_link"] = dfs["dandiset label"].apply(
        lambda x: f"https://dandiarchive.org/dandiset/{str(int(x)).zfill(6)}"
    )
    # Links come from the previous all_new.csv when it is there; only cells missing from it are
    # looked up on DANDI, one API round trip each. A failed lookup leaves the links empty
    # instead of aborting the merge.
    cached_links = {}
    if use_cached_metadata and df_old is not None:
        cached_links = {
            id_full: (meta, link)
            for id_full, meta, link in zip(df_old["id_full"], df_old["meta_data_link"], df_old["file_link"])
        }
    else:
        logger.warning(
            "no cached metadata (%s missing or use_cached_metadata=False): fetching links for "
            "all %d cells from DANDI, this is slow", merged_csv, len(dfs),
        )
    file_link = []
    meta_data_link = []
    n_fetched = n_failed = 0
    dandisets = {}  # (code, version) -> RemoteDandiset, so each is fetched once
    with DandiAPIClient() as client:
        for i, (dandiset_id, specimen_id) in enumerate(zip(dfs["dandiset label"], dfs["specimen_id"])):
            cached = cached_links.get(dandiset_id + "/" + specimen_id)
            if cached is not None:
                meta_data_link.append(cached[0])
                file_link.append(cached[1])
                continue
            meta, link = _fetch_asset_links(client, dandiset_id, specimen_id, dandisets)
            n_fetched += 1
            n_failed += meta == ""
            meta_data_link.append(meta)
            file_link.append(link)
            if n_fetched % 250 == 0:
                logger.info("fetched DANDI links for %d cells (%d failed), at cell %d / %d",
                            n_fetched, n_failed, i + 1, len(dfs))
    logger.info("asset links: %d from cache, %d fetched from DANDI (%d failed)",
                len(dfs) - n_fetched, n_fetched, n_failed)
    dfs["file_link"] = file_link
    dfs["meta_data_link"] = meta_data_link

    dfs.to_csv(merged_csv)
    for _id in dfs["id_full"]:
        cell_status[_id] = ("kept", "")
    status_rows = [
        {"id_full": k, "status": v[0], "detail": v[1]}
        for k, v in cell_status.items()
    ]
    status_df = pd.DataFrame(status_rows)
    status_df.to_csv(merged_errors_csv, index=False)
    terminal_counts = status_df["status"].value_counts().to_dict()
    logger.info(
        "merge complete: wrote %s (%d kept) and %s (%d rows); status breakdown=%s",
        merged_csv,
        int((status_df["status"] == "kept").sum()),
        merged_errors_csv,
        len(status_df),
        terminal_counts,
    )
