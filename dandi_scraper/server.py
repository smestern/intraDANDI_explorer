"""Web visualization server entry point (`build_server`)."""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd

import gigaseal.webViz.run_web_viz as wbz
import gigaseal.webViz.webVizConfig as wvc
from gigaseal.loadFile.loadNWB import GLOBAL_STIM_NAMES

from . import config

TRACES_REPO_URL = "https://smestern.github.io/dandi_explorer_traces/"


def build_server(
    database_csv: Optional[str] = None,
    output_dir: Optional[str] = None,
):
    """Configure and launch the static web visualization."""
    output_dir = output_dir or config.CONFIG.output_dir
    database_csv = database_csv or os.path.join(output_dir, "all_new.csv")
    shuffled_csv = os.path.join(output_dir, "all2_2.csv")

    GLOBAL_STIM_NAMES.stim_inc = [""]
    GLOBAL_VARS = wvc.webVizConfig()
    GLOBAL_VARS.file_index = "specimen_id"
    GLOBAL_VARS.file_path = "specimen_id"
    GLOBAL_VARS.table_vars_rq = [
        "specimen_id", "ap_1_width_0_long_square", "input_resistance", "tau",
        "v_baseline", "sag_nearest_minus_100", "ap_1_threshold_v_0_long_square",
        "ap_1_peak_v_0_long_square", "file_link", "dandiset_link", "meta_data_link",
    ]
    GLOBAL_VARS.table_vars = [
        "input_resistance", "tau", "v_baseline", "sag_nearest_minus_100",
        "species", "brain_region", "brain_subregion",
    ]
    GLOBAL_VARS.para_vars = [
        "ap_1_width_0_long_square", "input_resistance", "tau", "v_baseline",
        "sag_nearest_minus_100", "species", "brain_region",
    ]
    GLOBAL_VARS.para_var_colors = "ap_1_width_0_long_square"
    # Lab family, sampling rate and step duration shape the features (rig, filtering, protocol)
    # but are not corrected for; they are offered as colours so their effect is visible.
    GLOBAL_VARS.umap_labels = [
        "dandiset label", "species", "brain_region", "contributor", "lab",
        "sampling rate (kHz)", "step duration (s)", "coarse cluster", "fine cluster",
        {"Ephys Feat:": config.COLS_TO_KEEP},
    ]
    GLOBAL_VARS.plots_path = "."
    GLOBAL_VARS.umap_cols = ["umap X", "umap Y"]
    GLOBAL_VARS.hidden_table = True
    GLOBAL_VARS.hidden_table_vars = ["dandiset label", "species"]
    GLOBAL_VARS.db_title = "Intra Ephys Dandiset Visualization"
    GLOBAL_VARS.db_description = (
        " This is a visualization of some of the intracellular electrophysiology "
        "data found across the open \n    neuroscience initiative DANDI. "
        "The data is visualized using a UMAP and a parallel coordinates plot. "
        "The data is also visualized in a table format. \n    This is currently a "
        "work in progress and is not yet complete. Please cite the original authors "
        "of the data when using this data. \n    Cells are placed by their features alone, with no "
        "correction between datasets. Datasets recorded on the same rig and protocol (e.g. the Allen "
        "Institute releases) mix well, while differences between labs can reflect recording temperature, "
        "sampling rate and step protocol as well as real biology. Use the lab, sampling rate and step "
        "duration colourings to explore this. "
    )
    GLOBAL_VARS.db_subtitle = ""
    GLOBAL_VARS.db_links = {
        "about this project": "https://smestern.com/blog/index.html?post=intra_dandi",
        "Dandi": "https://dandiarchive.org/",
        "smestern on X": "https://twitter.com/smestern",
    }
    GLOBAL_VARS.db_para_title = "Paracoords"
    GLOBAL_VARS.db_embed_title = "UMAP"

    GLOBAL_VARS.col_rename = {
        "ap_1_width_0_long_square": "Rheo-AP width Log[(ms)]",
        "sag_nearest_minus_100": "Sag",
        "input_resistance": "Input resistance Log[(MOhm)]",
        "tau": "Tau Log[(ms)]",
        "ap_1_threshold_v_0_long_square": "Rheo-AP Threshold (mV)",
        "ap_1_peak_v_0_long_square": "Rheo-AP Peak (mV)",
        "ap_1_upstroke_0_long_square": "Rheo-AP Upstroke (mV/ms)",
        "ap_1_fast_trough_v_0_long_square": "Rheo-AP Fast Trough (mV)",
        "ap_mean_threshold_v_0_long_square": "Mean AP Threshold (mV)",
        "ap_mean_peak_v_0_long_square": "Mean AP Peak (mV)",
        "ap_mean_upstroke_0_long_square": "Mean AP Upstroke (mV/ms)",
        "ap_mean_width_0_long_square": "Mean AP Width Log[(ms)]",
        "ap_mean_fast_trough_v_0_long_square": "Mean AP Fast Trough (mV)",
        "avg_rate_0_long_square": "Avg Firing Rate (Hz)",
        "fi_linear_fit_slope": "f-I slope (Hz/pA)",
        "lab": "Lab family",
        "latency_0_long_square": "Latency (s)",
        "v_baseline": "Baseline voltage (mV)",
        "dandiset_link": "View Dandiset",
        "meta_data_link": "View File Metadata",
        "file_link": "File Download",
    }
    GLOBAL_VARS.table_spec = {
        "View Dandiset": "links",
        "View File Metadata": "links",
        "File Download": "links",
    }

    # Page style lives in explorer.css; the build overwrites index.html and assets/
    GLOBAL_VARS.custom_css = os.path.join(os.path.dirname(os.path.abspath(__file__)), "explorer.css")
    GLOBAL_VARS.umap_equal_axes = True

    # Card table layout (gigaseal webViz table_style="cards")
    GLOBAL_VARS.table_style = "cards"
    GLOBAL_VARS.card_badges = ["species", "brain_region", "brain_subregion", "fine cluster"]
    GLOBAL_VARS.card_features = [
        {"col": "Input resistance Log[(MOhm)]", "label": "Input resistance", "unit": "MΩ", "log10": True},
        {"col": "Tau Log[(ms)]", "label": "Tau", "unit": "ms", "log10": True},
        {"col": "Baseline voltage (mV)", "label": "Baseline", "unit": "mV"},
        {"col": "Sag", "label": "Sag"},
        {"col": "Rheo-AP Threshold (mV)", "label": "AP threshold", "unit": "mV"},
        {"col": "Rheo-AP Peak (mV)", "label": "AP peak", "unit": "mV"},
        {"col": "Rheo-AP width Log[(ms)]", "label": "AP width", "unit": "ms", "log10": True},
        {"col": "Rheo-AP Upstroke (mV/ms)", "label": "AP upstroke", "unit": "mV/ms"},
        {"col": "Avg Firing Rate (Hz)", "label": "Firing rate", "unit": "Hz"},
        {"col": "f-I slope (Hz/pA)", "label": "f-I slope", "unit": "Hz/pA"},
        {"col": "Latency (s)", "label": "Latency", "unit": "s"},
    ]
    GLOBAL_VARS.search_cols = [
        "specimen_id", "dandiset label", "species", "brain_region", "brain_subregion",
        "contributor", "lab", "coarse cluster", "fine cluster",
    ]
    GLOBAL_VARS.drop_cols = [
        "specimen_id.1", "species_meta", "foldername",
        "supervised umap X", "supervised umap Y", "norm umap X", "norm umap Y",
    ]

    file = pd.read_csv(database_csv)

    # Trace plots live in ./data/traces/<dandiset>/ when present locally, otherwise in
    # the companion traces repo (same <dandiset>/<subject>/<file> layout).
    local_traces = set(os.listdir(config.CONFIG.traces_dir)) if os.path.isdir(config.CONFIG.traces_dir) else set()
    dandisets = set(file["specimen_id"].astype(str).str.split("/").str[0])
    GLOBAL_VARS.trace_base_url = "./data/traces/"
    GLOBAL_VARS.trace_base_overrides = {
        d: TRACES_REPO_URL for d in sorted(dandisets - local_traces)
    }

    file["ap_1_width_0_long_square"] = np.log10(file["ap_1_width_0_long_square"] * 1000)
    file["tau"] = np.log10(file["tau"] * 1000)
    file["input_resistance"] = np.log10(file["input_resistance"])
    file["GMM cluster label"] = file["GMM cluster label"].apply(lambda x: f"Cluster {x}")
    for col in ("coarse cluster", "fine cluster"):
        if col in file:
            file[col] = file[col].apply(lambda x: f"Cluster {x}")
    # Few distinct values, so colour them as categories rather than a continuous scale.
    for col, unit in (("sampling rate (kHz)", "kHz"), ("step duration (s)", "s")):
        if col in file:
            file[col] = file[col].apply(lambda x: f"{x:g} {unit}" if pd.notna(x) else "unknown")

    file = file.sample(frac=1)
    file.to_csv(shuffled_csv)

    wbz.run_web_viz(database_file=shuffled_csv, config=GLOBAL_VARS, backend="static")
