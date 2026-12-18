"""Per-cell long square feature extraction for DANDI current clamp NWBs.

Run selection, feature extraction, the provenance columns and the QC plot are
gigaseal.database.long_square; the atlas policy (parameters, run ranking) is
gigaseal.database.atlas. This module loads each file the atlas way, writes the CSV row
and saves the QC debug plot next to the dandiset cache folder.
"""
import gc
import os
from functools import partial

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from gigaseal.loadFile.loadNWB import loadNWB, GLOBAL_STIM_NAMES
from gigaseal.database.build_database import glob_files
from gigaseal.database.long_square import (select_long_square_run, long_square_features, run_columns,
                                           plot_long_square_qc)
from gigaseal.database.atlas import rank_atlas
from gigaseal.database.protocol_detect import nwb_traces

from . import config, overrides


def run_analysis(folder, outfile='out.csv', ext="nwb", parallel=False, n_jobs=4):
    files = glob_files(folder, ext=ext)[::-1]
    file_idx = np.arange(len(files))
    import joblib
    GLOBAL_STIM_NAMES.stim_inc = ['']
    GLOBAL_STIM_NAMES.stim_exc = []
    get_data_partial = partial(data_for_specimen_id,
                            passed_only=False,
                            data_source='filesystem',
                            ontology=None,
                            file_list=files)
    if parallel == True:
        if n_jobs is None:
            n_jobs = joblib.cpu_count()
        results = joblib.Parallel(n_jobs=n_jobs, backend='multiprocessing')(joblib.delayed(get_data_partial)(specimen_id) for specimen_id in file_idx)
    else:
        results = [get_data_partial(specimen_id) for specimen_id in file_idx]

    results = pd.DataFrame().from_dict(results).set_index('specimen_id')
    return results


def data_for_specimen_id(specimen_id, passed_only, data_source, ontology, file_list=None, amp_interval=20, max_above_rheo=None, debug=True):
    #Long square features for one file, as one CSV row. Failures and rejections are recorded in
    #error_stage/error_class/error_message, which analysis.py and database.py summarize.
    result = {}
    result["specimen_id"] = file_list[specimen_id]
    #outside the try: a mistake in the overrides file should stop the run, not fail every cell
    rules = overrides.for_file(file_list[specimen_id])
    if rules.description:
        result["overrides"] = rules.description
    if rules.skip is not None:
        result.update(error_stage="override", error_class="SkippedByOverride", error_message=rules.skip)
        return result
    stage = "load"
    try:
        #ipfx does not play nice with many NWBs on dandi, so we load with gigaseal and use the lower level ipfx functions
        _, _, _, data_set = loadNWB(file_list[specimen_id], return_obj=True)
        if data_set is None or len(data_set.dataY)<1:
            result.update(error_stage=stage, error_class="EmptyFile", error_message="no sweeps loaded")
            return result

        stage = "select"
        run = select_long_square_run(rules.filter_traces(nwb_traces(data_set), data_set), rank=rank_atlas)
        sweeps, start_time, end_time = run.sweeps, run.start, run.end
        #the run's sweep ids (and stim amps), protocol groups and window, so plot_data can reuse them
        result.update(run_columns(run))

        stage = "debug_plot"
        # ========== Debugging and QC Visualization ==========
        if debug:
            #sweeps the trace source skipped have no analyzed trace: plot them as loaded
            fig = plot_long_square_qc(run, fallback=lambda s: (data_set.dataX[s], data_set.dataY[s]))
            dir_base = os.path.dirname(file_list[specimen_id])
            dir_of_the_dir = os.path.dirname(dir_base)
            os.makedirs(f"{dir_of_the_dir}/debug/{os.path.basename(dir_base)}", exist_ok=True)
            fig.savefig(f"{dir_of_the_dir}/debug/{os.path.basename(dir_base)}/{os.path.basename(file_list[specimen_id])}.png")
            plt.close(fig)
            #the figure's reference cycles keep every plotted trace alive until a full gc pass, which
            #python rarely runs on its own: without this, 000209 grew ~2 GB per file until the OOM killer hit
            del fig
            gc.collect()

        if len(sweeps.v) < 1:
            result.update(error_stage="select", error_class="NoLongSquareRun", error_message="no long square sweeps passed QC")
            return result

        stage = "features"
        params = dict(amp_interval=amp_interval, max_above_rheo=max_above_rheo, max_filter_hz=config.DVDT_FILTER_HZ,
                      thresh_frac=config.SPIKE_THRESH_FRAC, detect_lead=config.STIM_START_LEAD_S)
        params.update(rules.params)
        features, sweep_indexes = long_square_features(sweeps, start_time, end_time, **params)
        result.update(features)
        result["spike_thresh_frac"] = params["thresh_frac"]
        result["stim_start_lead_s"] = params["detect_lead"]
        #the cutoff gigaseal actually applied, after its 0.8 x Nyquist cap
        result["dvdt_filter_hz"] = min(params["max_filter_hz"], 0.8 * min(sweeps.sampling_rate) / 2)

        #we should record the name of the stimuli used and the sweeps used, for either plotting or debugging
        result["stimulus_name"] = data_set.sweepMetadata[0]['stim_dict']['description']
        result["sweeps_used"] = np.array2string(sweep_indexes, separator=";", threshold=np.inf, max_line_width=np.inf)

    except Exception as e:
        print("error with specimen_id: ", specimen_id)
        print(e)
        result.update(error_stage=stage, error_class=type(e).__name__, error_message=str(e))
        plt.close()
        return result
    plt.close()
    return result
