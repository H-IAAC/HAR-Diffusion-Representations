"""Collect diffusion benchmark metrics from experiment summary CSV files.

Inputs are ``configs/summary.csv`` files produced by ``summarizer.py``.
Pass the complete summary, including training and evaluation rows, so that
training sample counts can be resolved through execution UIDs. This module
reads recorded metrics; it does not train models or evaluate checkpoints.

Model, dataset, finetuning, timestep, pass strategy, and encoder depth are
reported alongside the target metric. Metric values retain their input units
(accuracy is normally a fraction). Aggregation adds a sample standard deviation
across rows with identical reported settings, not a confidence interval.

CLI examples, run from the repository root::

    python benchmarks/scripts/collect_results.py \
        --exp_path benchmarks/experiments/best-models-seed-42 \
        --output_path /tmp/best-models-seed-42-results.csv

    python benchmarks/scripts/collect_results.py \
        --base_dir benchmarks/experiments/examples/diffwave-base-representations-seed-42/ \
        --seed 42 --output_path /tmp/diffwave-seed-42-results.csv

``--exp_path`` takes precedence over ``--base_dir``. In the legacy layout,
``--base_dir`` requires a trailing separator and contains one directory per
dataset named ``seed-{seed}-{dataset}-finetunings``. ``--seed`` selects directory
names in that layout; it does not seed an RNG or add a seed column to the output.
Output parent directories must already exist; existing output files are replaced.
"""

from pathlib import Path
import pandas as pd
import argparse

d_target_map = {
    "kuhar": "KH",
    "motionsense": "MS",
    "rw_thigh": "RW-Thigh",
    "rw_waist": "RW-Waist",
    "uci": "UCI",
    "wisdm": "WISDM"
}

def extract_backbone(df):
    """Return the third underscore-separated token of legacy execution IDs.

    This helper assumes at least three tokens and is not used by the current
    summary schema.
    """
    return df["execution/id"].apply(lambda x: x.split("_")[2])


def extract_tsk_pretext(df):
    """Map execution ID model prefixes to display names.

    Accept both ``ldm`` and ``ts_ldm`` for LatentDiffusion. IDs must follow
    ``<stage>_<model>`` with an optional underscore-separated suffix.
    Unrecognized IDs produce missing values.
    """
    tsk_pretext_map = {
        "diffwave": "DiffWave",
        "biodiffusion": "BioDiffusion",
        "diffusionts": "DiffusionTS",
        "ldm": "LatentDiffusion",
        "ts_ldm": "LatentDiffusion",
    }
    model = df["execution/id"].str.extract(
        r"^[^_]+_(diffwave|biodiffusion|diffusionts|ts_ldm|ldm)(?:_|$)", expand=False
    )
    return model.map(tsk_pretext_map)

def extract_latent_dim(df):
    """Format the fourth token of legacy execution IDs as a ``D<number>`` label.

    This helper assumes at least four tokens and is not used by the current
    summary schema.
    """
    return df["execution/id"].apply(lambda x: f'D{x.split("_")[3]}')

def extract_d_pretext(df):
    """Map ``data/dataset`` to dataset labels for the legacy pretext field."""
    return df["data/dataset"].map(d_target_map)


def extract_ft_strategy(df):
    """Label overrides containing ``freeze`` as Freeze; otherwise Full Finetune."""
    def extract_ft_by_name(row):
        if "freeze" in row["model/override_id"]:
            return "Freeze"
        else:
            return "Full Finetune"
    
    return df.apply(extract_ft_by_name, axis=1)

def extract_head_pred(df):
    """Return one MLP head label per row for the legacy summary schema."""
    return ["MLP"] * len(df)


def extract_tsk_target(df):
    """Map supported pipeline tasks to target-task labels."""
    tsk_map = {
        "har": "HAR",
    }
    return df["pipeline/task"].map(tsk_map)


def extract_d_target(df):    
    """Map ``data/dataset`` identifiers to reporting labels; unknown IDs yield NaN."""
    return df["data/dataset"].map(d_target_map)

def extract_frac_dtarget(df: pd.DataFrame):
    """Resolve each row's training data selection through its dependency UID.

    Parameters
    ----------
    df : pd.DataFrame
        Complete summary containing ``execution/uid``, ``backbone/load_from_uid``,
        and ``data/override_id``. For an evaluation, its dependency UID must
        identify the corresponding training row in this dataframe.

    Returns
    -------
    pd.Series
        Sample-count labels such as ``"100"`` (samples per class), or ``"100%"``
        for the complete training set. Missing dependencies and unrecognized
        overrides yield NaN.

    Notes
    -----
    The lookup does not assume a fixed dependency depth. It supports both
    pretrain-to-finetune-to-evaluate plans and plans using external checkpoints.
    """
    frac_dtarget_map = {
        "multimodal_samples_001": "1",
        "multimodal_samples_005": "5",
        "multimodal_samples_010": "10",
        "multimodal_samples_025": "25",
        "multimodal_samples_050": "50",
        "multimodal_samples_100": "100",
        "multimodal_samples_200": "200",
        "multimodal_perc_100": "100%",
    }
    # Follow the training UID, whether pretraining is in this plan or external.
    frac_map = df.set_index("execution/uid")["data/override_id"].to_dict()
    return df["backbone/load_from_uid"].map(frac_map).map(frac_dtarget_map, na_action="ignore")

def extract_metric_target(df):
    """Map HAR to accuracy and HAPT to balanced accuracy; unknown tasks yield NaN."""
    metric_map = {
        "har": "accuracy",
        "hapt": "balanced_accuracy",
    }
    return df["pipeline/task"].map(metric_map)


def extract_metric(df):
    """Read the task-specific metric for each row, preserving input order and units.

    HAR uses ``metric/classification/accuracy``; HAPT uses
    ``metric/classification/balanced_accuracy``. Unsupported tasks or missing
    metric columns raise KeyError. Missing metric values are retained here.
    """
    metric_results = []
    metric_map = {
        "har": "metric/classification/accuracy",
        "hapt": "metric/classification/balanced_accuracy",
    }

    for _, row in df.iterrows():
        metric_column = metric_map[row["pipeline/task"]]
        metric_value = row[metric_column]
        metric_results.append(metric_value)

    return metric_results

def extract_timestep(df):
    # Example: diffusionts_fullfinetune_t599_enc2_double
    """Extract the override's timestep label, padded to at least three digits.

    Read the third token of ``<model>_<finetuning>_t<N>_enc<K>_<strategy>``.
    ``no_override`` returns an empty string. This reports the ID label, not the
    resolved model parameter: some historical ``t0`` overrides configure timestep 1.
    """
    def extract_timestep_by_name(row):
        if row["model/override_id"] == "no_override":
            return ""
        else:
            timestep = int(row["model/override_id"].strip().split("_")[2][1:])
            return f"{timestep:03d}"
    return df.apply(extract_timestep_by_name, axis=1)

def extract_diff_strategy(df):
    """Read SINGLE or DOUBLE from the fifth token of the model override ID.

    ``no_override`` returns an empty string. Other IDs must contain a supported
    lowercase strategy token (``single`` or ``double``).
    """
    updated_dict = {
        "single": "SINGLE",
        "double": "DOUBLE"
    }
    def extract_diff_by_name(row):
        if row["model/override_id"] == "no_override":
            return ""
        else:
            return updated_dict[row["model/override_id"].strip().split("_")[4]]
    return df.apply(extract_diff_by_name, axis=1)

def extract_diff_encoder(df):
    """Map override tokens enc1, enc2, enc3, and enc4 to 25%, 50%, 75%, and 100%.

    These are relative depth labels, not architecture-specific target blocks.
    ``no_override`` returns an empty string; other IDs must contain a supported
    encoder token in the fourth position.
    """
    updated_dict = {
        "ENC1": "25%",
        "ENC2": "50%",
        "ENC3": "75%",
        "ENC4": "100%"
    }
    def extract_diff_by_name(row):
        if row["model/override_id"] == "no_override":
            return ""
        else:
            return updated_dict[row["model/override_id"].strip().split("_")[3].upper()]
    return df.apply(extract_diff_by_name, axis=1)

def aggregate_results(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate metric values for identical reported configurations.

    Parameters
    ----------
    df : pd.DataFrame
        Parsed results with a numeric ``metric`` column. Every other column is
        treated as a grouping key; pass unaggregated results without an existing
        ``metric_stdev`` column.

    Returns
    -------
    pd.DataFrame
        One row per group, with ``metric`` replaced by its mean and
        ``metric_stdev`` containing its sample standard deviation (ddof=1).
        Undefined standard deviations, including singleton groups, become 0.0.
        An input with no retained groups produces an empty dataframe with no columns.

    Notes
    -----
    Pandas excludes rows with missing grouping keys by default. Consequently,
    unresolved model names or training selections can remove measured results.
    Seeds are not inferred: all rows sharing the grouping keys are aggregated.
    """
    agg_df = []
    every_column_expect_metric = [col for col in df.columns if col != "metric"]

    for _, grouped_df in df.groupby(every_column_expect_metric):
        grouped_df = grouped_df.copy()
        mean = grouped_df["metric"].mean()
        stdev = grouped_df["metric"].std()
        if pd.isna(stdev):
            stdev = 0.0
        grouped_df["metric"] = mean
        grouped_df["metric_stdev"] = stdev

        single_line = grouped_df.iloc[0]
        agg_df.append(single_line)

    df = pd.DataFrame(agg_df).reset_index(drop=True)
    return df


def parse_dataframe(
    df: pd.DataFrame,
    filter_nan_metric: bool = True,
    aggregate_runs: bool = False,
) -> pd.DataFrame:
    """Convert a complete execution summary into the reporting schema.

    Parameters
    ----------
    df : pd.DataFrame
        Summary as loaded by ``pd.read_csv``, with its default consecutive index.
        Must contain execution IDs and UIDs, dependency UIDs, model override IDs,
        dataset and data override IDs, pipeline tasks, and task-specific metric
        columns. Retain training rows so evaluation dependencies can be resolved.
    filter_nan_metric : bool, optional
        Remove rows without a measured target metric. Defaults to True.
    aggregate_runs : bool, optional
        Aggregate rows sharing all reported configuration fields. Defaults to False.

    Returns
    -------
    pd.DataFrame
        Columns ``tsk_pretext``, ``ft_strategy``, ``d_target``, ``frac_dtarget``,
        ``metric_target``, ``metric``, ``diff_timestep``, ``diff_strategy``, and
        ``diff_encoder``. Aggregation additionally produces ``metric_stdev``
        when groups are retained. Execution UIDs and seeds are not included.

    Notes
    -----
    Metadata is parsed before missing metrics are filtered. Override IDs must
    therefore follow the expected naming convention even for unmeasured rows,
    or use the ``no_override`` sentinel for diffusion-specific fields.
    The input dataframe is not modified.
    """
    d = {
        # "uid": pd.Series(df["execution/uid"], dtype="object"),
        # "backbone": pd.Series(extract_backbone(df), dtype="object"),
        "tsk_pretext": pd.Series(extract_tsk_pretext(df), dtype="object"),
        # "d_pretext": pd.Series(extract_d_pretext(df), dtype="object"),
        # "head_pred": pd.Series(extract_head_pred(df), dtype="object"),
        "ft_strategy": pd.Series(extract_ft_strategy(df), dtype="object"),
        # "tsk_target": pd.Series(extract_tsk_target(df), dtype="object"),
        "d_target": pd.Series(extract_d_target(df), dtype="object"),
        # Keep labels such as "100%" alongside sample counts.
        "frac_dtarget": pd.Series(extract_frac_dtarget(df), dtype="object"),
        # "latent_dim": pd.Series(extract_latent_dim(df), dtype="float"),
        "metric_target": pd.Series(extract_metric_target(df), dtype="object"),
        "metric": pd.Series(extract_metric(df), dtype="float"),
        # Pretraining rows have no timestep and are filtered below when unmeasured.
        "diff_timestep": pd.Series(extract_timestep(df), dtype="object"),
        "diff_strategy": pd.Series(extract_diff_strategy(df), dtype="object"),
        "diff_encoder": pd.Series(extract_diff_encoder(df), dtype="object"),
    }

    df = pd.DataFrame(d)

    if filter_nan_metric:
        df = df.dropna(subset=["metric"])

    if aggregate_runs:
        df = aggregate_results(df)
    return df

def process_all_sumaries(base_dir: str, output_path: str, seed: int = 42, datasets: list = None):
    # Read each dataset summary from the legacy directory layout.
    """Collect legacy per-dataset summaries for one seed and write a CSV.

    Parameters
    ----------
    base_dir : str
        Parent directory, including its trailing separator. Summaries are read
        from ``{base_dir}seed-{seed}-{dataset}-finetunings/configs/summary.csv``.
    output_path : str
        Destination CSV. Its parent directory must exist; an existing file is
        overwritten. No dataframe index is written.
    seed : int, optional
        Seed used in input directory names. Defaults to 42.
    datasets : list of str, optional
        Directory labels to process. Defaults to KH, MS, RW-thigh, RW-waist,
        UCI, and WISDM.

    Notes
    -----
    Each summary is filtered and aggregated before concatenation. Missing input
    files raise FileNotFoundError; they are not silently skipped. The historical
    function name is retained for compatibility.
    """
    if datasets is None:
        datasets = ["KH", "MS", "RW-thigh", "RW-waist", "UCI", "WISDM"]

    all_dfs = []
    for ds in datasets:
        path_exp = f"{base_dir}seed-{seed}-{ds}-finetunings/"
        print(f"Processing {path_exp}configs/summary.csv")
        df = pd.read_csv(f"{path_exp}configs/summary.csv")
        df_parsed = parse_dataframe(df, filter_nan_metric=True, aggregate_runs=True)
        all_dfs.append(df_parsed)

    # Combine the independently aggregated dataset summaries.
    final_df = pd.concat(all_dfs, ignore_index=True)

    # Write a single results table without the dataframe index.
    final_df.to_csv(output_path, index=False)
    
def process_summary_experiment(exp_path: str, output_path: str):
    """Collect one experiment's summary, aggregate measured results, and write a CSV.

    Parameters
    ----------
    exp_path : str
        Experiment directory containing ``configs/summary.csv``. It may contain
        multiple models and datasets.
    output_path : str
        Destination CSV. Its parent must exist; an existing file is overwritten.

    Notes
    -----
    Print the input and parsed dataframe shapes to help diagnose missing results.
    Missing input files raise FileNotFoundError. The output omits the dataframe index.
    """
    print('EXPERIMENT PATH:', exp_path)
    print('OUTPUT PATH:', output_path)
    print(f"Processing {exp_path}configs/summary.csv")
    df = pd.read_csv(f"{exp_path}/configs/summary.csv")
    print('DATAFRAME SHAPE:', df.shape)
    df_parsed = parse_dataframe(df, filter_nan_metric=True, aggregate_runs=True)
    print('PARSED DATAFRAME SHAPE:', df_parsed.shape)

    # Save the parsed dataframe to the specified output path
    df_parsed.to_csv(output_path, index=False)

def main():
    """Parse CLI arguments and collect either one experiment or the legacy layout.

    An explicit ``--exp_path`` selects single-experiment mode. Otherwise,
    ``--base_dir`` supplies the legacy parent directory and ``--seed`` selects
    its per-dataset subdirectories. Both modes require ``--output_path``.
    """
    parser = argparse.ArgumentParser(description="Process experiment summaries")

    parser.add_argument(
        "--base_dir",
        type=str,
        required=False,
        help="Base directory where experiments are stored"
    )

    parser.add_argument(
        "--output_path",
        type=str,
        required=True,
        help="Path to save the final CSV"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)"
    )

    parser.add_argument(
        "--exp_path",
        type=str,
        help="Experiment directory containing configs/summary.csv"
    )

    args = parser.parse_args()
    if args.exp_path:
        process_summary_experiment(
            exp_path=args.exp_path,
            output_path=args.output_path
        )
    else:
        process_all_sumaries(
            base_dir=args.base_dir,
            output_path=args.output_path,
            seed=args.seed
        )

if __name__ == "__main__":
    main()
