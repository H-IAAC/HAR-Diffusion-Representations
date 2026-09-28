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
    return df["execution/id"].apply(lambda x: x.split("_")[2])


def extract_tsk_pretext(df):
    tsk_pretext_map = {
        "diffwave": "DiffWave",
        "biodiffusion": "BioDiffusion",
        "diffusionts": "DiffusionTS",
        "ldm": "LatentDiffusion",
    }
    return df["execution/id"].str.split("_").str[1].map(tsk_pretext_map)

def extract_latent_dim(df):
    return df["execution/id"].apply(lambda x: f'D{x.split("_")[3]}')

def extract_d_pretext(df):
    return df["data/dataset"].map(d_target_map)


def extract_ft_strategy(df):
    def extract_ft_by_name(row):
        if "freeze" in row["model/override_id"]:
            return "Freeze"
        else:
            return "Full Finetune"
    
    return df.apply(extract_ft_by_name, axis=1)

def extract_head_pred(df):
    return ["MLP"] * len(df)


def extract_tsk_target(df):
    tsk_map = {
        "har": "HAR",
    }
    return df["pipeline/task"].map(tsk_map)


def extract_d_target(df):    
    return df["data/dataset"].map(d_target_map)

def extract_frac_dtarget(df: pd.DataFrame):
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
    frac_map = df[df["execution/num_deps"] == 1][["execution/uid", "data/override_id"]]
    frac_map = frac_map.set_index("execution/uid")["data/override_id"].to_dict()
    return df["backbone/load_from_uid"].map(frac_map).map(frac_dtarget_map, na_action="ignore")

def extract_metric_target(df):
    metric_map = {
        "har": "accuracy",
        "hapt": "balanced_accuracy",
    }
    return df["pipeline/task"].map(metric_map)


def extract_metric(df):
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
    # diffusionts_fullfinetune_t599_enc2_direct
    def extract_timestep_by_name(row):
        if row["model/override_id"] == "no_override":
            return ""
        else:
            timestep = int(row["model/override_id"].strip().split("_")[2][1:])
            return f"{timestep:03d}"
    return df.apply(extract_timestep_by_name, axis=1)

def extract_diff_strategy(df):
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
def extract_diff_skip(df):
    def extract_diff_by_name(row):
        if (len(row["model/override_id"].strip().split("_")) == 6):
            return 'Yes'
        else:
            return 'No'
    return df.apply(extract_diff_by_name, axis=1)

def extract_diff_skip(df):
    def extract_diff_by_name(row):
        if (len(row["model/override_id"].strip().split("_")) == 6):
            return 'Yes'
        else:
            return 'No'
    return df.apply(extract_diff_by_name, axis=1)

def aggregate_results(df: pd.DataFrame) -> pd.DataFrame:
    """Group the dataframe by all columns except the metric and aggregate the
    metric values using the mean and standard deviation.

    Parameters
    ----------
    df : pd.DataFrame
        The dataframe to be aggregated

    Returns
    -------
    _type_
        _description_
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
    """Parse the dataframe to extract the relevant columns and values for the
    experiment. If `filter_nan_metric` is True, the rows with NaN metric values
    are removed. If `aggregate_runs` is True, the results are aggregated by
    grouping the dataframe by all columns except the metric and calculating the
    mean and standard deviation of the metric values.

    Parameters
    ----------
    df : pd.DataFrame
        The dataframe to be parsed
    filter_nan_metric : bool, optional
        If True the rows with NaN metric values are removed, by default True
    aggregate_runs : bool, optional
        If True the results are aggregated, by default False

    Returns
    -------
    pd.DataFrame
        The parsed dataframe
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
        "diff_skip": pd.Series(extract_diff_skip(df), dtype="object"),
    }

    df = pd.DataFrame(d)

    if filter_nan_metric:
        df = df.dropna(subset=["metric"])

    if aggregate_runs:
        df = aggregate_results(df)
    return df

def process_all_sumaries(base_dir: str, output_path: str, seed: int = 42, datasets: list = None):
    # 1. Definir o caminho para os arquivos CSV de cada experimento
    if datasets is None:
        datasets = ["KH", "MS", "RW-thigh", "RW-waist", "UCI", "WISDM"]

    all_dfs = []
    for ds in datasets:
        path_exp = f"{base_dir}seed-{seed}-{ds}-finetunings/"
        print(f"Processing {path_exp}configs/summary.csv")
        df = pd.read_csv(f"{path_exp}configs/summary.csv")
        df_parsed = parse_dataframe(df, filter_nan_metric=True, aggregate_runs=True)
        all_dfs.append(df_parsed)

    # 2. Concatenar os dataframes de todos os experimentos em um único dataframe
    final_df = pd.concat(all_dfs, ignore_index=True)

    # 3. Salvar o dataframe final em um arquivo CSV
    final_df.to_csv(output_path, index=False)
    
def main():
    parser = argparse.ArgumentParser(description="Process experiment summaries")

    parser.add_argument(
        "--base_dir",
        type=str,
        required=True,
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

    args = parser.parse_args()

    process_all_sumaries(
        base_dir=args.base_dir,
        output_path=args.output_path,
        seed=args.seed
    )
    
if __name__ == "__main__":
    main()
