# Prepare combined datasets exclusively for LDM VAE training.
# Keep the train, validation, and test splits separate.

import argparse
import pandas as pd
from pathlib import Path

def combine_datasets(base_path):
    base_path = Path(base_path)

    # Define and create the 'combined' output directory inside the base path
    output_dir = base_path / "All"
    output_dir.mkdir(parents=True, exist_ok=True)

    # List all subdirectories (datasets) inside the base path automatically.
    # CRITICAL: We exclude the 'combined' folder itself to avoid reading our own output.
    datasets = [f.name for f in base_path.iterdir() if f.is_dir() and f.name != "All"]
    
    print(f"Detected datasets: {datasets}\n")

    # The three types of files we want to merge
    file_types = ['train.csv', 'validation.csv', 'test.csv']

    # Process each file type one by one
    for file_type in file_types:
        df_list = []
        print(f"=== Processing file type: {file_type} ===")

        for dataset in datasets:
            file_path = base_path / dataset / file_type

            # Check if the file actually exists in that subdirectory
            if file_path.exists():
                print(f"  -> Reading: {dataset}/{file_type}")
                try:
                    df = pd.read_csv(file_path)
                    
                    # Track which original dataset this row comes from
                    df['original_dataset'] = dataset
                    
                    df_list.append(df)
                except Exception as e:
                    print(f"  [Error] Could not read {file_path}: {e}")
            else:
                print(f"  [Warning] {file_type} not found in folder {dataset}")

        # If we successfully collected dataframes, concatenate and save them
        if df_list:
            print(f"Concatenating all {file_type} files...")
            combined_df = pd.concat(df_list, ignore_index=True)
            
            # Define the output filename inside the 'combined' directory
            output_file = output_dir / file_type
            
            # Save to disk
            combined_df.to_csv(output_file, index=False)
            print(f"Success! File saved at: {output_file}\n")
        else:
            print(f"[Warning] No files found to merge for type {file_type}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Combine datasets from a base directory.")
    parser.add_argument(
        "--base_path",
        "--base-path",
        type=Path,
        required=True,
        help="Directory containing the dataset subdirectories.",
    )
    args = parser.parse_args()
    combine_datasets(args.base_path)
