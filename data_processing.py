"""Data processing utilities for CAAQMS pollutant time-series data."""

import os
import re
import glob
import logging
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def load_and_process_stations(pollutant: str, exp_dir: str, data_dir: str = 'data', file_suffix: str = '') -> tuple:
    """Load all station CSV files, extract features for the given pollutant,
    and save processed arrays to the experiment directory.

    Args:
        pollutant: Target pollutant column prefix, e.g. 'PM2.5' or 'PM10'.
        exp_dir:   Path to the experiment output directory.
        data_dir:  Directory containing the raw CSV station files.
        file_suffix: Suffix to append to the saved numpy array files.

    Returns:
        Tuple of (data, targets, station_names) numpy arrays.
    """
    processed_input_path = os.path.join(exp_dir, f'Processed_TS2Vec_Input{file_suffix}.npy')
    target_raw_path = os.path.join(exp_dir, f'Target_Raw{file_suffix}.npy')
    station_names_path = os.path.join(exp_dir, f'Station_Names{file_suffix}.npy')

    # If already processed, just load and return
    if (os.path.exists(processed_input_path) and
            os.path.exists(target_raw_path) and
            os.path.exists(station_names_path)):
        logging.info(f"Found existing processed data in {exp_dir}. Loading from disk.")
        data = np.load(processed_input_path)
        targets = np.load(target_raw_path)
        station_names = np.load(station_names_path, allow_pickle=True).tolist()
        return data, targets, station_names

    # Otherwise, process from raw CSVs
    logging.info(f"Starting Data Processing for ALL stations ({pollutant})...")
    csv_files = glob.glob(os.path.join(data_dir, '*.csv'))
    logging.info(f"Found {len(csv_files)} CSV files in {data_dir}/.")

    if len(csv_files) == 0:
        raise FileNotFoundError("No CSV files found in the current directory!")

    all_data = []
    all_targets = []
    station_names = []

    for file_name in csv_files:
        try:
            df = pd.read_csv(file_name)
            df['Timestamp'] = pd.to_datetime(df['Timestamp'])

            # Resolve the target column name (handles encoding quirks)
            col_name = _resolve_column(df, pollutant)
            if col_name is None:
                logging.warning(f"Column for {pollutant} not found in {file_name}. Skipping.")
                continue

            # Interpolate missing values
            df[pollutant] = df[col_name].interpolate(method='linear').bfill().ffill()

            # Temporal features
            df['hour'] = df['Timestamp'].dt.hour
            df['day_of_week'] = df['Timestamp'].dt.dayofweek
            df['day_of_month'] = df['Timestamp'].dt.day
            df['month'] = df['Timestamp'].dt.month

            # Normalize
            scaler_pollutant = StandardScaler()
            df[f'{pollutant}_norm'] = scaler_pollutant.fit_transform(df[[pollutant]])

            scaler_time = StandardScaler()
            time_features = ['hour', 'day_of_week', 'day_of_month', 'month']
            df[time_features] = scaler_time.fit_transform(df[time_features])

            features = [f'{pollutant}_norm'] + time_features
            data = df[features].values

            all_data.append(data)
            all_targets.append(df[pollutant].values)

            name = _extract_station_name(file_name)
            station_names.append(name)
            logging.info(f"  Processed: {name} ({file_name})")

        except Exception as e:
            logging.error(f"Error processing file {file_name}: {e}")

    data = np.array(all_data)
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    targets = np.array(all_targets)
    targets = np.nan_to_num(targets, nan=0.0, posinf=0.0, neginf=0.0)

    np.save(target_raw_path, targets)
    np.save(processed_input_path, data)
    np.save(station_names_path, np.array(station_names))

    logging.info(f"Data processed successfully. TS2Vec Input Shape: {data.shape}")
    return data, targets, station_names


def _resolve_column(df: pd.DataFrame, pollutant: str) -> str | None:
    """Find the actual column name for a pollutant, handling encoding issues."""
    # Try exact match first
    exact = f"{pollutant} (µg/m³)"
    if exact in df.columns:
        return exact

    # Fallback: fuzzy match on the prefix
    for c in df.columns:
        if c.startswith(pollutant) and ('g/m' in c or 'm³' in c or 'µ' in c):
            return c
    return None


def _extract_station_name(file_name: str) -> str:
    """Extract a human-readable station name from the raw CSV filename."""
    match = re.search(r'site_\d+_(.+?)_15Min\.csv', file_name)
    if match:
        return match.group(1).replace('_', ' ')
    return file_name.replace('.csv', '')
