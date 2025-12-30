"""
This module gathers daily Cheq analysis reports for time series analysis.
"""

import logging

import pandas as pd

from cheq_analysis.cheq import CheqAnalytics


LOGGER = logging.getLogger("management_commands")


def create_time_series_dataframe(
        start_date: str,
        end_date: str,
        threshold: int,
        feature: str,
        include_combinations: bool,
        analysis_columns: list
) -> pd.DataFrame:
    """
    Gathers daily Cheq analysis reports and processes them into a time series DataFrame.

    Args:
        start_date (str): Start date of the time series in 'YYYY-MM-DD' format.
        end_date (str): End date of the time series in 'YYYY-MM-DD' format.
        threshold (int): The threshold factor for identifying high-risk features.
        feature (str): The feature to analyze (e.g., "verdict").
        include_combinations (bool): Whether to include combinations of features in the analysis.
        analysis_columns (list): List of columns to include in the analysis.

    Returns:
        pd.DataFrame: A DataFrame containing time series data for the specified feature.
    """
    LOGGER.info("Creating time series DataFrame from %s to %s for feature '%s'", start_date, end_date, feature)

    # Initialize an empty list to store daily data
    data = []

    # Loop through each day in the date range
    current_date = pd.to_datetime(start_date)
    end_date = pd.to_datetime(end_date)

    while current_date <= end_date:
        try:
            # Convert dates to string format
            current_date_str = current_date.strftime("%Y-%m-%d")

            # Retrieve the daily report using CheqAnalytics
            analytics = CheqAnalytics(
                start_date=current_date_str,
                end_date=current_date_str,
                threshold=int(threshold),
                analysis_feature=feature,
                include_combinations=include_combinations,
                analysis_columns=analysis_columns
            )

            daily_report = analytics.analyze()

            # Extract data for the specified feature
            for group, values in daily_report["analysis"].get(feature, {}).items():
                for entry in values:
                    data.append({
                        "date": current_date_str,
                        "group": group,
                        **entry
                    })

            LOGGER.info("Processed data for %s", current_date_str)

        except Exception as e:
            LOGGER.error("Failed to process data for %s: %s", current_date_str, str(e))

        current_date += pd.Timedelta(days=1)

    # Convert the list to a DataFrame
    df = pd.DataFrame(data)

    # Convert percentage strings to float
    if not df.empty:
        df["percentage"] = df["percentage"].str.rstrip("%").astype(float)

    LOGGER.info("Time series DataFrame creation complete")

    return df
