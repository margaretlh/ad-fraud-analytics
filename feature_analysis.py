"""This module contains the FraudAnalysis class.

The purpose of this class is to identify the prevalence of features in the data
and apply a threshold (if desired) in order to determine whether a rule could be
safely generated to exclude traffic.

Example:
    if a country code is present in 10x the amount of rows of the high fraud data
    than in the low - then perhaps we could safely exclude that traffic without
    excluding good traffic.  The threshold specifies the factor.
"""

import logging
from itertools import combinations

import pandas as pd


LOGGER = logging.getLogger("management_commands")


class FeatureAnalysis:
    def __init__(
            self,
            threshold: int,
            high_fraud_clicks: pd.DataFrame,
            low_fraud_clicks: pd.DataFrame,
            include_combinations: bool,
            analysis_columns: list
    ):
        self.threshold = threshold
        self.high_fraud_clicks = high_fraud_clicks
        self.low_fraud_clicks = low_fraud_clicks
        self.include_combinations = include_combinations
        self.analysis_columns = analysis_columns

    def analyze(self):
        """
        Main control method to execute the fraud analysis process.

        Returns:
            dict: Results of the analysis including identified high-risk combinations and rules.
        """
        LOGGER.info("Starting Analysis")

        # Step 1: Analyze Feature Combinations
        high_risk_combinations = self.analyze_risk_combinations()

        # Step 2: Generate exclusion rules
        exclusion_rules = self.generate_summary(high_risk_combinations)

        return exclusion_rules

    def analyze_list_column(
            self,
            column: str,
            high_fraud_data: pd.DataFrame,
            low_fraud_data: pd.DataFrame
    ):
        """
        Analyze a specific list-style column for high and low fraud data.

        Args:
            column (str): The column name to analyze.
            high_fraud_data (pd.DataFrame): High fraud click data.
            low_fraud_data (pd.DataFrame): Low fraud click data.

        Returns:
            dict: Analysis results for the column, filtered by threshold.
        """
        # Count occurrences in high fraud data, excluding empty entries
        high_counts = (
            high_fraud_data[column]
            .dropna()
            .apply(lambda codes: pd.Series([code for code in codes if code]))
            .stack()  # Flatten into a single series
            .value_counts()  # Count occurrences
        )

        # Count occurrences in low fraud data, excluding empty entries
        low_counts = (
            low_fraud_data[column]
            .dropna()
            .apply(lambda codes: pd.Series([code for code in codes if code]))
            .stack()  # Flatten into a single series
            .value_counts()  # Count occurrences
        )

        # Align indices to ensure comparability
        high_counts, low_counts = high_counts.align(low_counts, fill_value=0)

        # Total rows in high and low fraud datasets
        total_high_rows = max(len(high_fraud_data), 1)  # Avoid zero
        total_low_rows = max(len(low_fraud_data), 1)  # Avoid zero

        # Calculate percentages relative to the original row counts
        high_percentages = (high_counts / total_high_rows * 100).round(2)
        low_percentages = (low_counts / total_low_rows * 100).round(2)

        # Filter high percentages that meet the threshold condition
        filtered_high = high_percentages[
            (high_percentages > 0) & (high_percentages > self.threshold * low_percentages)
            ]

        # Simply get the top 5 most prevalent values in the low group
        filtered_low = low_percentages.nlargest(5)

        # Prepare the result
        return {
            "high": filtered_high.to_dict(),
            "low": filtered_low.to_dict(),
        }

    def analyze_risk_combinations(self):
        """
        Analyze high and low fraud click combinations to identify high-risk combinations.
        """
        all_top_results = {}

        # List-style columns to process separately
        list_columns = ["reasons", "reasons_codes", "threat_type", "threat_group"]

        for column in list_columns:
            if column in self.analysis_columns:
                all_top_results[column] = self.analyze_list_column(
                    column=column,
                    high_fraud_data=self.high_fraud_clicks,
                    low_fraud_data=self.low_fraud_clicks
                )

        # Filter the analysis columns excluding list-style columns
        non_list_columns = [col for col in self.analysis_columns if col not in list_columns]
        if non_list_columns:
            high_fraud_data = self.high_fraud_clicks[non_list_columns].copy()
            low_fraud_data = self.low_fraud_clicks[non_list_columns].copy()

            # Add fraud type for combined analysis
            high_fraud_data["fraud_type"] = "high"
            low_fraud_data["fraud_type"] = "low"

            combined_data = pd.concat([high_fraud_data, low_fraud_data])

            max_combinations = len(non_list_columns)

            # Set range for combinations based on include_combinations
            column_range = range(1, max_combinations + 1) if self.include_combinations else range(1, 2)

            for column in column_range:
                for combo in combinations(non_list_columns, column):
                    combo_name = " and ".join(combo)
                    group_counts = combined_data.groupby(list(combo) + ["fraud_type"]).size().unstack(fill_value=0)

                    # Calculate fraud rates
                    group_counts["high_fraud_rate"] = round(group_counts["high"] / group_counts["high"].sum(), 5) * 100
                    group_counts["low_fraud_rate"] = round(group_counts["low"] / group_counts["low"].sum(), 5) * 100

                    # Identify high-risk combinations
                    high_risk_combinations = group_counts[
                        (group_counts["high"] / (group_counts["low"] + 1)) > self.threshold
                        ].sort_values("high_fraud_rate", ascending=False).head(5)

                    low_risk_combinations = group_counts.sort_values("low_fraud_rate", ascending=False).head(5)

                    all_top_results[combo_name] = {
                        "high": high_risk_combinations[["high", "low", "high_fraud_rate"]].to_dict(),
                        "low": low_risk_combinations[["high", "low", "low_fraud_rate"]].to_dict(),
                    }

        return all_top_results

    @staticmethod
    def generate_summary(fraud_results: dict):
        """
        Generate summary of findings, handling both flat and nested dictionary structures.

        Args:
            fraud_results (dict): The results containing high fraud combinations and low fraud occurrences.

        Returns:
            dict: A structured dictionary of feature combinations to exclude, prioritized by impact.
        """
        exclusion_rules = {}
        list_columns = ["reasons", "reasons_codes", "threat_type", "threat_group"]

        # Loop through the dictionary of results
        for feature_combination, data in fraud_results.items():
            if feature_combination in list_columns:
                # Handle "reasons" key as a flat dictionary of percentages
                high_reasons = data["high"]
                low_reasons = data["low"]

                exclusion_rules[feature_combination] = {
                    "high": [
                        {"reason": reason, "percentage": f"{percentage:.2f}%"}
                        for reason, percentage in sorted(high_reasons.items(), key=lambda x: x[1], reverse=True)[:5]
                    ],
                    "low": [
                        {"reason": reason, "percentage": f"{percentage:.2f}%"}
                        for reason, percentage in sorted(low_reasons.items(), key=lambda x: x[1], reverse=True)[:5]
                    ]
                }
            else:
                # Handle other feature combinations with nested dictionary structures
                high_data = data["high"]
                low_data = data["low"]

                # Sort and extract top entries for high fraud
                high_top_entries = sorted(
                    high_data["high_fraud_rate"].items(), key=lambda x: x[1], reverse=True
                )[:5]

                # Sort and extract top entries for low fraud
                low_top_entries = sorted(
                    low_data["low_fraud_rate"].items(), key=lambda x: x[1], reverse=True
                )[:5]

                exclusion_rules[feature_combination] = {
                    "high": [
                        {feature_combination: key, "percentage": f"{value:.2f}%"}
                        for key, value in high_top_entries
                    ],
                    "low": [
                        {feature_combination: key, "percentage": f"{value:.2f}%"}
                        for key, value in low_top_entries
                    ]
                }

        return exclusion_rules
