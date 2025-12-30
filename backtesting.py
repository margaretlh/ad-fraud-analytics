"""This module contains the backtesting framework for Cheq exclusion rules."""


import json
import logging
from datetime import datetime

from dateutil.relativedelta import relativedelta

from api_snowflake.database import SnowflakeDatabase


LOGGER = logging.getLogger("management_commands")


class CheqBacktester:
    def __init__(self):
        """
        Initialize the Snowflake database connection or any other necessary setup.
        """
        self.snowflake_db = SnowflakeDatabase(database="EXTERNAL", schema="CHEQ")

    def get_total_traffic_count(self) -> int:
        """
        Retrieves the total count of click data from the Snowflake database.

        Returns:
            int: Total count of records in the click data.
        """
        sql_query = "SELECT COUNT(*) FROM report_data_dynamic_30_day"
        result = self.snowflake_db.fetch_all(sql_query)

        return result[0]["count(*)"]

    def get_filtered_traffic_count(self, feature_combination: str, exclusion_rule: str, date: str) -> int:
        """
        Retrieves the count of click data that matches the specified feature combination and exclusion rule.

        Args:
            feature_combination (str): The combined feature names (e.g., "network geolocation").
            exclusion_rule (dict): The exclusion rule containing the feature value.

        Returns:
            int: Count of records that match the feature combination.
        """
        LOGGER.info("Getting filtered traffic count for feature combination %s and exclusion rule %s",
                    feature_combination, exclusion_rule)

        features = feature_combination.split(" ")
        excluded_values = exclusion_rule.split("-")

        LOGGER.info("Split features: %s", features)
        LOGGER.info("Excluded values: %s", excluded_values)

        # Construct the WHERE clause dynamically
        conditions = []
        for index, feature in enumerate(features):
            feature_value = excluded_values[index]
            try:
                print("feature value: ", feature_value)
                json_value = json.loads(feature_value)  # Try to parse the value as JSON
                conditions.append(f"{feature} = PARSE_JSON('{json.dumps(json_value)}')")
            except json.JSONDecodeError:
                conditions.append(f"{feature} = '{feature_value}'")

        conditions.append(f"DATE(timestamp) = '{date}'")

        # Join the conditions
        where_clause = " AND ".join(conditions)

        sql_query = f"""
            SELECT COUNT(*)
            FROM report_data_dynamic_30_day
            WHERE {where_clause}
        """

        LOGGER.info("SQL Query: %s", sql_query)

        result = self.snowflake_db.fetch_all(sql_query)

        return result[0]["count(*)"]

    def calculate_traffic_loss(self, exclusion_rules: dict) -> dict:
        """
        Calculates the percentage of traffic lost if each exclusion rule is applied.

        Args:
            exclusion_rules (dict): A dictionary containing exclusion rules.

        Returns:
            dict: A dictionary with each exclusion rule and it's retrospect loss.
        """
        traffic_loss_results = {}

        # Get the total traffic count
        total_traffic = self.get_total_traffic_count()

        LOGGER.info("Total traffic count: %s", total_traffic)

        # Apply each exclusion rule and calculate traffic loss
        for feature_combination, rules in exclusion_rules.items():
            for rule in rules:
                exclusion_rule = rule["feature_value"]

                # Get the count after applying the exclusion rule
                excluded_traffic_count = self.get_filtered_traffic_count(feature_combination, exclusion_rule)

                # Calculate the traffic loss percentage
                traffic_loss = (excluded_traffic_count / total_traffic) * 100

                traffic_loss_results[feature_combination] = {
                    "rule": exclusion_rule,
                    "traffic_loss": round(traffic_loss, 2)
                }

        return traffic_loss_results

    def analyze_daily_traffic_loss(self, exclusion_rules: dict) -> dict:
        """
        Analyze traffic loss for each day over the last 30 days.

        Args:
            exclusion_rules (dict): A dictionary containing exclusion rules.

        Returns:
            dict: A dictionary with daily losses and total losses for each rule.
        """
        daily_loss_results = {}
        total_loss_results = {rule["feature_value"]: 0 for rules in exclusion_rules.values() for rule in rules}
        total_traffic_count = self.get_total_traffic_count()

        # Iterate over the last 30 days
        today = datetime.now()
        for i in range(2):  # Adjusted to cover the last 30 days
            date = (today - relativedelta(days=i)).strftime("%Y-%m-%d")
            daily_loss_results[date] = {}

            # Calculate loss for each rule
            for feature_combination, rules in exclusion_rules.items():
                for rule in rules:
                    exclusion_rule = rule["feature_value"]
                    excluded_traffic_count = self.get_filtered_traffic_count(feature_combination, exclusion_rule, date)
                    traffic_loss = (excluded_traffic_count / total_traffic_count) * 100

                    # Store daily results only if the loss is greater than 0
                    if traffic_loss > 0.0:
                        daily_loss_results[date][exclusion_rule] = round(traffic_loss, 2)

                        # Accumulate total losses
                        total_loss_results[exclusion_rule] += traffic_loss

        # # Print results with readability enhancements
        # print("Daily Loss Results:\n")
        # for date, losses in daily_loss_results.items():
        #     print(f"Date: {date}")
        #     for rule, loss in losses.items():
        #         print(f"  {rule}: {loss}%")
        #     print("\n")  # Add a line break for readability

        print("Total Loss Results:\n")
        for rule, loss in total_loss_results.items():
            print(f"{rule}: {round(loss, 2)}%")
            print("\n")  # Add a line break for readability

        return daily_loss_results, total_loss_results

