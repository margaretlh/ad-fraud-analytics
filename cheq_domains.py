import json
from datetime import datetime

import pandas as pd

from api_snowflake.database import SnowflakeDatabase
from cheq_analysis.country_mappings import country_code_to_name


class CheqDomainAnalytics:
    def __init__(self, start_date: str, end_date: str, domains: list, analysis_feature: str = "clawback"):
        self.start_date = datetime.strptime(start_date, "%Y-%m-%d")
        self.end_date = datetime.strptime(end_date, "%Y-%m-%d")
        self.domains = domains
        self.analysis_feature = analysis_feature
        self.db = SnowflakeDatabase(database="EXTERNAL", schema="CHEQ")
        self.excluded_columns = ["timestamp", "url", "network_as_number", "network_postal_code", "reference",
                                 "request_id"]

    def analyze(self):
        if self.start_date > self.end_date:
            return {"error": "start_date cannot be after end_date."}

        sql_query = self.build_query()
        result = self.db.fetch_all(sql_query)
        df = pd.DataFrame(result)

        # Convert country codes to country names if column exists
        if "network_geolocation" in df.columns:
            df["country_name"] = df["network_geolocation"].map(country_code_to_name)
            df.drop(columns=["network_geolocation"], inplace=True)

        summary = self.summarize_data(df)

        return summary

    def build_query(self):
        domain_filter = ", ".join([f"'{domain}'" for domain in self.domains])
        sql_query = f"""
            SELECT *
            FROM report_data_dynamic_30_day
            WHERE DATE(timestamp) BETWEEN '{self.start_date.strftime("%Y-%m-%d")}' AND '{self.end_date.strftime("%Y-%m-%d")}'
            AND root_url IN ({domain_filter});
        """
        return sql_query

    def summarize_data(self, df):
        summaries = {}
        total_rows = len(df)

        for column in df.columns:
            if column not in self.excluded_columns:
                # Calculate the top 25 values and counts
                top_values = df[column].value_counts().nlargest(25)
                top_percentages = (top_values / total_rows * 100).round(
                    2)

                summary_data = {
                    value: {
                        "count": count,
                        "percentage": f"{percent}%"
                    } for value, count, percent in zip(top_values.index, top_values, top_percentages, strict=False)
                }

                summaries[column] = summary_data

            if "reasons" in df.columns:
                all_reasons = []
                for reasons_list in df["reasons"]:
                    try:
                        if reasons_list.startswith("[") and reasons_list.endswith("]"):
                            reasons = json.loads(reasons_list.replace("\n", ""))
                            all_reasons.extend(reasons)
                        else:
                            continue
                    except json.JSONDecodeError:
                        continue

                # Count each reason and calculate percentages
                reason_counts = pd.Series(all_reasons).value_counts()
                reason_percentages = (reason_counts / total_rows * 100).round(2)

                # Update summaries with counts and percentages for reasons
                reason_summary_data = {
                    reason: {
                        "count": count,
                        "percentage": f"{percent}%"
                    } for reason, count, percent in zip(reason_counts.index, reason_counts, reason_percentages, strict=False)
                }

                summaries["reasons"] = reason_summary_data

        return summaries
