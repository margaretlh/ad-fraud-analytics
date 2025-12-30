#!/usr/bin/env python
import os
import sys
import django
import requests

from pathlib import Path

BASE_PATH = Path(__file__).resolve(strict=True).parent.parent.parent
sys.path.append(f"{BASE_PATH}")
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "main.settings.development")

django.setup()


def test_cheq_analytics():
    from cheq_analysis.cheq import CheqAnalytics

    # Retrieve the daily report using CheqAnalytics
    analytics = CheqAnalytics(
        start_date="2024-11-20",
        end_date="2024-11-20",
        threshold=0,
        analysis_feature="spam score",
        include_combinations=False,
        analysis_columns=["root_url"]
    )

    # Perform analysis on the click data
    analysis_results = analytics.analyze()

    print("Analysis Results:\n")

    print(analysis_results)


def test_create_time_series_dataframe():

    from cheq_analysis.time_series_analysis import create_time_series_dataframe

    # Define the parameters for the test
    start_date = "2024-11-20"
    end_date = "2024-11-21"
    threshold = 10
    feature = "verdict"
    include_combinations = False
    analysis_columns = ["verdict", "root_url"]

    # Run the time series DataFrame creation
    df = create_time_series_dataframe(
        start_date=start_date,
        end_date=end_date,
        threshold=threshold,
        feature=feature,
        include_combinations=include_combinations,
        analysis_columns=analysis_columns
    )

    print("Time Series DataFrame:\n")
    print(df.head())


def test_domains_endpoint():
    # Note: Remove before commiting to production - used for testing only.

    url = "https://aim-adbrain.com/api/v1/cheq-analysis/domains/"
    querystring_parameters = {
        "start_date": "2024-11-10",
        "end_date": "2024-11-11",
        "domains": "dental-grant-seeks.today"
    }
    headers = {
        "Authorization": "Bearer XXXXX"
    }
    response = requests.get(url, headers=headers, params=querystring_parameters)
    print(response)
    print(response.text)


def main():
    # test_cheq_analytics()
    # test_create_time_series_dataframe()
    # test_domains_endpoint()
    print("Done!")


if __name__ == "__main__":
    main()
