"""This module contains the CheqAnalytics class.

The purpose of this class is to conduct an in-depth, multi-modal appraisal of
Cheq click data in order to identify DRID-level indicators of poor fraud scores.
"""

import logging

import numpy as np
import pandas as pd
import pywt
import shap
import xgboost as xgb
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer

from api_crossroads.service import CrossroadsAPI
from api_snowflake.database import SnowflakeDatabase
from cheq_analysis.backtesting import CheqBacktester
from cheq_analysis.country_mappings import country_code_to_name
from cheq_analysis.feature_analysis import FeatureAnalysis
from cheq_analysis.helpers import clean_reasons, convert_to_list, summarize_correlations


LOGGER = logging.getLogger("management_commands")


class CheqAnalytics:
    def __init__(
            self,
            start_date: str,
            end_date: str,
            threshold: int,
            analysis_feature: str,
            include_combinations: bool,
            analysis_columns=None
    ):
        """
        Initialize the Snowflake database connection with the specified
        database (EXTERNAL) and schema (CHEQ).

        Args:
            analysis_feature (str): the feature by which to consider traffic "fraudulent".
                Possible values are "click_spam_score" or "clawback".  Click spam score
                is assigned by Google.  Clawback is the percentage difference between TPA and
                Drid revenue - this reveals how much clawback we saw from Google.
            include_combinations (bool): determines whether or not we include combinations in the
                response.
        """
        self.start_date = start_date
        self.end_date = end_date
        self.threshold = threshold
        self.backtester = CheqBacktester()
        self.snowflake_db = SnowflakeDatabase(database="EXTERNAL", schema="CHEQ")
        self.crossroads_api = CrossroadsAPI()
        self.analysis_feature = analysis_feature
        self.include_combinations = include_combinations
        self.analysis_columns = analysis_columns or [
            "country_name", "c_block", "device_fingerprints", "root_url",
            "device_model", "device_vendor", "referrer"
        ]
        self.meta = {}

    @staticmethod
    def get_sort_key(drid, analysis_feature):
        if analysis_feature == "click_spam_score":
            return drid["click_spam_score"]
        if analysis_feature == "clawback":
            # Calculate the revenue difference percentage directly for the drid
            clawback_value = ((drid["tpa_revenue"] - drid["drid_revenue"]) /
                              drid["drid_revenue"] * 100) if drid["drid_revenue"] else 0

            # Add clawback value to the drid dictionary
            drid["clawback"] = clawback_value

            return clawback_value

    def log_fraud_range(self, drids: list, is_high_range: bool) -> None:
        """
        Logs the clawback range for the given DRIDs based on the analysis feature.

        Args:
            drids (list): List of DRIDs to analyze.
            is_high_range (bool): Specifies the end of the spectrum (high or low)
        """
        end_of_spectrum = "High" if is_high_range else "Low"
        if self.analysis_feature == "clawback":
            clawback_percentages = [drid.get("clawback", 0) for drid in drids]

            # Log the range
            LOGGER.info("%s clawback range: %.2f%% - %.2f%%",
                        end_of_spectrum,
                        min(clawback_percentages),
                        max(clawback_percentages))

            self.meta[f"{end_of_spectrum} clawback range"] = f"{min(clawback_percentages)} - {max(clawback_percentages)}"

        elif self.analysis_feature == "click_spam_score":
            spam_scores = [drid["click_spam_score"] for drid in drids]

            # Log the range
            LOGGER.info("%s Click spam score range: %.2f - %.2f",
                        end_of_spectrum,
                        min(spam_scores),
                        max(spam_scores))

            self.meta[f"{end_of_spectrum} spam score range"] = f"{min(spam_scores)} - {max(spam_scores)}"

    def get_drid_report(self):
        """Uses the Crossroads API to retrieve the DRID report.

        Returns:
            A tuple containing high and low fraud TPAs.
        """
        # Ensure start_date and end_date are provided
        if not self.start_date or not self.end_date:
            raise ValueError("Both start_date and end_date must be provided.")

        # Retrieve DRID report
        drid_report = self.crossroads_api.get_drid_report(
            start_date=self.start_date, end_date=self.end_date
        )

        # Calculate "clawback" or analysis feature for sorting and filtering
        for drid in drid_report:
            drid[self.analysis_feature] = self.get_sort_key(drid, self.analysis_feature)

        # Sort the DRID report based on the analysis feature
        sorted_drids = sorted(
            drid_report,
            key=lambda drid: drid[self.analysis_feature],
            reverse=True
        )

        # Filter for high and low fraud groups
        high_fraud_drids = [
                               drid for drid in sorted_drids if 80 <= drid[self.analysis_feature] <= 300
                           ][:10]  # Take top 10 high fraud
        low_fraud_drids = [
                              drid for drid in sorted_drids if 0 <= drid[self.analysis_feature] <= 10
                          ][:50]  # Take top 50 low fraud

        # Log fraud ranges
        self.log_fraud_range(drids=high_fraud_drids, is_high_range=True)
        self.log_fraud_range(drids=low_fraud_drids, is_high_range=False)

        # Extract TPAs for high fraud and low fraud lists
        high_fraud_drid_tpas = [tpa for drid in high_fraud_drids for tpa in drid["tpas"]]
        low_fraud_drid_tpas = [tpa for drid in low_fraud_drids for tpa in drid["tpas"]]

        return high_fraud_drid_tpas, low_fraud_drid_tpas

    def get_tpa_domains(self, tpa_ids: list):
        """
        Retrieves all domains, TPA IDs, and usernames associated with a list of TPA IDs from the
        Crossroads API.

        Args:
            tpa_ids (list): TPA IDs for which to retrieve domains.

        Returns:
            tuple: Contains three elements:
                - list of all domain names,
                - list of all TPA IDs,
                - list of all usernames.
        """
        domain_data = self.crossroads_api.get_tpa_domains(tpa_ids=tpa_ids)

        # Initialize containers to hold the different types of data
        all_domains = []
        all_tpa_ids = []
        all_usernames = []

        # Iterate through the returned data to populate the lists
        for username, tpas in domain_data.items():
            all_usernames.append(username)
            for tpa_id, domains in tpas.items():
                all_tpa_ids.append(tpa_id)
                all_domains.extend(domains)

        # Limit domains to keep click data query executable.
        return all_domains[:1000], all_tpa_ids, all_usernames

    def get_click_data(self, domains: list = None) -> pd.DataFrame:
        """
        Retrieves click data from the Snowflake database for a specific set of domains or the specified date range.

        Args:
            domains (list, optional): List of domains to filter by. If None, retrieves all data.

        Returns:
            pd.DataFrame: A pandas DataFrame containing the click data.
        """
        # Validate that start_date and end_date are available
        if not self.start_date or not self.end_date:
            raise ValueError("Both start_date and end_date must be provided as strings.")

        # Create the base query with the date range
        sql_query = f"""
            SELECT *
            FROM report_data_dynamic_30_day
            WHERE DATE(timestamp) BETWEEN '{self.start_date}' AND '{self.end_date}'
        """

        # Add domain filter if domains are provided
        if domains:
            domain_filter = ", ".join([f"'{domain}'" for domain in domains])
            sql_query += f" AND root_url IN ({domain_filter});"
        else:
            sql_query += ";"

        # Fetch data from Snowflake
        click_data = self.snowflake_db.fetch_all(sql_query)

        # Convert the results into a DataFrame
        df = pd.DataFrame(click_data)

        # Columns to clean and convert to lists
        list_columns = ["reasons", "reasons_codes", "threat_group", "threat_type"]

        # Apply the cleaning function to each of the specified columns
        for cheq_column in list_columns:
            if cheq_column in df.columns:  # Check if the column exists
                df[cheq_column] = df[cheq_column].apply(convert_to_list)

        # Convert the timestamp column to datetime if necessary
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601")

        # Map country codes to names if the column exists
        if "network_geolocation" in df.columns:
            df["country_name"] = df["network_geolocation"].map(country_code_to_name)

        return df

    def analyze(self) -> dict:
        """
        Analyzes clicks to detect features which predict Google clawback for high and low fraud domains.

        Returns:
            dict: A dictionary containing the analysis results for high and low fraud domains.
        """
        LOGGER.info("Getting drid report")

        high_fraud_tpas, low_fraud_tpas = self.get_drid_report()

        LOGGER.info("Getting domains")

        high_fraud_tpa_ids = [tpa["tpa_id"] for tpa in high_fraud_tpas]
        (high_fraud_domains,
         high_fraud_tpa_ids,
         high_fraud_publishers
         ) = self.get_tpa_domains(high_fraud_tpa_ids)

        LOGGER.info("%s high fraud tpas", len(high_fraud_tpas))
        LOGGER.info("%s high fraud domains", len(high_fraud_domains))

        low_fraud_tpa_ids = [tpa["tpa_id"] for tpa in low_fraud_tpas]
        (low_fraud_domains,
         low_fraud_tpa_ids,
         low_fraud_publishers
         ) = self.get_tpa_domains(low_fraud_tpa_ids)

        self.meta[f"High {self.analysis_feature} tpa count"] = len(high_fraud_tpas)
        self.meta[f"High {self.analysis_feature} domain count"] = len(high_fraud_domains)
        self.meta[f"Low {self.analysis_feature} tpa count"] = len(low_fraud_tpas)
        self.meta[f"Low {self.analysis_feature} domain count"] = len(low_fraud_domains)

        LOGGER.info("%s low fraud tpas", len(low_fraud_tpas))
        LOGGER.info("%s low fraud domains", len(low_fraud_domains))

        LOGGER.info("Getting click data")

        # Retrieve data for high and low fraud domains
        high_fraud_click_data = self.get_click_data(domains=high_fraud_domains)
        low_fraud_click_data = self.get_click_data(domains=low_fraud_domains)

        self.meta[f"High {self.analysis_feature} click count"] = len(high_fraud_click_data)
        self.meta[f"Low {self.analysis_feature} click count"] = len(low_fraud_click_data)

        LOGGER.info("high fraud click data count: %s", len(high_fraud_click_data))
        LOGGER.info("low fraud click data count: %s", len(low_fraud_click_data))

        fraud_analyzer = FeatureAnalysis(
            threshold=self.threshold,
            high_fraud_clicks=high_fraud_click_data,
            low_fraud_clicks=low_fraud_click_data,
            include_combinations=self.include_combinations,
            analysis_columns=self.analysis_columns
        )

        exclusion_rules = fraud_analyzer.analyze()

        # Wavelet analysis module
        # self.perform_wavelet_analysis(grouped_dataframe)

        exclusion_rules["high_clawback_publishers"] = high_fraud_publishers
        exclusion_rules["low_clawback_publishers"] = low_fraud_publishers

        # backtest_results = self.backtester.analyze_daily_traffic_loss(exclusion_rules)

        # LOGGER.info("Backtest results: %s", backtest_results)

        # Add advisory information to meta
        self.meta.update(self.generate_advisory())

        response = {
            "meta": self.meta,
            "analysis": exclusion_rules
        }

        return response


        # The following code executes a rudimentary analysis without rule formation.

        # # Conduct network analyses
        # analysis_results["high_fraud_correlation"] = self.perform_correlation_analysis(high_fraud_click_data)
        # analysis_results["low_fraud_correlation"] = self.perform_correlation_analysis(low_fraud_click_data)
        #
        # # Conduct XGBoost analysis
        # analysis_results["xgboost"] = self.analyze_with_xgboost(high_fraud_click_data, low_fraud_click_data)

        # return analysis_results

    @staticmethod
    def perform_correlation_analysis(data: pd.DataFrame) -> dict:
        """
        Perform correlation analysis on the provided DataFrame.

        This function calculates the correlation matrix for the features in the DataFrame,
        excluding specified columns, and generates a summary of correlations. Categorical
        columns are encoded to numerical values to facilitate correlation calculations.

        Args:
            data (pd.DataFrame): The input DataFrame containing features to analyze.

        Returns:
            Dict[str, dict]: A summary of high correlations, organized by feature.
        """
        # Create a copy of the DataFrame to avoid modifying the original

        LOGGER.info("Performing correlation analysis")

        df = data.copy()

        # Remove specified columns
        columns_to_remove = [
            "action",
            "channel",
            "request_id",
            "reference",
            "email_disposable",
            "email_invalid_format",
            "email_unreachable",
            "phone_disposable",
            "device_js_disabled"
        ]
        df.drop(columns=columns_to_remove, inplace=True, errors="ignore")

        # Identify columns that need to be encoded
        categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()

        # Encode categorical columns using LabelEncoder
        le = LabelEncoder()
        for col in categorical_cols:
            df[col] = le.fit_transform(df[col].astype(str))

        # Calculate the correlation matrix
        correlation_matrix = df.corr()

        LOGGER.info("Summarizing correlations")

        # Generate the summary for high correlations
        correlation_summary = summarize_correlations(correlation_matrix)

        # Set up the matplotlib figure
        # plt.figure(figsize=(12, 10))

        # Create a heatmap
        # sns.heatmap(correlation_matrix, annot=True, fmt=".2f", cmap="coolwarm", square=True, cbar_kws={"shrink": .8})
        # plt.title("Feature Correlation Matrix")
        # plt.show()

        return correlation_summary

    @staticmethod
    def analyze_with_xgboost(
        high_fraud_domains: pd.DataFrame,
        low_fraud_domains: pd.DataFrame
    ) -> dict:
        """
        Analyzes the click data using an XGBoost model to find complex relationships between features
        that predict fraud. It labels the data as 'fraudulent' or 'not fraudulent' and then trains the model.

        Returns:
            dict: Contains feature importance and SHAP analysis results.
        """
        LOGGER.info("Analyzing with XGBoost")

        # Label the data
        high_fraud_domains["fraudulent"] = True
        low_fraud_domains["fraudulent"] = False

        LOGGER.info("Concatenating dataframes afer classification")

        # Trim both dataframes to reasonable sizes considering feature cardinality
        high_fraud_domains_trimmed = high_fraud_domains.sample(n=150000, random_state=42)
        low_fraud_domains_trimmed = low_fraud_domains.sample(n=150000, random_state=42)

        # Combine datasets
        data = pd.concat([high_fraud_domains_trimmed, low_fraud_domains_trimmed], ignore_index=True)
        data["reasons"] = data["reasons"].apply(clean_reasons)

        multi_label_binarizer = MultiLabelBinarizer()
        reasons_encoded = multi_label_binarizer.fit_transform(data["reasons"])

        reasons_df = pd.DataFrame(reasons_encoded, columns=multi_label_binarizer.classes_)
        reasons_df.columns = reasons_df.columns.astype(str)

        data = data.drop(columns=["reasons"])
        data = pd.concat([data, reasons_df], axis=1)

        LOGGER.info("Dropping unneccessary columns")

        ultra_high_cardinality_columns = [
            "ip", "timestamp", "url", "u2_value", "device_user_agent",
            "reference", "request_id", "network_as_number", "network_postal_code", "reasons_codes"
        ]

        # Prepare the feature matrix and labels
        # Drop unnecessary columns - this helps greatly in feature relevance as well
        # As one-hot encoding time
        X = data.drop(columns=["fraudulent", "timestamp", "root_url"] + ultra_high_cardinality_columns)
        y = data["fraudulent"]

        LOGGER.info("one-hot encoding columns")

        # Convert categorical columns using one-hot encoding
        X = pd.get_dummies(X, drop_first=True)

        # Replace problematic column name characters
        X.columns = [
            col
            .replace("[", "")
            .replace("]", "")
            .replace("<", "")
            .replace(">", "") for col in X.columns
        ]

        LOGGER.info(f"Size of data after one-hot encoding: {X.shape}")
        LOGGER.info("Splitting data for training and testing")

        # Split the data into training and testing sets
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

        LOGGER.info("Training model")

        # invalid_columns = [col for col in X.columns if any(char in col for char in ['[', ']', '<', '>'])]

        # Train the XGBoost model
        model = xgb.XGBClassifier(eval_metric="logloss")
        model.fit(X_train, y_train, verbose=True)

        LOGGER.info("Making predictions")

        # Make predictions
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        # Extract feature importance
        feature_importance = model.get_booster().get_score(importance_type="weight")

        LOGGER.info("SHAP analysis in progress")

        # SHAP analysis for detailed insights
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)

        # Visualize or summarize SHAP values for more detailed insights
        shap.summary_plot(shap_values, X_test)

        threshold = 7

        # Filter the dictionary based on the threshold
        filtered_feature_importance = {
            k: v for k, v in sorted(
                feature_importance.items(),
                key=lambda item: item[1], reverse=True
            ) if v > threshold}

        # Return analysis results
        return {
            "accuracy": accuracy,
            "feature_importance": filtered_feature_importance,
            "explainer": explainer
        }

    @staticmethod
    def perform_wavelet_analysis(dataframe: pd.DataFrame):
        """
        Applies a continuous wavelet transform to the daily percentages of malicious clicks and prints an interpretable summary of the results.

        Args:
            dataframe (pd.DataFrame): DataFrame containing the aggregated click data with columns 'date' and 'verdict_percentage'.

        Returns:
            None: This method prints an interpretable summary of the wavelet transform results.
        """
        LOGGER.info("Performing wavelet analysis")

        # Ensure data is sorted by date
        df = dataframe.sort_values("date")

        # Extract the series of verdict percentages
        data_series = df["verdict_percentage"].values

        # Define scales for the wavelet transform
        # Expected periodicities
        scales = np.arange(1, 31)

        # Perform the Continuous Wavelet Transform (CWT)
        # 'mexh' = Mexican (Ricker) hat wavelet
        cwtmatr, freqs = pywt.cwt(data_series, scales, "mexh")

        # Print structured summary of the results
        print("Wavelet Coefficients Summary:")
        for idx, scale in enumerate(scales):
            max_coeff = np.max(cwtmatr[idx])
            min_coeff = np.min(cwtmatr[idx])
            mean_coeff = np.mean(cwtmatr[idx])
            print(
                f"Scale {scale} (Frequency ~{freqs[idx]:.2f}): Max={max_coeff:.2f}, Min={min_coeff:.2f}, Mean={mean_coeff:.2f}")

        # Identify days with significant coefficients
        significant_days = np.argmax(cwtmatr, axis=1)
        print("\nDays with Peak Coefficients by Scale:")
        for idx, day in enumerate(significant_days):
            print(f"Scale {scales[idx]}: Day {day + 1} with Coefficient {cwtmatr[idx, day]:.2f}")

        print("\nFrequencies associated with CWT scales:")
        print(freqs)

    def generate_advisory(self):
        """
        Generate advisory insights based on the current meta data.

        Returns:
            dict: A dictionary of advisory insights or warnings.
        """
        advisory_messages = []

        # Example rules - note * might move this to a separate file with expanded scope.
        rules = {
            "click_count_ratio": {
                "condition": lambda high, low: high / (low + 1) > 2,
                "message": "High {feature} click count exceeds low by more than {ratio:.2f}%. "
                           "Ensure similar sample sizes for reliable results."
            },
            "tpa_count_ratio": {
                "condition": lambda high, low: high / (low + 1) > 3,
                "message": "High {feature} TPA count exceeds low by more than {ratio:.2f}%. "
                           "Consider verifying the TPA distribution."
            },
            "domain_count_disparity": {
                "condition": lambda high, low: high > 2 * low,
                "message": "High {feature} domain count is significantly larger than low. "
                           "This might skew the analysis."
            }
        }

        # Dynamically analyze the meta data
        feature = self.analysis_feature  # Example: "clawback", "spam score"
        high_clicks = self.meta.get(f"High {feature} click count", 0)
        low_clicks = self.meta.get(f"Low {feature} click count", 0)

        high_tpas = self.meta.get(f"High {feature} tpa count", 0)
        low_tpas = self.meta.get(f"Low {feature} tpa count", 0)

        high_domains = self.meta.get(f"High {feature} domain count", 0)
        low_domains = self.meta.get(f"Low {feature} domain count", 0)

        # Apply rules
        for key, rule in rules.items():
            if "click_count_ratio" in key and rule["condition"](high_clicks, low_clicks):
                advisory_messages.append(
                    rule["message"].format(feature=feature, ratio=(high_clicks / (low_clicks + 1)) * 100)
                )
            if "tpa_count_ratio" in key and rule["condition"](high_tpas, low_tpas):
                advisory_messages.append(
                    rule["message"].format(feature=feature, ratio=(high_tpas / (low_tpas + 1)) * 100)
                )
            if "domain_count_disparity" in key and rule["condition"](high_domains, low_domains):
                advisory_messages.append(
                    rule["message"].format(feature=feature)
                )

        return {"advisory": advisory_messages}
