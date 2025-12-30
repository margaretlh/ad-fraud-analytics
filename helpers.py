"""This module contains helpers for the Cheq analysis application"""

import ast

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder


def summarize_correlations(corr_matrix: pd.DataFrame, threshold: float = 0.7) -> dict:
    """
    Summarize feature correlations from a correlation matrix.

    This function iterates over the columns of the provided correlation matrix and identifies
    features that are correlated with an absolute correlation coefficient greater than or equal
    to the specified threshold. The function returns a summary dictionary where each key is a
    feature, and the associated value is another dictionary containing its correlated features
    and their respective correlation coefficients.

    Args:
        corr_matrix (pd.DataFrame): The correlation matrix containing features and their
                                     correlation coefficients.
        threshold (float, optional): The absolute threshold for correlation. Features with
                                     correlations above this threshold will be included in
                                     the summary. Default is 0.7.

    Returns:
        dict: A dictionary summarizing features and their correlated features with
              correlation coefficients.
    """
    summary = {}
    for col in corr_matrix.columns:
        correlated_features = corr_matrix.index[corr_matrix[col].abs() >= threshold].tolist()
        correlated_features.remove(col)  # Exclude the feature itself

        if correlated_features:
            summary[col] = {feature: corr_matrix[col][feature] for feature in correlated_features}

    return summary


def clean_reasons(reason):
    if isinstance(reason, str):
        # Remove newlines and extra spaces
        cleaned = reason.replace("\n", "").replace(" ", "")
        # Convert string representation of list to actual list
        try:
            return ast.literal_eval(cleaned) if cleaned != "[]" else []
        except (ValueError, SyntaxError):
            return []
    return []


def cluster_and_summarize(df, n_clusters=10):
    # Drop the prediction column
    feature_columns = df.columns.drop("prediction")

    # Dictionary to store label encoders for decoding later
    label_encoders = {}

    # Ensure all columns are numerical (apply LabelEncoder if needed)
    for col in feature_columns:
        if df[col].dtype == "object":  # Check if it's a string column
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            label_encoders[col] = le  # Store the encoder for decoding later

    # Apply KMeans clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    df["cluster"] = kmeans.fit_predict(df[feature_columns])

    # Group by the cluster and calculate mean for each feature
    clustered_summary = df.groupby("cluster").mean().reset_index()

    # Decode the columns back to original values for interpretability
    for column, encoder in label_encoders.items():
        clustered_summary[column] = encoder.inverse_transform(clustered_summary[column].astype(int))

    return clustered_summary


def convert_to_list(data):
    """Converts problematic string representations of lists to actual lists."""
    if pd.isna(data) or data == "[]":
        return []
    try:
        # Remove newline characters and extra spaces
        cleaned_data = data.replace("\n", "").replace(" ", "")
        # Convert string to list
        return ast.literal_eval(cleaned_data)
    except (ValueError, SyntaxError):
        # Log the error or handle it as per your policy
        return []
