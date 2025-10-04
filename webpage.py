import json
from flask import Flask, request, jsonify
from datetime import datetime
import numpy as np

# --- 1. CONFIGURATION AND MOCK DATA SETUP ---

# Define the metrics (M1 to M5) and their respective weights (W_i).
# Weights should sum to 1.0. These would be derived from the Post-Analysis
# regression coefficients (as suggested in the scoring framework).
METRIC_WEIGHTS = {
    # M1: Tight Turn Indicator (Higher = Harder)
    'tight_turn_indicator': 0.35,
    # M2: Transfer Bag Ratio (Higher = Harder)
    'transfer_bag_ratio': 0.25,
    # M3: Load Factor (Higher = Harder)
    'load_factor': 0.15,
    # M4: SSR Intensity (Higher = Harder)
    'ssr_intensity': 0.15,
    # M5: Predicted/Current Delay (Higher = Harder)
    'predicted_delay_mins': 0.10,
}

# Total weight check (should be close to 1.0)
if abs(sum(METRIC_WEIGHTS.values()) - 1.0) > 1e-6:
    print("Warning: Metric weights do not sum exactly to 1.0")

# Mock Daily Normalization Data:
# In a real system, a nightly job would run a batch analysis on the day's
# scheduled flights to calculate the min/max for each metric. This allows
# real-time scoring to normalize against the *expected* daily difficulty spectrum.
MOCK_DAILY_BOUNDARIES = {
    '2025-10-05': {
        'tight_turn_indicator': {'min': 0.05, 'max': 0.85},  # e.g., 1 / (Turn Time - Min Time)
        'transfer_bag_ratio': {'min': 0.10, 'max': 0.90},  # Ratio of transfer bags
        'load_factor': {'min': 0.50, 'max': 1.00},        # Percentage load
        'ssr_intensity': {'min': 0.005, 'max': 0.15},     # SSRs per passenger
        'predicted_delay_mins': {'min': 0, 'max': 90},     # Max expected/observed delay
    },
    '2025-10-06': {
        # ... this dictionary would be populated daily from a database ...
        'tight_turn_indicator': {'min': 0.08, 'max': 0.90},
        'transfer_bag_ratio': {'min': 0.20, 'max': 0.95},
        'load_factor': {'min': 0.45, 'max': 0.95},
        'ssr_intensity': {'min': 0.01, 'max': 0.18},
        'predicted_delay_mins': {'min': 0, 'max': 120},
    }
}

# --- 2. CORE SCORING LOGIC ---

def min_max_normalize(value, min_val, max_val):
    """Applies Min-Max normalization to scale a value between 0 and 1."""
    if max_val <= min_val:
        return 0.5  # Handle division by zero or constant data gracefully
    
    # Clip the value to ensure it stays within [min_val, max_val] for a valid [0, 1] output
    value_clipped = max(min_val, min(max_val, value))
    return (value_clipped - min_val) / (max_val - min_val)

def calculate_fds(flight_metrics: dict, date_str: str) -> dict:
    """
    Calculates the Flight Difficulty Score (FDS) for a single flight in real-time.

    Args:
        flight_metrics: Dictionary containing raw metric values (M1-M5).
        date_str: The operational date ('YYYY-MM-DD') for fetching normalization boundaries.

    Returns:
        A dictionary containing the raw metrics, normalized scores, and the final FDS.
    """
    if date_str not in MOCK_DAILY_BOUNDARIES:
        return {"error": f"Normalization boundaries for date {date_str} not found."}, 400

    daily_boundaries = MOCK_DAILY_BOUNDARIES[date_str]
    normalized_scores = {}
    weighted_score = 0.0

    # 1. Normalize each metric using the daily boundaries
    for metric, weight in METRIC_WEIGHTS.items():
        if metric not in flight_metrics or metric not in daily_boundaries:
            return {"error": f"Missing metric data for {metric}"}, 400

        raw_value = flight_metrics[metric]
        min_val = daily_boundaries[metric]['min']
        max_val = daily_boundaries[metric]['max']

        # Apply normalization
        score = min_max_normalize(raw_value, min_val, max_val)
        
        # Apply weighting and sum up
        weighted_score += score * weight
        normalized_scores[metric] = round(score, 4)

    # 2. Final FDS calculation (scaled to 100 for better reporting)
    final_fds = round(weighted_score * 100, 2)
    
    result = {
        "flight_date": date_str,
        "raw_input": flight_metrics,
        "normalized_scores": normalized_scores,
        "final_fds_100": final_fds,
        "interpretation": "Difficult" if final_fds > 70 else ("Medium" if final_fds > 40 else "Easy")
    }

    return result, 200

# --- 3. FLASK API IMPLEMENTATION ---

app = Flask(__name__)

@app.route('/score_flight', methods=['POST'])
def score_flight_endpoint():
    """
    API endpoint to receive live flight data and return the FDS.
    Expected POST body (JSON):
    {
        "flight_id": "UA123",
        "date": "2025-10-05",
        "metrics": {
            "tight_turn_indicator": 0.65,
            "transfer_bag_ratio": 0.82,
            "load_factor": 0.95,
            "ssr_intensity": 0.12,
            "predicted_delay_mins": 45
        }
    }
    """
    try:
        data = request.json
        flight_id = data.get('flight_id')
        date_str = data.get('date')
        metrics = data.get('metrics')

        if not all([flight_id, date_str, metrics]):
            return jsonify({"error": "Missing flight_id, date, or metrics in request."}), 400

        # Perform the calculation
        result, status_code = calculate_fds(metrics, date_str)
        
        if status_code != 200:
            return jsonify(result), status_code

        # Add flight ID and return the final result
        result['flight_id'] = flight_id
        return jsonify(result), 200

    except Exception as e:
        # Log the error in a real production environment
        print(f"An error occurred during scoring: {e}")
        return jsonify({"error": "Internal server error during processing."}), 500

# Helper to run the app if executed directly
if __name__ == '__main__':
    # To run this, save the file as realtime_fds_calculator.py and execute:
    # python realtime_fds_calculator.py
    # Then access the endpoint via POST request.
    print("Flight Difficulty Scoring Microservice is running.")
    print("Example Date Available: 2025-10-05")
    app.run(debug=True, port=5000)
