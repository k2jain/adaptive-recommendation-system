# Adaptive Recommendation System with Online Feedback

This project implements a real-time adaptive recommendation system that updates user preferences dynamically based on interaction feedback.

## Features
- User and item embeddings
- Similarity-based ranking (cosine similarity)
- Online learning from feedback (like, click, skip)
- History-aware re-ranking to avoid repetition
- Exploration vs exploitation mechanism
- Probabilistic feedback simulation
- Round-by-round logging and analytics
- Visualization of recommendation trends

## Example Behavior
- Recommendations evolve based on user interactions
- System avoids repeatedly recommending the same item
- Tracks CTR proxy and category drift over time

## CTR Proxy Over Time
![CTR Trend](adaptive_outputs/ctr_proxy_trend.png)

## Recommendation Quality Improvement
![Score Trend](adaptive_outputs/positive_score_trend.png)

## Category Adaptation Over Time
![Category Shift](adaptive_outputs/category_shift_trend.png)

## Outputs
- `user_history.csv`
- `round_logs.csv`
- `positive_score_trend.png`
- `ctr_proxy_trend.png`
- `category_shift_trend.png`

## Tech Stack
Python, NumPy, Pandas, Scikit-learn, Matplotlib

## Run
pip install numpy pandas scikit-learn matplotlib
python adaptive_recommender.py
