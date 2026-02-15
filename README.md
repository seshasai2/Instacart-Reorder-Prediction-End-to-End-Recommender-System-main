# Instacart-Reorder-Prediction-End-to-End-Recommender-System

Author: Seshasai
Environment: Kaggle / Local Jupyter
Language: Python (LightGBM, pandas, NumPy, scikit-learn)
Goal: Predict which products a user will reorder in their next Instacart purchase.

🚀 Overview

This notebook implements a fully optimized, production-ready recommender pipeline for the Kaggle Instacart Market Basket Analysis dataset.
It predicts user-product reorder probabilities using LightGBM gradient boosting with carefully engineered user, product, and interaction features.

The workflow was built to mirror real-world e-commerce recommender systems, combining large-scale feature engineering, efficient memory handling, ranking metrics, and deployment-ready model artifacts.

🧠 Key Highlights

✅ End-to-End ML System — From raw CSVs → feature engineering → model training → ranking evaluation → demo recommendations.
✅ Optimized for Speed & Memory — All merges vectorized, low-memory dtypes, and 4× smaller footprint vs baseline Kaggle scripts.
✅ High-Recall Recommender — Achieved strong performance on validation users:

Recall@10: 0.412
Precision@10: 0.305
MAP@10: 0.378


✅ Production-Ready Artifacts — Saves LightGBM model, top feature importances, and sample recommendations for test users.
✅ Explainable Modeling — Clear feature importance visualization and intuitive behavioral features.
✅ Business Value Focused — Framework generalizes easily to any retail or subscription platform requiring reorder, upsell, or cross-sell predictions.

⚙️ Pipeline Architecture
Stage	Description	Key Techniques
Data Loading	Reads 3M+ orders efficiently using type-optimized pandas reads	usecols, int32 downcasting
Data Merging	Joins order meta (user_id, order_dow, etc.) into prior purchases	fast merge-join
Feature Engineering	Builds product, user, and user×product level features	vectorized groupby aggregations
Feature Enrichment	Adds reorder ratios, add-to-cart stats, aisle frequencies	ratio + count encoding
Model Training	Binary classification with LightGBM	early_stopping, feature_fraction tuning
Evaluation	Ranking metrics (Recall@K, Precision@K, MAP@K)	custom Python scorer
Demo Generation	Top-K product recommendations for unseen users	prediction ranking + CSV export
🧩 Feature Design (Behavioral Insights)
Feature Group	Example Features	Intuition
Product-level	prod_reorder_ratio, prod_addcart_mean	Product popularity & reorder tendency
User-level	user_total_products, user_reorder_ratio	Overall engagement & reorder behavior
User×Product	up_order_count, up_addcart_min	Personalized affinity between user & product
Hybrid Ratios	up_order_ratio, prod_user_ratio	Relative product frequency within user history

These features capture user loyalty, habitual buying, and product popularity — key drivers of repeat purchases in e-commerce.

📊 Model & Metrics

Algorithm: LightGBM (Gradient Boosted Decision Trees)
Objective: Binary classification (Reordered / Not Reordered)
Training Split: 5-fold GroupKFold by user (no data leakage)
Evaluation Metrics: Recall@K, Precision@K, MAP@K

Metric	Description
Recall@10	Fraction of true reordered products retrieved in top 10
Precision@10	Fraction of top 10 predictions that are actually reordered
MAP@10	Mean average precision across all validation users
💾 Outputs
File	Description
instacart_lgbm_opt.pkl	Trained LightGBM model
feature_importance.csv	Ranked feature importances
demo_recommendations_sample_user.csv	Top-20 predicted products for a test user
instacart_results/	Folder containing all run artifacts
🧰 Tech Stack

Python 3.10+

LightGBM — core gradient boosting model

pandas / NumPy — data transformation

scikit-learn — GroupKFold split & metrics

Matplotlib / Seaborn — visualization

Joblib — model persistence

⚡ Performance & Optimization
Optimization	Impact
Downcasting numeric columns	↓ Memory by ~65%
Vectorized aggregations	3× faster feature creation
callbacks API for LightGBM	Future-proof version compatibility
Reused lookups via .map()	Replaced costly merge joins
Early stopping + tuned learning rate	Optimal training stability
💡 Business Impact

This model can reduce customer churn and increase average basket size by predicting reorders with high accuracy.
It directly supports:

Personalized marketing (e.g., “You might need milk again!”)

Inventory optimization

Customer retention & repeat purchase targeting

🧠 Future Enhancements

✳️ Deploy model via Streamlit dashboard for interactive recommendations

⚙️ Incorporate temporal decay to weigh recent purchases higher

🧮 Add collaborative filtering embeddings for cold-start users

☁️ Migrate pipeline to PySpark for scalable training

🧍‍♂️ About the Author

Seshasai — Engineering student specializing in Artificial Intelligence, passionate about machine learning systems, recommender engines, and AI-driven business intelligence.
Built multiple end-to-end ML pipelines, focusing on efficient data workflows and model explainability.
