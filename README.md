# SmartCart — Customer Segmentation

An unsupervised ML pipeline that segments ~2,240 US retail customers into 4 behavioural clusters to support targeted marketing and personalised promotions.

**Techniques:** Feature Engineering · PCA · K-Means · Agglomerative Clustering · Elbow Method · Silhouette Score

---

## Project Structure

```
SmartCart/
├── smartCart.py             # End-to-end ML pipeline
├── smartcart_customers.csv  # Raw dataset (2,240 rows, 22 features)
└── requirements.txt         # Python dependencies
```

---

## Dataset

`smartcart_customers.csv` covers demographics (`Age`, `Income`, `Education`, `Marital_Status`), household composition (`Kidhome`, `Teenhome`), spending across 6 product categories, purchase channel behaviour, and campaign response flags.

---

## Pipeline

| Step | What happens |
|---|---|
| **1. Clean** | Impute missing `Income` with column median |
| **2. Feature Engineering** | Derive `Age`, `Total_Spending`, `Total_Children`, `Customer_Tenure_Days`; bucket `Education` into 3 levels; map `Marital_Status` → `Living_With` (Partner / Alone) |
| **3. Outlier Removal** | Drop Age ≥ 90 and Income ≥ $600,000 |
| **4. Encode & Scale** | OneHotEncoder on categoricals · StandardScaler on all features |
| **5. PCA** | Reduce to 3 principal components |
| **6. Find K** | Elbow method (KneeLocator on WCSS) + silhouette score for K = 2–10 → **K = 4** |
| **7. Cluster** | K-Means (K=4) and Agglomerative Clustering with Ward linkage (K=4) |
| **8. Analyse** | Cluster size, Income vs Spending scatter, per-cluster mean feature statistics |

---

## Setup & Usage

```bash
# Install dependencies
pip install -r requirements.txt

# Run the full pipeline
python smartCart.py
```

Plots are rendered sequentially via matplotlib. Cluster summary statistics are printed to the console at the end.

---

## Dependencies

| Package | Purpose |
|---|---|
| `pandas` | Data loading and manipulation |
| `matplotlib` / `seaborn` | Visualisation |
| `scikit-learn` | Preprocessing, PCA, clustering, silhouette score |
| `kneed` | Automated elbow/knee detection |
