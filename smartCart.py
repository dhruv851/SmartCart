import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from kneed import KneeLocator


# 1. Load data and handle missing values

df = pd.read_csv("smartcart_customers.csv")

# Income is the only column with missing values - impute with median
df["Income"] = df["Income"].fillna(df["Income"].median())


# 2. Feature engineering

# Customer age (reference year: 2026)
df["Age"] = 2026 - df["Year_Birth"]

# Customer tenure in days, measured from the most recent enrolment
df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"], dayfirst=True)
reference_date = df["Dt_Customer"].max()
df["Customer_Tenure_Days"] = (reference_date - df["Dt_Customer"]).dt.days

# Total amount spent across all product categories
df["Total_Spending"] = (
    df["MntWines"] + df["MntFruits"] + df["MntMeatProducts"]
    + df["MntFishProducts"] + df["MntSweetProducts"] + df["MntGoldProds"]
)

# Total children in household
df["Total_Children"] = df["Kidhome"] + df["Teenhome"]

# Simplify education levels into 3 buckets
df["Education"] = df["Education"].replace({
    "Basic": "Undergraduate", "2n Cycle": "Undergraduate",
    "Graduation": "Graduate",
    "Master": "Postgraduate", "PhD": "Postgraduate",
})

# Simplify marital status into living arrangement
df["Living_With"] = df["Marital_Status"].replace({
    "Married": "Partner", "Together": "Partner",
    "Single": "Alone", "Divorced": "Alone",
    "Widow": "Alone", "Absurd": "Alone", "YOLO": "Alone",
})


# 3. Drop redundant / raw columns

drop_cols = [
    "ID", "Year_Birth", "Marital_Status",
    "Kidhome", "Teenhome", "Dt_Customer",
    "MntWines", "MntFruits", "MntMeatProducts",
    "MntFishProducts", "MntSweetProducts", "MntGoldProds",
]
df_cleaned = df.drop(columns=drop_cols)


# 4. Outlier removal

# Quick visual check of relationships between key features
eda_cols = ["Income", "Recency", "Response", "Age", "Total_Spending", "Total_Children"]
sns.pairplot(df_cleaned[eda_cols])
plt.suptitle("Pairwise relationships of key features", y=1.02)
plt.show()

print("Rows before outlier removal:", len(df_cleaned))
df_cleaned = df_cleaned[df_cleaned["Age"] < 90]
df_cleaned = df_cleaned[df_cleaned["Income"] < 600_000]
print("Rows after outlier removal: ", len(df_cleaned))


# 5. Correlation heatmap

corr = df_cleaned.corr(numeric_only=True)

plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, annot_kws={"size": 6}, cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.show()


# 6. Encode categorical features

cat_cols = ["Education", "Living_With"]

ohe = OneHotEncoder()
encoded_array = ohe.fit_transform(df_cleaned[cat_cols])
encoded_df = pd.DataFrame(
    encoded_array.toarray(),
    columns=ohe.get_feature_names_out(cat_cols),
    index=df_cleaned.index,
)

df_encoded = pd.concat([df_cleaned.drop(columns=cat_cols), encoded_df], axis=1)


# 7. Scale features

X = df_encoded.copy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# 8. Dimensionality reduction with PCA (3 components)

pca = PCA(n_components=3)
X_pca = pca.fit_transform(X_scaled)

print("Explained variance ratio (PCA):", pca.explained_variance_ratio_)
print("Total variance retained:       ", pca.explained_variance_ratio_.sum())

# 3D projection of customers in PCA space
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d")
ax.scatter(X_pca[:, 0], X_pca[:, 1], X_pca[:, 2])
ax.set_xlabel("PCA1")
ax.set_ylabel("PCA2")
ax.set_zlabel("PCA3")
ax.set_title("3D projection of customers (PCA)")
plt.show()


# 9. Choose optimal number of clusters (elbow + silhouette)

# Elbow method - within-cluster sum of squares
wcss = []
for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit_predict(X_pca)
    wcss.append(kmeans.inertia_)

knee = KneeLocator(range(1, 11), wcss, curve="convex", direction="decreasing")
optimal_k = knee.elbow
print("Optimal K (elbow method):", optimal_k)

# Silhouette score for K = 2..10
silhouette_scores = []
for k in range(2, 11):
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(X_pca)
    silhouette_scores.append(silhouette_score(X_pca, labels))

# Combined plot: WCSS and silhouette score on dual axes
k_range = range(2, 11)
fig, ax1 = plt.subplots(figsize=(8, 6))

ax1.plot(k_range, wcss[1:], marker="o", color="blue", label="WCSS")
ax1.set_xlabel("K")
ax1.set_ylabel("WCSS", color="blue")

ax2 = ax1.twinx()
ax2.plot(k_range, silhouette_scores, marker="x", color="red", linestyle="--",
         label="Silhouette")
ax2.set_ylabel("Silhouette Score", color="red")

plt.title("Elbow & Silhouette Score vs K")
plt.show()


# 10. Clustering with K = 4

# K-Means
kmeans = KMeans(n_clusters=4, random_state=42)
labels_kmeans = kmeans.fit_predict(X_pca)

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d")
ax.scatter(X_pca[:, 0], X_pca[:, 1], X_pca[:, 2], c=labels_kmeans)
ax.set_title("K-Means clusters (K=4)")
plt.show()

# Agglomerative clustering
agg_clf = AgglomerativeClustering(n_clusters=4, linkage="ward")
labels_agg = agg_clf.fit_predict(X_pca)

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d")
ax.scatter(X_pca[:, 0], X_pca[:, 1], X_pca[:, 2], c=labels_agg)
ax.set_title("Agglomerative clusters (K=4)")
plt.show()


# 11. Cluster analysis (using Agglomerative labels)

X["cluster"] = labels_agg

palette = ["red", "blue", "yellow", "green"]

# Distribution of customers across clusters
sns.countplot(x=X["cluster"], hue=X["cluster"], palette=palette, legend=False)
plt.title("Number of customers per cluster")
plt.show()

# Income vs Total Spending coloured by cluster
sns.scatterplot(x=X["Total_Spending"], y=X["Income"],
                hue=X["cluster"], palette=palette)
plt.title("Income vs Total Spending by Cluster")
plt.show()

# Cluster-wise summary statistics
cluster_summary = X.groupby("cluster").mean()
print("\nCluster Summary (mean values per cluster):")
print(cluster_summary)