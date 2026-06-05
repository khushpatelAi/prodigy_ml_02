# 🛍️ Mall Customer Segmentation using K-Means Clustering

> **Internship Project** — Unsupervised Machine Learning | Python | Scikit-learn

---

## 📌 Project Overview

This project applies the **K-Means Clustering** algorithm to segment mall customers into distinct groups based on their demographic and purchase behaviour data. The goal is to help the retail store understand its customer base and design targeted marketing strategies for each segment.

---

## 📂 Dataset

| Field | Details |
|---|---|
| **File** | `Mall_Customers.csv` |
| **Source** | Mall customer records |
| **Rows** | 200 customers |
| **Columns** | 5 features |

### Features
| Column | Description |
|---|---|
| `CustomerID` | Unique customer identifier |
| `Gender` | Male / Female |
| `Age` | Customer age (years) |
| `Annual Income (k$)` | Annual income in thousands of dollars |
| `Spending Score (1-100)` | Store-assigned score based on spending behaviour |

---

## 🧠 Algorithm — K-Means Clustering

K-Means is an **unsupervised machine learning** algorithm that partitions data into **K distinct clusters** by minimizing the within-cluster sum of squares (WCSS).

### How it works:
1. Initialize K centroids using **k-means++** (smarter initialization)
2. Assign each point to the nearest centroid
3. Recalculate centroids as the mean of assigned points
4. Repeat until convergence

---

## ⚙️ Tech Stack

| Tool | Purpose |
|---|---|
| `Python 3.x` | Programming language |
| `Pandas` | Data loading & manipulation |
| `NumPy` | Numerical operations |
| `Scikit-learn` | K-Means algorithm & StandardScaler |
| `Matplotlib` | Visualizations |
| `Seaborn` | Statistical plots |

---

## 🚀 How to Run

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/mall-customer-segmentation.git
cd mall-customer-segmentation
```

### 2. Install dependencies
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### 3. Run the script
```bash
python kmeans_clustering.py
```

> ✅ Make sure `Mall_Customers.csv` is in the **same folder** as the script.

---

## 📊 Results

### Optimal K Selection
- Tested K = 2 to 10 using **Elbow Curve** and **Silhouette Score**
- **Optimal K = 6** (Silhouette Score = 0.4284)

### Customer Segments Discovered

| Cluster | Label | Customers | Avg Age | Avg Income | Avg Spending |
|---|---|---|---|---|---|
| 0 | Middle-income, Older Moderate | 45 | 56 | $54k | 49 |
| 1 | Middle-income, Young Moderate | 39 | 27 | $57k | 48 |
| 2 | High Income, Low Spend | 33 | 42 | $89k | 17 |
| **3** | **High Income, High Spend ⭐** | **39** | **33** | **$87k** | **82** |
| 4 | Low Income, High Spend | 23 | 25 | $25k | 78 |
| 5 | Low Income, Low Spend | 21 | 46 | $26k | 19 |

> ⭐ **Cluster 3** is the most valuable segment — young, high income, high spending customers.

---

## 📈 Visualizations

The script generates a **9-panel dashboard** (`kmeans_clustering.png`) including:

- 📉 Elbow Curve (WCSS vs K)
- 📊 Silhouette Score per K
- 🔵 Income vs Spending Score scatter plot
- 🔵 Age vs Spending Score scatter plot
- 🔵 Age vs Income scatter plot
- 📦 Cluster size bar chart
- 📦 Income distribution by cluster (box plot)
- 📦 Spending Score by cluster (box plot)
- 🌡️ Cluster profile heatmap

---

## 📁 Output Files

| File | Description |
|---|---|
| `kmeans_clustering.png` | 9-panel visualization dashboard |
| `customers_clustered.csv` | Original data + `Cluster` + `Cluster_Label` columns |

---

## 💡 Business Insights & Marketing Strategy

| Cluster | Customer Type | Recommended Strategy |
|---|---|---|
| Cluster 3 | High Income, High Spend | Premium products, loyalty rewards, VIP programs |
| Cluster 4 | Young impulse buyers | Flash sales, BNPL offers, trend-driven campaigns |
| Cluster 2 | Wealthy but cautious | Quality-focused messaging, exclusive offers |
| Cluster 1 | Young moderate spenders | Bundled deals, membership discounts |
| Cluster 0 | Older moderate spenders | Comfort & reliability messaging, loyalty programs |
| Cluster 5 | Budget-conscious | Discount campaigns, value-for-money offers |

---

## 👤 Author

**Pat**
Internship Project — Machine Learning & Data Science

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
