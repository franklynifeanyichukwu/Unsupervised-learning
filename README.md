# Customer Segmentation Using Machine Learning

## 1. Project Overview

This project uses Unsupervised Machine Learning to group mall customers into different segments based on their age, annual income, and spending score. The goal is to help businesses understand customer behaviour and develop targeted marketing strategies for different customer groups.

The project applies K-Means Clustering, compares it with Agglomerative Clustering, and uses Principal Component Analysis (PCA) to visualize customer segments.

## 2. Dataset

**Dataset:** Mall Customer Segmentation

**Source:** [Kaggle - Mall Customer Segmentation](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)

- Number of records: 200
- Number of columns: 5
- File: `Mall_Customers.csv`

### Dataset Features

- CustomerID
- Gender
- Age
- Annual Income (k$)
- Spending Score (1-100)

## 3. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## 4. Project Methodology

The following steps were performed:

1. Loaded and explored the dataset.
2. Checked for missing values and duplicate records.
3. Cleaned and prepared the dataset.
4. Selected Age, Annual Income, and Spending Score as clustering features.
5. Applied StandardScaler to scale the features.
6. Used the Elbow Method to investigate the optimal number of clusters.
7. Trained a K-Means clustering model.
8. Compared K-Means with Agglomerative Clustering.
9. Evaluated the models using the Silhouette Score.
10. Applied PCA to visualize customer segments in two dimensions.
11. Interpreted and named the customer segments.
12. Saved the trained model and scaler for deployment.

## 5. Model Evaluation

The models were evaluated using the Silhouette Score.

| Model | Silhouette Score |
|---|---:|
| K-Means | 0.4166 |
| Agglomerative Clustering | 0.3900 |

K-Means achieved a higher Silhouette Score than Agglomerative Clustering in the five-cluster comparison. This indicates that K-Means produced better-separated customer groups in this experiment.

The Elbow Method and Silhouette Score were considered when selecting the clustering configuration.

## 6. Customer Segments

The K-Means model identifies five customer segments:

1. Budget-conscious customers
2. Young enthusiastic shoppers
3. Premium high-value customers
4. Wealthy low-spending customers
5. Average customers

These segments help businesses understand differences in customer income and spending behaviour.

## 7. Streamlit Web Application

The trained model was deployed using Streamlit.

Users enter:
- Customer Age
- Annual Income
- Spending Score

After clicking the prediction button, the application displays the assigned customer cluster, segment name, and a description of the customer's behaviour.

## 8. Project Structure

```text
customer-segmentation/
│
├── data/
│   └── Mall_Customers.csv
│
├── notebooks/
│   └── customer_segmentation.ipynb
│
├── models/
│   ├── kmeans_model.pkl
│   ├── scaler.pkl
│   └── segment_names.pkl
│
├── streamlit_app.py
├── requirements.txt
└── README.md
```

## 9. How to Run the Project

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate to the project directory:

```bash
cd customer-segmentation
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run streamlit_app.py
```

## 10. Project Conclusion

This project demonstrates how Unsupervised Machine Learning can be used to identify customer groups based on their characteristics and spending behaviour.

The resulting customer segments can help businesses make better marketing decisions, personalize offers, and improve customer engagement.

The trained K-Means model is integrated into an interactive Streamlit application for customer segment prediction.