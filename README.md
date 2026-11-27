# Forest CoverType Classification and Clustering

## Project Overview

This project presents a comprehensive comparative study of Machine Learning algorithms using the **Forest CoverType Dataset** from the UCI Machine Learning Repository (available through Scikit-learn).

The primary objective is to predict the forest cover type of a given geographical area using cartographic and environmental features. The project also explores unsupervised learning techniques to identify patterns and clusters in the dataset.

The project combines supervised classification and unsupervised clustering to understand how different Machine Learning approaches perform on a large, multiclass, imbalanced dataset.

## Objectives

- Perform Exploratory Data Analysis (EDA) on the Forest CoverType Dataset.
- Understand the distribution of features and target classes.
- Apply and compare multiple supervised Machine Learning algorithms.
- Evaluate models using appropriate classification metrics.
- Perform hyperparameter tuning using GridSearchCV.
- Apply unsupervised clustering techniques using K-Means and DBSCAN.
- Use the Elbow Method to investigate a suitable number of clusters.

## Dataset Description

The Forest CoverType Dataset contains **581,012 observations and 54 input features**.

| Property            | Description               |
| ------------------- | ------------------------- |
| Total observations  | 581,012                   |
| Input features      | 54                        |
| Target classes      | 7                         |
| Continuous features | 10                        |
| Binary features     | 44                        |
| Prediction task     | Multiclass classification |

### Feature Categories

The dataset includes:

- Elevation
- Aspect
- Slope
- Horizontal Distance to Hydrology
- Vertical Distance to Hydrology
- Horizontal Distance to Roadways
- Hillshade measurements
- Horizontal Distance to Fire Points
- Wilderness Area indicators
- Soil Type indicators

### Target Classes

The target variable represents seven forest cover types:

1. Spruce/Fir
2. Lodgepole Pine
3. Ponderosa Pine
4. Cottonwood/Willow
5. Aspen
6. Douglas-fir
7. Krummholz

## Technologies and Libraries

- Python
- Google Colab / Jupyter Notebook
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## Project Workflow

The project follows these major steps:

1. **Data Collection:** Load the Forest CoverType Dataset using Scikit-learn.
2. **Exploratory Data Analysis:** Examine dataset dimensions, feature distributions, class distribution, and missing values.
3. **Data Preprocessing:** Perform stratified train-test splitting and feature scaling where required.
4. **Feature Selection:** Conduct feature-reduction experiments using correlation-based selection and L1 regularization.
5. **Model Training:** Train different supervised classification algorithms.
6. **Model Evaluation:** Evaluate performance using Accuracy, Macro F1, Weighted F1, and Balanced Accuracy.
7. **Hyperparameter Tuning:** Use GridSearchCV with stratified cross-validation.
8. **Unsupervised Learning:** Apply K-Means and DBSCAN to explore clustering patterns.
9. **Visualization:** Use the Elbow Method and WCSS to study cluster compactness.
10. **Model Saving:** Save the optimized Random Forest model using Joblib.

## Machine Learning Algorithms

### Supervised Learning

The following classification algorithms are explored:

| Algorithm                 | Description                                      |
| ------------------------- | ------------------------------------------------ |
| Logistic Regression       | Linear classification algorithm                  |
| K-Nearest Neighbors (KNN) | Classifies observations using nearby data points |
| Decision Tree             | Uses rule-based decision splits                  |
| Random Forest             | Ensemble of multiple decision trees              |

The main model comparison uses the complete set of 54 features. Separate feature-reduction experiments are also conducted using 15 selected features.

### Unsupervised Learning

**1. K-Means Clustering**

K-Means groups observations into clusters based on their distances from cluster centroids.

The Elbow Method is used to investigate a suitable number of clusters.

**2. DBSCAN**

DBSCAN (Density-Based Spatial Clustering of Applications with Noise) identifies clusters based on the density of data points.

It can identify noise points and does not require the number of clusters to be specified in advance.

### Elbow Method and WCSS

WCSS (Within-Cluster Sum of Squares) measures the compactness of clusters by calculating the sum of squared distances between observations and their assigned cluster centroids.

The Elbow Method plots WCSS against different values of K. The point where the decrease in WCSS starts becoming less significant is considered a potential elbow point.

## Model Evaluation Metrics

The supervised classification models are evaluated using:

- **Accuracy:** Measures the proportion of correctly classified observations.
- **Macro F1-Score:** Calculates the F1-score independently for each class and takes their unweighted average.
- **Weighted F1-Score:** Calculates the average F1-score while considering the number of observations in each class.
- **Balanced Accuracy:** Calculates the average recall across all classes.
- **Confusion Matrix:** Shows the distribution of correct and incorrect predictions across classes.

For clustering, metrics such as Silhouette Score, Adjusted Rand Index (ARI), and Normalized Mutual Information (NMI) are used where applicable.

## Results

### Random Forest – Best Saved Model

The best saved Random Forest model achieved the following results in the test set:

| Metric         |  Score |
| -------------- | -----: |
| Accuracy       | 93.53% |
| Macro F1-Score | 0.8887 |

### Best Hyperparameters

| Hyperparameter       | Value |
| -------------------- | ----- |
| Number of Estimators | 200   |
| Max Features         | 0.5   |
| Max Depth            | None  |
| Min Samples Leaf     | 1     |

The saved model uses 15 selected features.

**Note:** The reported Random Forest result comes from the saved 15-feature model. Results from experiments using different feature sets should be interpreted separately.

## Model Saving and Loading

The optimized Random Forest model is saved in Joblib format.

Example:

```python
import joblib

joblib.dump(model, "optimized_random_forest.joblib")
```

Load the saved model:

```python
loaded_rf = joblib.load("optimized_random_forest.joblib")

best_rf = loaded_rf["model"]
selected_features = loaded_rf["features"]
```

The saved object contains the trained model, selected feature names, best parameters, and recorded evaluation metrics.

## Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
```

### 2. Navigate to the Project Directory

```bash
cd YOUR_REPOSITORY
```

### 3. Install Dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn joblib
```

### 4. Run the Notebook

Open the project notebook in Jupyter Notebook or Google Colab.

The dataset can be loaded using:

```python
from sklearn.datasets import fetch_covtype

data = fetch_covtype(as_frame=True)

X = data.data
y = data.target
```

## Key Learnings

Through this project, we explored:

- Handling a large-scale multiclass dataset.
- Understanding class imbalance and its impact on classification.
- Applying different classification algorithms.
- Comparing models using multiple evaluation metrics.
- Performing hyperparameter tuning using GridSearchCV.
- Understanding feature selection and dimensionality reduction experiments.
- Applying K-Means and DBSCAN for unsupervised learning.
- Understanding WCSS and the Elbow Method.
- Saving and loading trained Machine Learning models.

## Future Improvements

- Experiment with additional classification algorithms.
- Explore advanced hyperparameter optimization techniques.
- Investigate different feature-selection strategies.
- Improve clustering performance through parameter tuning.
- Compare clustering results using multiple evaluation metrics.
- Explore dimensionality reduction techniques for high-dimensional clustering.

## Conclusion

This project explores both supervised and unsupervised Machine Learning techniques on the Forest CoverType Dataset.

The supervised learning experiments demonstrate the effectiveness of ensemble learning, particularly Random Forest, in handling multiclass classification. The unsupervised learning experiments extend the analysis by exploring natural groupings and density-based structures in the data.

The project provides practical experience in the complete Machine Learning workflow, from data preprocessing and model development to evaluation, optimization, and deployment through model serialization.

---

**Project:** Forest CoverType Classification and Clustering
**Language:** Python
**Environment:** Google Colab / Jupyter Notebook
**Primary Library:** Scikit-learn
