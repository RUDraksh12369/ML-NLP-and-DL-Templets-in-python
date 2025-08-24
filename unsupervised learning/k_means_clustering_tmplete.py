# # K-Means Clustering
# ## Importing the libraries
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# ## Importing the dataset

dataset = pd.read_csv('name of dataset.csv')
X = dataset.iloc[:, 1:].values

# ## Using the elbow method to find the optimal number of clusters

from sklearn.cluster import KMeans
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)
plt.plot(range(1, 11), wcss)
plt.title('The Elbow Method')
plt.xlabel('Number of clusters')
plt.ylabel('WCSS')
plt.show()

# ## Training the K-Means model on the dataset
kmeans = KMeans(n_clusters = 5, init = 'k-means++', random_state = 42)#n_clusters can be adjusted based on elbow method
y_kmeans = kmeans.fit_predict(X)

#Visualising the clusters
print(y_kmeans)