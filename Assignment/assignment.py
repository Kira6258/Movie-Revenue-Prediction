#ch.sc.u4aie24041
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering, SpectralClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score
from scipy.spatial.distance import cdist
from scipy.linalg import eigh
BASE = r"src/main/resources/datasets/artificial"
OUT = "outputs"
os.makedirs(OUT, exist_ok=True)

def load_arff(filepath):

    X, y = [], []
    in_data = False
    label_map = {}

    with open(filepath) as f:
        for line in f:

            line = line.strip()

            if not line or line.startswith("%"):
                continue

            if line.upper() == "@DATA":
                in_data = True
                continue

            if in_data:

                parts = line.split(",")

                if len(parts) < 3:
                    continue

                x1 = float(parts[0])
                x2 = float(parts[1])
                lbl = parts[2]

                if lbl not in label_map:
                    label_map[lbl] = len(label_map)

                X.append([x1, x2])
                y.append(label_map[lbl])

    return np.array(X), np.array(y)

def similarity_graph(X):

    dists = cdist(X, X, metric="sqeuclidean")

    sigma = np.sqrt(np.median(dists[dists > 0]))

    W = np.exp(-dists/(2*sigma**2))

    np.fill_diagonal(W,0)

    return W

def compute_laplacian(W):

    D = np.diag(W.sum(axis=1))

    L = D - W

    return D, L

def spectral_clustering(X, k):

    W = similarity_graph(X)

    D, L = compute_laplacian(W)

    eigenvalues, eigenvectors = eigh(L)

    U = eigenvectors[:, :k]

    kmeans = KMeans(n_clusters=k, n_init=20)

    labels = kmeans.fit_predict(U)

    return labels

def compare_algorithms(X, k):

    scaler = StandardScaler()

    Xs = scaler.fit_transform(X)

    algos = {}

    algos["KMeans"] = KMeans(n_clusters=k).fit_predict(Xs)

    algos["Agglomerative"] = AgglomerativeClustering(n_clusters=k).fit_predict(Xs)

    algos["Spectral sklearn"] = SpectralClustering(n_clusters=k).fit_predict(Xs)

    algos["DBSCAN"] = DBSCAN(eps=0.3).fit_predict(Xs)

    return algos

datasets = {
"Flame":"flame.arff",
"Spiral":"spiral.arff",
"Aggregation":"aggregation.arff",
"Compound":"compound.arff"
}

for name,file in datasets.items():

    path = os.path.join(BASE,file)

    X,y = load_arff(path)

    k = len(np.unique(y))

    print("\nProcessing:",name)

    W = similarity_graph(X)

    plt.figure(figsize=(6,5))

    for i in range(len(X)):
        for j in range(i+1,len(X)):
            if W[i,j] > 0.5:
                plt.plot([X[i,0],X[j,0]],[X[i,1],X[j,1]],color="lightblue",linewidth=0.5)

    plt.scatter(X[:,0],X[:,1],c="blue",s=10)

    plt.title(f"{name} - Similarity Graph")

    plt.savefig(f"{OUT}/{name}_1_similarity_graph.png")

    plt.close()

    D,L = compute_laplacian(W)

    plt.figure(figsize=(10,4))

    plt.subplot(1,2,1)

    plt.imshow(D,cmap="viridis")

    plt.title("Degree Matrix")

    plt.colorbar()

    plt.subplot(1,2,2)

    plt.imshow(L,cmap="coolwarm")

    plt.title("Graph Laplacian")

    plt.colorbar()

    plt.savefig(f"{OUT}/{name}_2_laplacian.png")

    plt.close()

    labels = spectral_clustering(X,k)

    plt.figure(figsize=(6,5))

    plt.scatter(X[:,0],X[:,1],c=labels,cmap="rainbow",s=12)

    plt.title(f"{name} - Spectral Clustering")

    plt.savefig(f"{OUT}/{name}_3_spectral.png")

    plt.close()

    algos = compare_algorithms(X,k)

    plt.figure(figsize=(16,4))

    plt.subplot(1,len(algos)+1,1)

    plt.scatter(X[:,0],X[:,1],c=y,cmap="rainbow",s=12)

    plt.title("Ground Truth")

    i=2
    for algo,lab in algos.items():

        plt.subplot(1,len(algos)+1,i)

        plt.scatter(X[:,0],X[:,1],c=lab,cmap="rainbow",s=12)

        plt.title(algo)

        i+=1

    plt.savefig(f"{OUT}/{name}_4_comparison.png")

    plt.close()

print("\nAll visualizations saved in outputs folder.")