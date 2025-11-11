#%% packages
from langchain_ollama.embeddings import OllamaEmbeddings

#%% embedding model instances
local_embedding_model = OllamaEmbeddings(model="nomic-embed-text")

#%% create local embeddings

# (3 versions of text samples with varying lengths and details)
text_sample = ["Java ist eine Programmiersprache", "Python ist auch eine Programmiersprache", "Esperanto ist eine internationale Plansprache", "Balu der Bär", "Shir Khan der Tiger"]
#text_sample = ["Sprache Java", "Sprache Python", "Sprache Esperanto", "Balu der Bär", "Shir Khan der Tiger"]
#text_sample = ["Java", "Python", "Esperanto", "Balu", "Shir Khan"]

embeddings = local_embedding_model.embed_documents(text_sample)
print(f"{len(embeddings)} embeddings created.")

# %% visualize embeddings
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import numpy as np

# reduce the embedding dimensionality
pca = PCA(n_components=2)
vis_dims = pca.fit_transform(embeddings)# create an 2D plot
print(vis_dims )

colors = np.array(['red','blue','yellow', 'gray', 'purple'])  # fixed colors for each point

x = vis_dims[:, 0]
print(f"x: {x}")
y = vis_dims[:, 1]
print(f"y: {y}")

plt.figure(figsize=(10, 8))

plt.subplot(2, 2, 1)
plt.scatter(x, y, c=colors, s=200)
plt.title('Embeddings Visualization with PCA (2D)')
plt.xlabel('X')
plt.ylabel('Y')
plt.show()
