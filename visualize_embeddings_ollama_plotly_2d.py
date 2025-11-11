#%% packages
from langchain_ollama.embeddings import OllamaEmbeddings

#%% embedding model instances
local_embedding_model = OllamaEmbeddings(model="nomic-embed-text")

#%% create local embeddings

# 3 versions of text samples with varying lengths and details
text_sample = ["Java ist eine Programmiersprache", "Python ist auch eine Programmiersprache", "Esperanto ist eine internationale Plansprache", "Balu der Bär", "Shir Khan der Tiger"]
#text_sample = ["Sprache Java", "Sprache Python", "Sprache Esperanto", "Balu der Bär", "Shir Khan der Tiger"]
#text_sample = ["Java", "Python", "Esperanto", "Balu", "Shir Khan"]

embeddings = local_embedding_model.embed_documents(text_sample)
print(f"{len(embeddings)} embeddings created.")

# %% visualize embeddings
from sklearn.decomposition import PCA
import numpy as np
import plotly.express as px

# reduce the embedding dimensionality
pca = PCA(n_components=2)
vis_dims = pca.fit_transform(embeddings)# create an 2D plot
print(vis_dims )

x = vis_dims[:, 0]
print(f"x: {x}")
y = vis_dims[:, 1]
print(f"y: {y}")

labels = [x[0:20] for x in text_sample]
fig = px.scatter(
    x=vis_dims[:, 0],
    y=vis_dims[:, 1],
    text=labels,
    labels={'x': 'PCA Component 1', 'y': 'PCA Component 2'}, 
    title='2D PCA of Embeddings | Java, Python, Esperanto, Balu, Shir Khan'
)

fig.show()