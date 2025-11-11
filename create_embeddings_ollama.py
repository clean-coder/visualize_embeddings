#%% packages
from langchain_ollama.embeddings import OllamaEmbeddings

#%% embedding model instances
local_embedding_model = OllamaEmbeddings(model="nomic-embed-text")

#%% create local embeddings
text_sample = ["hallo und willkommen", "dies ist ein weiterer Beispielsatz"]
embeddings = local_embedding_model.embed_documents(text_sample)

#%% output
print(f"{len(embeddings)} embeddings created.")
print(f"first embedding len: {len(embeddings[0])}")

# %%
from pprint import pprint
pprint(embeddings[0], width=30)

