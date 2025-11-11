# Visualize Embeddings
* visualize the embeddings of 5 words (or sentences) using `matplotlib` and `plotly`
* PCA (Principal component analysis) from `scikit-learn` is used for the projection to data (embedding vectors) to a lower dimensional space
* for the creation of the embeddings, the Ollama `nomic-embed-text` model is used
* there are 3 versions of text samples with varying lengths and details:
  * "Java ist eine Programmiersprache", "Python ist auch eine Programmiersprache", "Esperanto ist eine internationale Plansprache", "Balu der Bär", "Shir Khan der Tiger"
  * "Sprache Java", "Sprache Python", "Sprache Esperanto", "Balu der Bär", "Shir Khan der Tiger"
  * "Java", "Python", "Esperanto", "Balu", "Shir Khan"

## Screenshots
<img src="images/scatter_matplot.png" alt="with matplotlib" width="300"/>
<img src="images/scatter_plotly_2d.png" alt="with plotly 2d" width="300"/>
<img src="images/scatter_plotly_3d.png" alt="with plotly 3d" width="300"/>

## Installation Tip
* in case you run into trouble using `uv` for installing `scikit-learn` or `plotly`, you can use as workaround `pip`
```
pip install scikit-learn

pip install plotly
pip install plotly_express
```