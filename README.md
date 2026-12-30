# TORGO Transformer

Control vs dysarthric speech classification on TORGO, TensorFlow/Keras.
Speaker-independent split (test speakers unseen in training).

Notebook: `notebooks/TORGO_Transformer_Simple.ipynb`

## Model

Log-Mel spectrogram (251 x 80) -> 2 Transformer encoder blocks,
d_model 128, 4 heads, dropout 0.4 -> masked mean pooling -> softmax.

Training: AdamW lr 3e-4, label smoothing 0.1, SpecAugment, class weights.

XAI: Integrated Gradients over the spectrogram, plus attention heatmaps.

![Architecture](assets/architecture.png)

## Results

| Accuracy | Macro F1 | ROC AUC | Balanced accuracy |
|---|---|---|---|
| 0.737 | 0.675 | 0.643 | 0.666 |

![Metrics](assets/metrics.png)

![XAI heatmap example](assets/xai_heatmap_example.png)

XAI figure is an illustrative format, generated example — replace with model output.

## Run

```bash
pip install -r requirements.txt
python -m src.torgo.train --data-root /path/to/torgo
streamlit run app/streamlit_app.py
```

Dataset: [TORGO](https://www.cs.toronto.edu/~complingweb/data/TORGO/torgo.html)
(not included in this repo). Streamlit app needs
`model/best_transformer_tuned.keras`.

MIT license.
