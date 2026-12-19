# DeBERTa Sentiment Analysis

[Workflow overview](#workflow-overview) · [Quick check](#quick-check)

A binary sentiment classifier for short English social-media text. The training notebook fine-tunes DeBERTa v3 on Sentiment140 and compares it with a TF-IDF logistic regression baseline. The Gradio demo shows the cleaned text, both class scores, and inference time.

![DeBERTa Sentiment Analysis showing side-by-side classifier results](docs/screenshots/readme-preview.jpg)

## Run locally

Use Python 3.11 or 3.12 and Git LFS. A regular Git clone with LFS enabled downloads the model and dataset. If you cloned with LFS downloads disabled, fetch the model separately:

```bash
git lfs install
git lfs pull --include="output/saved_model/model.safetensors"
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:7860` and use **Compare two texts** to score two snippets independently and review their results side by side. To score text from a terminal, run the following command.

```bash
python app.py --text "I loved it!"
```

If you have the fine-tuned export elsewhere, pass `--model-dir PATH`. The directory must contain the model weights and tokenizer files. The [training notebook](nlp-kaggle1.ipynb) records the Kaggle workflow and exports the model. To reproduce training with Kaggle, attach Sentiment140 or adjust the notebook's input CSV path. The [Git LFS dataset](data/training.1600000.processed.noemoticon.csv) is also available in this repository.

![Review the cleaned text and scores for one input.](docs/screenshots/sentiment-workbench.jpg)

## Recorded evaluation

| Metric | DeBERTa v3 | TF-IDF baseline |
| --- | ---: | ---: |
| Accuracy | 88.38% | |
| F1 | 0.883 | |
| Matthews correlation coefficient | 0.768 | 0.633 |

Values come from the [saved evaluation](output/final_metrics.json). Model scores are softmax outputs. The labels are positive and negative, so neutral, mixed, sarcastic, and out-of-domain inputs can be ambiguous.

![Compare actual and predicted classes in the saved evaluation.](output/confusion_matrix.png)

## How a prediction is made

```mermaid
flowchart LR
  A["Short English text"] --> B["Decode entities, expand emojis, remove URLs"]
  B --> C["DeBERTa tokenizer"]
  C --> D["Fine-tuned classifier"]
  D --> E["Positive and negative scores"]
```

The demo illustrates how a support or feedback team could use a sentiment score to prioritize review. It shows the cleaned input beside the scores so the reader can see what reached the model.

The app splits longer texts into windows of up to 128 tokens, including special tokens. Adjacent windows share 24 text tokens. This gives the model context when a phrase crosses the boundary. For each shared span, the app assigns 12 tokens of weight to each window. The total weight equals the original token count, even across batches. Each call scores at most eight windows. Padding and special tokens have zero weight. Run `python -m unittest test_long_text` to verify token counts and compare a short input with direct model output. These checks do not measure a change in accuracy on long reviews. **Segments disagree** means the highest-scoring class differs across segments. Review the source text before you act on a mixed result. This aggregation is a heuristic for a model trained on short posts. The app checks each input separately and accepts up to 2,000 characters.

## Workflow overview

![Sentiment scoring workflow](docs/workflow.svg)

1. Enter English text.
2. Clean the text.
3. Run DeBERTa.
4. Read both scores.

## Quick check

1. Open Compare two texts.
2. Enter a positive example.
3. Enter a negative example.
4. Select Compare scores.
5. Review the predicted class and both scores for each input.

**Expected result.** The results show a predicted class and two class scores for each input.

**If the check fails.** If the model cannot load, run Git LFS pull for the weights. Check the model directory before you restart the app.
