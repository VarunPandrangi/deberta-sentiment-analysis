import argparse
import html
import re
from pathlib import Path
from time import perf_counter

DEFAULT_MODEL = Path(__file__).resolve().parent / "output" / "saved_model"
LFS_HEADER = b"version https://git-lfs.github.com/spec/v1"


def clean_text(text):
    import emoji

    text = emoji.demojize(html.unescape(text))
    text = re.sub(r"https?://\S+|www\.\S+|@\w+", "", text)
    return text.strip()


def load_model(model_dir):
    weights = model_dir / "model.safetensors"
    if not weights.is_file():
        raise ValueError(f"No model.safetensors in {model_dir}")
    with weights.open("rb") as file:
        if file.read(len(LFS_HEADER)) == LFS_HEADER:
            raise ValueError("Model weights are a Git LFS pointer. Run git lfs pull or pass --model-dir.")
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True).eval()
    if model.config.num_labels != 2:
        raise ValueError("The sentiment classifier needs two labels (0 = negative, 1 = positive).")
    return tokenizer, model


def predict(text, tokenizer, model):
    import torch

    cleaned = clean_text(text)
    if not cleaned:
        return {}, cleaned, "Enter some text to analyze."
    start = perf_counter()
    inputs = tokenizer(cleaned, return_tensors="pt", truncation=True, max_length=128)
    with torch.inference_mode():
        negative, positive = model(**inputs).logits.softmax(dim=-1)[0].tolist()
    return {"Negative": negative, "Positive": positive}, cleaned, (
        f"{inputs['input_ids'].shape[-1]} tokens · {perf_counter() - start:.3f} s"
    )


def make_demo(tokenizer, model):
    import gradio as gr

    def analyze(text):
        return predict(text, tokenizer, model)

    with gr.Blocks(title="DeBERTa Sentiment Analysis") as demo:
        gr.Markdown(
            "# DeBERTa Sentiment Analysis\n"
            "Explore the positive and negative model scores for short English text."
        )
        input_text = gr.Textbox(label="Text", lines=3, max_length=2000)
        button = gr.Button("Analyze sentiment", variant="primary")
        scores = gr.Label(label="Model scores", num_top_classes=2)
        cleaned = gr.Textbox(label="Preprocessed text", interactive=False)
        detail = gr.Textbox(label="Inference", interactive=False)
        outputs = [scores, cleaned, detail]
        button.click(analyze, input_text, outputs)
        input_text.submit(analyze, input_text, outputs)
        gr.Examples(
            [["I loved this, thanks so much! 😊"], ["That was a waste of time."], ["The train is here."]],
            inputs=input_text,
        )
    return demo


def main():
    parser = argparse.ArgumentParser(description="Run the local DeBERTa sentiment demo.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--text", help="Print scores for one example instead of opening the web UI.")
    args = parser.parse_args()
    try:
        tokenizer, model = load_model(args.model_dir)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.text is not None:
        scores, _, details = predict(args.text, tokenizer, model)
        print(dict(scores, inference=details))
    else:
        make_demo(tokenizer, model).launch()


if __name__ == "__main__":
    main()
