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
    tokenizer.padding_side = "right"
    if not tokenizer.is_fast:
        raise ValueError("The model export must support a fast tokenizer for long-text scoring.")
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True).eval()
    if model.config.num_labels != 2:
        raise ValueError("The sentiment classifier needs two labels (0 = negative, 1 = positive).")
    return tokenizer, model


WINDOW_SIZE = 128
OVERLAP = 24


def window_weights(owners, lengths, overlap=OVERLAP):
    """Split credit for shared context equally between adjacent windows."""
    if len(owners) != len(lengths):
        raise ValueError("Each segment needs one owner and length.")
    weights = list(lengths)
    for pos in range(1, len(owners)):
        if owners[pos - 1] == owners[pos]:
            if min(lengths[pos - 1], lengths[pos]) <= overlap:
                raise ValueError("A repeated segment must add new tokens.")
            weights[pos - 1] -= overlap // 2
            weights[pos] -= overlap - overlap // 2
    return weights


def predict_many(texts, tokenizer, model):
    import torch

    cleaned_texts = [clean_text(text or "") if len(text or "") <= 2000 else "" for text in texts]
    results = [({}, cleaned, "Enter some text to analyze.") for cleaned in cleaned_texts]
    valid = []
    for index, cleaned in enumerate(cleaned_texts):
        if len(texts[index] or "") > 2000:
            results[index] = ({}, cleaned, "Limit each input to 2,000 characters.")
        elif cleaned:
            valid.append(index)
    if not valid:
        return results
    start = perf_counter()
    texts_to_score = [cleaned_texts[index] for index in valid]
    # Keep the mapping so overflow from A cannot affect B in comparison mode.
    encoded = tokenizer(texts_to_score, return_tensors="pt", padding=True,
                        truncation=True, max_length=WINDOW_SIZE, stride=OVERLAP,
                        return_overflowing_tokens=True)
    owners = encoded.pop("overflow_to_sample_mapping").tolist()
    counts = encoded["attention_mask"].sum(dim=1).tolist()
    special = tokenizer.num_special_tokens_to_add(pair=False)
    weights = window_weights(owners, [count - special for count in counts])
    segments = [[] for _ in valid]
    with torch.inference_mode():
        for offset in range(0, len(owners), 8):
            width = max(counts[offset:offset + 8])
            inputs = {key: tensor[offset:offset + 8, :width] for key, tensor in encoded.items()}
            probabilities = model(**inputs).logits.softmax(dim=-1).tolist()
            for pos, scores in enumerate(probabilities, offset):
                segments[owners[pos]].append((weights[pos], scores))

    elapsed = perf_counter() - start
    for index, parts in zip(valid, segments):
        total = sum(count for count, _ in parts)
        if not total:
            continue
        scores = {
            label: sum(n * values[column] for n, values in parts) / total
            for column, label in enumerate(("Negative", "Positive"))
        }
        usage = f"{total} text tokens"
        if len(parts) > 1:
            usage += f" · {len(parts)} segments"
            if len({values[1] > values[0] for _, values in parts}) > 1:
                usage += " · Segments disagree"
        results[index] = (scores, cleaned_texts[index], f"{usage} · {elapsed:.3f} s per batch")
    return results


def predict(text, tokenizer, model):
    return predict_many([text], tokenizer, model)[0]


def make_demo(tokenizer, model):
    import gradio as gr

    empty = (
        '<div class="score-body"><p>Run the model to compare both class scores.</p>'
        '<div class="score-preview" aria-hidden="true"><span>Negative</span><span></span>'
        '<span>Positive</span><span></span></div></div>'
    )

    def render_result(scores, cleaned, detail):
        if not scores:
            return f'<div class="score-body"><p>{html.escape(detail)}</p></div>', cleaned, ""
        top = max(scores, key=scores.get)
        rows = "".join(
            f'<div class="score-row"><span>{label}</span>'
            f'<meter min="0" max="1" value="{score}" aria-label="{label} score"></meter>'
            f'<span class="score-count">{score:.1%}</span></div>'
            for label, score in scores.items()
        )
        result = (
            f'<div class="score-body" role="status"><div class="score-head">'
            f'<span class="score-result">{top}</span><span>{scores[top]:.1%}</span></div>{rows}'
            f'<p>{html.escape(detail)}</p></div>'
        )
        return result, cleaned, detail

    def analyze(text):
        return render_result(*predict(text, tokenizer, model))

    def compare_texts(a, b):
        return tuple(render_result(*result)[0] for result in predict_many([a, b], tokenizer, model))

    css = Path(__file__).with_name("interface.css").read_text(encoding="utf-8")
    with gr.Blocks(title="DeBERTa Sentiment Analysis", css=css,
                   theme=gr.themes.Base(primary_hue="orange")) as demo:
        with gr.Row(elem_id="sentiment-masthead"):
            gr.Markdown(
                "# DeBERTa Sentiment Analysis\n"
                "Compare how a fine-tuned model scores short English text.",
                elem_id="sentiment-intro",
            )
            gr.HTML(
                '<div class="token-stage" aria-hidden="true"><div class="token-rig">'
                '<div class="token-layer token-input"><span></span><span></span><span></span></div>'
                '<div class="token-layer token-hidden"><span></span><span></span><span></span></div>'
                '<div class="token-layer token-output"><span></span><span></span><span></span></div>'
                '</div></div>',
                elem_id="token-viz",
            )
        with gr.Tab("Score text"):
            with gr.Row(equal_height=False):
                with gr.Column(elem_id="input-panel"):
                    input_text = gr.Textbox(label="Text to analyze", lines=5, max_length=2000,
                                            placeholder="Paste a comment or try an example below.")
                    button = gr.Button("Analyze sentiment", variant="primary")
                    gr.Examples(
                        [["I loved this, thanks so much! 😊"], ["That was a waste of time."], ["The train is here."]],
                        inputs=input_text,
                    )
                with gr.Column(elem_classes=["result-panel"]):
                    gr.Markdown("## Model scores")
                    scores = gr.HTML(value=empty)
                    cleaned = gr.Textbox(label="Preprocessed text", interactive=False)
                    detail = gr.Textbox(label="Inference", interactive=False)
        with gr.Tab("Compare two texts"):
            gr.Markdown("Check how wording changes the model’s scores. Each input is scored independently.")
            with gr.Row(equal_height=False):
                first = gr.Textbox(label="Text A", lines=4, max_length=2000)
                second = gr.Textbox(label="Text B", lines=4, max_length=2000)
            compare = gr.Button("Compare scores", variant="primary")
            gr.Examples(
                [["The handoff was straightforward.", "The handoff took three tries."]],
                inputs=[first, second],
            )
            with gr.Row(equal_height=False):
                with gr.Column(elem_classes=["result-panel"]):
                    gr.Markdown("## Text A scores")
                    first_scores = gr.HTML(value=empty)
                with gr.Column(elem_classes=["result-panel"]):
                    gr.Markdown("## Text B scores")
                    second_scores = gr.HTML(value=empty)
            compare.click(compare_texts, [first, second], [first_scores, second_scores])
        gr.Markdown(
            "The model learned from short English posts. Longer texts share 24 tokens of context between segments. Each token counts once. Review mixed results with care.",
            elem_id="model-limits",
        )
        outputs = [scores, cleaned, detail]
        button.click(analyze, input_text, outputs)
        input_text.submit(analyze, input_text, outputs)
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
