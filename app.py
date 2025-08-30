import gradio as gr
import torch
import json
import base64
import argparse
from lm import TransformerLM
from tokenization import Tokenizer

def load_model_from_checkpoint(checkpoint_path, config_path):
    with open(config_path, "r") as f:
        config = json.load(f)

    model = TransformerLM(
        vocab_size=config["vocab_size"],
        d_model=config["d_model"],
        num_heads=config["num_heads"],
        num_layers=config["num_layers"],
        max_seq_len=config["context_length"],
        d_ff=config["d_ff"],
        theta=config["rope_theta"],
        device="cuda" if torch.cuda.is_available() else "cpu"
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    return model

def load_tokenizer(vocab_path, merges_path):
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab_data = json.load(f)
        vocab = {int(k): base64.b64decode(v) if isinstance(v, str) else v
                 for k, v in vocab_data.items()}

    merges = []
    with open(merges_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                parts = line.split()
                if len(parts) == 2:
                    byte1 = bytes.fromhex(parts[0])
                    byte2 = bytes.fromhex(parts[1])
                    merges.append((byte1, byte2))

    return Tokenizer(vocab, merges, ["<|endoftext|>", "<|pad|>"])

def generate_text(prompt, max_new_tokens, model, tokenizer):
    tokens = tokenizer.encode(prompt)
    input_tensor = torch.tensor([tokens]).to(next(model.parameters()).device)
    generated_text = prompt

    for _ in range(max_new_tokens):
        with torch.no_grad():
            logits = model(input_tensor)
            next_token = torch.argmax(logits[0, -1, :]).item()

        next_word = tokenizer.decode([next_token])
        generated_text += " " + next_word

        tokens.append(next_token)
        if len(tokens) >= model.max_seq_len:
            tokens = tokens[-model.max_seq_len:]
        input_tensor = torch.tensor([tokens]).to(input_tensor.device)

    return generated_text

def main():
    parser = argparse.ArgumentParser(description="Gradio LM Inference")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Path to the folder containing trained model and tokenizer")
    args = parser.parse_args()

    output_dir = args.output_dir
    model = load_model_from_checkpoint(f"{output_dir}/best_model.pt", f"{output_dir}/config.json")
    tokenizer = load_tokenizer(f"{output_dir}/vocab.json", f"{output_dir}/merges.txt")

    def gr_generate(prompt, max_new_tokens):
        return generate_text(prompt, max_new_tokens, model, tokenizer)

    with gr.Blocks() as demo:
        gr.Markdown("## 📝 Mini GPT-3 Style LM Demo")
        with gr.Row():
            with gr.Column():
                prompt = gr.Textbox(lines=2, label="Enter your prompt", placeholder="Type a story beginning...")
                max_new_tokens = gr.Slider(10, 100, value=30, step=5, label="Max New Tokens")
                generate_btn = gr.Button("Generate")
            with gr.Column():
                output = gr.Textbox(lines=10, label="Generated Text", interactive=False)

        generate_btn.click(fn=gr_generate, inputs=[prompt, max_new_tokens], outputs=output)
        demo.launch(share=True)

if __name__ == "__main__":
    main()

