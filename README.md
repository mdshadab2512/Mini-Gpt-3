# 📝 Mini-GPT-3:22.7M Parameter Transformer for Large-Scale Coherent Story Generation Across Diverse Prompts

💡 **Project Overview**

I built a complete 22M-parameter GPT-3 style Transformer language model with:

- Custom byte-level BPE tokenizer  
- SwiGLU feedforward layers  
- RMSNorm normalization  
- RoPE positional encodings  
- Tied embeddings for input/output  

The TinyStories dataset (2.2GB) was curated and processed into a 10K BPE vocabulary with context length 256 for memory-efficient large-scale training.

The model was trained end-to-end, achieving:

- **Validation loss:** 1.62  
- **Validation perplexity:** 5.07  

These metrics demonstrate strong GPT-level fluency and generalization.

Finally, I deployed a **Gradio-based inference app** for real-time story generation, creating a fully functional mini GPT-3 system.


# 📂 Project Directory Structure

    project_root/
    │
    ├── train.py                 # Training script
    ├── pre_tokenize.py          # Tokenizer preparation
    ├── app.py                   # Gradio inference app
    ├── train.sh                 # Shell script to train the model
    ├── inference.sh             # Shell script to run inference
    ├── requirements.txt         # Python dependencies
    ├── final_output/            # Output directory after training
    │   ├── vocab.json
    │   ├── merges.txt
    │   ├── config.json
    │   ├── final_model.pt
    │   ├── best_model.pt
    │   ├── training_ppl.png
    │   ├── validation_ppl.png
    │   ├── training_loss.png
    │   └── validation_loss.png
    └── README.md


**Note:** The plots in `training_results/` were generated manually for reference.  
To reproduce, run training and log loss/perplexity metrics over iterations.

🚀 **Getting Started (Training & Inference)**

1️⃣ **Download Dataset**  

Download the TinyStories dataset into the root directory (same folder as `train.sh`) and rename as:

- `train.txt` – TinyStoriesV2-GPT4 Training  
- `val.txt` – TinyStoriesV2-GPT4 Validation  

**Dataset links:**  

- Train: [TinyStoriesV2-GPT4 Training](https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-)  
- Validation: [TinyStoriesV2-GPT4 Validation](https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt)  

⚠️ **Do not place datasets inside the repo.**

2️⃣ **Install Requirements**  

    pip install torch numpy tqdm wandb einops regex multiprocess pyyaml

    # Compatible versions used:
    # torch 2.8.0+cu126
    # numpy 2.0.2
    # tqdm 4.67.1
    # wandb 0.21.1
    # einops 0.8.1
    # regex 2024.11.6
    # multiprocess 0.70.16
    # pyyaml 6.0.2

✅ Notes:  
- All commands and versions are **inside a single code block**.  
- Using `#` makes the version info readable but not executed.  
- This ensures your converter keeps everything formatted neatly.

🖥 **Training Instructions**

Step 1 – Pre-tokenize the training data  

    python pre_tokenize.py --input train.txt --output pre_tokenized_dict.pkl

This generates `pre_tokenized_dict.pkl` in the root directory.

Step 2 – Create `train.sh` file  

    #!/bin/bash
    # Set root directory as working directory
    # Training and validation data should be here as train.txt and val.txt

    python train.py \
      --train_corpus train.txt \
      --val_corpus val.txt \
      --pre_tokenized_path pre_tokenized_dict.pkl \
      --output_dir final_output \
      --max_iterations 2500 \
      --vocab_size 10000 \
      --special_tokens "<|endoftext|>" "<|pad|>" \
      --context_length 256 \
      --d_model 512 \
      --d_ff 1344 \
      --num_layers 4 \
      --num_heads 16 \
      --rope_theta 10000.0 \
      --batch_size 32 \
      --max_lr 6e-4 \
      --min_lr 6e-5 \
      --warmup_steps 300 \
      --weight_decay 0.1 \
      --grad_clip 1.0 \
      --eval_every 500 \
      --log_every 100 \
      --checkpoint_every 1000 \
      --wandb \
      --wandb_key "<YOUR_WANDB_KEY>"

Run the script:

    chmod +x train.sh
    ./train.sh

This will:

- Pre-tokenize the training data (if not already done)  
- Train the Transformer LM on TinyStories  
- Save outputs (model, vocab, merges, config) to `final_output/`  
- Optionally log metrics to WandB


🚀 **Inference Instructions**

Step 1 – Create `inference.sh` file  

    #!/bin/bash
    # Set root directory as working directory
    # Ensure final_output folder exists with trained model and vocab

    python app.py --output_dir final_output

Run:

    chmod +x inference.sh
    ./inference.sh

This launches a **Gradio web UI** for interactive story generation.  
Enter a prompt to generate stories in real-time.

5️⃣ **Reference Plots**

The reference plots in `training_results/` (manually generated) include:

- `training_loss.png` – Training loss curve  
- `validation_loss.png` – Validation loss curve  
- `training_ppl.png` – Training perplexity curve  
- `validation_ppl.png` – Validation perplexity curve  

💡 **Tip:** To generate your own plots, log loss and perplexity during training and plot using `matplotlib` or similar.
