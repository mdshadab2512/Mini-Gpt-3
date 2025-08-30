import os
import time
import argparse
import numpy as np
import torch
from pathlib import Path
from tqdm import tqdm
import base64
import json

import wandb
# Absolute imports for direct execution
from tokenization import train_bpe_tokenizer, Tokenizer
from lm import TransformerLM
from utils import (
    AdamOptimizer,
    Crossentropy,
    cosine_lr_sched,
    gradient_clipping,
    save_checkpoint,
    load_checkpoint
)

def parse_args():
    parser = argparse.ArgumentParser(description="Transformer LM Training with Optimal Hyperparameters")

    # Data parameters
    parser.add_argument("--train_corpus", type=str, required=True,
                  help="Path to training corpus file")
    parser.add_argument("--val_corpus", type=str, required=True,
                  help="Path to validation corpus file")
    parser.add_argument("--output_dir", type=str, default="./output",
                      help="Directory for all outputs")
    parser.add_argument("--pre_tokenized_path", type=str, default="./pre_tokenized_dict.pkl",
                    help="Path to save/load pre-tokenized dictionary for incremental processing")

    # Optimized tokenizer parameters
    parser.add_argument("--vocab_size", type=int, default=10000,
                      help="Vocabulary size (tens to hundreds of thousands)")
    parser.add_argument("--special_tokens", nargs="+",
                      default=["<|endoftext|>", "<|pad|>"],
                      help="Special tokens to add")

    # Model architecture (optimized)
    parser.add_argument("--d_model", type=int, default=512,
                      help="Model dimension (balanced performance)")
    parser.add_argument("--d_ff", type=int, default=1344,
                      help="FFN dimension (83% of d_model, multiple of 64)")
    parser.add_argument("--num_heads", type=int, default=16,
                      help="Number of attention heads")
    parser.add_argument("--num_layers", type=int, default=4,
                      help="Number of transformer layers")
    parser.add_argument("--context_length", type=int, default=32,
                      help="Sequence length (adjust for dataset)")
    parser.add_argument("--rope_theta", type=float, default=10000.0,
                      help="RoPE base frequency")

    # Training parameters (optimized)
    parser.add_argument("--batch_size", type=int, default=64,
                      help="Batch size (adjust based on GPU memory)")
    parser.add_argument("--total_tokens", type=int, default=327680000,
                      help="Total tokens to process (batch × steps × context_len)")

    # Derived training parameters
    parser.add_argument("--max_iterations", type=int,
                      help="Total steps (calculated from total_tokens)")
    parser.add_argument("--warmup_steps", type=int, default=2000,
                      help="Learning rate warmup period")

    # Optimization
    parser.add_argument("--max_lr", type=float, default=6e-4,
                      help="Peak learning rate")
    parser.add_argument("--min_lr", type=float, default=6e-5,
                      help="Minimum learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.1,
                      help="Weight decay coefficient")
    parser.add_argument("--grad_clip", type=float, default=1.0,
                      help="Gradient clipping norm")

    # Experiment management
    parser.add_argument("--eval_every", type=int, default=500,
                      help="Evaluate validation every N steps")
    parser.add_argument("--log_every", type=int, default=100,
                      help="Log metrics every N steps")
    parser.add_argument("--resume", type=str, default=None,
                      help="Checkpoint path to resume from")
    parser.add_argument("--wandb_key", type=str, default=None,
                      help="Weights & Biases API key (logs in automatically if provided)")
                      
    parser.add_argument("--wandb", action="store_true",
                      help="Enable Weights & Biases logging")
    parser.add_argument("--checkpoint_every", type=int, default=500,
                      help="Checkpoint every N steps")

    args = parser.parse_args()

    # Calculate iterations if not specified
    if args.max_iterations is None:
      args.max_iterations = args.total_tokens // (args.batch_size * args.context_length)
      print(f"Automatically set max_iterations to {args.max_iterations} based on total_tokens")
     
   # WandB login if key is provided

   if args.wandb and args.wandb_key is not None:
        wandb.login(key=args.wandb_key)
        print("Logged into Weights & Biases successfully.")

    return args

class MemoryEfficientDataLoader:
    def __init__(self, tokenizer, output_dir):
        self.tokenizer = tokenizer
        self.output_dir = Path(output_dir)

    def _tokenize_text(self, text):
        """Tokenize text in chunks"""
        tokens = []
        chunk_size = 10_000_000
        for i in tqdm(range(0, len(text), chunk_size)):
            chunk = text[i:i+chunk_size]
            tokens.extend(self.tokenizer.encode(chunk))
        return tokens

    def prepare_data(self, train_text, val_text):
        """Tokenize and create memory-mapped datasets from separate data"""
        self.output_dir.mkdir(exist_ok=True)

        # Tokenize TRAINING data only
        print("Tokenizing training corpus...")
        train_tokens = self._tokenize_text(train_text)

        # Tokenize VALIDATION data separately
        print("Tokenizing validation corpus...")
        val_tokens = self._tokenize_text(val_text)

        # Save as memory-mapped arrays
        print("Creating memory-mapped arrays...")
        self.train_path = self._save_memmap("train.bin", train_tokens)
        self.val_path = self._save_memmap("val.bin", val_tokens)
        self.train_size = len(train_tokens)
        self.val_size = len(val_tokens)

        return self.train_size, self.val_size

    def _save_memmap(self, filename, tokens):
        path = self.output_dir / filename
        arr = np.memmap(path, dtype=np.int32, mode='w+', shape=(len(tokens),))
        arr[:] = np.array(tokens, dtype=np.int32)
        arr.flush()
        return path

    def get_batch(self, split, batch_size, seq_len, device):
        """Memory-efficient batch generation"""
        path = self.train_path if split == "train" else self.val_path
        size = self.train_size if split == "train" else self.val_size

        # Sample random positions
        max_start = size - seq_len - 1
        starts = np.random.randint(0, max_start, size=batch_size)

        # Load directly from disk
        memmap = np.memmap(path, dtype=np.int32, mode='r')
        inputs = np.stack([memmap[i:i+seq_len] for i in starts])
        targets = np.stack([memmap[i+1:i+seq_len+1] for i in starts])

        return (
            torch.from_numpy(inputs).long().to(device),
            torch.from_numpy(targets).long().to(device)
        )

class TrainingMonitor:
    def __init__(self, args):
        self.args = args
        self.start_time = time.time()
        self.wandb = None
        if args.wandb:
            import wandb
            self.wandb = wandb
            wandb.init(project="transformer-lm", config=vars(args))

    def log(self, metrics):
        """Unified logging to console and WandB"""
        # Format console output
        elapsed = time.time() - self.start_time
        log_str = f"[{time.strftime('%Y-%m-%d %H:%M:%S')} | {elapsed:.1f}s] "
        log_str += " | ".join(f"{k}={v:.4f}" if isinstance(v, (float, int)) else f"{k}={v}" for k, v in metrics.items())
        print(log_str)

        if self.wandb:
            self.wandb.log(metrics)

class TransformerTrainer:
    def __init__(self, args, model, data_loader):
        self.args = args
        self.model = model
        self.data = data_loader
        self.device = next(model.parameters()).device
        self.monitor = TrainingMonitor(args)

        # Initialize optimizer
        self.optimizer = AdamOptimizer(
            model.parameters(),
            lr=args.max_lr,
            weight_decay=args.weight_decay,
            betas=(0.9, 0.95),
            eps=1e-8
        )

        # Resume if checkpoint exists
        self.start_iter = 0
        if args.resume:
            self.start_iter = load_checkpoint(args.resume, model, self.optimizer)
            self.monitor.log({'resume_iter': self.start_iter})

    def train(self):
        self.model.train()
        best_val_loss = float('inf')

        for iter in range(self.start_iter, self.args.max_iterations):
            # Update learning rate
            lr = cosine_lr_sched(
                iter,
                self.args.max_lr,
                self.args.min_lr,
                self.args.warmup_steps,
                self.args.max_iterations
            )
            self.optimizer.set_lr(lr)

            # Forward/backward pass
            inputs, targets = self.data.get_batch(
                "train",
                self.args.batch_size,
                self.args.context_length,
                self.device
            )
            logits = self.model(inputs)
            loss = Crossentropy(logits.view(-1, logits.size(-1)), targets.view(-1))

            self.optimizer.zero_grad()
            loss.backward()
            gradient_clipping(self.model.parameters(), self.args.grad_clip)
            self.optimizer.step()

            # Log training metrics
            if iter % self.args.log_every == 0:
                tokens_processed = iter * self.args.batch_size * self.args.context_length
                self.monitor.log({
                    'iter': iter,
                    'loss': loss.item(),
                    'lr': lr,
                    'tokens': tokens_processed,
                    'ppl': torch.exp(loss).item()
                })

            # Validation
            if iter % self.args.eval_every == 0 and iter > 0:
                val_loss = self.validate()
                val_ppl = torch.exp(torch.tensor(val_loss)).item()
                self.monitor.log({
                    'val_loss': val_loss,
                    'val_ppl': val_ppl
                })

                # Save best model
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    self.save_checkpoint(iter, "best_model.pt")

            # Checkpoint
            if iter % self.args.checkpoint_every == 0 and iter > 0:
                self.save_checkpoint(iter, f"checkpoint_{iter}.pt")

        # Final save
        self.save_checkpoint(self.args.max_iterations, "final_model.pt")

    def validate(self):
        """Run validation on fixed number of batches"""
        self.model.eval()
        total_loss = 0
        eval_batches = min(100, self.args.batch_size)

        with torch.no_grad():
            for _ in range(eval_batches):
                inputs, targets = self.data.get_batch(
                    "val",
                    self.args.batch_size,
                    self.args.context_length,
                    self.device
                )
                logits = self.model(inputs)
                loss = Crossentropy(logits.view(-1, logits.size(-1)), targets.view(-1))
                total_loss += loss.item()

        self.model.train()
        return total_loss / eval_batches

    def save_checkpoint(self, iter, filename):
        path = os.path.join(self.args.output_dir, filename)
        save_checkpoint(self.model, self.optimizer, iter, path)
        self.monitor.log({'checkpoint_saved': path})

def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    vocab_path = os.path.join(args.output_dir, "vocab.json")
    merges_path = os.path.join(args.output_dir, "merges.txt")

    if os.path.exists(vocab_path) and os.path.exists(merges_path):
        print("Loading existing vocab and merges...")
        with open(vocab_path, 'r', encoding='utf-8') as f:
            vocab_data = json.load(f)
            vocab = {int(k): base64.b64decode(v) if isinstance(v, str) else v
                    for k, v in vocab_data.items()}

        merges = []
        with open(merges_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    parts = line.split()
                    if len(parts) == 2:
                        byte1 = bytes.fromhex(parts[0])
                        byte2 = bytes.fromhex(parts[1])
                        merges.append((byte1, byte2))
    else:
        print("Training tokenizer for the first time...")
        vocab, merges = train_bpe_tokenizer(
            args.pre_tokenized_path,
            vocab_size=args.vocab_size,
            special_tokens=args.special_tokens
        )

        os.makedirs(args.output_dir, exist_ok=True)

        with open(vocab_path, 'w', encoding='utf-8') as f:
            json.dump({k: base64.b64encode(v).decode('utf-8') if isinstance(v, bytes) else v
                      for k, v in vocab.items()}, f, indent=2)

        with open(merges_path, 'w', encoding='utf-8') as f:
            for merge in merges:
                f.write(f"{merge[0].hex()} {merge[1].hex()}\n")

    with open(args.train_corpus, 'r', encoding='utf-8') as f:
        train_text = f.read()

    with open(args.val_corpus, 'r', encoding='utf-8') as f:
        val_text = f.read()

    tokenizer = Tokenizer(vocab, merges, args.special_tokens)

    print("Preparing memory-mapped datasets...")
    data_loader = MemoryEfficientDataLoader(tokenizer, args.output_dir)
    train_size, val_size = data_loader.prepare_data(train_text, val_text)
    print(f"Data prepared - Train: {train_size:,} tokens | Val: {val_size:,} tokens")

    print("Initializing model with optimized architecture...")
    model = TransformerLM(
        vocab_size=len(vocab),
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        max_seq_len=args.context_length,
        d_ff=args.d_ff,
        theta=args.rope_theta,
        device=device
    )
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    trainer = TransformerTrainer(args, model, data_loader)
    trainer.train()

    with open(os.path.join(args.output_dir, "vocab.json"), "w", encoding='utf-8') as f:
        json.dump({k: base64.b64encode(v).decode('utf-8') if isinstance(v, bytes) else v for k, v in vocab.items()}, f, indent=2)

    with open(os.path.join(args.output_dir, "merges.txt"), "w", encoding='utf-8') as f:
        for merge in merges:
            f.write(f"{merge[0].hex()} {merge[1].hex()}\n")

    with open(os.path.join(args.output_dir, "config.json"), "w") as f:
        json.dump({
            "vocab_size": len(vocab),
            "d_model": args.d_model,
            "d_ff": args.d_ff,
            "num_heads": args.num_heads,
            "num_layers": args.num_layers,
            "context_length": args.context_length,
            "rope_theta": args.rope_theta,
            "special_tokens": args.special_tokens
        }, f, indent=2)

if __name__ == "__main__":
    main()
