import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
PROMPT = "Explain what a KV cache is, in two sentences."
NEW_TOKENS = 128


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def main():
    device = pick_device()
    dtype = torch.float16 if device in ("cuda", "mps") else torch.float32

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype)
    model = model.to(device).eval()

    ids = tok(PROMPT, return_tensors="pt").to(device)
    prompt_len = ids["input_ids"].shape[-1]

    # warmup: the first call pays for kernel compilation and allocator setup
    with torch.no_grad():
        model.generate(**ids, max_new_tokens=8, do_sample=False)
    sync(device)

    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=NEW_TOKENS, do_sample=False)
    sync(device)
    dt = time.perf_counter() - t0

    generated = out.shape[-1] - prompt_len
    print(f"device={device} dtype={dtype}")
    print(f"prompt_tokens={prompt_len} generated={generated}")
    print(f"elapsed={dt:.3f}s  tokens_per_sec={generated / dt:.1f}")


if __name__ == "__main__":
    main()
