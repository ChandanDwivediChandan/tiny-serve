import time
from argparse import ArgumentParser
from statistics import median
from threading import Thread

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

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


class TokenIteratorStreamer(TextIteratorStreamer):
    def put(self, value):
        if self.skip_prompt and self.next_tokens_are_prompt:
            self.next_tokens_are_prompt = False
            return

        for token_id in value.reshape(-1).tolist():
            self.text_queue.put(token_id)

    def end(self):
        self.text_queue.put(self.stop_signal)


def long_prompt(tok):
    paragraph = (
        "A language model first processes all the input tokens. "
        "It then produces one output token per step, reusing the attention "
        "keys and values stored from previous steps."
    )
    prompt = PROMPT
    while len(tok(prompt).input_ids) < 1000:
        prompt = f"{paragraph}\n\n{prompt}"
    return prompt


def main():
    parser = ArgumentParser()
    parser.add_argument("--long", action="store_true")
    args = parser.parse_args()

    device = pick_device()
    dtype = torch.float16 if device in ("cuda", "mps") else torch.float32

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype)
    model = model.to(device).eval()

    prompt = long_prompt(tok) if args.long else PROMPT
    ids = tok(prompt, return_tensors="pt").to(device)
    prompt_len = ids["input_ids"].shape[-1]

    # warmup: the first call pays for kernel compilation and allocator setup
    with torch.no_grad():
        model.generate(**ids, max_new_tokens=8, do_sample=False)
    sync(device)

    streamer = TokenIteratorStreamer(tok, skip_prompt=True)
    generate_kwargs = {
        **ids,
        "max_new_tokens": NEW_TOKENS,
        "do_sample": False,
        "streamer": streamer,
    }
    arrivals = []
    errors = []

    def generate():
        try:
            with torch.no_grad():
                model.generate(**generate_kwargs)
        except Exception as exc:
            errors.append(exc)
            streamer.end()  # Unblock the reader if generation fails.

    thread = Thread(target=generate)
    t0 = time.perf_counter()
    thread.start()

    for _token_id in streamer:
        arrivals.append(time.perf_counter())

    thread.join()
    if errors:
        raise errors[0]

    sync(device)
    elapsed = time.perf_counter() - t0
    print(f"device={device} dtype={dtype}")
    print(f"prompt_tokens={prompt_len} generated={len(arrivals)}")
    print(f"elapsed={elapsed:.3f}s  tokens_per_sec={len(arrivals) / elapsed:.1f}")

    if not arrivals:
        raise RuntimeError("Generation returned no tokens")

    print(f"ttft_ms={(arrivals[0] - t0) * 1000:.2f}")

    if len(arrivals) < 2:
        print("tpot_ms=n/a  decode_tokens_per_sec=n/a")
        return

    gaps = [later - earlier for earlier, later in zip(arrivals, arrivals[1:])]
    tpot = median(gaps)
    print(f"tpot_ms={tpot * 1000:.2f}  decode_tokens_per_sec={1 / tpot:.1f}")


if __name__ == "__main__":
    main()
