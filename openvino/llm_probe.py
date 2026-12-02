"""Try one OpenVINO LLM under several device/backend settings and print what it answers.

Run via ./scripts/llm-probe.sh (it stops the server first so the GPU is free). For each setting it asks a short
question and a long one (~6K tokens, past the 4096-token LongRoPE switch of Phi models) and prints the start of
each answer, so you can see which setting gives sane text.
"""
import os
import sys
import time



def main():
    # Imported here, not at the top: some of these libraries start helper processes, and on Python versions that
    # start them with "spawn"/"forkserver" each helper re-imports this file. Unguarded top-level code then ran
    # the whole probe twice at once (every line printed twice, two models in memory, out-of-memory kills).
    import openvino_genai as ov_genai
    from transformers import AutoTokenizer

    print(f"probe process {os.getpid()}")
    model_dir = sys.argv[1]
    # Vision-language exports (Gemma 3/4) have openvino_language_model.xml instead of openvino_model.xml
    VLM = (os.path.exists(os.path.join(model_dir, "openvino_language_model.xml"))
           and not os.path.exists(os.path.join(model_dir, "openvino_model.xml")))
    Pipeline = ov_genai.VLMPipeline if VLM else ov_genai.LLMPipeline
    args = sys.argv[2:]
    sizes = []  # --sizes 12000,16000,32000: test prompts of about these token counts instead of short/mid/long
    if "--sizes" in args:
        i = args.index("--sizes")
        sizes = [int(x) for x in args[i + 1].split(",") if x.strip()]
        args = args[:i] + args[i + 2:]
    only = args  # optional: names of settings to run

    SETTINGS = [
        ("GPU default backend", "GPU", {}),
        ("GPU SDPA", "GPU", {"ATTENTION_BACKEND": "SDPA"}),
        ("GPU SDPA f32", "GPU", {"ATTENTION_BACKEND": "SDPA", "INFERENCE_PRECISION_HINT": "f32"}),
        ("GPU default f32", "GPU", {"INFERENCE_PRECISION_HINT": "f32"}),
        ("CPU SDPA", "CPU", {"ATTENTION_BACKEND": "SDPA"}),
    ]

    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    colors = ["red", "blue", "green", "yellow", "purple", "orange", "black", "white"]
    facts = " ".join(f"Item {i} is painted {colors[(i * 5) % 8]} and was built in {1900 + i}." for i in range(1, 451))
    facts_mid = " ".join(f"Item {i} is painted {colors[(i * 5) % 8]} and was built in {1900 + i}." for i in range(1, 231))
    ASK = "\n\nUsing only the list above: what color is item 7, and in which year was it built?"
    QUESTIONS = {
        "short": "What is the capital of France? Answer in one sentence.",
        "mid": facts_mid + ASK,   # ~3.3K tokens: under the 4096-token LongRoPE switch of Phi models
        "long": facts + ASK,      # ~6.3K tokens: over it
    }
    if sizes:
        QUESTIONS = {"short": QUESTIONS["short"]}
        for target in sizes:
            n_items, text = 50, ""
            while True:
                text = " ".join(f"Item {i} is painted {colors[(i * 5) % 8]} and was built in {1900 + i}."
                                for i in range(1, n_items + 1))
                if len(tok(text, add_special_tokens=False)["input_ids"]) >= target - 40:
                    break
                n_items += 50
            QUESTIONS[f"{target // 1000}K"] = text + ASK
    prompts = {k: tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
               for k, q in QUESTIONS.items()}
    for k, p in prompts.items():
        print(f"{k} prompt: {len(tok(p, add_special_tokens=False)['input_ids'])} tokens")
    print("expected mid/long answer: item 7 is " + colors[35 % 8] + ", built 1907\n")

    for name, device, props in SETTINGS:
        if only and name not in only:
            continue
        print(f"=== {name} {props}")
        try:
            t0 = time.time()
            pipe = Pipeline(model_dir, device, **props)
            print(f"    loaded in {time.time() - t0:.1f}s ({Pipeline.__name__})")
        except Exception as e:
            print(f"    LOAD FAILED: {str(e)[:300]}")
            continue
        for k, p in prompts.items():
            cfg = ov_genai.GenerationConfig()
            cfg.max_new_tokens = 60
            cfg.apply_chat_template = False
            try:
                t0 = time.time()
                out = pipe.generate(p, generation_config=cfg) if VLM else pipe.generate(p, cfg)
                text = out if isinstance(out, str) else (getattr(out, "texts", None) or [str(out)])[0]
                print(f"    {k:6s} ({time.time() - t0:5.1f}s): {text.strip()[:160]!r}")
            except Exception as e:
                print(f"    {k:6s} FAILED: {str(e)[:300]}")
        del pipe
        sys.stdout.flush()


if __name__ == "__main__":
    main()
