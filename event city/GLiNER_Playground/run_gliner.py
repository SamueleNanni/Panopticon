"""Run every GLiNER configuration once over the 286 articles and cache the spans (resumable).

    python run_gliner.py                 # all configurations in glab.CONFIGS
    python run_gliner.py it_base g2_rich # only these
    python run_gliner.py --smoke         # 3 articles each, to check that everything runs

CPU threads are capped at 3: these runs take ~10 minutes per configuration and must not freeze the PC.
"""
import os
import sys
import time

os.environ.update(OMP_NUM_THREADS="3", MKL_NUM_THREADS="3", TOKENIZERS_PARALLELISM="false")
import torch  # noqa: E402

torch.set_num_threads(3)
import glab  # noqa: E402


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    smoke = "--smoke" in sys.argv
    for name in args or list(glab.CONFIGS):
        if smoke:
            arts = glab.ARTICLES[:3]
            cfg_cache = glab.CACHE / f"{name}.json"
            out = {}
            for a in arts:
                out[a["url"]] = {"title": glab._predict(glab.CONFIGS[name], a["title"]),
                                 "text": glab._predict(glab.CONFIGS[name], a["text"][:900])}
            n = sum(len(v["title"]) + len(v["text"]) for v in out.values())
            labels = sorted({e["label"] for v in out.values() for e in v["title"] + v["text"]})
            log(f"smoke {name}: {n} spans, labels {labels}")
            continue
        t = time.time()
        spans = glab.run_config(name, log=log)
        log(f"{name} done: {len(spans)} articles, {glab.ms_per_article(spans):.0f} ms/article, {time.time() - t:.0f} s")
