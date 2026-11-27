"""Run the upstream offline beam reference on reproducible short and 8K inputs."""
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import vllm
from vllm import LLM
from vllm.entrypoints.generate.beam_search.utils import create_sort_beams_key_function
from vllm.v1.hisparse.layout import get_hisparse_kv_cache_groups
from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm.sampling_params import BeamSearchParams

from baseline_inputs import long_prompt

RUN = Path("runs/baseline")
SETTINGS = json.loads(Path("configs/baseline.json").read_text())


def check_native_layout(model):
    config = json.loads((model / "config.json").read_text())
    qwen_spec = FullAttentionSpec(
        block_size=SETTINGS["quest_page_tokens"], num_kv_heads=config["num_key_value_heads"],
        head_size=config["head_dim"], dtype=torch.bfloat16,
    )
    enabled = SimpleNamespace(attention_config=SimpleNamespace(hisparse_config=object()))
    native_groups = get_hisparse_kv_cache_groups(enabled, {"model.layers.0.self_attn": qwen_spec})
    assert native_groups is None, native_groups
    return {"cache_spec": type(qwen_spec).__name__, "native_hisparse_groups": native_groups}


def run_beams(llm, name, tokens, steps, ignore_eos):
    width = SETTINGS["beam_width"]
    start = time.perf_counter()
    [result] = llm.beam_search(
        [{"prompt_token_ids": tokens}],
        BeamSearchParams(beam_width=width, max_tokens=steps,
                         temperature=0.0, ignore_eos=ignore_eos, include_stop_str_in_output=True),
    )
    elapsed = time.perf_counter() - start
    ranking_key = create_sort_beams_key_function(1.0)
    ranking_scores = [ranking_key(beam) for beam in result.sequences]
    assert ranking_scores == sorted(ranking_scores, reverse=True)
    beams = [
        {"generated": list(beam.tokens[len(tokens):]), "cumulative_logprob": beam.cum_logprob}
        for beam in result.sequences
    ]
    assert 0 < len(beams) <= width
    assert len({tuple(beam["generated"]) for beam in beams}) == len(beams)
    assert all(math.isfinite(beam["cumulative_logprob"]) for beam in beams)
    if ignore_eos:
        assert len(beams) == width and all(len(beam["generated"]) == steps for beam in beams)
    print(name, len(tokens), [len(beam["generated"]) for beam in beams], elapsed, flush=True)
    config_eos = llm.llm_engine.input_processor.generation_config_fields.get("eos_token_id")
    eos_ids = {llm.get_tokenizer().eos_token_id}
    eos_ids.update(config_eos if isinstance(config_eos, (list, tuple)) else [config_eos])
    for beam, ranked_score in zip(beams, ranking_scores):
        beam["ranking_score"] = ranked_score
        beam["eos_positions"] = [i for i, token in enumerate(beam["generated"], start=1) if token in eos_ids]
    return {"prompt_tokens": len(tokens), "max_steps": steps, "ignore_eos": ignore_eos,
            "elapsed_seconds": elapsed, "beams": beams}


if __name__ == "__main__":
    model = Path((RUN / "model.path").read_text().strip())
    layout = check_native_layout(model)
    (RUN / "vllm-native-layout.json").write_text(json.dumps(layout, indent=2) + "\n")
    llm = LLM(model=str(model), dtype=SETTINGS["dtype"], seed=SETTINGS["seed"],
              max_model_len=8448, max_num_seqs=8, tensor_parallel_size=1,
              gpu_memory_utilization=0.70, enforce_eager=True,
              enable_prefix_caching=True, block_size=SETTINGS["quest_page_tokens"])
    tokenizer = llm.get_tokenizer()
    short = tokenizer.apply_chat_template([{"role": "user", "content": "Reply with only the number 42."}],
                                          tokenize=True, add_generation_prompt=True, enable_thinking=False)
    if hasattr(short, "input_ids"):
        short = short.input_ids
    long, doc = long_prompt(tokenizer, SETTINGS["prefix_tokens"])
    checks = {"short": run_beams(llm, "short", short, 8, False)}
    checks["long"] = run_beams(llm, "long", long, SETTINGS["decode_steps"], True)
    checks["long"]["document"] = doc
    (RUN / "vllm-beam.json").write_text(json.dumps({
        "vllm": vllm.__version__, "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(), "config": SETTINGS, "checks": checks,
        "model": json.loads((RUN / "model.json").read_text()),
        "data": json.loads(Path("runs/setup/longbench.json").read_text()),
    }, indent=2) + "\n")
