import argparse
import csv
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLM, SamplingParams

from data import load_gsm8k
from reward import compute_reward
from timing import PhaseTimer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
BS = 4
MICRO_BS = 8
MAX_PROMPT = 256
MAX_RESP = 512
MAX_SEQ = MAX_PROMPT + MAX_RESP


def grpo_loss_microbatch(model, tok, prompts, comps, rewards, dev, micro_bs=MICRO_BS):
    B = len(prompts)
    G = len(comps) // B
    N = B * G

    mu = rewards.mean(dim=1, keepdim=True)
    std = rewards.std(dim=1, keepdim=True).clamp(min=1e-8)
    adv = ((rewards - mu) / std).view(N).to(dev)

    prompts_rep = [p for p in prompts for _ in range(G)]

    p_enc = tok(prompts_rep, add_special_tokens=True, padding=False, return_tensors=None)
    c_enc = tok(comps, add_special_tokens=False, padding=False, return_tensors=None)

    pad = tok.pad_token_id

    ids, attn, cmask = [], [], []
    for p_ids, c_ids in zip(p_enc["input_ids"], c_enc["input_ids"]):
        seq = (p_ids + c_ids)[:MAX_SEQ]
        cm = ([0] * len(p_ids) + [1] * len(c_ids))[:MAX_SEQ]
        ids.append(seq)
        cmask.append(cm)
        attn.append([1] * len(seq))

    mlen = max(len(s) for s in ids)
    for i in range(len(ids)):
        plen = mlen - len(ids[i])
        ids[i] += [pad] * plen
        cmask[i] += [0] * plen
        attn[i] += [0] * plen

    ids_all = torch.tensor(ids, dtype=torch.long, device=dev)
    attn_all = torch.tensor(attn, dtype=torch.long, device=dev)
    cmask_all = torch.tensor(cmask, dtype=torch.float32, device=dev)

    ntok = int(attn_all.sum().item())

    n_chunks = (N + micro_bs - 1) // micro_bs
    total_loss = 0.0

    for chunk_idx in range(n_chunks):
        start = chunk_idx * micro_bs
        end = min(start + micro_bs, N)
        chunk_size = end - start

        ids_t = ids_all[start:end]
        attn_t = attn_all[start:end]
        cmask_t = cmask_all[start:end]
        adv_chunk = adv[start:end]

        out = model(input_ids=ids_t, attention_mask=attn_t)
        logits = out.logits

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = ids_t[:, 1:].contiguous()

        lp = F.log_softmax(shift_logits, dim=-1)
        tok_lp = lp.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)

        cmask_shift = cmask_t[:, 1:]
        seq_lp = (tok_lp * cmask_shift).sum(dim=-1)

        chunk_loss = -(adv_chunk * seq_lp).sum() / N
        chunk_loss.backward()
        total_loss += chunk_loss.item() * chunk_size

    return total_loss, ntok


def bucket_prepass(llm, data, outdir, seed):
    cache = os.path.join(outdir, "bucketed_prompts.json")
    if os.path.exists(cache):
        with open(cache) as f:
            d = json.load(f)
        return [(x[0], x[1]) for x in d["data"]]

    sp = SamplingParams(n=1, max_tokens=MAX_RESP, temperature=0.8, top_p=0.95, seed=seed)
    outs = llm.generate([p for p, _ in data], sp)

    lens = [len(o.outputs[0].token_ids) for o in outs]
    order = sorted(range(len(data)), key=lambda i: lens[i], reverse=True)
    sdata = [data[i] for i in order]
    slens = [lens[i] for i in order]

    os.makedirs(outdir, exist_ok=True)
    with open(cache, "w") as f:
        json.dump({"data": [[p, g] for p, g in sdata], "lengths": slens}, f)

    return sdata


def run(G, steps, nprompts, outdir, seed, bucket=False):
    assert torch.cuda.is_available(), "CUDA required"

    dev = torch.device("cuda:0")
    torch.manual_seed(seed)

    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="right")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map={"": dev})
    model.gradient_checkpointing_enable()
    model.train()
    model.config.use_cache = False

    llm = LLM(model=MODEL, dtype="bfloat16", gpu_memory_utilization=0.45, max_model_len=MAX_SEQ, seed=seed)
    sp = SamplingParams(n=G, max_tokens=MAX_RESP, temperature=0.8, top_p=0.95, seed=seed)

    data = load_gsm8k(nprompts)
    if bucket:
        data = bucket_prepass(llm, data, outdir, seed)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)

    os.makedirs(outdir, exist_ok=True)
    suffix = "_bucketed" if bucket else ""
    csvpath = os.path.join(outdir, f"results_G{G}{suffix}.csv")
    fields = [
        "step", "rollout_time", "gradient_time", "overhead_time", "total_step_time",
        "tokens_generated", "rollout_throughput", "gradient_throughput",
        "rollout_gpu_util", "gradient_gpu_util",
    ]

    f = open(csvpath, "w", newline="")
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()

    for step in range(steps):
        idx = (step * BS) % len(data)
        batch = data[idx:idx + BS]
        if len(batch) < BS:
            batch = batch + data[:BS - len(batch)]

        prompts = [x[0] for x in batch]
        golds = [x[1] for x in batch]

        torch.cuda.synchronize()
        t0 = time.perf_counter()

        with PhaseTimer() as rt:
            vouts = llm.generate(prompts, sp)

        comps = []
        rews = []
        ntok_gen = 0

        for i, vo in enumerate(vouts):
            gr = []
            for c in vo.outputs:
                comps.append(c.text)
                ntok_gen += len(c.token_ids)
                gr.append(compute_reward(c.text, golds[i]))
            rews.append(gr)

        rews_t = torch.tensor(rews, dtype=torch.float32)

        ntok_upd = 0
        try:
            with PhaseTimer() as gt:
                opt.zero_grad()
                loss, ntok_upd = grpo_loss_microbatch(model, tok, prompts, comps, rews_t, dev)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        except Exception as e:
            print(f"[{step}] grad failed: {e}", file=sys.stderr)
            gt.elapsed = math.nan
            gt.gpu_util = math.nan

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        rsec = rt.elapsed
        gsec = gt.elapsed
        overhead = elapsed - ((rsec if not math.isnan(rsec) else 0) + (gsec if not math.isnan(gsec) else 0))

        rtput = ntok_gen / rsec if ntok_gen > 0 and rsec > 0 and not math.isnan(rsec) else math.nan
        gtput = ntok_upd / gsec if ntok_upd > 0 and gsec > 0 and not math.isnan(gsec) else math.nan

        w.writerow({
            "step": step,
            "rollout_time": rsec,
            "gradient_time": gsec,
            "overhead_time": overhead,
            "total_step_time": elapsed,
            "tokens_generated": ntok_gen,
            "rollout_throughput": rtput,
            "gradient_throughput": gtput,
            "rollout_gpu_util": rt.gpu_util,
            "gradient_gpu_util": gt.gpu_util,
        })
        f.flush()

    f.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--group_size", type=int, required=True, choices=[4, 8, 16, 32])
    p.add_argument("--n_steps", type=int, default=20)
    p.add_argument("--n_prompts", type=int, default=500)
    p.add_argument("--output_dir", type=str, default="../results")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bucket", action="store_true")
    args = p.parse_args()

    run(args.group_size, args.n_steps, args.n_prompts, args.output_dir, args.seed, args.bucket)


if __name__ == "__main__":
    main()
