"""
plan_step54_claude_difficulty_baseline.py
============================================
Claude-API re-run of plan_step48_llm_difficulty_baseline.py (Appendix B.7 / "LLM baseline" row:
absolute-scoring |rho|=0.826, pairwise |rho|=0.524 on Qwen2.5-72B). Same support block, same prompt
templates, same TE/TR domain split, same metric. Only the call layer changes (Anthropic API instead
of Ollama HTTP).

This is EXPERIMENT 1 of the Phase-6 Claude re-run: does an instruction-tuned, much smaller/cheaper
model (Haiku) or a mid-size model (Sonnet 5) reproduce the "LLM in-context difficulty prediction is
surprisingly strong" finding?

USAGE:
  python plan_step54_claude_difficulty_baseline.py --model haiku   --n_query 30 --n_pairs 60
  python plan_step54_claude_difficulty_baseline.py --model sonnet5 --n_query 30 --n_pairs 60
(--model accepts the aliases "haiku"/"sonnet5" or a literal API model string.)
"""
import argparse, json, re, sys, time
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from claude_api_helper import call_claude, warmup_check, resolve_model

TE = ["blocksworld", "logistics", "mystery_blocksworld"]
TR = ["depot", "rovers", "satellite"]
RESULTS = Path("results_planning_v3"); RESULTS.mkdir(exist_ok=True)

ABS_TMPL = (
    "You are an expert at analyzing PDDL planning problems. Below are labeled examples from RELATED "
    "planning domains, each showing a problem and its optimal (shortest) plan length. The query problem "
    "is from a DIFFERENT domain with different predicates and actions, but similar structural principles "
    "(object counts, goal complexity, initial state structure) may transfer.\n\n"
    "=== LABELED EXAMPLES (from other domains) ===\n{support}\n\n=== QUERY DOMAIN ===\n{qdomain}\n\n"
    "=== QUERY PROBLEM (predict difficulty for this one) ===\n{qproblem}\n\n"
    "Based on the pattern in the labeled examples (how problem structure relates to plan length), "
    "estimate a DIFFICULTY SCORE for the query problem, from 0 (trivially easy, very short plan) to "
    "100 (very hard, very long plan).\nOutput ONLY a single integer between 0 and 100. No explanation.\nScore:"
)
PAIR_TMPL = (
    "You are an expert at analyzing PDDL planning problems. Below are labeled examples from RELATED "
    "planning domains, each showing a problem and its optimal (shortest) plan length.\n\n"
    "=== LABELED EXAMPLES (from other domains) ===\n{support}\n\n=== QUERY DOMAIN ===\n{qdomain}\n\n"
    "=== PROBLEM A ===\n{a}\n\n=== PROBLEM B ===\n{b}\n\n"
    "Which problem requires a LONGER optimal plan (is harder)? Output ONLY 'A' or 'B'. No explanation.\nAnswer:"
)


def build_support_block(eps_by_domain, rng, k=20):
    pool = []
    for d in TR:
        pool += eps_by_domain[d]
    chosen = rng.choice(len(pool), min(k, len(pool)), replace=False)
    lines = []
    for i in chosen:
        ep = pool[i]
        lines.append(f"Problem:\n{ep['problem_pddl']}\nOptimal plan length: {ep['n_steps']}\n")
    return "\n".join(lines)


def parse_score(resp):
    if resp.startswith("ERROR:"):
        return None
    m = re.search(r"-?\d+", resp)
    if not m:
        return None
    v = int(m.group())
    if v < 0 or v > 100:
        return None
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sonnet5", help="'haiku', 'sonnet5', or a literal API model string")
    ap.add_argument("--n_query", type=int, default=30, help="query instances per domain (absolute scoring)")
    ap.add_argument("--n_pairs", type=int, default=60, help="pairwise comparisons per domain")
    ap.add_argument("--data_dir", default="data/planning_v3")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    model_id = resolve_model(args.model)
    warm = warmup_check(args.model)
    if warm.startswith("ERROR:"):
        print(f"ABORT: no usable Claude API access for model '{model_id}' ({warm})."); sys.exit(2)
    print(f"model alias='{args.model}' -> api model='{model_id}'; warmup ok: {warm.strip()!r}")

    D = Path(args.data_dir)
    eps_all = json.loads((D / "episodes.json").read_text())
    valid = np.load(D / "y_valid.npy")
    tt = np.array([str(t) for t in np.load(D / "task_types.npy", allow_pickle=True)])
    eps_by_domain = {d: [e for e, v, t in zip(eps_all, valid, tt) if v and t == d] for d in set(tt)}

    rng = np.random.default_rng(args.seed)
    support = build_support_block(eps_by_domain, rng)
    print(f"support block: 20 examples, {len(support)} chars")

    out = {"model": model_id, "absolute": {}, "pairwise": {}, "protocol": {"n_support_examples": 20}}

    print("=== Absolute scoring ===")
    for dom in TE:
        pool = eps_by_domain[dom]
        idx = rng.choice(len(pool), min(args.n_query, len(pool)), replace=False)
        scores, targets, n_unparsed = [], [], 0
        t_dom = time.time()
        for k_, i in enumerate(idx):
            if k_ % 10 == 0:
                print(f"    abs {dom}: {k_}/{len(idx)} done, {time.time()-t_dom:.0f}s elapsed", flush=True)
            ep = pool[i]
            resp = call_claude(args.model,
                                ABS_TMPL.format(support=support, qdomain=ep["domain_pddl"], qproblem=ep["problem_pddl"]),
                                max_tokens=8)
            s = parse_score(resp)
            if s is None:
                n_unparsed += 1; continue
            scores.append(s); targets.append(ep["n_steps"])
        if len(scores) < 10:
            print(f"  {dom}: only {len(scores)} parsed scores, skipping"); continue
        rho = abs(stats.spearmanr(scores, targets)[0])
        out["absolute"][dom] = dict(n=len(scores), n_unparsed=n_unparsed, rho=float(rho))
        print(f"  {dom:22s} N={len(scores)} (unparsed={n_unparsed}) |rho|={rho:.3f}")

    print("\n=== Pairwise comparison ===")
    for dom in TE:
        pool = eps_by_domain[dom]
        n_inst = min(args.n_query * 2, len(pool))
        inst_idx = rng.choice(len(pool), n_inst, replace=False)
        wins = {i: 0 for i in inst_idx}; comps = {i: 0 for i in inst_idx}
        n_pairs = min(args.n_pairs, n_inst * (n_inst - 1) // 2)
        pairs_done = 0
        seen_pairs = set()
        t_dom = time.time()
        while pairs_done < n_pairs:
            if pairs_done % 10 == 0:
                print(f"    pair {dom}: {pairs_done}/{n_pairs} done, {time.time()-t_dom:.0f}s elapsed", flush=True)
            a, b = rng.choice(inst_idx, 2, replace=False)
            key = (min(a, b), max(a, b))
            if key in seen_pairs:
                continue
            seen_pairs.add(key); pairs_done += 1
            ea, eb = pool[a], pool[b]
            resp = call_claude(args.model,
                                PAIR_TMPL.format(support=support, qdomain=ea["domain_pddl"],
                                                  a=ea["problem_pddl"], b=eb["problem_pddl"]), max_tokens=4)
            ans = resp.strip().upper()
            if "A" in ans and "B" not in ans:
                wins[a] += 1
            elif "B" in ans and "A" not in ans:
                wins[b] += 1
            comps[a] += 1; comps[b] += 1
        win_rate = [wins[i] / comps[i] if comps[i] > 0 else np.nan for i in inst_idx]
        targets = [pool[i]["n_steps"] for i in inst_idx]
        mask = ~np.isnan(win_rate)
        rho = abs(stats.spearmanr(np.array(win_rate)[mask], np.array(targets)[mask])[0])
        out["pairwise"][dom] = dict(n_instances=int(n_inst), n_pairs=pairs_done,
                                     avg_comparisons_per_instance=float(np.mean(list(comps.values()))), rho=float(rho))
        print(f"  {dom:22s} N_instances={n_inst} N_pairs={pairs_done} "
              f"avg_comparisons/instance={np.mean(list(comps.values())):.1f}  |rho|={rho:.3f}")

    out_path = RESULTS / f"claude_difficulty_baseline_{args.model}.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {out_path}")

    def mean_of(d):
        return float(np.mean([d[k]["rho"] for k in TE if k in d])) if d else float("nan")
    print(f"\nMean |rho|: absolute={mean_of(out['absolute']):.3f}  pairwise={mean_of(out['pairwise']):.3f}")
    print("Compare against h_add=0.931, Qwen2.5-72B absolute=0.826/pairwise=0.524, and the structural "
          "baselines (goal count=0.802, Ridge on x_s=0.707, |O|=0.657).")


if __name__ == "__main__":
    main()
