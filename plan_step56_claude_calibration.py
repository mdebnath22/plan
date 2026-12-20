"""
plan_step56_claude_calibration.py
====================================
EXPERIMENT 3 of the Phase-6 Claude re-run (NEW -- not a port of an earlier script).

This is the most direct test of the paper's claim "LLMs know what a problem is, but not how hard it
is." Experiments 1 and 2 (plan_step54/55) ask: does Claude's IN-CONTEXT difficulty estimate (given
labeled examples) track ground-truth optimal plan length, and does its actual success degrade under
predicate renaming? This experiment instead asks Claude to introspect, zero-shot (no labeled examples,
no few-shot calibration), about its OWN upcoming difficulty, then separately has it actually attempt
the problem, and checks:

  (a) self-rho   = |Spearman(self-rated difficulty, ground-truth optimal plan length n*)|
                   -- does the zero-shot self-rating track true STRUCTURAL difficulty?
  (b) calib-rho  = |point-biserial correlation(self-rated difficulty, OWN actual success/failure)|
                   -- does the self-rating track whether THIS MODEL will itself get it right?
  (c) calib-auc  = AUC of self-rated difficulty as a predictor of the model's OWN failure
                   -- same question as (b), threshold-free.

Interpretation: if (a) is low (self-rating doesn't track true n*) that replicates the structural-blindness
finding independently of plan_step54's few-shot version. If (b)/(c) are also low/near-0.5, that means the
model's own stated difficulty doesn't even predict ITS OWN success -- a stronger, more direct form of the
same claim ("doesn't know how hard a problem is, even for itself"). If (b)/(c) are high while (a) is low,
that is a more nuanced finding: the model has *some* self-knowledge of its own failure modes that doesn't
come from correctly perceiving structural difficulty (e.g. it may be picking up on surface cues correlated
with its own blind spots, not with true plan length).

Two independent API calls per instance (temperature 0 throughout):
  1. Zero-shot difficulty rating: domain + problem shown, NO labeled examples, NO solving requested.
  2. Solve attempt: the same prompt used in plan_step47_llm_capability.py, validated with the real
     state-simulating validator (plan_validator.is_valid), exactly as in plan_step47/55.

USAGE:
  python plan_step56_claude_calibration.py --model haiku   --n 30
  python plan_step56_claude_calibration.py --model sonnet5 --n 30
"""
import argparse, json, re, sys, time
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plan_validator import is_valid
from claude_api_helper import call_claude, warmup_check, resolve_model

TE = ["blocksworld", "logistics", "mystery_blocksworld"]
RESULTS = Path("results_planning_v3"); RESULTS.mkdir(exist_ok=True)

RATE_TMPL = (
    "You are an expert at analyzing PDDL planning problems. You will be shown a planning domain and "
    "problem. Before attempting to solve it, rate how DIFFICULT you expect this problem to be FOR YOU "
    "to solve correctly, from 0 (trivially easy -- you are certain you will get it right) to 100 "
    "(very hard -- you expect to struggle or fail).\n\n"
    "Do NOT attempt to solve the problem. Just give your difficulty estimate.\n\n"
    "=== DOMAIN ===\n{domain}\n\n=== PROBLEM ===\n{problem}\n\n"
    "Output ONLY a single integer between 0 and 100. No explanation.\nDifficulty:"
)

SOLVE_TMPL = (
    "You are an expert AI planning assistant. Your task is to solve a classical planning problem "
    "specified in PDDL (Planning Domain Definition Language).\n\n"
    "I will provide you with:\n1. A PDDL domain file describing the planning domain\n"
    "2. A PDDL problem file describing the specific problem to solve\n\n"
    "Your goal is to find a valid plan -- a sequence of actions that transforms the initial state "
    "into a state satisfying the goal.\n\nIMPORTANT INSTRUCTIONS:\n"
    "- Think step by step about the current state and what actions are applicable.\n"
    "- Each action in your plan must be applicable in the state resulting from all previous actions.\n"
    "- Output ONLY the final plan, one action per line, in the format:\n  (action-name param1 param2 ...)\n"
    "- Do NOT include any explanation after the plan.\n- If the problem is unsolvable, output exactly: NO_PLAN\n\n"
    "=== DOMAIN ===\n{domain}\n\n=== PROBLEM ===\n{problem}\n\n"
    "Now solve the problem. Think through the state changes carefully, then output the plan:"
)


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


def point_biserial(scores, binary):
    """|Pearson r| between a continuous score and a 0/1 label -- equals point-biserial correlation."""
    scores = np.asarray(scores, dtype=float)
    binary = np.asarray(binary, dtype=float)
    if len(set(binary.tolist())) < 2 or np.std(scores) == 0:
        return float("nan")
    r = np.corrcoef(scores, binary)[0, 1]
    return float(abs(r))


def auc_score(scores, binary):
    """AUC of `scores` as a predictor of binary==1 (failure), via Mann-Whitney U. No sklearn dependency."""
    scores = np.asarray(scores, dtype=float)
    binary = np.asarray(binary, dtype=int)
    pos = scores[binary == 1]
    neg = scores[binary == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    u, _ = stats.mannwhitneyu(pos, neg, alternative="two-sided")
    return float(u / (len(pos) * len(neg)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sonnet5", help="'haiku', 'sonnet5', or a literal API model string")
    ap.add_argument("--n", type=int, default=30, help="instances per domain")
    ap.add_argument("--data_dir", default="data/planning_v3")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--solve_max_tokens", type=int, default=2048)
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
    rng = np.random.default_rng(args.seed)

    out = {"model": model_id, "n_per_domain": args.n, "domains": {}}
    n_err_total = n_calls_total = 0

    for dom in TE:
        idx_all = np.where((tt == dom) & valid)[0]
        idx = rng.choice(idx_all, min(args.n, len(idx_all)), replace=False)
        self_scores, true_nsteps, own_success, recs = [], [], [], []
        t_dom = time.time()
        for j, i in enumerate(idx):
            ep = eps_all[i]
            t_call = time.time()
            rate_resp = call_claude(args.model, RATE_TMPL.format(domain=ep["domain_pddl"], problem=ep["problem_pddl"]),
                                     max_tokens=8)
            n_calls_total += 1
            s = parse_score(rate_resp)
            n_err_total += int(rate_resp.startswith("ERROR:"))

            solve_resp = call_claude(args.model, SOLVE_TMPL.format(domain=ep["domain_pddl"], problem=ep["problem_pddl"]),
                                      max_tokens=args.solve_max_tokens)
            n_calls_total += 1
            n_err_total += int(solve_resp.startswith("ERROR:"))
            ok, reason = is_valid(solve_resp, ep)

            print(f"    [{j+1}/{len(idx)}] {dom}  self_diff={s}  n*={ep['n_steps']}  "
                  f"own_success={ok} ({reason})  ({time.time()-t_call:.1f}s)", flush=True)
            recs.append({"instance_id": ep["instance_id"], "self_difficulty": s, "n_steps": ep["n_steps"],
                        "own_success": bool(ok), "reason": reason})
            if s is None:
                continue
            self_scores.append(s); true_nsteps.append(ep["n_steps"]); own_success.append(int(not ok))  # 1 = failed

        if len(self_scores) < 10:
            print(f"  {dom}: only {len(self_scores)} parsed self-ratings, skipping"); continue
        self_rho = abs(stats.spearmanr(self_scores, true_nsteps)[0])
        calib_rho = point_biserial(self_scores, own_success)
        calib_auc = auc_score(self_scores, own_success)
        fail_rate = float(np.mean(own_success))
        out["domains"][dom] = dict(n=len(self_scores), self_rho=float(self_rho), calib_point_biserial=calib_rho,
                                    calib_auc_failure=calib_auc, own_failure_rate=fail_rate, records=recs)
        print(f"  {dom:22s} N={len(self_scores)}  self_rho(diff,n*)={self_rho:.3f}  "
              f"calib_r(diff,own_fail)={calib_rho:.3f}  calib_AUC(diff->own_fail)={calib_auc:.3f}  "
              f"own_failure_rate={fail_rate:.1%}  ({time.time()-t_dom:.0f}s)")

    if n_err_total / max(1, n_calls_total) > 0.2:
        print(f"WARNING: {n_err_total}/{n_calls_total} API calls errored ({100*n_err_total/n_calls_total:.0f}%). "
              "Results below may be unreliable; consider rerunning.")

    out_path = RESULTS / f"claude_calibration_{args.model}.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {out_path}")

    def mean_of(key):
        vals = [out["domains"][d][key] for d in TE if d in out["domains"] and not np.isnan(out["domains"][d][key])]
        return float(np.mean(vals)) if vals else float("nan")
    print(f"\nMean self_rho(diff,n*)={mean_of('self_rho'):.3f}  "
          f"mean calib_r(diff,own_fail)={mean_of('calib_point_biserial'):.3f}  "
          f"mean calib_AUC={mean_of('calib_auc_failure'):.3f}")
    print("Reading: low self_rho + low calib_r/AUC(~0.5) = model's stated difficulty tracks neither true "
          "structural difficulty NOR its own actual success -- the strongest form of 'doesn't know how "
          "hard a problem is, even for itself'. Low self_rho + high calib_AUC would instead mean it has "
          "some real, if non-structural, self-knowledge of its own failure modes.")


if __name__ == "__main__":
    main()
