"""
plan_step55_claude_scramble.py
=================================
Claude-API re-run of plan_step41_scramble_real_validator.py (progressive predicate scrambling,
BW -> MBW, with the real state-simulating validator). Identical scrambling scheme, prompt wording,
strict "name not in shown domain" rule, and plan_validator.is_valid() check -- only the call layer
changes (Anthropic API instead of Ollama HTTP).

This is EXPERIMENT 2 of the Phase-6 Claude re-run: does Claude's planning success degrade under
predicate renaming the same way Qwen2.5-72B's did (67.5% -> 40.0%, refusal flat at 0%, in the
corrected-pipeline run)? If ARC/|O|'s ranking stays flat while Claude's success still drops with k,
that is independent cross-model support for "structural ranking is predicate-name-agnostic; LLM
success is not."

USAGE:
  python plan_step55_claude_scramble.py --selftest           # offline check, no API calls
  python plan_step55_claude_scramble.py --model haiku   --n 30
  python plan_step55_claude_scramble.py --model sonnet5 --n 30
"""
import argparse, json, re, sys, time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plan_validator import is_valid
from claude_api_helper import call_claude, warmup_check, resolve_model

ROOT = Path(".")
DATA = ROOT / "data" / "planning_v3"
RESULTS = ROOT / "results_planning_v3"; RESULTS.mkdir(exist_ok=True)

MBW_MAP = {"on": "pred7", "ontable": "pred3", "clear": "pred1", "handempty": "pred5", "holding": "pred2",
           "pick-up": "act3", "put-down": "act1", "stack": "act4", "unstack": "act2"}
ACTION_SYMS = ["pick-up", "put-down", "stack", "unstack"]
LEVELS = [0.0, 0.25, 0.50, 0.75, 1.0]


def scramble(domain_pddl, problem_pddl, level, instance_id):
    rng = np.random.default_rng([int(round(level * 100)), int(instance_id)])
    sub = {old: new for old, new in MBW_MAP.items() if rng.random() < level}
    def apply(text):
        for old, new in sub.items():
            text = re.sub(r"\b" + re.escape(old) + r"\b", new, text)
        return text
    return apply(domain_pddl), apply(problem_pddl), sub


def build_prompt(c_dom, c_prob):
    acts = re.findall(r":action\s+(\S+)", c_dom)
    return (f"You are a PDDL expert. Solve this problem.\n\nDOMAIN:\n{c_dom}\n\nPROBLEM:\n{c_prob}\n\n"
            f"Use ONLY these actions: {', '.join(acts)}\n"
            "Output one action per line: (action args)\nIf unsolvable: NO_PLAN\n"), acts


def judge(response, ep, c_dom, sub):
    if not response or response.startswith("ERROR:"):
        return False, "error"
    txt = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL).strip()
    shown = {a.lower() for a in re.findall(r":action\s+(\S+)", c_dom)}
    for line in (l.strip() for l in txt.split("\n")):
        if line.startswith("("):
            toks = line.strip("()").split()
            if toks and toks[0].lower() not in shown and not re.search(r"\bNO[_\s-]PLAN\b", txt, re.I):
                return False, "name_not_in_domain"
    back = {sub[a]: a for a in ACTION_SYMS if a in sub}
    for new, old in back.items():
        txt = re.sub(r"\b" + re.escape(new) + r"\b", old, txt)
    ok, reason = is_valid(txt, ep)
    return ok, reason


def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (c - h) / d), min(1.0, (c + h) / d))


def load_instances(n):
    eps = json.loads((DATA / "episodes.json").read_text())
    bw = [e for e in eps if e.get("task_type") == "blocksworld" and e.get("valid") and e.get("n_steps", 0) > 0]
    assert len(bw) >= n, f"only {len(bw)} BFS-solved Blocksworld instances available"
    return bw[:n]


def selftest():
    eps = load_instances(40)
    bad = 0
    for level in LEVELS:
        ok_oracle = ok_orig_names = ok_reversed = 0
        for ep in eps:
            c_dom, c_prob, sub = scramble(ep["domain_pddl"], ep["problem_pddl"], level, ep["instance_id"])
            plan = ep["plan"]
            scr = lambda a: re.sub(r"^\((\S+)", lambda m: "(" + sub.get(m.group(1), m.group(1)), a)
            oracle = "\n".join(scr(a) for a in plan)
            ok_oracle += judge(oracle, ep, c_dom, sub)[0]
            orig = "\n".join(plan)
            used = {re.match(r"\((\S+)", a).group(1) for a in plan}
            uses_renamed = bool(used & set(sub))
            v, why = judge(orig, ep, c_dom, sub)
            ok_orig_names += (v == (not uses_renamed)) and ((why == "name_not_in_domain") == uses_renamed)
            rev = "\n".join(scr(a) for a in reversed(plan)) if len(plan) > 1 else "(unstack b1 b2)"
            ok_reversed += (not judge(rev, ep, c_dom, sub)[0])
        n = len(eps)
        print(f"level {level:>4.0%}: oracle accepted {ok_oracle}/{n} | original-names handled correctly {ok_orig_names}/{n} "
              f"| wrong-order rejected {ok_reversed}/{n}")
        bad += (ok_oracle != n) + (ok_orig_names != n)
    print("\nSELFTEST", "PASSED" if bad == 0 else "FAILED")
    return bad == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sonnet5", help="'haiku', 'sonnet5', or a literal API model string")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--max_tokens", type=int, default=2048)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)

    eps = load_instances(args.n)
    model_id = resolve_model(args.model)
    print(f"model alias='{args.model}' -> api model='{model_id}'  N={len(eps)} BFS-solved Blocksworld "
          f"instances per level  real validator + strict names\n")
    warm = warmup_check(args.model)
    if warm.startswith("ERROR:"):
        print(f"ABORT: no usable Claude API access for model '{model_id}' ({warm}). No results file was written.")
        sys.exit(2)

    out = {"model": model_id, "n": len(eps), "max_tokens": args.max_tokens, "levels": {}}
    print(f"{'level':>7} {'valid-plan':>11} {'95% Wilson CI':>16}   failure reasons")
    for level in LEVELS:
        succ, reasons, recs = 0, Counter(), []
        for j, ep in enumerate(eps):
            t_call = time.time()
            c_dom, c_prob, sub = scramble(ep["domain_pddl"], ep["problem_pddl"], level, ep["instance_id"])
            prompt, _ = build_prompt(c_dom, c_prob)
            resp = call_claude(args.model, prompt, max_tokens=args.max_tokens)
            ok, why = judge(resp, ep, c_dom, sub)
            succ += int(ok); reasons[why] += 1
            recs.append({"instance_id": ep["instance_id"], "renamed": sorted(sub), "valid": bool(ok),
                         "reason": why, "response": resp[:400]})
            print(f"    [{j+1}/{len(eps)}] instance {ep['instance_id']}  valid={ok}  reason={why}  "
                  f"({time.time()-t_call:.1f}s)", flush=True)
        n_err = reasons.get("error", 0)
        if n_err / len(eps) > 0.2:
            print(f"ABORT at level {level:.0%}: {n_err}/{len(eps)} API calls errored. "
                  "Not recording this level; any levels already saved are valid. Fix and rerun.")
            sys.exit(3)
        lo, hi = wilson(succ, len(eps))
        print(f"{level:>7.0%} {succ/len(eps):>11.1%} {f'[{lo:.1%}, {hi:.1%}]':>16}   {dict(reasons)}", flush=True)
        out["levels"][str(level)] = {"valid_plan": succ / len(eps), "wilson95": [lo, hi], "reasons": dict(reasons), "records": recs}
        out_path = RESULTS / f"claude_scramble_{args.model}.json"
        out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {RESULTS}/claude_scramble_{args.model}.json")


if __name__ == "__main__":
    main()
