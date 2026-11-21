# Execution Environment

## Claude cross-model replication (Section 6.4 / Appendix C)
These three experiments (`plan_step54_claude_difficulty_baseline.py`,
`plan_step55_claude_scramble.py`, `plan_step56_claude_calibration.py`) were
run with:
- OS: Linux (x86_64), cloud sandbox container
- Python: 3 (via `pip install --break-system-packages anthropic`)
- `anthropic` Python SDK: v2.5.0
- Models: `claude-haiku-5-5`, `claude-sonnet-5` (Anthropic API, consumer
  session-token endpoint), called at `temperature=0`, extended thinking
  explicitly disabled (`thinking={"type": "disabled"}`) for every call
- No GPU required for this component (API calls only)
- Per-call timeout 120s, up to 3 retries with exponential backoff

## ARC training and the Qwen/open-weight experiments (Sections 5–6.3)
<!-- FILL IN: this component was run on the project's SLURM cluster
     (Ollama-served open-weight models) from an earlier phase of this
     project, whose exact specs are not available in this session.
     Needed to complete this section truthfully: -->
- GPU make/model(s) and count:
- CPU make/model:
- RAM (and cache, if relevant):
- OS name and version:
- CUDA / driver version:
- Ollama version:
- Any other relevant library versions (PyTorch, scikit-learn, etc.):

Once filled in, this file (or its content folded into the paper's own
appendix) is the artifact that makes "execution environment is described"
true as a factual claim rather than an assumption.
