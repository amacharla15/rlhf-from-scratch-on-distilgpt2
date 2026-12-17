# Coursework provenance

This repository started as Deep-ML's project
[*RLHF from Scratch on DistilGPT2*](https://www.deep-ml.com/) (65 steps, 8 parts). The project's original
end-to-end harness is kept here unchanged apart from an import-path fix:

```bash
python coursework/scaffold.py   # uses sshleifer/tiny-gpt2; its numbers are a smoke test, not results
```

The experimental study in the main README (GRPO/Dr. GRPO, the gold-judge evaluation, ablations, multi-seed runs)
goes beyond the course project. See [`../docs/implementation.md`](../docs/implementation.md) for what is course
structure and what is an extension.
