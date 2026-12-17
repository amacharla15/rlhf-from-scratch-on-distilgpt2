"""Figures from results/logs/*.json and results/eval.json."""
import _bootstrap  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rlhf.utils import RESULTS, load_json

LOGS = RESULTS / "logs"
C = {"base": "#d1d5db", "sft": "#6b7280", "grpo": "#059669", "grpo_s1": "#059669", "ppo": "#2563eb",
     "ppo_s1": "#2563eb", "dpo": "#dc2626", "ipo": "#ea580c", "kto": "#ca8a04", "orpo": "#9333ea",
     "simpo": "#0891b2", "grpo_nokl": "#86efac", "grpo_g8": "#065f46"}


def smooth(x, k=5):
    x = np.asarray(x, dtype=float)
    if len(x) < k:
        return np.arange(len(x)), x
    return np.arange(k - 1, len(x)), np.convolve(x, np.ones(k) / k, mode="valid")


def load_iters(name):
    p = LOGS / f"{name}.json"
    return load_json(p)["iters"] if p.exists() else None


def rl_figure():
    """GRPO vs PPO (+ GRPO ablations): gold reward, RM score and KL per iteration."""
    runs = {"GRPO (G=4)": ["grpo", "grpo_s1"], "PPO": ["ppo", "ppo_s1"],
            "GRPO, no KL (beta=0)": ["grpo_nokl"], "GRPO (G=8)": ["grpo_g8"]}
    colors = {"GRPO (G=4)": C["grpo"], "PPO": C["ppo"], "GRPO, no KL (beta=0)": C["grpo_nokl"], "GRPO (G=8)": C["grpo_g8"]}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for label, names in runs.items():
        logs = [load_iters(n) for n in names]
        logs = [lg for lg in logs if lg]
        if not logs:
            continue
        for k, (key, title) in enumerate([("gold", "Gold reward of rollouts (never optimised)"),
                                          ("rm_score_norm", "Reward-model score (normalised, optimised)"),
                                          ("kl", "KL(policy || SFT) per response, nats")]):
            curves = np.array([[r[key] for r in lg] for lg in logs])
            mean = curves.mean(0)
            xs, ys = smooth(mean)
            ax[k].plot(xs + 1, ys, color=colors[label], lw=2, label=f"{label} ({len(logs)} seed{'s' if len(logs) > 1 else ''})",
                       ls="--" if "no KL" in label else "-")
            if len(logs) > 1:
                lo, hi = smooth(curves.min(0))[1], smooth(curves.max(0))[1]
                ax[k].fill_between(xs + 1, lo, hi, color=colors[label], alpha=0.15)
            ax[k].set(title=title, xlabel="iteration (32 rollouts each)")
    ax[0].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULTS / "grpo_vs_ppo.png", dpi=130)


def stage_figure():
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    if (LOGS / "sft.json").exists():
        s = load_json(LOGS / "sft.json")
        ax[0].plot([r["step"] for r in s["steps"]], [r["loss"] for r in s["steps"]], color="#9ca3af", lw=1, label="train")
        ax[0].plot([r["step"] for r in s["val"]], [r["loss"] for r in s["val"]], "o-", color="k", label="val")
        ax[0].set(title="SFT: response-token cross-entropy", xlabel="step", yscale="log")
        ax[0].legend()
    if (LOGS / "rm.json").exists():
        r = load_json(LOGS / "rm.json")
        xs, ys = smooth([x["accuracy"] for x in r["steps"]], 9)
        ax[1].plot(xs + 1, ys, color="#9ca3af", label="train batch acc (smoothed)")
        ax[1].plot([v["step"] for v in r["val"]], [v["acc_heldout_topics"] for v in r["val"]], "o-", color="k",
                   label="val acc, held-out topics")
        ax[1].set(title="Reward model: pairwise accuracy", xlabel="step", ylim=(0.4, 1.02))
        ax[1].legend()
    for m in ["dpo", "ipo", "kto", "orpo"]:
        if (LOGS / f"{m}.json").exists():
            d = load_json(LOGS / f"{m}.json")["steps"]
            xs, ys = smooth([x["avg_logp_chosen"] for x in d])
            ax[2].plot(xs + 1, ys, color=C[m], label=f"{m.upper()} chosen")
            xs, ys = smooth([x["avg_logp_rejected"] for x in d])
            ax[2].plot(xs + 1, ys, color=C[m], ls=":", label=f"{m.upper()} rejected")
    ax[2].set(title="Offline methods: mean token log-prob", xlabel="step", ylim=(-12, 0.5))
    ax[2].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(RESULTS / "training_curves.png", dpi=130)


def eval_figure():
    if not (RESULTS / "eval.json").exists():
        return
    ev = load_json(RESULTS / "eval.json")["models"]
    names = list(ev)
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    ax[0].bar(names, [ev[n]["gold"] for n in names], color=[C.get(n, "#999") for n in names])
    for i, n in enumerate(names):
        ax[0].text(i, ev[n]["gold"] + 0.01, f"{ev[n]['gold']:.2f}", ha="center", fontsize=8)
    ax[0].set(title="Gold reward, held-out topics (greedy)", ylim=(0, 1.1))
    ax[0].tick_params(axis="x", rotation=45)
    for n in names:
        if n == "base":
            continue
        ax[1].scatter(ev[n]["kl_sft"], ev[n]["gold"], s=60, color=C.get(n, "#999"), zorder=3)
        ax[1].annotate(n, (ev[n]["kl_sft"], ev[n]["gold"]), textcoords="offset points", xytext=(5, 4), fontsize=9)
    ax[1].set(title="Gold reward vs KL(policy || SFT)", xlabel="KL to SFT (nats / sampled response)", ylabel="gold")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "eval_summary.png", dpi=130)


if __name__ == "__main__":
    rl_figure()
    stage_figure()
    eval_figure()
    print("wrote figures to", RESULTS)
