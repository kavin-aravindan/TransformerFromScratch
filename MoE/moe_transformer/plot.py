# plot_expert_usage_all_layers.py
import argparse, os
import pandas as pd
import matplotlib.pyplot as plt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--metric", default="load_frac", choices=["load_frac","imp_frac","count"])
    ap.add_argument("--dpi", type=int, default=180)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    df = pd.read_csv(args.csv)

    required = {"layer_idx","global_step","expert_idx"}
    if not required.issubset(df.columns):
        raise SystemExit("CSV must contain columns: layer_idx, global_step, expert_idx")

    layers = sorted(df["layer_idx"].dropna().unique().tolist())
    if not layers:
        raise SystemExit("No layers found in CSV.")

    for L in layers:
        dL = df[df["layer_idx"] == L].copy()
        if dL.empty:
            continue

        metric = args.metric
        if metric not in dL.columns or dL[metric].isna().all():
            if "count" in dL.columns:
                metric = "count"
            else:
                print(f"[WARN] Layer {L}: metric '{args.metric}' missing; skipping.")
                continue

        wide = dL.pivot_table(index="global_step", columns="expert_idx", values=metric, aggfunc="mean").sort_index()

        # If using raw counts, normalize per-step so lines are comparable
        if metric == "count":
            s = wide.sum(axis=1).replace(0, 1)
            wide = wide.div(s, axis=0)

        plt.figure(figsize=(10, 4))
        for e in wide.columns:
            plt.plot(wide.index, wide[e], linewidth=1, label=f"e{e}")
        plt.xlabel("global_step")
        ylabel = metric if metric != "count" else "count (normalized)"
        plt.ylabel(ylabel)
        plt.title(f"Expert usage — layer {L}")
        # simple legend
        ncols = min(len(wide.columns), 6) if len(wide.columns) > 0 else 1
        plt.legend(ncol=ncols, fontsize=8, frameon=False)
        plt.tight_layout()

        out_path = os.path.join(args.outdir, f"expert_usage_layer{L}_{ylabel.replace(' ','_')}.png")
        plt.savefig(out_path, dpi=args.dpi)
        plt.close()
        print(f"[OK] {out_path}")

if __name__ == "__main__":
    main()
