import pandas as pd
import matplotlib.pyplot as plt

# Load CSVs
csv1 = pd.read_csv("RoPEmetrics.csv")
csv2 = pd.read_csv("RPEmetrics.csv")

for df in (csv1, csv2):
    df["epoch"] = pd.to_numeric(df["epoch"], errors="coerce")
    df["train_loss_epoch"] = pd.to_numeric(df["train_loss_epoch"], errors="coerce")

e1 = csv1.loc[csv1["train_loss_epoch"].notna(), ["epoch", "train_loss_epoch"]].sort_values("epoch")
e2 = csv2.loc[csv2["train_loss_epoch"].notna(), ["epoch", "train_loss_epoch"]].sort_values("epoch")

plt.figure(figsize=(10,6))
plt.plot(e1["epoch"], e1["train_loss_epoch"], "-o", label="RoPE")
plt.plot(e2["epoch"], e2["train_loss_epoch"], "-o", label="RPE")

plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("Training Loss vs Epoch ")
plt.legend()
plt.grid(True)

plt.savefig("RoPEvsRPE.png", dpi=300)
plt.show()
