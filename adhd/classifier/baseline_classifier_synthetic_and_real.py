import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
import pandas as pd


# ----------------------------------------------------------------
# PATHS
# ----------------------------------------------------------------
BASE = r"C:\Users\vinay\Downloads\adhd-930\adhd\data"
REAL = os.path.join(BASE, "graphs_foldwise")
SYN  = os.path.join(BASE, "generated_diffusion_conditional")
SAVE = os.path.join(BASE, "final_results_classifier.csv")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using:", device)


# ----------------------------------------------------------------
# CLEAN GRAPH BUILDER — works for dict + synthetic
# ----------------------------------------------------------------
def clean_graph(d, fold_id):
    """Convert dict or Data → cleaned Data object."""
    if isinstance(d, Data):
        x = d.x.float()
        edge_index = d.edge_index.long()
        y = d.y.view(-1).long()
    else:
        # d is dict
        x = d["x"].float()
        edge_index = d["edge_index"].long()
        y = d["y"].view(-1).long()

    return Data(
        x=x,
        edge_index=edge_index,
        y=y,
        fold_id=torch.tensor([fold_id])
    )


# ----------------------------------------------------------------
# LOAD REAL GRAPHS
# ----------------------------------------------------------------
def load_real_graphs():
    all_real = []
    for fold in range(5):
        folder = os.path.join(REAL, f"fold{fold}")
        for f in os.listdir(folder):
            if f.endswith(".pt"):
                d = torch.load(os.path.join(folder, f), map_location="cpu")
                g = clean_graph(d, fold)
                all_real.append(g)
    print("Loaded REAL:", len(all_real))
    return all_real


# ----------------------------------------------------------------
# LOAD SYNTHETIC GRAPHS
# ----------------------------------------------------------------
def load_synthetic_graphs(fold):
    out = []
    path = os.path.join(SYN, f"synthetic_fold{fold}")

    if not os.path.exists(path):
        return out

    for cls_dir in os.listdir(path):
        folder = os.path.join(path, cls_dir)
        if not os.path.isdir(folder):
            continue

        for f in os.listdir(folder):
            if f.endswith(".pt"):
                d = torch.load(os.path.join(folder, f), map_location="cpu")

                # ensure dict → Data
                g = clean_graph(d, fold)
                out.append(g)

    print(f"Synthetic for fold {fold}: {len(out)}")
    return out

# ----------------------------------------------------------------
# MODEL
# ----------------------------------------------------------------
class StrongGCN(nn.Module):
    def __init__(self, in_dim, hidden=64):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden)
        self.conv2 = GCNConv(hidden, hidden)
        self.lin = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, 2)
        )

    def forward(self, x, edge_index, batch):
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = global_mean_pool(x, batch)
        return self.lin(x)


# ----------------------------------------------------------------
# CLASS WEIGHTS
# ----------------------------------------------------------------
def class_weights(graphs):
    labels = [int(g.y.item()) for g in graphs]
    c = torch.bincount(torch.tensor(labels))
    w = (1.0 / (c + 1e-6)) * (len(c) / c.sum())
    return nn.CrossEntropyLoss(weight=w.to(device))


# ----------------------------------------------------------------
# SELF-TRAINING: KEEP HIGH CONF SYNTH
# ----------------------------------------------------------------
def filter_synth(model, synth):
    model.eval()
    good = []
    for g in synth:
        loader = DataLoader([g], batch_size=1)
        for b in loader:
            with torch.no_grad():
                b = b.to(device)
                logits = model(b.x, b.edge_index, b.batch)
                prob = F.softmax(logits, dim=1)
                conf, lab = prob.max(dim=1)

        if conf.item() >= 0.70:
            g.y = lab.cpu()
            good.append(g)

    print("  High-confidence synthetic:", len(good))
    return good


# ----------------------------------------------------------------
# TRAIN / EVAL
# ----------------------------------------------------------------
def train_epoch(model, loader, opt, crit):
    model.train()
    total = 0
    for b in loader:
        b = b.to(device)
        opt.zero_grad()
        out = model(b.x, b.edge_index, b.batch)
        loss = crit(out, b.y)
        loss.backward()
        opt.step()
        total += loss.item()
    return total / len(loader)


def evaluate(model, loader):
    model.eval()
    yp, yt = [], []
    with torch.no_grad():
        for b in loader:
            b = b.to(device)
            pred = model(b.x, b.edge_index, b.batch).argmax(1).cpu().numpy()
            yp.extend(pred)
            yt.extend(b.y.cpu().numpy())
    return (
        accuracy_score(yt, yp),
        balanced_accuracy_score(yt, yp),
        f1_score(yt, yp, average="macro")
    )


# ----------------------------------------------------------------
# MAIN 5-FOLD TRAINING
# ----------------------------------------------------------------
real = load_real_graphs()
results = []

EPOCHS_REAL = 15
EPOCHS_FINAL = 40
BATCH_SIZE = 8

for fold in range(5):
    print(f"\n========== FOLD {fold} ==========")

    train_real = [g for g in real if g.fold_id != fold]
    test_real  = [g for g in real if g.fold_id == fold]

    synth = load_synthetic_graphs(fold)

    in_dim = train_real[0].x.size(1)

    model = StrongGCN(in_dim).to(device)
    opt = Adam(model.parameters(), lr=1e-3)
    crit = class_weights(train_real)

    # ---------------- FIRST TRAIN REAL ----------------
    loader_real = DataLoader(train_real, batch_size=BATCH_SIZE, shuffle=True)
    for _ in range(EPOCHS_REAL):
        train_epoch(model, loader_real, opt, crit)

    # ---------------- FILTER SYNTH ----------------
    synth_good = filter_synth(model, synth)

    # ---------------- FINAL TRAIN ----------------
    train_all = train_real + synth_good
    loader_final = DataLoader(train_all, batch_size=BATCH_SIZE, shuffle=True)
    loader_test  = DataLoader(test_real, batch_size=BATCH_SIZE)

    for _ in range(EPOCHS_FINAL):
        train_epoch(model, loader_final, opt, crit)

    # ---------------- EVAL ----------------
    acc, bal, f1 = evaluate(model, loader_test)
    results.append([fold, acc, bal, f1])
    print(f"Fold {fold}: ACC={acc:.3f} BAL_ACC={bal:.3f} F1={f1:.3f}")

# SAVE
df = pd.DataFrame(results, columns=["Fold", "ACC", "Balanced_ACC", "F1"])
df.to_csv(SAVE, index=False)
print("\nSaved →", SAVE)
print(df)
