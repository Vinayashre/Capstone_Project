#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import SAGEConv, global_mean_pool
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
import pandas as pd

# ==========================
# Paths (LOCAL)
# ==========================
BASE_DIR = r"C:\Users\venka\Downloads\adhd\data"
base_graph_path = os.path.join(BASE_DIR, "graphs_foldwise")

# ==========================
# Device
# ==========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("\nUsing device:", device)

# ==========================
# Load graphs for a fold
# ==========================
def load_graphs_for_fold(fold_id):
    folder = os.path.join(base_graph_path, f"fold{fold_id}")
    graphs = []

    for file in os.listdir(folder):
        if not file.endswith(".pt"):
            continue

        d = torch.load(os.path.join(folder, file), map_location="cpu")

        g = Data(
            x=d["x"].float(),
            edge_index=d["edge_index"],
            y=d["y"].long(),
        )
        graphs.append(g)

    return graphs

# ==========================
# Strong GraphSAGE Model (BEST)
# ==========================
class StrongSAGE(nn.Module):
    def __init__(self, in_dim, hidden=128, num_classes=2):
        super().__init__()

        self.sage1 = SAGEConv(in_dim, hidden, normalize=True)
        self.bn1 = nn.BatchNorm1d(hidden)

        self.sage2 = SAGEConv(hidden, hidden, normalize=True)
        self.bn2 = nn.BatchNorm1d(hidden)

        self.dropout = nn.Dropout(0.4)

        self.lin = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, num_classes)
        )

    def forward(self, x, edge_index, batch):
        x = self.sage1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout(x)

        x = self.sage2(x, edge_index)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.dropout(x)

        x = global_mean_pool(x, batch)
        x = self.lin(x)
        return x

# ==========================
# Weighted Loss
# ==========================
def make_weighted_loss(graphs):
    labels = [int(g.y.item()) for g in graphs]
    counts = torch.bincount(torch.tensor(labels)) + 1e-6
    weights = (1.0 / counts) * (len(counts) / counts.sum())
    return nn.CrossEntropyLoss(weight=weights.to(device), label_smoothing=0.05)

# ==========================
# Train / Evaluate
# ==========================
def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0.0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        out = model(batch.x, batch.edge_index, batch.batch)
        loss = criterion(out, batch.y)

        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / max(len(loader), 1)

def evaluate(model, loader):
    model.eval()
    y_true, y_pred = [], []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch.x, batch.edge_index, batch.batch)
            pred = out.argmax(1).cpu().numpy()
            y_pred.extend(pred)
            y_true.extend(batch.y.cpu().numpy())

    acc = accuracy_score(y_true, y_pred)
    bal = balanced_accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    return acc, bal, f1

# ==========================
# MAIN 5-fold
# ==========================
results = []
NUM_EPOCHS = 50

for fold_id in range(5):
    print(f"\n===== Fold {fold_id} =====")

    test_graphs = load_graphs_for_fold(fold_id)

    train_graphs = []
    for f in range(5):
        if f != fold_id:
            train_graphs.extend(load_graphs_for_fold(f))

    print(f"Train={len(train_graphs)}, Test={len(test_graphs)}")

    train_loader = DataLoader(train_graphs, batch_size=8, shuffle=True)
    test_loader = DataLoader(test_graphs, batch_size=8, shuffle=False)

    in_dim = train_graphs[0].x.size(1)
    model = StrongSAGE(in_dim).to(device)

    loss_fn = make_weighted_loss(train_graphs)
    opt = Adam(model.parameters(), lr=1e-3)
    scheduler = ReduceLROnPlateau(opt, mode='max', patience=5, factor=0.5)

    best_acc, best_bal, best_f1 = 0, 0, 0

    for epoch in range(NUM_EPOCHS):
        train_loss = train_epoch(model, train_loader, opt, loss_fn)
        acc, bal, f1 = evaluate(model, test_loader)
        scheduler.step(acc)

        if acc > best_acc:
            best_acc, best_bal, best_f1 = acc, bal, f1

        print(
            f"Fold {fold_id} | Epoch {epoch+1}/{NUM_EPOCHS} "
            f"| Loss={train_loss:.4f} | ACC={acc:.3f} | BAL_ACC={bal:.3f} | F1={f1:.3f}"
        )

    print(
        f"*** Fold {fold_id} BEST *** -> ACC={best_acc:.3f}, BAL_ACC={best_bal:.3f}, F1={best_f1:.3f}"
    )
    results.append([best_acc, best_bal, best_f1])

df = pd.DataFrame(results, columns=["Accuracy", "Balanced_Accuracy", "F1"])
df["Fold"] = range(5)

csv_path = os.path.join(BASE_DIR, "GraphSAGE_results.csv")
df.to_csv(csv_path, index=False)

print("\nSaved:", csv_path)
print(df)
