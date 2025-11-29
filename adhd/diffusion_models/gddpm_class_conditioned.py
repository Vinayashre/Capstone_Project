#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Class-Conditioned GDDPM for ADHD vs Control
Optimized for local CPU (Windows) execution
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

# ============================================================
# Paths (CHANGE this to your local folder root if needed)
# ============================================================
BASE_DIR = r"C:\Users\Edify\Desktop\ADHD_Project_new\data"
base_graph_path = os.path.join(BASE_DIR, "graphs_foldwise")
diffusion_save_path = os.path.join(BASE_DIR, "generated_diffusion_conditional")
os.makedirs(diffusion_save_path, exist_ok=True)

# ============================================================
# Device
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("\nUsing device:", device)

# ============================================================
# LOAD Graph helper
# ============================================================
def load_graph_any(path):
    """Load saved .pt graph (dict or Data) and normalize to Data."""
    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict):
        return Data(
            x=obj["x"],
            edge_index=obj["edge_index"],
            edge_attr=obj.get("edge_attr", None),
            y=obj["y"]
        )
    return obj

# ============================================================
# Diffusion Model (class-conditioned)
# ============================================================
class GCNBasedDiffusionModel(nn.Module):
    def __init__(self, node_dim, num_classes=2):
        super().__init__()
        self.conv1 = GCNConv(node_dim, 64)
        self.conv2 = GCNConv(64, 64)
        self.conv3 = GCNConv(64, node_dim)

        # Time embedding
        self.time_mlp = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Linear(64, node_dim)
        )

        # Class embedding: 0 = Control, 1 = ADHD
        self.label_emb = nn.Embedding(num_classes, node_dim)

    def forward(self, x_t, edge_index, t, y):
        """
        x_t : [N_nodes, node_dim]
        t   : [N_nodes] or [N_nodes, 1] (continuous in [0,1])
        y   : [B] graph labels (during training) or [1] during sampling
        """
        if t.dim() == 1:
            t = t.view(-1, 1)  # [N,1]

        # time embedding per node
        t_embed = self.time_mlp(t)  # [N, node_dim]

        # label embedding per graph
        y_embed = self.label_emb(y)  # [B, node_dim]

        # expand class embedding to all nodes
        r = x_t.size(0) // y_embed.size(0)
        y_embed = y_embed.repeat_interleave(r, dim=0)  # [N, node_dim]

        x_t = x_t + t_embed + y_embed

        x = F.relu(self.conv1(x_t, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        return self.conv3(x, edge_index)

# ============================================================
# Noise schedule (with clone() fix for Windows shared-memory)
# ============================================================
def cosine_beta_schedule(T, s=0.008):
    """
    Cosine schedule from Nichol & Dhariwal, 2021,
    with clone() to avoid in-place issues on Windows.
    """
    x = torch.linspace(0, T, T + 1)

    alphas_cumprod = torch.cos(((x / T) + s) / (1 + s) * torch.pi * 0.5) ** 2
    # clone() on both sides to avoid shared memory overlap error
    alphas_cumprod = alphas_cumprod.clone() / alphas_cumprod[0].clone()

    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 1e-5, 0.999)


# ============================================================
# MAIN TRAIN + GENERATE
# ============================================================

T = 600          # diffusion steps (reduced for faster CPU run)
EPOCHS = 40      # training epochs per fold
BATCH_SIZE = 6   # GNN batch size
NUM_SAMPLES = 1000  # synthetic graphs per fold (balanced ADHD/Control)

# precompute schedule
betas = cosine_beta_schedule(T)
alphas = 1.0 - betas
alpha_bars = torch.cumprod(alphas, dim=0)

betas = betas.to(device)
alphas = alphas.to(device)
alpha_bars = alpha_bars.to(device)

for fold_id in range(5):

    print(f"\n==========================")
    print(f"====== FOLD {fold_id} ======")
    print("==========================")

    fold_folder = os.path.join(base_graph_path, f"fold{fold_id}")
    if not os.path.isdir(fold_folder):
        print("Missing graphs folder:", fold_folder)
        continue

    # Load all real graphs for this fold
    files = sorted([f for f in os.listdir(fold_folder) if f.endswith(".pt")])
    graphs = [load_graph_any(os.path.join(fold_folder, f)) for f in files]

    if len(graphs) == 0:
        print("No graphs found for this fold, skipping...")
        continue

    # Normalize graph tensors
    for g in graphs:
        g.x = g.x.float()
        if g.x.dim() == 1:
            g.x = g.x.view(-1, 1)
        g.y = g.y.view(-1).long()

    node_dim = graphs[0].x.shape[1]

    # Model + optimizer
    model = GCNBasedDiffusionModel(node_dim=node_dim, num_classes=2).to(device)
    optimizer = Adam(model.parameters(), lr=1e-3)

    # Dataloader
    loader = DataLoader(graphs, batch_size=BATCH_SIZE, shuffle=True)

    # ============================================================
    # TRAIN
    # ============================================================
    print("\nTraining conditional GDDPM...")
    model.train()

    for epoch in range(EPOCHS):
        total_loss = 0.0

        for batch in loader:
            x0 = batch.x.to(device)             # [sum_nodes, d]
            edge_index = batch.edge_index.to(device)
            y = batch.y.to(device)              # [B]

            # pick ONE timestep per batch
            t_int = torch.randint(0, T, (1,), device=device).item()
            alpha_bar = alpha_bars[t_int]       # scalar

            # same t (normalized) for all nodes in batch
            t_nodes = torch.full((x0.size(0),), t_int, device=device) / float(T)

            noise = torch.randn_like(x0)
            x_t = torch.sqrt(alpha_bar) * x0 + torch.sqrt(1.0 - alpha_bar) * noise

            pred_x0 = model(x_t, edge_index, t_nodes, y)
            loss = F.mse_loss(pred_x0, x0)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Fold {fold_id} | Epoch {epoch+1:02d}/{EPOCHS} | Loss={total_loss:.4f}")

    # Save model
    model_path = os.path.join(diffusion_save_path, f"gddpm_conditional_fold{fold_id}.pt")
    torch.save(model.state_dict(), model_path)
    print("✅ Saved model →", model_path)

    # ============================================================
    # GENERATION
    # ============================================================
    print("Generating synthetic graphs...")

    model.eval()
    num_nodes = graphs[0].x.size(0)
    k = 10  # top-k neighbors per node

    scaffold = graphs[0].edge_index.to(device)

    # balanced classes
    classes = [0] * (NUM_SAMPLES // 2) + [1] * (NUM_SAMPLES // 2)

    save_dir = os.path.join(diffusion_save_path, f"synthetic_fold{fold_id}")
    os.makedirs(save_dir, exist_ok=True)

    with torch.no_grad():
        for i, class_label in enumerate(classes):

            if (i + 1) % 100 == 0:
                print(f"  → generating sample {i+1}/{len(classes)} (class={class_label})")

            y = torch.tensor([class_label], device=device)

            # start from pure noise
            x_t = torch.randn((num_nodes, node_dim), device=device)

            for t_step in reversed(range(T)):
                t_norm = torch.full((num_nodes,), t_step, device=device) / float(T)

                x0_pred = model(x_t, scaffold, t_norm, y)

                alpha_bar_t = alpha_bars[t_step]
                alpha_t = alphas[t_step]
                beta_t = betas[t_step]

                # predicted noise
                eps = (torch.sqrt(alpha_bar_t) * x_t - x0_pred) / torch.sqrt(1.0 - alpha_bar_t)

                # DDPM mean step
                mean = (1.0 / torch.sqrt(alpha_t)) * (
                    x_t - (beta_t / torch.sqrt(1.0 - alpha_bar_t)) * eps
                )

                if t_step > 0:
                    x_t = mean + torch.sqrt(beta_t) * torch.randn_like(x_t)
                else:
                    x_t = mean

            # final x_t ~ x0
            x = x_t.cpu()  # [num_nodes, node_dim]

            # build adjacency from embeddings
            adj = (x @ x.T).numpy()
            adj = (adj + adj.T) / 2.0
            np.fill_diagonal(adj, 0.0)

            # top-k mask
            mask = np.zeros_like(adj, dtype=np.int32)
            for row in range(num_nodes):
                strongest = np.argsort(adj[row])[-k:]
                mask[row, strongest] = 1
            mask = np.maximum(mask, mask.T)
            np.fill_diagonal(mask, 0)

            adj = adj * mask
            r, c = np.nonzero(adj)

            if len(r) == 0:
                # fallback: simple chain
                r = np.arange(num_nodes - 1)
                c = np.arange(1, num_nodes)

            # ✅ fast, warning-free tensor creation
            rc = np.stack([r, c], axis=0)                      # (2, E)
            edge_index = torch.from_numpy(rc).long()

            edge_vals = adj[r, c].astype(np.float32)           # (E,)
            edge_attr = torch.from_numpy(edge_vals).view(-1, 1)

            y_tensor = torch.tensor([class_label], dtype=torch.long)

            g = Data(
                x=x,
                edge_index=edge_index,
                edge_attr=edge_attr,
                y=y_tensor
            )
            g.is_synthetic = True

            label_dir = "ADHD" if class_label == 1 else "Control"
            subdir = os.path.join(save_dir, label_dir)
            os.makedirs(subdir, exist_ok=True)

            out_path = os.path.join(subdir, f"sample_{i+1}.pt")
            torch.save(g, out_path)

    print(f"✔ Fold {fold_id} synthetic generation done. ({NUM_SAMPLES} graphs)\n")

print("\n🎉 ALL DONE SUCCESSFULLY!")
