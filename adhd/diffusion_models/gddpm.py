#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Converted from Jupyter Notebook: notebook.ipynb
Conversion Date: 2025-11-25T06:39:00.970Z
"""

# Mount Drive
from google.colab import drive
drive.mount('/content/drive')

# Install PyTorch
!pip install torch torchvision torchaudio -q

# Install PyTorch Geometric
!pip install -q torch-geometric

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
import numpy as np

# ------------------------------
# Paths 
# ------------------------------
base_graph_path = "/content/drive/MyDrive/ADHD_Project/data/graphs_foldwise"
diffusion_save_path = "/content/drive/MyDrive/ADHD_Project/data/generated_diffusion"
os.makedirs(diffusion_save_path, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------------------
# Helper: load a graph file
# ------------------------------
def load_graph_any(path):
    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict):
        return Data(
            x=obj["x"],
            edge_index=obj["edge_index"],
            edge_attr=obj.get("edge_attr", None),
            y=obj["y"],
        )
    return obj

# ------------------------------
# GDDPM Model
# ------------------------------
class GCNBasedDiffusionModel(nn.Module):
    def __init__(self, node_dim):
        super().__init__()
        self.conv1 = GCNConv(node_dim, 64)
        self.conv2 = GCNConv(64, 64)
        self.conv3 = GCNConv(64, node_dim)
        self.relu = nn.ReLU()

        self.time_mlp = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Linear(64, node_dim)
        )

    def forward(self, x_t, edge_index, t=None):
        if t is not None:
            if t.dim() == 1:
                t = t.view(-1, 1)
            t_embed = self.time_mlp(t)
            x_t = x_t + t_embed

        x = self.relu(self.conv1(x_t, edge_index))
        x = self.relu(self.conv2(x, edge_index))
        return self.conv3(x, edge_index)

# ------------------------------
# Cosine noise schedule
# ------------------------------
def cosine_beta_schedule(T, s=0.008):
    steps = T + 1
    x = torch.linspace(0, T, steps)
    alphas_cumprod = torch.cos(((x / T) + s) / (1 + s) * torch.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 1e-5, 0.999)

# ------------------------------
# Fold-wise training
# ------------------------------
fold_ids = range(5)
T = 1000

for fold_id in fold_ids:
    print(f"\n=== Fold {fold_id} ===")

    fold_folder = os.path.join(base_graph_path, f"fold{fold_id}")
    if not os.path.isdir(fold_folder):
        print(f"⚠ Folder missing: {fold_folder}")
        continue

    files = sorted([f for f in os.listdir(fold_folder) if f.endswith(".pt")])
    graphs = [load_graph_any(os.path.join(fold_folder, f)) for f in files]

    if len(graphs) == 0:
        continue

    for g in graphs:
        if g.x.dtype != torch.float32:
            g.x = g.x.float()
        if g.x.dim() == 1:
            g.x = g.x.view(-1, 1)

    node_dim = graphs[0].x.shape[1]
    model = GCNBasedDiffusionModel(node_dim).to(device)
    optimizer = Adam(model.parameters(), lr=1e-3)

    betas = cosine_beta_schedule(T).to(device)
    alphas = 1. - betas
    alpha_bars = torch.cumprod(alphas, dim=0)

    # ------------------------------
    # Training
    # ------------------------------
    model.train()
    loader = DataLoader(graphs, batch_size=4, shuffle=True)

    for epoch in range(100):
        total_loss = 0
        for batch in loader:
            x0 = batch.x.to(device)
            edge_index = batch.edge_index.to(device)

            # 🔁 CHANGED — use normalized t
            t = torch.randint(0, T, (x0.size(0),), device=device)
            t_norm = t.float() / T

            alpha_bar = alpha_bars[t].unsqueeze(1)
            noise = torch.randn_like(x0)
            xt = torch.sqrt(alpha_bar) * x0 + torch.sqrt(1-alpha_bar) * noise

            pred_x0 = model(xt, edge_index, t_norm)  # 🔁 normalized t
            loss = F.mse_loss(pred_x0, x0)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Fold {fold_id} | Epoch {epoch+1:03d} | Loss={total_loss:.4f}")

    torch.save(model.state_dict(), os.path.join(diffusion_save_path, f"gddpm_fold{fold_id}.pt"))
    print("Model saved.")

    # ------------------------------
    # Generation
    # ------------------------------
    synthetic_dir = os.path.join(diffusion_save_path, f"synthetic_fold{fold_id}")
    os.makedirs(synthetic_dir, exist_ok=True)

    model.eval()
    num_samples = 930
    num_nodes = graphs[0].x.size(0)
    k = 10

    scaffold_edge = graphs[0].edge_index.to(device)

    for i in range(num_samples):

        xt = torch.randn((num_nodes, node_dim), device=device)

        # 🔥 CORRECT DDPM SAMPLING HERE
        # ----------------------------
        for t_step in reversed(range(T)):
            t_tensor = torch.full((num_nodes,), float(t_step), device=device)
            t_norm = t_tensor / T

            x0_pred = model(xt, scaffold_edge, t_norm)

            alpha_bar = alpha_bars[t_step]
            alpha = alphas[t_step]
            beta = betas[t_step]

            eps_pred = (torch.sqrt(alpha_bar) * xt - x0_pred) / torch.sqrt(1 - alpha_bar)

            mean = (1.0 / torch.sqrt(alpha)) * (
                xt - (beta / torch.sqrt(1 - alpha_bar)) * eps_pred
            )

            if t_step > 0:
                noise = torch.randn_like(xt)
                xt = mean + torch.sqrt(beta) * noise
            else:
                xt = mean

        # xt ≈ x0
        x = xt.detach().cpu()

        # build adjacency
        adj = (x @ x.T).numpy()
        adj = (adj + adj.T) / 2
        np.fill_diagonal(adj, 0)

        mask = np.zeros_like(adj)
        for r in range(num_nodes):
            strongest = np.argsort(adj[r])[-k:]
            mask[r, strongest] = 1
        mask = np.maximum(mask, mask.T)
        np.fill_diagonal(mask, 0)
        adj = adj * mask

        rows, cols = np.nonzero(adj)
        if rows.size == 0:
            rows = np.arange(num_nodes-1)
            cols = np.arange(1, num_nodes)

        edge_index = torch.tensor([rows, cols], dtype=torch.long)
        edge_attr = torch.tensor(adj[rows, cols], dtype=torch.float32).view(-1, 1)
        y = torch.tensor([-1], dtype=torch.long)

        syn = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)
        syn.is_synthetic = torch.tensor([1], dtype=torch.bool)
        syn.fold_id = fold_id

        save_path = os.path.join(synthetic_dir, f"synthetic_gddpm_{i+1}.pt")
        torch.save(syn, save_path)

    print(f"Generated {num_samples} synthetic graphs for fold {fold_id}.")
