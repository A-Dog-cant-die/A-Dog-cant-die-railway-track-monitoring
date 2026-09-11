"""
Cross-Modal Fusion — Local CPU
3 fusion × 3 pairs × 10 folds, 30 epochs, PCA=32d
"""
import numpy as np, pandas as pd
import torch, torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score
from pathlib import Path
import json, time, warnings, sys
warnings.filterwarnings("ignore")

WS = Path("d:/RAILWAY/workspace/region5")
DEVICE = torch.device('cpu')
N_EPOCHS, PATIENCE, N_FOLDS, PCA_DIM = 30, 5, 10, 32
LR, WD, BS = 1e-3, 1e-4, 256

# ── Models ──
class ConcatFusion(nn.Module):
    def __init__(self, d1, d2, h=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d1+d2, h), nn.ReLU(), nn.Dropout(0.3),
                                 nn.Linear(h, h//2), nn.ReLU(), nn.Dropout(0.3), nn.Linear(h//2, 1))
    def forward(self, x1, x2):
        return self.net(torch.cat([x1, x2], dim=1)), x1[:, :16]

class GatedFusion(nn.Module):
    def __init__(self, d1, d2, h=128):
        super().__init__()
        self.fc1 = nn.Linear(d1, h); self.fc2 = nn.Linear(d2, h)
        self.gate = nn.Sequential(nn.Linear(d1+d2, h), nn.Sigmoid(), nn.Linear(h, h))
        self.head = nn.Sequential(nn.ReLU(), nn.Dropout(0.3), nn.Linear(h, 1))
    def forward(self, x1, x2):
        h1, h2 = self.fc1(x1), self.fc2(x2)
        g = self.gate(torch.cat([x1, x2], dim=1))
        return self.head(g*h1 + (1-g)*h2), h1

class CrossAttnFusion(nn.Module):
    def __init__(self, d1, d2, h=128):
        super().__init__()
        self.proj1 = nn.Linear(d1, h); self.proj2 = nn.Linear(d2, h)
        self.attn = nn.MultiheadAttention(h, 4, batch_first=True)
        self.head = nn.Sequential(nn.ReLU(), nn.Linear(h*2, h), nn.ReLU(),
                                  nn.Dropout(0.3), nn.Linear(h, 1))
    def forward(self, x1, x2):
        q = self.proj1(x1).unsqueeze(1); kv = self.proj2(x2).unsqueeze(1)
        a, _ = self.attn(q, kv, kv)
        return self.head(torch.cat([q.squeeze(1), a.squeeze(1)], dim=1)), q.squeeze(1)

# ── Data ──
print("Loading data...", flush=True)
df = pd.read_parquet(WS / "data_processed/features_region5_cochlear_v3.parquet")
labels = pd.read_csv(WS / "data_processed/labels_strict60_region5.csv")

CONFIGS = ['coch_low', 'coch_mid', 'coch_wide']
coch_cols = [c for c in df.columns if any(c.startswith(cfg+'_') for cfg in CONFIGS)]
env_cols = [c for c in coch_cols if 'ch_envelope' in c]
energy_cols = [c for c in df.columns if '_energy' in c and c not in coch_cols]
stat_cols = [c for c in df.columns if any(c.endswith(s) for s in ['_mean','_std','_skew','_kurt','_min','_max','_rms','_ptp'])]
vib_cols = energy_cols + stat_cols

print(f"Coch={len(coch_cols)} Env={len(env_cols)} Energy={len(energy_cols)} Stat={len(stat_cols)} Vib={len(vib_cols)}", flush=True)

# LOPO
df['_key'] = df['pass_id'] + '_' + df['center_pos'].round(1).astype(str)
pos_df = labels[labels['maintenance_type']=='tamping'].copy()
pos_df['_key'] = pos_df['pass_id'] + '_' + pos_df['center_pos'].round(1).astype(str)
pos_set = set(pos_df['_key']) & set(df['_key'])
neg_set = set(df['_key']) - pos_set
k2i = {k:i for i,k in enumerate(df['_key'].values)}
pos_idx = np.array([k2i[k] for k in pos_set], dtype=np.intp)
neg_idx = np.array([k2i[k] for k in neg_set], dtype=np.intp)
all_idx = np.concatenate([pos_idx, neg_idx])
y_all = np.array([1]*len(pos_idx) + [0]*len(neg_idx))
pass_arr = df['pass_id'].values[all_idx]
ppp = {p:int(y_all[pass_arr==p].sum()) for p in np.unique(pass_arr)}
fold_passes = sorted([p for p,c in ppp.items() if c>=5], key=lambda p:-ppp[p])[:N_FOLDS]

print(f"Pos={len(pos_idx)} Neg={len(neg_idx)} Folds={len(fold_passes)}", flush=True)

# ── Run ──
PAIRS = {'Env+Vib':(env_cols,vib_cols), 'Coch+Vib':(coch_cols,vib_cols), 'Env+Energy':(env_cols,energy_cols)}
MODELS = {'Concat': ConcatFusion, 'Gated': GatedFusion, 'CrossAttn': CrossAttnFusion}

all_results = {}
t_start = time.time()

for pair_name, (c_cols, v_cols) in PAIRS.items():
    print(f"\n[{pair_name}] c={len(c_cols)}d v={len(v_cols)}d", flush=True)
    all_results[pair_name] = {}

    Xc = PCA(n_components=min(PCA_DIM,len(c_cols)), random_state=42).fit_transform(
         StandardScaler().fit_transform(df[c_cols].values.astype(np.float32)[all_idx]))
    Xv = PCA(n_components=min(PCA_DIM,len(v_cols)), random_state=42).fit_transform(
         StandardScaler().fit_transform(df[v_cols].values.astype(np.float32)[all_idx]))
    print(f"  PCA: {Xc.shape[1]}d + {Xv.shape[1]}d", flush=True)

    for mn, MFn in MODELS.items():
        t0 = time.time()
        scores = []
        print(f"  {mn:>10s} fold ", end="", flush=True)

        for fi, tp in enumerate(fold_passes):
            te = pass_arr == tp; tr = ~te
            if te.sum() < 2 or y_all[tr].sum() < 1:
                continue

            ct = torch.FloatTensor(Xc[tr]); vt = torch.FloatTensor(Xv[tr]); yt = torch.FloatTensor(y_all[tr])
            ce = torch.FloatTensor(Xc[te]); ve = torch.FloatTensor(Xv[te]); ye = y_all[te]
            pw = (len(yt)-yt.sum().item())/max(yt.sum().item(),1)
            if fi == 0:
                print(f"", end="", flush=True)  # newline after "fold"

            model = MFn(Xc.shape[1], Xv.shape[1]).to(DEVICE)
            if fi == 0:
                npar = sum(p.numel() for p in model.parameters())
                print(f"    params={npar:,}", flush=True)

            # Train
            model.train()
            opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
            sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=PATIENCE//3, factor=0.5)
            crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pw]))
            loader = DataLoader(TensorDataset(ct, vt, yt), batch_size=min(BS, len(yt)), shuffle=True)
            best_loss, best_st, no_imp = float('inf'), None, 0

            for ep in range(N_EPOCHS):
                model.train(); el, nb = 0.0, 0
                for bc, bv, by in loader:
                    opt.zero_grad()
                    logits, _ = model(bc, bv)
                    loss = crit(logits.squeeze(), by)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    el += loss.item(); nb += 1
                al = el/max(nb,1); sch.step(al)
                if al < best_loss - 1e-6:
                    best_loss = al; best_st = {k:v.clone() for k,v in model.state_dict().items()}; no_imp = 0
                else:
                    no_imp += 1
                if no_imp >= PATIENCE:
                    break

            if best_st is not None:
                model.load_state_dict(best_st)

            # Predict
            model.eval()
            probs = []
            with torch.no_grad():
                for bc, bv in DataLoader(TensorDataset(ce, ve), batch_size=512, shuffle=False):
                    logits, _ = model(bc, bv)
                    probs.append(torch.sigmoid(logits.squeeze()).cpu().numpy())
            prob = np.concatenate(probs)
            pr = average_precision_score(ye, prob)
            roc = roc_auc_score(ye, prob) if len(np.unique(ye))>1 else np.nan
            scores.append({'pr':pr, 'roc':roc})
            print(f"{fi+1}/{len(fold_passes)}", end=" ", flush=True)
            del model

        elapsed = time.time() - t0
        prs = [s['pr'] for s in scores if not np.isnan(s['pr'])]
        rocs = [s['roc'] for s in scores if not np.isnan(s['roc'])]
        prm = np.mean(prs) if prs else np.nan; prs_std = np.std(prs) if prs else np.nan
        rocm = np.mean(rocs) if rocs else np.nan
        all_results[pair_name][mn] = {'pr_mean':float(prm), 'pr_std':float(prs_std),
                                       'roc_mean':float(rocm), 'time_s':float(elapsed), 'n_folds':len(prs)}
        print(f" PR={prm:.4f}±{prs_std:.4f} ROC={rocm:.4f} [{elapsed:.0f}s]", flush=True)

# ── Save ──
tt = time.time()-t_start
out = {'experiment':'cross_modal_fusion_cpu', 'config':f'folds={N_FOLDS} ep={N_EPOCHS} pca={PCA_DIM}d',
       'results':all_results, 'total_s':float(tt)}
(WS/"experiments/results").mkdir(exist_ok=True)
with open(WS/"experiments/results/fusion_local.json",'w') as f:
    json.dump(out, f, indent=2, default=str)
print(f"\nSaved: fusion_local.json ({tt/60:.1f}min)")

print("\n=== SUMMARY ===")
for pn in PAIRS:
    print(f"  {pn}:")
    for mn in MODELS:
        r = all_results[pn].get(mn,{})
        print(f"    {mn:>10s}: {r.get('pr_mean',np.nan):.4f}")
print("Done.", flush=True)
