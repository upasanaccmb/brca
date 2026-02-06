import os
import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
import time
from tqdm import tqdm

# 

# ==========================================
# 1. MODEL (GATED ATTENTION)
# ==========================================
class GatedAttention(nn.Module):
    def __init__(self, L=1024, D=256, K=1):
        super(GatedAttention, self).__init__()
        self.attention_V = nn.Sequential(nn.Linear(L, D), nn.Tanh())
        self.attention_U = nn.Sequential(nn.Linear(L, D), nn.Sigmoid())
        self.attention_weights = nn.Linear(D, K)

    def forward(self, x):
        a_v = self.attention_V(x)
        a_u = self.attention_U(x)
        a = self.attention_weights(a_v * a_u) 
        return a

class CLAMRegression(nn.Module):
    def __init__(self, embed_dim=1024, hidden_dim=256):
        super().__init__()
        self.attention_net = GatedAttention(L=embed_dim, D=hidden_dim)
        self.classifier = nn.Linear(embed_dim, 1)

    def forward(self, x):
        a = self.attention_net(x) 
        A = torch.softmax(a, dim=0)
        M = torch.sum(A * x, dim=0, keepdim=True) 
        logits = self.classifier(M)
        return logits, A

# ==========================================
# 2. DATASET (WITH DEBUG PRINTS)
# ==========================================
class CLAMDataset(Dataset):
    def __init__(self, csv_path, data_dir, target_col, remove_svs=False):
        self.data_dir = data_dir
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"❌ CSV file not found at: {csv_path}")
            
        df = pd.read_csv(csv_path)
        print(f"📊 Total rows in CSV: {len(df)}")
        
        if remove_svs:
            df['slide_id'] = df['slide_id'].apply(lambda x: str(x).replace('.svs', ''))
            
        df = df.rename(columns={target_col: 'target'})
        self.slide_data = df.dropna(subset=['target']).reset_index(drop=True)
        print(f"✅ Slides with valid '{target_col}' values: {len(self.slide_data)}")
        
        if len(self.slide_data) == 0:
            print(f"❌ ERROR: No data found for target '{target_col}'. Check your CSV column names.")

    def __len__(self): return len(self.slide_data)
    
    def __getitem__(self, idx):
        row = self.slide_data.iloc[idx]
        slide_id = str(row['slide_id'])
        path = os.path.join(self.data_dir, f"{slide_id}.pt")
        
        if not os.path.exists(path):
            path = os.path.join(self.data_dir, 'pt_files', f"{slide_id}.pt")
        
        if not os.path.exists(path):
            # Instead of crashing, we print the missing path once
            raise FileNotFoundError(f"❌ Missing .pt file for slide {slide_id} at {path}")

        return torch.load(path, weights_only=True), torch.tensor(float(row['target'])), slide_id

def mil_collate(batch):
    f, t, s = zip(*batch)
    return f[0], t[0], s[0]

# ==========================================
# 3. TRAINING ENGINE
# ==========================================
def run_training_fold(fold, model, loaders, optimizer, criterion, epochs, device, fold_dir):
    best_val_mae = np.inf
    best_metrics = {}
    best_df = None

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        
        # ADDING PROGRESS BAR
        pbar = tqdm(loaders['train'], desc=f"Fold {fold} | Epoch {epoch+1}", unit="slide", leave=False)
        
        for features, target, _ in pbar:
            optimizer.zero_grad()
            logits, _ = model(features.to(device))
            loss = criterion(logits.squeeze(), target.to(device).squeeze())
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        model.eval()
        preds, truths, s_ids = [], [], []
        with torch.no_grad():
            for feat, targ, sid in loaders['val']:
                logits, _ = model(feat.to(device))
                preds.append(logits.cpu().item())
                truths.append(targ.item())
                s_ids.append(sid)
        
        m_mae = mean_absolute_error(truths, preds)
        
        if m_mae < best_val_mae:
            best_val_mae = m_mae
            best_metrics = {
                "r2": r2_score(truths, preds), 
                "mae": m_mae, 
                "rmse": np.sqrt(mean_squared_error(truths, preds)), 
                "spearman": spearmanr(truths, preds)[0]
            }
            best_df = pd.DataFrame({'slide_id': s_ids, 'target': truths, 'pred': preds, 'fold': fold})
            torch.save(model.state_dict(), os.path.join(fold_dir, f"s_{fold}_checkpoint.pth"))

    return best_df, best_metrics

# ==========================================
# 4. MAIN
# ==========================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_path", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--out", default="./results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--remove_svs", action="store_true")
    args = parser.parse_args()

    print(f"🚀 Initializing Run for: {args.target}")

    # Initialize Dataset first to check if paths are valid
    dataset = CLAMDataset(args.csv_path, args.data_dir, args.target, args.remove_svs)

    # CREATE OUTPUT DIR
    run_name = f"{args.target}_{time.strftime('%Y%m%d-%H%M%S')}"
    main_dir = os.path.abspath(os.path.join(args.out, run_name))
    os.makedirs(main_dir, exist_ok=True)
    print(f"📂 Results will be saved to: {main_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"💻 Using device: {device}")

    kf = KFold(n_splits=5, shuffle=True, random_state=args.seed)
    indices = np.arange(len(dataset))
    
    all_fold_results = []
    summary_list = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(indices)):
        print(f"\n--- FOLD {fold+1} / 5 ---")
        
        loaders = {
            'train': DataLoader(Subset(dataset, train_idx), batch_size=1, shuffle=True, collate_fn=mil_collate),
            'val': DataLoader(Subset(dataset, val_idx), batch_size=1, shuffle=False, collate_fn=mil_collate)
        }

        model = CLAMRegression().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=2e-4, weight_decay=1e-5)
        
        fold_df, metrics = run_training_fold(fold+1, model, loaders, optimizer, nn.HuberLoss(), args.epochs, device, main_dir)
        
        all_fold_results.append(fold_df)
        summary_list.append(metrics)
        print(f"✅ Fold {fold+1} Finish | R2: {metrics['r2']:.4f} | Spearman: {metrics['spearman']:.4f}")

    # SAVE FINAL SUMMARIES
    pd.concat(all_fold_results).to_csv(os.path.join(main_dir, "predictions_all_folds.csv"), index=False)
    summary_df = pd.DataFrame(summary_list)
    summary_df.loc['Mean'] = summary_df.mean()
    summary_df.to_csv(os.path.join(main_dir, "summary_metrics.csv"))

    print(f"\n✨ ALL DONE! Summary CSV: {os.path.join(main_dir, 'summary_metrics.csv')}")
