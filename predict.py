"""
predict.py - inference on a single replay file
Usage: python predict.py replays/match_12345678.dem
"""
import sys
import os
import pickle
import subprocess
import pandas as pd
import numpy as np
import torch
import torch.nn as nn

# ── CONFIG (must match train.py) ─────────────────────────────────────────────
MAX_GAME_TIME = 420
HIDDEN        = 128
LAYERS        = 1
DROPOUT       = 0.4
EMBED_DIM     = 8
JAR           = 'clarity/build/libs/clarity-4.0.1-all.jar'
PARSER_CLASS  = 'CombatLogDataset'
SNAP_INTERVAL = 30

num_cols = [
    'health_pct', 'mana_pct', 'level', 'kills', 'deaths', 'assists',
    'last_hits', 'denies', 'net_worth', 'total_earned_gold', 'xp',
    'gpm', 'xpm', 'hero_damage', 'tower_damage', 'healing_done',
    'roshans_killed', 'observer_wards', 'sentry_wards',
    'smokes_used', 'tp_used', 'buybacks'
]
stat_cols = (
    [f'rad_{c}'  for c in num_cols] +
    [f'dire_{c}' for c in num_cols] +
    [f'diff_{c}' for c in num_cols]
)
hero_cols = [f'rad_hero_{i}' for i in range(5)] + [f'dire_hero_{i}' for i in range(5)]

# ── MODEL ─────────────────────────────────────────────────────────────────────
class DotaLSTMWithHeroes(nn.Module):
    def __init__(self, stat_size, num_heroes, embed_dim, hidden, layers, dropout):
        super().__init__()
        self.hero_emb = nn.Embedding(num_heroes, embed_dim, padding_idx=0)
        hero_flat = 10 * embed_dim
        self.hero_proj = nn.Sequential(
            nn.Linear(hero_flat, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.lstm = nn.LSTM(stat_size, hidden, layers,
                            batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        combined = hidden + hidden // 2
        self.head = nn.Sequential(
            nn.Linear(combined, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 32),       nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(32, 1),        nn.Sigmoid()
        )

    def forward(self, x_stat, x_hero, lengths=None):
        h_emb = self.hero_emb(x_hero)
        h_flat = h_emb.view(h_emb.size(0), -1)
        hero_vec = self.hero_proj(h_flat)
        out, (h, _) = self.lstm(x_stat)
        if lengths is not None:
            idx = (torch.tensor(lengths) - 1).clamp(min=0).to(x_stat.device)
            batch_idx = torch.arange(x_stat.size(0), device=x_stat.device)
            stat_vec = out[batch_idx, idx]
        else:
            stat_vec = h[-1]
        stat_vec = self.dropout(stat_vec)
        combined = torch.cat([stat_vec, hero_vec], dim=1)
        return self.head(combined).squeeze(1)

def load_models():
    scaler   = pickle.load(open('scaler.pkl', 'rb'))
    hero2idx = pickle.load(open('hero2idx.pkl', 'rb'))
    NUM_HEROES = max(hero2idx.values()) + 2

    model = DotaLSTMWithHeroes(len(stat_cols), NUM_HEROES, EMBED_DIM, HIDDEN, LAYERS, DROPOUT)
    model.load_state_dict(torch.load('best_model.pth', map_location='cpu'))
    model.eval()

    xgb_model = None
    if os.path.exists('xgb_model.pkl'):
        xgb_model = pickle.load(open('xgb_model.pkl', 'rb'))

    return model, scaler, hero2idx, xgb_model

def parse_replay(dem_file):
    csv_path = dem_file.replace('.dem', '_dataset.csv')
    if os.path.exists(csv_path):
        print(f"Using existing CSV: {csv_path}")
    else:
        print(f"Parsing {dem_file}...")
        cmd = ['java', '-Xmx4g', '-cp', f'{JAR};.', PARSER_CLASS,
               dem_file, str(SNAP_INTERVAL)]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print("Parser error:", result.stderr)
            sys.exit(1)
        print("Parsing done.")
    return csv_path

def build_features(csv_path, hero2idx):
    df = pd.read_csv(csv_path)
    df = df[df['game_time'] <= MAX_GAME_TIME]

    if df.empty:
        print("ERROR: no data within time cap")
        sys.exit(1)

    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0)

    df['game_time'] = (df['game_time'] / 30).round() * 30

    # Stats
    rad_s  = df[df['team'] == 2].groupby('game_time')[num_cols].sum().reset_index()
    dire_s = df[df['team'] == 3].groupby('game_time')[num_cols].sum().reset_index()
    rad_s  = rad_s.rename(columns={c: f'rad_{c}'  for c in num_cols})
    dire_s = dire_s.rename(columns={c: f'dire_{c}' for c in num_cols})
    agg = rad_s.merge(dire_s, on='game_time')
    for c in num_cols:
        agg[f'diff_{c}'] = agg[f'rad_{c}'] - agg[f'dire_{c}']
    agg = agg.sort_values('game_time').reset_index(drop=True)

    # Heroes (from first snapshot)
    draft = df.groupby(['team', 'team_slot'])['hero_name'].first().reset_index()
    rad_draft  = draft[draft['team'] == 2].set_index('team_slot')['hero_name']
    dire_draft = draft[draft['team'] == 3].set_index('team_slot')['hero_name']

    hero_ids = []
    for i in range(5):
        h = rad_draft.get(i, '')
        hero_ids.append(hero2idx.get(h, 0))
    for i in range(5):
        h = dire_draft.get(i, '')
        hero_ids.append(hero2idx.get(h, 0))

    # Print draft
    print("\nDraft:")
    print("  Radiant:", [rad_draft.get(i, '?') for i in range(5)])
    print("  Dire:   ", [dire_draft.get(i, '?') for i in range(5)])

    return agg, np.array(hero_ids, dtype=np.int64)

def predict(dem_file):
    print(f"\n=== Predicting: {dem_file} ===")

    model, scaler, hero2idx, xgb_model = load_models()
    csv_path = parse_replay(dem_file)
    agg, hero_ids = build_features(csv_path, hero2idx)

    X_raw    = agg[stat_cols].values
    X_scaled = scaler.transform(X_raw)

    X_hero_t = torch.tensor(hero_ids, dtype=torch.long).unsqueeze(0)  # (1, 10)

    print(f"\n{'Time':>6} | {'Radiant Win%':>12} | {'Dire Win%':>10} | XGB Rad%")
    print("-" * 52)

    all_preds_lstm = []
    all_preds_xgb  = []

    for i in range(len(agg)):
        t = agg['game_time'].iloc[i]
        seq = torch.tensor(X_scaled[:i+1], dtype=torch.float32).unsqueeze(0)
        length = [i + 1]

        with torch.no_grad():
            prob_rad = model(seq, X_hero_t, length).item()

        all_preds_lstm.append(prob_rad)

        if xgb_model is not None:
            xgb_feat = np.concatenate([X_scaled[i], hero_ids]).reshape(1, -1)
            prob_xgb = xgb_model.predict_proba(xgb_feat)[0][1]
            all_preds_xgb.append(prob_xgb)
            xgb_str = f"{prob_xgb*100:>7.1f}%"
        else:
            all_preds_xgb.append(None)
            xgb_str = "    N/A"

        print(f"{int(t)//60:>3}:{int(t)%60:02d}  | "
              f"{prob_rad*100:>10.1f}%  | "
              f"{(1-prob_rad)*100:>8.1f}%  | {xgb_str}")

    final_lstm = all_preds_lstm[-1]
    final_xgb  = all_preds_xgb[-1]

    print("\n" + "=" * 52)
    print(f"LSTM    final: Radiant {final_lstm*100:.1f}% | Dire {(1-final_lstm)*100:.1f}%")
    if final_xgb:
        print(f"XGBoost final: Radiant {final_xgb*100:.1f}% | Dire {(1-final_xgb)*100:.1f}%")

    winner = "Radiant" if final_lstm > 0.5 else "Dire"
    print(f"\nLSTM prediction: >>> {winner} wins <<<")

    df = pd.read_csv(csv_path)
    if 'radiant_win' in df.columns:
        actual = df['radiant_win'].iloc[0]
        actual_str = "Radiant" if actual else "Dire"
        correct = (final_lstm > 0.5) == bool(actual)
        print(f"Actual result:   >>> {actual_str} wins <<<  "
              f"({'CORRECT' if correct else 'WRONG'})")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python predict.py <replay.dem>")
        sys.exit(1)
    predict(sys.argv[1])
