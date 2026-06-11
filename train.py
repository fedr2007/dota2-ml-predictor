import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit
import pickle
import warnings
warnings.filterwarnings('ignore')

# ── CONFIG ───────────────────────────────────────────────────────────────────
CSV_PATH      = 'replays/full_dataset.csv'
MAX_GAME_TIME = 600    # 10 min cap
MIN_MATCH_DUR = 900    # only matches lasting >15 min
BATCH_SIZE    = 64
EPOCHS        = 150
LR            = 5e-4
HIDDEN        = 128
LAYERS        = 1
DROPOUT       = 0.4
PATIENCE      = 25
EMBED_DIM     = 8      # hero embedding size
DEVICE        = torch.device('cpu')

num_cols = [
    'health_pct', 'mana_pct', 'level', 'kills', 'deaths', 'assists',
    'last_hits', 'denies', 'net_worth', 'total_earned_gold', 'xp',
    'gpm', 'xpm', 'hero_damage', 'tower_damage', 'healing_done',
    'roshans_killed', 'observer_wards', 'sentry_wards',
    'smokes_used', 'tp_used', 'buybacks',
    'reliable_gold', 'unreliable_gold', 'respawn_time'
]

# ── LOAD ──────────────────────────────────────────────────────────────────────
print("Loading data...")
df = pd.read_csv(CSV_PATH)
print(f"Rows: {len(df):,} | Matches: {df['match_id'].nunique():,}")

match_max = df.groupby('match_id')['game_time'].max()
long_matches = match_max[match_max > MIN_MATCH_DUR].index
df = df[df['match_id'].isin(long_matches)]
print(f"Matches with duration > {MIN_MATCH_DUR//60} min: {df['match_id'].nunique():,} "
      f"(dropped {len(match_max) - df['match_id'].nunique():,} short matches)")

df = df[df['game_time'] <= MAX_GAME_TIME]
print(f"Rows after filter (<={MAX_GAME_TIME//60} min): {len(df):,}")

# Round game_time
df['game_time'] = (df['game_time'] / 30).round() * 30

for c in num_cols:
    df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0)

# ── HERO VOCABULARY ───────────────────────────────────────────────────────────
all_heroes = sorted(df['hero_name'].dropna().unique())
hero2idx = {h: i+1 for i, h in enumerate(all_heroes)}  # 0 = unknown/padding
hero2idx[''] = 0
NUM_HEROES = len(hero2idx) + 1
print(f"Heroes in vocab: {len(all_heroes)} (+ 1 padding = {NUM_HEROES})")

with open('hero2idx.pkl', 'wb') as f:
    pickle.dump(hero2idx, f)
print("Hero vocab saved to hero2idx.pkl")

# ── AGGREGATE: stats per team ─────────────────────────────────────────────────
print("\nAggregating by team...")

# Numeric stats: sum per team per snapshot
rad_stats  = df[df['team'] == 2].groupby(['match_id', 'game_time'])[num_cols].sum().reset_index()
dire_stats = df[df['team'] == 3].groupby(['match_id', 'game_time'])[num_cols].sum().reset_index()

rad_stats  = rad_stats.rename(columns={c: f'rad_{c}'  for c in num_cols})
dire_stats = dire_stats.rename(columns={c: f'dire_{c}' for c in num_cols})

agg = rad_stats.merge(dire_stats, on=['match_id', 'game_time'])
for c in num_cols:
    agg[f'diff_{c}'] = agg[f'rad_{c}'] - agg[f'dire_{c}']

stat_cols = (
    [f'rad_{c}'  for c in num_cols] +
    [f'dire_{c}' for c in num_cols] +
    [f'diff_{c}' for c in num_cols]
)

# Hero draft: get hero lineup per match (constant across all snapshots)
# Take first snapshot per match to get the draft
draft = df.groupby(['match_id', 'team', 'team_slot'])['hero_name'].first().reset_index()

# Radiant heroes: slots 0-4 for team=2
rad_draft  = draft[draft['team'] == 2].pivot(index='match_id', columns='team_slot', values='hero_name')
dire_draft = draft[draft['team'] == 3].pivot(index='match_id', columns='team_slot', values='hero_name')

rad_draft.columns  = [f'rad_hero_{i}'  for i in rad_draft.columns]
dire_draft.columns = [f'dire_hero_{i}' for i in dire_draft.columns]

draft_df = rad_draft.join(dire_draft, how='inner').reset_index()
hero_cols = [f'rad_hero_{i}' for i in range(5)] + [f'dire_hero_{i}' for i in range(5)]

# Fill missing hero slots with empty string
for c in hero_cols:
    if c not in draft_df.columns:
        draft_df[c] = ''
    draft_df[c] = draft_df[c].fillna('')

# Map hero names to indices
for c in hero_cols:
    draft_df[c] = draft_df[c].map(lambda h: hero2idx.get(h, 0))

# Merge draft into agg
agg = agg.merge(draft_df[['match_id'] + hero_cols], on='match_id', how='left')

# ── HERO META FEATURES (roles, attr) ─────────────────────────────────────────
print("Loading hero meta...")
meta = pd.read_csv('hero_meta.csv')
meta_cols = ['is_carry','is_support','is_initiator','is_jungler',
             'is_pusher','is_nuker','is_escape','is_durable',
             'late_game_score','early_game_score']
# primary_attr as int
attr_map = {'agi': 0, 'str': 1, 'int': 2, 'all': 3}
meta['attr_int'] = meta['primary_attr'].map(attr_map).fillna(0).astype(int)
meta_cols_all = meta_cols + ['attr_int']
meta_dict = meta.set_index('hero_name')[meta_cols_all].to_dict('index')

# Build team-level role aggregations per match
# For each match: sum roles of 5 radiant heroes and 5 dire heroes
draft_names = df.groupby(['match_id', 'team', 'team_slot'])['hero_name'].first().reset_index()

role_rows = []
for mid, grp in draft_names.groupby('match_id'):
    row = {'match_id': mid}
    for team_val, prefix in [(2, 'rad'), (3, 'dire')]:
        tg = grp[grp['team'] == team_val]
        for mc in meta_cols_all:
            total = 0
            for _, r in tg.iterrows():
                hm = meta_dict.get(r['hero_name'], {})
                total += hm.get(mc, 0)
            row[f'{prefix}_{mc}'] = total
    role_rows.append(row)

role_df = pd.DataFrame(role_rows)

# diff columns
for mc in meta_cols_all:
    role_df[f'diff_{mc}'] = role_df[f'rad_{mc}'] - role_df[f'dire_{mc}']

role_feat_cols = (
    [f'rad_{c}'  for c in meta_cols_all] +
    [f'dire_{c}' for c in meta_cols_all] +
    [f'diff_{c}' for c in meta_cols_all]
)

# Merge into agg (role features are constant per match, broadcast to all timesteps)
agg = agg.merge(role_df[['match_id'] + role_feat_cols], on='match_id', how='left')
for c in role_feat_cols:
    agg[c] = agg[c].fillna(0)

# Add role features to stat_cols
stat_cols = stat_cols + role_feat_cols
print(f"Role features added: {len(role_feat_cols)} | Total stat features: {len(stat_cols)}")

# Labels
labels = df[['match_id', 'radiant_win']].drop_duplicates().set_index('match_id')['radiant_win']
agg['radiant_win'] = agg['match_id'].map(labels)
agg = agg.dropna(subset=['radiant_win'])
agg['radiant_win'] = agg['radiant_win'].astype(int)

print(f"Aggregated rows: {len(agg):,}")
print(f"Stat features: {len(stat_cols)} | Hero slots: {len(hero_cols)}")

# ── DATA AUGMENTATION: mirror matches (swap Radiant <-> Dire) ─────────────────
print("Augmenting data (mirroring Radiant<->Dire)...")
agg_mirror = agg.copy()
agg_mirror['match_id'] = agg_mirror['match_id'] + 9_000_000_000  # unique id

# Swap rad_* <-> dire_* stat columns
for c in num_cols:
    r = agg[f'rad_{c}'].values.copy()
    d = agg[f'dire_{c}'].values.copy()
    agg_mirror[f'rad_{c}']  = d
    agg_mirror[f'dire_{c}'] = r
    agg_mirror[f'diff_{c}'] = d - r

# Swap hero cols
for i in range(5):
    r = agg[f'rad_hero_{i}'].values.copy()
    d = agg[f'dire_hero_{i}'].values.copy()
    agg_mirror[f'rad_hero_{i}']  = d
    agg_mirror[f'dire_hero_{i}'] = r

# Flip label
agg_mirror['radiant_win'] = 1 - agg_mirror['radiant_win']

agg = pd.concat([agg, agg_mirror], ignore_index=True)
print(f"After augmentation: {agg['match_id'].nunique():,} matches, {len(agg):,} rows")

# ── SPLIT (before scaling) ────────────────────────────────────────────────────
match_ids_all = agg['match_id'].unique()
gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
idx = np.arange(len(match_ids_all))
train_m_idx, test_m_idx = next(gss.split(idx, groups=match_ids_all))
train_match_ids = set(match_ids_all[train_m_idx])
test_match_ids  = set(match_ids_all[test_m_idx])

agg_train = agg[agg['match_id'].isin(train_match_ids)].copy()
agg_test  = agg[agg['match_id'].isin(test_match_ids)].copy()

# ── SCALE stat features (fit only on train) ───────────────────────────────────
scaler = StandardScaler()
agg_train[stat_cols] = scaler.fit_transform(agg_train[stat_cols])
agg_test[stat_cols]  = scaler.transform(agg_test[stat_cols])
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("Scaler saved to scaler.pkl")

# ── BUILD SEQUENCES ───────────────────────────────────────────────────────────
print("Building sequences...")

def build_sequences(data, match_ids):
    seqs_stat, seqs_hero, tgts = [], [], []
    data = data.sort_values(['match_id', 'game_time'])
    for mid in match_ids:
        m = data[data['match_id'] == mid]
        if len(m) == 0:
            continue
        # stat sequence: (T, len(stat_cols))
        seq_s = m[stat_cols].values.astype(np.float32)
        # hero indices: constant across time, shape (10,)
        # take first row (draft doesn't change)
        hero_ids = m[hero_cols].iloc[0].values.astype(np.int64)
        label = int(m['radiant_win'].iloc[0])
        seqs_stat.append(seq_s)
        seqs_hero.append(hero_ids)
        tgts.append(label)
    return seqs_stat, seqs_hero, tgts

train_seqs_s, train_seqs_h, train_labs = build_sequences(agg_train, list(train_match_ids))
test_seqs_s,  test_seqs_h,  test_labs  = build_sequences(agg_test,  list(test_match_ids))

max_len  = max(max(len(s) for s in train_seqs_s), max(len(s) for s in test_seqs_s))
avg_len  = np.mean([len(s) for s in train_seqs_s])
print(f"Train: {len(train_seqs_s)} matches | Test: {len(test_seqs_s)} matches")
print(f"Avg sequence length: {avg_len:.1f} steps | Max: {max_len}")
print(f"Radiant win rate: {np.mean(train_labs):.1%}")

# ── DATASET ───────────────────────────────────────────────────────────────────
def pad_stat_sequences(seqs, max_len):
    F = seqs[0].shape[1]
    X = np.zeros((len(seqs), max_len, F), dtype=np.float32)
    lengths = []
    for i, s in enumerate(seqs):
        X[i, :len(s)] = s
        lengths.append(len(s))
    return X, lengths

class DotaDataset(Dataset):
    def __init__(self, seqs_s, seqs_h, labels, max_len):
        X, self.lengths = pad_stat_sequences(seqs_s, max_len)
        self.X_stat = torch.tensor(X)
        self.X_hero = torch.tensor(np.array(seqs_h), dtype=torch.long)  # (N, 10)
        self.y = torch.tensor(labels, dtype=torch.float32)
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        return self.X_stat[i], self.X_hero[i], self.y[i], self.lengths[i]

train_ds = DotaDataset(train_seqs_s, train_seqs_h, train_labs, max_len)
test_ds  = DotaDataset(test_seqs_s,  test_seqs_h,  test_labs,  max_len)
train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
test_dl  = DataLoader(test_ds,  batch_size=BATCH_SIZE)

print(f"Stat tensor: {train_ds.X_stat.shape} | Hero tensor: {train_ds.X_hero.shape}")

# ── MODEL ─────────────────────────────────────────────────────────────────────
class DotaLSTMWithHeroes(nn.Module):
    """
    Architecture:
      - Hero embeddings: 10 heroes x EMBED_DIM -> flatten -> linear -> hero_vec
      - LSTM on stat sequence -> last hidden state -> stat_vec
      - Concat [stat_vec, hero_vec] -> head -> win probability
    """
    def __init__(self, stat_size, num_heroes, embed_dim, hidden, layers, dropout):
        super().__init__()
        # Hero embedding: one embedding table for all heroes
        self.hero_emb = nn.Embedding(num_heroes, embed_dim, padding_idx=0)
        hero_flat = 10 * embed_dim
        self.hero_proj = nn.Sequential(
            nn.Linear(hero_flat, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        # LSTM for time-series stats
        self.lstm = nn.LSTM(stat_size, hidden, layers,
                            batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        # Combined head
        combined = hidden + hidden // 2
        self.head = nn.Sequential(
            nn.Linear(combined, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 32),       nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(32, 1),        nn.Sigmoid()
        )

    def forward(self, x_stat, x_hero, lengths=None):
        # Hero branch: (B, 10) -> (B, 10, E) -> (B, 10*E) -> (B, H//2)
        h_emb = self.hero_emb(x_hero)               # (B, 10, embed_dim)
        h_flat = h_emb.view(h_emb.size(0), -1)      # (B, 10*embed_dim)
        hero_vec = self.hero_proj(h_flat)             # (B, H//2)

        # LSTM branch: (B, T, F) -> last valid hidden -> (B, H)
        out, (h, _) = self.lstm(x_stat)
        if lengths is not None:
            idx = (torch.tensor(lengths) - 1).clamp(min=0).to(x_stat.device)
            batch_idx = torch.arange(x_stat.size(0), device=x_stat.device)
            stat_vec = out[batch_idx, idx]           # (B, H)
        else:
            stat_vec = h[-1]
        stat_vec = self.dropout(stat_vec)

        # Combine and predict
        combined = torch.cat([stat_vec, hero_vec], dim=1)  # (B, H + H//2)
        return self.head(combined).squeeze(1)

model = DotaLSTMWithHeroes(
    stat_size=len(stat_cols),
    num_heroes=NUM_HEROES,
    embed_dim=EMBED_DIM,
    hidden=HIDDEN,
    layers=LAYERS,
    dropout=DROPOUT
).to(DEVICE)

optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-3)
criterion = nn.BCELoss()
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='max', patience=10, factor=0.5)

n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\nDevice: {DEVICE} | Parameters: {n_params:,}")
print(f"LSTM: hidden={HIDDEN}, layers={LAYERS}, dropout={DROPOUT}")
print(f"Hero embedding: {NUM_HEROES} heroes x {EMBED_DIM} dims")
print(f"\nTraining for {EPOCHS} epochs...")
print(f"{'Epoch':>5} | {'Loss':>8} | {'Train Acc':>9} | {'Test Acc':>8}")
print("-" * 42)

# ── TRAINING ──────────────────────────────────────────────────────────────────
best_acc    = 0.0
best_epoch  = 0
patience_cnt = 0

def eval_acc(dl):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for X_s, X_h, y, lengths in dl:
            X_s, X_h, y = X_s.to(DEVICE), X_h.to(DEVICE), y.to(DEVICE)
            pred = model(X_s, X_h, lengths)
            correct += ((pred > 0.5) == y.bool()).sum().item()
            total += len(y)
    return correct / total

for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0
    for X_s, X_h, y, lengths in train_dl:
        X_s, X_h, y = X_s.to(DEVICE), X_h.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        pred = model(X_s, X_h, lengths)
        loss = criterion(pred, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()

    avg_loss   = total_loss / len(train_dl)
    train_acc  = eval_acc(train_dl)
    test_acc   = eval_acc(test_dl)
    scheduler.step(test_acc)

    marker = ''
    if test_acc > best_acc:
        best_acc   = test_acc
        best_epoch = epoch
        patience_cnt = 0
        torch.save(model.state_dict(), 'best_model.pth')
        marker = ' <-- best'
    else:
        patience_cnt += 1

    print(f"{epoch:>5} | {avg_loss:>8.4f} | {train_acc:>9.3f} | {test_acc:>8.3f}{marker}")

    if patience_cnt >= PATIENCE:
        print(f"Early stopping at epoch {epoch}")
        break

print(f"\nBest test accuracy: {best_acc:.1%} (epoch {best_epoch})")
print("Model saved to best_model.pth")
print("Scaler saved to scaler.pkl")
print("Hero vocab saved to hero2idx.pkl")

# ── XGBoost BASELINE ──────────────────────────────────────────────────────────
print("\n--- XGBoost baseline (last snapshot + hero one-hot) ---")
try:
    import xgboost as xgb
    from sklearn.metrics import accuracy_score

    # Last snapshot per match
    agg_last_train = agg_train.sort_values('game_time').groupby('match_id').last().reset_index()
    agg_last_test  = agg_test.sort_values('game_time').groupby('match_id').last().reset_index()

    # Features: stats + hero indices (XGBoost handles them as categorical integers)
    xgb_feat_cols = stat_cols + hero_cols
    X_tr = agg_last_train[xgb_feat_cols].values
    y_tr = agg_last_train['radiant_win'].values
    X_te = agg_last_test[xgb_feat_cols].values
    y_te = agg_last_test['radiant_win'].values

    clf = xgb.XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8,
                             eval_metric='logloss', random_state=42, device='cpu')
    clf.fit(X_tr, y_tr, eval_set=[(X_te, y_te)], verbose=False)
    xgb_acc = accuracy_score(y_te, clf.predict(X_te))
    print(f"XGBoost test accuracy (7-min snapshot + heroes): {xgb_acc:.1%}")
    pickle.dump(clf, open('xgb_model.pkl', 'wb'))
    print("XGBoost model saved to xgb_model.pkl")

    # Feature importance top-10
    import pandas as pd
    fi = pd.Series(clf.feature_importances_, index=xgb_feat_cols)
    print("\nTop-10 most important features:")
    print(fi.nlargest(10).to_string())

except ImportError:
    print("xgboost not installed. Run: pip install xgboost")

# ── NET WORTH BASELINE ────────────────────────────────────────────────────────
print("\nNet worth diff baseline by game time:")
df2 = pd.read_csv(CSV_PATH)
df2 = df2[df2['match_id'].isin(long_matches)]
df2['game_time'] = (df2['game_time'] / 30).round() * 30
rad2  = df2[df2['team'] == 2].groupby(['match_id', 'game_time'])['net_worth'].sum().reset_index()
dire2 = df2[df2['team'] == 3].groupby(['match_id', 'game_time'])['net_worth'].sum().reset_index()
nw = rad2.merge(dire2, on=['match_id', 'game_time'], suffixes=('_r', '_d'))
nw['pred']  = (nw['net_worth_r'] > nw['net_worth_d']).astype(int)
nw['label'] = nw['match_id'].map(labels).astype(int)
for t in [0, 300, 600]:
    snap = nw[nw['game_time'] <= t + 1]
    if len(snap) == 0:
        continue
    last = snap.sort_values('game_time').groupby('match_id').last()
    acc = (last['pred'] == last['label']).mean()
    print(f"  {t//60:>3} min: {acc:.1%}")
