"""
gsi_server.py - Dota 2 ML Predictor via GSI
Usage: python gsi_server.py
Dashboard: http://127.0.0.1:5000/status
Last match: http://127.0.0.1:5000/last
"""
from flask import Flask, request, jsonify
import numpy as np
import torch
import torch.nn as nn
import pickle
import os
import csv
from collections import defaultdict

# ── CONFIG ────────────────────────────────────────────────────────────────────
ANALYSIS_CAP  = 600    # 10 min
MAX_SEQ_STEPS = 50
SNAP_INTERVAL = 30
HIDDEN        = 128
LAYERS        = 1
DROPOUT       = 0.4
EMBED_DIM     = 8

num_cols = [
    'health_pct', 'mana_pct', 'level', 'kills', 'deaths', 'assists',
    'last_hits', 'denies', 'net_worth', 'total_earned_gold', 'xp',
    'gpm', 'xpm', 'hero_damage', 'tower_damage', 'healing_done',
    'roshans_killed', 'observer_wards', 'sentry_wards',
    'smokes_used', 'tp_used', 'buybacks',
    'reliable_gold', 'unreliable_gold', 'respawn_time'
]
STAT_SIZE = len(num_cols) * 3 + 11 * 3  # 75 + 33 = 108

# ── MODEL ─────────────────────────────────────────────────────────────────────
class DotaLSTMWithHeroes(nn.Module):
    def __init__(self, stat_size, num_heroes, embed_dim, hidden, layers, dropout):
        super().__init__()
        self.hero_emb  = nn.Embedding(num_heroes, embed_dim, padding_idx=0)
        self.hero_proj = nn.Sequential(
            nn.Linear(10 * embed_dim, hidden // 2), nn.ReLU(), nn.Dropout(dropout))
        self.lstm = nn.LSTM(stat_size, hidden, layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden + hidden // 2, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(32, 1), nn.Sigmoid())

    def forward(self, x_stat, x_hero, lengths=None):
        h_emb    = self.hero_emb(x_hero).view(x_hero.size(0), -1)
        hero_vec = self.hero_proj(h_emb)
        out, (h, _) = self.lstm(x_stat)
        if lengths is not None:
            idx      = (torch.tensor(lengths) - 1).clamp(min=0)
            stat_vec = out[torch.arange(x_stat.size(0)), idx]
        else:
            stat_vec = h[-1]
        return self.head(torch.cat([self.dropout(stat_vec), hero_vec], dim=1)).squeeze(1)

# ── LOAD MODELS ───────────────────────────────────────────────────────────────
print("Loading models...")
scaler   = pickle.load(open('scaler.pkl', 'rb'))
hero2idx = pickle.load(open('hero2idx.pkl', 'rb'))
NUM_HEROES = max(hero2idx.values()) + 2

meta_cols_all = ['is_carry','is_support','is_initiator','is_jungler',
                 'is_pusher','is_nuker','is_escape','is_durable',
                 'late_game_score','early_game_score','attr_int']
attr_map = {'agi': 0, 'str': 1, 'int': 2, 'all': 3}
hero_meta = {}
try:
    with open('hero_meta.csv', 'r', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            hero_meta[row['hero_name']] = {
                'is_carry':         int(row.get('is_carry', 0)),
                'is_support':       int(row.get('is_support', 0)),
                'is_initiator':     int(row.get('is_initiator', 0)),
                'is_jungler':       int(row.get('is_jungler', 0)),
                'is_pusher':        int(row.get('is_pusher', 0)),
                'is_nuker':         int(row.get('is_nuker', 0)),
                'is_escape':        int(row.get('is_escape', 0)),
                'is_durable':       int(row.get('is_durable', 0)),
                'late_game_score':  int(row.get('late_game_score', 0)),
                'early_game_score': int(row.get('early_game_score', 0)),
                'attr_int':         attr_map.get(row.get('primary_attr', ''), 0),
            }
    print(f"Hero meta loaded: {len(hero_meta)} heroes")
except FileNotFoundError:
    print("hero_meta.csv not found")

model = DotaLSTMWithHeroes(STAT_SIZE, NUM_HEROES, EMBED_DIM, HIDDEN, LAYERS, DROPOUT)
model.load_state_dict(torch.load('best_model.pth', map_location='cpu'))
model.eval()

xgb_model = None
if os.path.exists('xgb_model.pkl'):
    xgb_model = pickle.load(open('xgb_model.pkl', 'rb'))
print("Models loaded OK")

# ── GAME STATE ────────────────────────────────────────────────────────────────
class GameState:
    def __init__(self):
        self.last_completed = None
        self.reset()

    def reset(self):
        self.sequence     = []
        self.hero_ids     = None
        self.last_snap_t  = -SNAP_INTERVAL
        self.game_time    = 0
        self.active       = False
        self.history      = []
        self.rad_names    = ['?'] * 5
        self.dire_names   = ['?'] * 5
        self.rad_score    = 0
        self.dire_score   = 0
        self.roshan_state = 'alive'
        self._last_draft  = ''

    def save_completed(self, win_team):
        self.last_completed = {
            'history':    self.history.copy(),
            'rad_names':  self.rad_names.copy(),
            'dire_names': self.dire_names.copy(),
            'rad_score':  self.rad_score,
            'dire_score': self.dire_score,
            'game_time':  self.game_time,
            'win_team':   win_team,
            'final_prob': self.history[-1][1] if self.history else 0.5,
        }

    def is_in_game(self, data):
        return data.get('map', {}).get('game_state') in (
            'DOTA_GAMERULES_STATE_GAME_IN_PROGRESS',
            'DOTA_GAMERULES_STATE_PRE_GAME')

game = GameState()

# ── GSI HELPERS ───────────────────────────────────────────────────────────────
def pstat(data, slot, key):
    team = 'team2' if slot < 5 else 'team3'
    return float(data.get('player', {}).get(team, {}).get(f'player{slot}', {}).get(key, 0) or 0)

def hstat(data, slot, key):
    team = 'team2' if slot < 5 else 'team3'
    return float(data.get('hero', {}).get(team, {}).get(f'player{slot}', {}).get(key, 0) or 0)

def hero_name(data, slot):
    team = 'team2' if slot < 5 else 'team3'
    return data.get('hero', {}).get(team, {}).get(f'player{slot}', {}).get('name', '')

def short_hero(full_name):
    # Map internal names to display names
    name_fixes = {
        'rattletrap':          'Clockwerk',
        'shredder':            'Timbersaw',
        'necrolyte':           'Necrophos',
        'obsidian_destroyer':  'Outworld Destroyer',
        'skeleton_king':       'Wraith King',
        'doom_bringer':        'Doom',
        'furion':              "Nature's Prophet",
        'zuus':                'Zeus',
        'windrunner':          'Windranger',
        'magnataur':           'Magnus',
        'wisp':                'Io',
        'life_stealer':        'Lifestealer',
        'nevermore':           'Shadow Fiend',
        'vengefulspirit':      'Vengeful Spirit',
        'queenofpain':         'Queen of Pain',
        'abyssal_underlord':   'Underlord',
        'ancient_apparition':  'Ancient Apparition',
        'bounty_hunter':       'Bounty Hunter',
        'chaos_knight':        'Chaos Knight',
        'crystal_maiden':      'Crystal Maiden',
        'dark_seer':           'Dark Seer',
        'dark_willow':         'Dark Willow',
        'dragon_knight':       'Dragon Knight',
        'earth_spirit':        'Earth Spirit',
        'ember_spirit':        'Ember Spirit',
        'faceless_void':       'Faceless Void',
        'legion_commander':    'Legion Commander',
        'lone_druid':          'Lone Druid',
        'monkey_king':         'Monkey King',
        'naga_siren':          'Naga Siren',
        'night_stalker':       'Night Stalker',
        'nyx_assassin':        'Nyx Assassin',
        'ogre_magi':           'Ogre Magi',
        'phantom_assassin':    'Phantom Assassin',
        'phantom_lancer':      'Phantom Lancer',
        'sand_king':           'Sand King',
        'shadow_demon':        'Shadow Demon',
        'shadow_shaman':       'Shadow Shaman',
        'skywrath_mage':       'Skywrath Mage',
        'spirit_breaker':      'Spirit Breaker',
        'storm_spirit':        'Storm Spirit',
        'templar_assassin':    'Templar Assassin',
        'treant':              'Treant Protector',
        'troll_warlord':       'Troll Warlord',
        'void_spirit':         'Void Spirit',
        'witch_doctor':        'Witch Doctor',
        'winter_wyvern':       'Winter Wyvern',
        'arc_warden':          'Arc Warden',
        'death_prophet':       'Death Prophet',
        'keeper_of_the_light': 'Keeper of the Light',
        'primal_beast':        'Primal Beast',
    }
    if not full_name:
        return '?'
    short = full_name.replace('npc_dota_hero_', '')
    if short in name_fixes:
        return name_fixes[short]
    return short.replace('_', ' ').title()

def get_draft_ids(data):
    ids = [0] * 10
    draft = data.get('draft', {})
    for team_key, offset in [('team2', 0), ('team3', 5)]:
        td = draft.get(team_key, {})
        for i in range(5):
            short = td.get(f'pick{i}_class', '')
            if short:
                ids[offset + i] = hero2idx.get(f'npc_dota_hero_{short}', 0)
    if not any(ids):
        for slot in range(10):
            n = hero_name(data, slot)
            ids[slot] = hero2idx.get(n, 0)
    return np.array(ids, dtype=np.int64)

def get_role_features(rad_hero_names, dire_hero_names):
    row = []
    for names in [rad_hero_names, dire_hero_names]:
        for mc in meta_cols_all:
            row.append(sum(hero_meta.get(h, {}).get(mc, 0) for h in names))
    n = len(meta_cols_all)
    for i in range(n):
        row.append(row[i] - row[n + i])
    return np.array(row, dtype=np.float32)

def build_stat_vector(data):
    rv, dv = defaultdict(float), defaultdict(float)
    for slot in range(10):
        vals = rv if slot < 5 else dv
        mhp  = hstat(data, slot, 'max_health') or 1
        mmp  = hstat(data, slot, 'max_mana')   or 1
        vals['health_pct']        += hstat(data, slot, 'health') / mhp
        vals['mana_pct']          += hstat(data, slot, 'mana')   / mmp
        vals['level']             += hstat(data, slot, 'level')
        vals['kills']             += pstat(data, slot, 'kills')
        vals['deaths']            += pstat(data, slot, 'deaths')
        vals['assists']           += pstat(data, slot, 'assists')
        vals['last_hits']         += pstat(data, slot, 'last_hits')
        vals['denies']            += pstat(data, slot, 'denies')
        vals['net_worth']         += pstat(data, slot, 'net_worth')
        vals['total_earned_gold'] += pstat(data, slot, 'gold_reliable') + pstat(data, slot, 'gold_unreliable')
        vals['xp']                += hstat(data, slot, 'xp')
        vals['gpm']               += pstat(data, slot, 'gpm')
        vals['xpm']               += pstat(data, slot, 'xpm')
        vals['hero_damage']       += pstat(data, slot, 'hero_damage')
        vals['tower_damage']      += pstat(data, slot, 'tower_damage')
        vals['healing_done']      += pstat(data, slot, 'hero_healing')
        vals['roshans_killed']    += 0
        vals['observer_wards']    += pstat(data, slot, 'wards_placed')
        vals['sentry_wards']      += 0
        vals['smokes_used']       += 0
        vals['tp_used']           += 0
        vals['buybacks']          += float(pstat(data, slot, 'gold_spent_on_buybacks') > 0)
        vals['reliable_gold']     += pstat(data, slot, 'gold_reliable')
        vals['unreliable_gold']   += pstat(data, slot, 'gold_unreliable')
        vals['respawn_time']      += hstat(data, slot, 'respawn_seconds')

    stat_row = ([rv[c] for c in num_cols] +
                [dv[c] for c in num_cols] +
                [rv[c] - dv[c] for c in num_cols])
    rad_names_full  = [hero_name(data, i)   for i in range(5)]
    dire_names_full = [hero_name(data, i+5) for i in range(5)]
    role_row = get_role_features(rad_names_full, dire_names_full)
    return np.concatenate([stat_row, role_row]).astype(np.float32)

def predict_now():
    if not game.sequence or game.hero_ids is None:
        return None, None
    seq    = np.array(game.sequence[-MAX_SEQ_STEPS:], dtype=np.float32)
    X_t    = torch.tensor(seq).unsqueeze(0)
    X_hero = torch.tensor(game.hero_ids, dtype=torch.long).unsqueeze(0)
    with torch.no_grad():
        prob_rad = model(X_t, X_hero, [len(seq)]).item()
    prob_xgb = None
    if xgb_model is not None:
        xgb_feat = np.concatenate([seq[-1], game.hero_ids]).reshape(1, -1)
        prob_xgb = xgb_model.predict_proba(xgb_feat)[0][1]
    return prob_rad, prob_xgb

def hero_badge(name, color):
    return (f'<span style="background:{color}22;border:1px solid {color}55;'
            f'border-radius:4px;padding:2px 8px;margin:2px;'
            f'display:inline-block;font-size:0.85em">{name}</span>')

# ── FLASK ─────────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.url_map.strict_slashes = False  # /last и /last/ работают одинаково

@app.route('/gsi', methods=['POST'])
def gsi_endpoint():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({'status': 'no data'}), 200
    if data.get('auth', {}).get('token') != 'dota2ml_secret':
        return jsonify({'status': 'unauthorized'}), 403

    mp = data.get('map', {})
    gs = mp.get('game_state', 'N/A')
    if not hasattr(gsi_endpoint, '_last_gs') or gsi_endpoint._last_gs != gs:
        print(f"[GSI] game_state={gs} | clock_time={mp.get('clock_time','?')}")
        gsi_endpoint._last_gs = gs

    if not game.is_in_game(data):
        if game.active:
            win_team = mp.get('win_team', 'none')
            print(f"\n[GSI] Game ended. Winner: {win_team}. Saving state.")
            game.save_completed(win_team)
            game.reset()
        return jsonify({'status': 'not in game'}), 200

    game.active       = True
    game_time         = float(mp.get('clock_time', 0))
    game.game_time    = game_time
    game.roshan_state = mp.get('roshan_state', 'alive')
    game.rad_score    = sum(int(pstat(data, i, 'kills')) for i in range(5))
    game.dire_score   = sum(int(pstat(data, i, 'kills')) for i in range(5, 10))
    gsi_endpoint._last_data = data

    # Draft
    if game.hero_ids is None or not any(game.hero_ids[5:]):
        ids = get_draft_ids(data)
        game.hero_ids = ids
        draft = data.get('draft', {})
        rad_names, dire_names = [], []
        for i in range(5):
            short = draft.get('team2', {}).get(f'pick{i}_class', '')
            rad_names.append(short_hero(f'npc_dota_hero_{short}') if short else short_hero(hero_name(data, i)))
        for i in range(5):
            short = draft.get('team3', {}).get(f'pick{i}_class', '')
            dire_names.append(short_hero(f'npc_dota_hero_{short}') if short else short_hero(hero_name(data, i+5)))
        draft_str = str(rad_names + dire_names)
        if draft_str != game._last_draft:
            game._last_draft = draft_str
            game.rad_names   = rad_names
            game.dire_names  = dire_names
            print(f"\n[DRAFT] Radiant: {rad_names}")
            print(f"        Dire:    {dire_names}")

    # Snapshot
    if game_time - game.last_snap_t >= SNAP_INTERVAL and game_time >= 0:
        raw    = build_stat_vector(data)
        scaled = scaler.transform(raw.reshape(1, -1))[0]
        game.sequence.append(scaled)
        game.last_snap_t = game_time

        rad_prob, xgb_prob = predict_now()
        if rad_prob is not None:
            t_min = int(game_time) // 60
            t_sec = int(game_time) % 60
            game.history.append((game_time, rad_prob))
            bar  = 'R' * int(rad_prob * 30) + 'D' * (30 - int(rad_prob * 30))
            tag  = ' [PAST CAP]' if game_time > ANALYSIS_CAP else ''
            xstr = f"  XGB:{xgb_prob*100:.0f}%" if xgb_prob else ''
            print(f"[{t_min:02d}:{t_sec:02d}] [{bar}] Rad {rad_prob*100:.1f}% | Dire {(1-rad_prob)*100:.1f}%{xstr}{tag}")

    return jsonify({'status': 'ok', 'game_time': game_time}), 200

@app.route('/dump')
def dump():
    d = getattr(gsi_endpoint, '_last_data', None)
    if not d:
        return "No data yet", 200
    import json
    with open('gsi_dump.json', 'w') as f:
        json.dump(d, f, indent=2)
    return f"Saved at clock_time={d.get('map',{}).get('clock_time','?')}", 200

@app.route('/last')
def last_match():
    lc = game.last_completed
    if not lc:
        return """<!DOCTYPE html><html><head><title>Last Match</title></head>
        <body style="font-family:sans-serif;background:#0d1117;color:#c9d1d9;
                     display:flex;align-items:center;justify-content:center;
                     height:100vh;margin:0;flex-direction:column;gap:16px">
        <h2 style="color:#58a6ff">No completed match yet</h2>
        <p style="color:#8b949e">Play or watch a replay to see results here</p>
        <a href="/status" style="color:#58a6ff">← Live view</a>
        </body></html>""", 200

    hist_times = [h[0] for h in lc['history']]
    hist_probs = [h[1]*100 for h in lc['history']]
    final_prob = lc['final_prob']
    win_team   = lc['win_team']
    t_min = int(lc['game_time']) // 60
    t_sec = int(lc['game_time']) % 60

    pred_radiant   = final_prob > 0.5
    actual_radiant = win_team == 'radiant'
    correct = pred_radiant == actual_radiant if win_team != 'none' else None

    pred_color = '#3fb950' if pred_radiant else '#f85149'
    pred_str   = f"Radiant {final_prob*100:.1f}%" if pred_radiant else f"Dire {(1-final_prob)*100:.1f}%"

    if win_team == 'radiant':
        actual_str, actual_color = '🟢 Radiant won', '#3fb950'
    elif win_team == 'dire':
        actual_str, actual_color = '🔴 Dire won', '#f85149'
    else:
        actual_str, actual_color = '❓ Unknown', '#8b949e'

    correct_html = ''
    if correct is not None:
        icon = '✅ CORRECT' if correct else '❌ WRONG'
        correct_html = f'<div style="font-size:1.4em;margin-top:10px">{icon}</div>'

    rad_badges  = ''.join(hero_badge(h, '#3fb950') for h in lc['rad_names'])
    dire_badges = ''.join(hero_badge(h, '#f85149') for h in lc['dire_names'])

    return f"""<!DOCTYPE html>
<html>
<head><title>Last Match Result</title><meta charset="utf-8">
<style>
  *{{box-sizing:border-box;margin:0;padding:0}}
  body{{font-family:'Segoe UI',sans-serif;background:#0d1117;color:#c9d1d9;padding:24px}}
  h1{{color:#58a6ff;margin-bottom:4px}}
  .card{{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:16px;margin-bottom:16px}}
  a.back{{color:#58a6ff;text-decoration:none;font-size:0.9em;display:inline-block;margin-bottom:16px}}
  canvas{{width:100%;border-radius:6px;display:block}}
</style>
</head>
<body>
  <a href="/status" class="back">← Live view</a>
  <h1>🏁 Last Match Result</h1>
  <p style="color:#8b949e;margin-bottom:16px">Duration: {t_min:02d}:{t_sec:02d}</p>

  <div class="card">
    <div style="font-size:1.8em;font-weight:bold;color:{actual_color}">{actual_str}</div>
    <div style="font-size:1.3em;margin:8px 0">Score:
      <span style="color:#3fb950">{lc['rad_score']}</span> :
      <span style="color:#f85149">{lc['dire_score']}</span>
    </div>
    <hr style="border-color:#30363d;margin:12px 0">
    <div style="color:#8b949e;font-size:0.9em">Model prediction (at {ANALYSIS_CAP//60} min):</div>
    <div style="font-size:1.2em;color:{pred_color};font-weight:bold">{pred_str}</div>
    {correct_html}
  </div>

  <div class="card">
    <div style="color:#8b949e;font-size:0.85em;margin-bottom:8px">DRAFT</div>
    <div style="margin-bottom:8px">
      <div style="color:#8b949e;font-size:0.8em;margin-bottom:4px">🟢 Radiant</div>
      {rad_badges}
    </div>
    <div>
      <div style="color:#8b949e;font-size:0.8em;margin-bottom:4px">🔴 Dire</div>
      {dire_badges}
    </div>
  </div>

  <div class="card">
    <div style="color:#8b949e;font-size:0.85em;margin-bottom:8px">WIN PROBABILITY HISTORY</div>
    <canvas id="chart" height="160"></canvas>
  </div>

  <script>
  const times={hist_times}, probs={hist_probs};
  const canvas=document.getElementById('chart');
  const W=canvas.parentElement.clientWidth-32;
  canvas.width=W; canvas.height=160;
  const ctx=canvas.getContext('2d'), H=canvas.height;
  ctx.fillStyle='#0d1117'; ctx.fillRect(0,0,W,H);
  ctx.strokeStyle='#30363d'; ctx.lineWidth=1;
  ctx.beginPath(); ctx.moveTo(0,H/2); ctx.lineTo(W,H/2); ctx.stroke();
  if(probs.length>1){{
    const maxT=Math.max(...times,{ANALYSIS_CAP});
    ctx.beginPath();
    probs.forEach((p,i)=>{{const x=(times[i]/maxT)*W,y=H-(p/100)*H;i===0?ctx.moveTo(x,y):ctx.lineTo(x,y);}});
    ctx.lineTo((times[times.length-1]/maxT)*W,H/2);
    ctx.lineTo((times[0]/maxT)*W,H/2);
    ctx.closePath();
    const g=ctx.createLinearGradient(0,0,0,H);
    g.addColorStop(0,'#3fb95044');g.addColorStop(0.5,'transparent');g.addColorStop(1,'#f8514944');
    ctx.fillStyle=g; ctx.fill();
    ctx.beginPath();
    probs.forEach((p,i)=>{{const x=(times[i]/maxT)*W,y=H-(p/100)*H;i===0?ctx.moveTo(x,y):ctx.lineTo(x,y);}});
    ctx.strokeStyle=probs[probs.length-1]>50?'#3fb950':'#f85149';
    ctx.lineWidth=2.5; ctx.stroke();
    const lx=(times[times.length-1]/maxT)*W, ly=H-(probs[probs.length-1]/100)*H;
    ctx.beginPath(); ctx.arc(lx,ly,5,0,Math.PI*2);
    ctx.fillStyle=probs[probs.length-1]>50?'#3fb950':'#f85149'; ctx.fill();
  }}
  ctx.fillStyle='#8b949e'; ctx.font='10px monospace';
  ctx.fillText('100% Rad',4,12); ctx.fillText('50%',4,H/2-3); ctx.fillText('100% Dire',4,H-4);
  </script>
</body></html>""", 200

@app.route('/status')
def status():
    rad_prob, xgb_prob = predict_now()

    if rad_prob is None:
        return """<!DOCTYPE html><html><head><title>Dota 2 ML</title></head>
        <body style="font-family:sans-serif;background:#0d1117;color:#c9d1d9;
                     display:flex;align-items:center;justify-content:center;
                     height:100vh;margin:0;flex-direction:column;gap:12px">
        <h1 style="color:#58a6ff">Dota 2 ML Predictor</h1>
        <p style="color:#8b949e;font-size:1.1em">Waiting for game data...</p>
        <p style="color:#8b949e">Open a replay or start a match in Dota 2</p>
        <a href="/last" style="color:#58a6ff;font-size:0.9em">Last match result →</a>
        <script>setTimeout(()=>location.reload(),3000)</script>
        </body></html>""", 200

    dire_prob  = 1 - rad_prob
    t_min      = int(game.game_time) // 60
    t_sec      = int(game.game_time) % 60
    past_cap   = game.game_time > ANALYSIS_CAP
    winner     = "RADIANT" if rad_prob > 0.5 else "DIRE"
    win_color  = "#3fb950" if rad_prob > 0.5 else "#f85149"
    rad_pct    = f"{rad_prob*100:.1f}"
    dire_pct   = f"{dire_prob*100:.1f}"
    reload_ms  = 30000 if past_cap else 5000

    rad_badges_html  = ''.join(hero_badge(h, '#3fb950') for h in game.rad_names)
    dire_badges_html = ''.join(hero_badge(h, '#f85149') for h in game.dire_names)

    xgb_html = ''
    if xgb_prob:
        xc = "#3fb950" if xgb_prob > 0.5 else "#f85149"
        xw = "Radiant" if xgb_prob > 0.5 else "Dire"
        xgb_html = f'<div style="color:#8b949e;font-size:0.9em;margin-top:6px">XGBoost: <span style="color:{xc}">{xw} {xgb_prob*100:.1f}%</span></div>'

    cap_html = ''
    if past_cap:
        cap_html = f'<div style="color:#d29922;font-size:0.8em;margin-top:4px">⚠ Past training cap ({ANALYSIS_CAP//60} min) — extrapolating</div>'

    sc_r = "#3fb950" if game.rad_score >= game.dire_score else "#8b949e"
    sc_d = "#f85149" if game.dire_score > game.rad_score  else "#8b949e"

    hist_times = [h[0] for h in game.history]
    hist_probs = [h[1]*100 for h in game.history]

    return f"""<!DOCTYPE html>
<html>
<head>
  <title>Dota 2 ML Predictor</title>
  <meta charset="utf-8">
  <style>
    *{{box-sizing:border-box;margin:0;padding:0}}
    body{{font-family:'Segoe UI',sans-serif;background:#0d1117;color:#c9d1d9;padding:24px}}
    h1{{color:#58a6ff;font-size:1.4em;margin-bottom:4px}}
    .sub{{color:#8b949e;font-size:0.9em;margin-bottom:20px}}
    .card{{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:16px;margin-bottom:16px}}
    .winner{{font-size:2.2em;font-weight:bold;color:{win_color};margin:8px 0}}
    .bar-wrap{{background:#f85149;border-radius:6px;height:36px;overflow:hidden;margin:12px 0;
               display:flex;align-items:center;position:relative}}
    .bar-rad{{height:100%;width:{rad_pct}%;background:#3fb950;display:flex;align-items:center;
              justify-content:center;font-weight:bold;color:white;font-size:1em;flex-shrink:0}}
    .bar-dire{{flex:1;display:flex;align-items:center;justify-content:center;
               font-weight:bold;color:white;font-size:1em}}
    .teams{{display:flex;justify-content:space-between;font-size:1.1em;margin:4px 0}}
    .rad{{color:#3fb950;font-weight:bold}} .dire{{color:#f85149;font-weight:bold}}
    canvas{{width:100%;border-radius:6px;display:block}}
  </style>
</head>
<body>
  <h1>🎮 Dota 2 ML Predictor</h1>
  <div class="sub">Live win probability &nbsp;|&nbsp;
    <a href="/last" style="color:#58a6ff;font-size:0.85em">Last match →</a>
  </div>

  <div class="card">
    <div style="display:flex;justify-content:space-between;align-items:center">
      <div>
        <div style="color:#8b949e;font-size:0.9em">Game time: {t_min:02d}:{t_sec:02d}</div>
        {cap_html}
      </div>
      <div style="font-size:2em;font-weight:bold">
        <span style="color:{sc_r}">{game.rad_score}</span>
        <span style="color:#8b949e;font-size:0.6em"> : </span>
        <span style="color:{sc_d}">{game.dire_score}</span>
      </div>
      <div style="color:#8b949e;font-size:0.85em;text-align:right">
        Roshan: {game.roshan_state.replace('_',' ')}
      </div>
    </div>
  </div>

  <div class="card">
    <div class="winner">{winner} leading</div>
    <div class="bar-wrap">
      <div class="bar-rad">{rad_pct}%</div>
      <div class="bar-dire">{dire_pct}%</div>
    </div>
    <div class="teams">
      <span class="rad">🟢 Radiant {rad_pct}%</span>
      <span class="dire">Dire {dire_pct}% 🔴</span>
    </div>
    {xgb_html}
  </div>

  <div class="card">
    <div style="color:#8b949e;font-size:0.85em;margin-bottom:8px">DRAFT</div>
    <div style="margin-bottom:8px">
      <div style="color:#8b949e;font-size:0.8em;margin-bottom:4px">🟢 Radiant</div>
      {rad_badges_html}
    </div>
    <div>
      <div style="color:#8b949e;font-size:0.8em;margin-bottom:4px">🔴 Dire</div>
      {dire_badges_html}
    </div>
  </div>

  <div class="card">
    <div style="color:#8b949e;font-size:0.85em;margin-bottom:8px">WIN PROBABILITY HISTORY</div>
    <canvas id="chart" height="160"></canvas>
  </div>

  <script>
  const times={hist_times}, probs={hist_probs}, capT={ANALYSIS_CAP};
  const canvas=document.getElementById('chart');
  const W=canvas.parentElement.clientWidth-32;
  canvas.width=W; canvas.height=160;
  const ctx=canvas.getContext('2d'), H=canvas.height;
  ctx.fillStyle='#0d1117'; ctx.fillRect(0,0,W,H);
  if(capT>0&&times.length>0){{
    const maxT=Math.max(...times,capT);
    const cx=(capT/maxT)*W;
    ctx.strokeStyle='#d29922'; ctx.setLineDash([4,4]); ctx.lineWidth=1;
    ctx.beginPath(); ctx.moveTo(cx,0); ctx.lineTo(cx,H); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle='#d29922'; ctx.font='10px monospace';
    ctx.fillText(Math.round(capT/60)+'min cap',cx+3,12);
  }}
  ctx.strokeStyle='#30363d'; ctx.lineWidth=1;
  ctx.beginPath(); ctx.moveTo(0,H/2); ctx.lineTo(W,H/2); ctx.stroke();
  if(probs.length>1){{
    const maxT=Math.max(...times,capT);
    ctx.beginPath();
    probs.forEach((p,i)=>{{const x=(times[i]/maxT)*W,y=H-(p/100)*H;i===0?ctx.moveTo(x,y):ctx.lineTo(x,y);}});
    ctx.lineTo((times[times.length-1]/maxT)*W,H/2);
    ctx.lineTo((times[0]/maxT)*W,H/2);
    ctx.closePath();
    const g=ctx.createLinearGradient(0,0,0,H);
    g.addColorStop(0,'#3fb95044');g.addColorStop(0.5,'transparent');g.addColorStop(1,'#f8514944');
    ctx.fillStyle=g; ctx.fill();
    ctx.beginPath();
    probs.forEach((p,i)=>{{const x=(times[i]/maxT)*W,y=H-(p/100)*H;i===0?ctx.moveTo(x,y):ctx.lineTo(x,y);}});
    ctx.strokeStyle=probs[probs.length-1]>50?'#3fb950':'#f85149';
    ctx.lineWidth=2.5; ctx.stroke();
    const lx=(times[times.length-1]/maxT)*W,ly=H-(probs[probs.length-1]/100)*H;
    ctx.beginPath(); ctx.arc(lx,ly,5,0,Math.PI*2);
    ctx.fillStyle=probs[probs.length-1]>50?'#3fb950':'#f85149'; ctx.fill();
  }}
  ctx.fillStyle='#8b949e'; ctx.font='10px monospace';
  ctx.fillText('100% Rad',4,12); ctx.fillText('50%',4,H/2-3); ctx.fillText('100% Dire',4,H-4);
  setTimeout(()=>location.reload(),{reload_ms});
  </script>
</body></html>""", 200

if __name__ == '__main__':
    print("=" * 52)
    print("  Dota 2 ML Predictor - GSI Server")
    print("=" * 52)
    print(f"  Dashboard:  http://127.0.0.1:5000/status")
    print(f"  Last match: http://127.0.0.1:5000/last")
    print(f"  Dump:       http://127.0.0.1:5000/dump")
    print(f"  Cap: {ANALYSIS_CAP//60}min | Interval: {SNAP_INTERVAL}s")
    print("=" * 52)
    app.run(host='127.0.0.1', port=5000, debug=False)
