"""
Fetch hero stats from OpenDota API and create hero_meta.csv
Contains: hero_name, primary_attr, attack_type, roles, complexity
"""
import urllib.request
import json
import csv
import time

print("Fetching hero data from OpenDota API...")

# Get heroes list
url = "https://api.opendota.com/api/heroes"
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
with urllib.request.urlopen(req, timeout=15) as r:
    heroes = json.loads(r.read())

print(f"Got {len(heroes)} heroes")

# Write CSV
rows = []
for h in heroes:
    name = h.get('name', '')  # e.g. npc_dota_hero_axe
    rows.append({
        'hero_name':    name,
        'localized_name': h.get('localized_name', ''),
        'primary_attr': h.get('primary_attr', ''),   # str, agi, int, all
        'attack_type':  h.get('attack_type', ''),    # Melee, Ranged
        'roles':        '|'.join(h.get('roles', [])),# Carry|Support|etc
        'legs':         h.get('legs', 0),
    })

with open('hero_meta.csv', 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print(f"Saved {len(rows)} heroes to hero_meta.csv")
print()

# Show sample
print("Sample heroes:")
for r in rows[:10]:
    print(f"  {r['localized_name']:20s} attr={r['primary_attr']} roles={r['roles']}")

# Manual late/early game scores based on roles
# Carry = late game, Support/Initiator = early game
print()
print("Adding game phase scores...")

late_game_roles  = {'Carry', 'Nuker'}
early_game_roles = {'Support', 'Disabler', 'Initiator', 'Jungler'}

with open('hero_meta.csv', 'r', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    rows2 = list(reader)

for r in rows2:
    role_set = set(r['roles'].split('|')) if r['roles'] else set()
    late_score  = len(role_set & late_game_roles)
    early_score = len(role_set & early_game_roles)
    r['late_game_score']  = late_score
    r['early_game_score'] = early_score
    r['is_carry']   = int('Carry'     in role_set)
    r['is_support'] = int('Support'   in role_set)
    r['is_initiator'] = int('Initiator' in role_set)
    r['is_jungler'] = int('Jungler'   in role_set)
    r['is_pusher']  = int('Pusher'    in role_set)
    r['is_nuker']   = int('Nuker'     in role_set)
    r['is_escape']  = int('Escape'    in role_set)
    r['is_durable'] = int('Durable'   in role_set)

fieldnames = list(rows2[0].keys())
with open('hero_meta.csv', 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows2)

print(f"hero_meta.csv updated with role scores")
print()
print("Late game heroes sample:")
late = sorted(rows2, key=lambda x: -int(x['late_game_score']))
for r in late[:5]:
    print(f"  {r['localized_name']:20s} late={r['late_game_score']} roles={r['roles']}")
print()
print("Early game heroes sample:")
early = sorted(rows2, key=lambda x: -int(x['early_game_score']))
for r in early[:5]:
    print(f"  {r['localized_name']:20s} early={r['early_game_score']} roles={r['roles']}")
