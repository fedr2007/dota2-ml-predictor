import skadistats.clarity.Clarity;
import skadistats.clarity.model.CombatLogEntry;
import skadistats.clarity.model.Entity;
import skadistats.clarity.model.FieldPath;
import skadistats.clarity.processor.entities.Entities;
import skadistats.clarity.processor.entities.OnEntityCreated;
import skadistats.clarity.processor.entities.OnEntityUpdated;
import skadistats.clarity.processor.entities.UsesEntities;
import skadistats.clarity.processor.gameevents.OnCombatLogEntry;
import skadistats.clarity.processor.runner.Context;
import skadistats.clarity.processor.runner.SimpleRunner;
import skadistats.clarity.source.MappedFileSource;
import skadistats.clarity.wire.dota.common.proto.DOTACombatLog.DOTA_COMBATLOG_TYPES;
import skadistats.clarity.wire.shared.demo.proto.Demo.CDemoFileInfo;

import java.io.*;
import java.util.*;

// javac -cp "clarity/build/libs/clarity-4.0.1-all.jar" CombatLogDataset.java
// java -Xmx4g -cp "clarity/build/libs/clarity-4.0.1-all.jar;." CombatLogDataset replays/match.dem output.csv 30

@UsesEntities
public class CombatLogDataset {

    private float  snapshotInterval = 30.0f;
    private String matchId          = "unknown";
    private int    winner           = 0; // 2=Radiant, 3=Dire, 0=unknown
    private static final float TICKRATE = 30.0f;

    private float gameStartTick = -1;

    // ----------------------------------------------------------------
    // Combat log accumulators
    // ----------------------------------------------------------------

    private final Map<String, HeroAccum> accum = new HashMap<>();
    private HeroAccum getAccum(String h) { return accum.computeIfAbsent(h, k -> new HeroAccum()); }

    static class HeroAccum {
        int heroDamage, towerDamage, healingDone;
        int roshansKilled, courierKills;
        int observerWards, sentryWards, smokesUsed, tpUsed, buybacks;
    }

    @OnCombatLogEntry
    public void onCombatLogEntry(CombatLogEntry cle) {
        try {
            String atk = cle.getAttackerName();
            String tgt = cle.getTargetName();
            String inf = cle.getInflictorName();
            switch (cle.getType()) {
                case DOTA_COMBATLOG_DAMAGE:
                    if (isHero(atk)) {
                        int d = cle.getValue();
                        if (isHero(tgt))     getAccum(atk).heroDamage  += d;
                        if (isBuilding(tgt)) getAccum(atk).towerDamage += d;
                    }
                    break;
                case DOTA_COMBATLOG_HEAL:
                    if (isHero(atk) && isHero(tgt)) getAccum(atk).healingDone += cle.getValue();
                    break;
                case DOTA_COMBATLOG_DEATH:
                    if (isHero(atk) && tgt != null) {
                        if (tgt.contains("roshan"))  getAccum(atk).roshansKilled++;
                        if (tgt.contains("courier")) getAccum(atk).courierKills++;
                    }
                    break;
                case DOTA_COMBATLOG_GOLD:
                    if (tgt != null && cle.getValue() < 0 && cle.getGoldReason() == 6)
                        getAccum(tgt).buybacks++;
                    break;
                case DOTA_COMBATLOG_ITEM:
                case DOTA_COMBATLOG_ABILITY:
                    if (isHero(atk) && inf != null) {
                        if (inf.equals("item_ward_observer"))        getAccum(atk).observerWards++;
                        else if (inf.equals("item_ward_sentry"))     getAccum(atk).sentryWards++;
                        else if (inf.equals("item_smoke_of_deceit")) getAccum(atk).smokesUsed++;
                        else if (inf.startsWith("item_travel_boots")
                              || inf.equals("item_tpscroll"))        getAccum(atk).tpUsed++;
                    }
                    break;
                default: break;
            }
        } catch (Exception ignored) {}
    }

    // ----------------------------------------------------------------
    // Entity caches
    // ----------------------------------------------------------------

    private Entity playerResource = null;
    private Entity dataRadiant    = null;
    private Entity dataDire       = null;
    // hero handle -> entity  (populated as heroes are seen)
    private final Map<Integer, Entity> heroByHandle = new HashMap<>();
    // item handle -> name
    private final Map<Integer, String>  itemName    = new HashMap<>();
    private final Map<Integer, Integer> itemCharges = new HashMap<>();

    @OnEntityCreated
    public void onCreated(Entity e) { cache(e); }

    @OnEntityUpdated
    public void onUpdated(Entity e, FieldPath[] fps, int n) { cache(e); }

    private void cache(Entity e) {
        String name = e.getDtClass().getDtName();
        if (name.equals("CDOTAGamerulesProxy"))  calibrateTick(e);
        if (name.equals("CDOTA_PlayerResource")) playerResource = e;
        if (name.equals("CDOTA_DataRadiant"))    dataRadiant    = e;
        if (name.equals("CDOTA_DataDire"))       dataDire       = e;
        if (name.startsWith("CDOTA_Unit_Hero_")) heroByHandle.put(e.getHandle(), e);
        if (name.startsWith("CDOTA_Item_")) {
            itemName.put(e.getHandle(), name);
            itemCharges.put(e.getHandle(), getIntSafe(e, "m_iCurrentCharges", 0));
        }
    }

    private void calibrateTick(Entity gr) {
        if (gameStartTick >= 0) return;
        float start = getFloatSafe(gr, "m_pGameRules.m_flGameStartTime", -1f);
        float pre   = getFloatSafe(gr, "m_pGameRules.m_flPreGameStartTime", -1f);
        if (start > 0 && pre > 0) gameStartTick = start * TICKRATE;
    }

    // ----------------------------------------------------------------
    // Snapshot trigger
    // ----------------------------------------------------------------

    private float lastSnapshotTime = Float.NEGATIVE_INFINITY;
    private int   currentTick      = 0;
    private final List<String> rows = new ArrayList<>();

    @OnEntityUpdated(classPattern = "CDOTAGamerulesProxy")
    public void onGameRules(Entity e, FieldPath[] fps, int n) {
        currentTick++;
        if (gameStartTick < 0 || playerResource == null) return;
        float gameTime = (currentTick - gameStartTick) / TICKRATE;
        if (gameTime < 0f) return;
        if (gameTime - lastSnapshotTime < snapshotInterval) return;
        lastSnapshotTime = gameTime;
        takeSnapshot(gameTime, currentTick);
    }

    // ----------------------------------------------------------------
    // Snapshot
    // ----------------------------------------------------------------

    private void takeSnapshot(float gameTime, int tick) {
        Entity pr = playerResource;
        if (pr == null) return;
        for (int slot = 0; slot < 10; slot++) {
            try {
                String row = buildRow(pr, slot, gameTime, tick);
                if (row != null) rows.add(row);
            } catch (Exception ignored) {}
        }
    }

    private String buildRow(Entity pr, int slot, float gameTime, int tick) {
        // Team
        int team = getIntSafe(pr, f("m_vecPlayerData.%04d.m_iPlayerTeam", slot), 0);
        if (team != 2 && team != 3) return null;

        int teamSlot = getIntSafe(pr, f("m_vecPlayerTeamData.%04d.m_iTeamSlot", slot), slot < 5 ? slot : slot - 5);

        // Hero via m_hSelectedHero handle
        int heroHandle  = getIntSafe(pr, f("m_vecPlayerTeamData.%04d.m_hSelectedHero", slot), -1);
        Entity hero     = (heroHandle > 0) ? heroByHandle.get(heroHandle) : null;
        String heroName = (hero != null) ? dtToNpc(hero.getDtClass().getDtName()) : "";

        // KDA / level
        int level   = getIntSafe(pr, f("m_vecPlayerTeamData.%04d.m_iLevel",   slot), 0);
        int kills   = getIntSafe(pr, f("m_vecPlayerTeamData.%04d.m_iKills",   slot), 0);
        int deaths  = getIntSafe(pr, f("m_vecPlayerTeamData.%04d.m_iDeaths",  slot), 0);
        int assists = getIntSafe(pr, f("m_vecPlayerTeamData.%04d.m_iAssists", slot), 0);

        // Economy
        Entity de          = (team == 2) ? dataRadiant : dataDire;
        int lastHits       = de != null ? getIntSafe(de, f("m_vecDataTeam.%04d.m_iLastHitCount",   teamSlot), 0) : 0;
        int denies         = de != null ? getIntSafe(de, f("m_vecDataTeam.%04d.m_iDenyCount",       teamSlot), 0) : 0;
        int netWorth       = de != null ? getIntSafe(de, f("m_vecDataTeam.%04d.m_iNetWorth",        teamSlot), 0) : 0;
        int totalGold      = de != null ? getIntSafe(de, f("m_vecDataTeam.%04d.m_iTotalEarnedGold", teamSlot), 0) : 0;
        int reliableGold   = de != null ? getIntSafe(de, f("m_vecDataTeam.%04d.m_iReliableGold",    teamSlot), 0) : 0;
        int unreliableGold = de != null ? getIntSafe(de, f("m_vecDataTeam.%04d.m_iUnreliableGold",  teamSlot), 0) : 0;

        float mins = Math.max(gameTime / 60f, 0.01f);
        float gpm  = totalGold / mins;

        // Hero entity stats
        int health = 0, maxHealth = 1, mana = 0, maxMana = 1, xp = 0;
        float respawnTime = 0f;
        boolean isAlive = true;
        String[] items   = new String[10]; Arrays.fill(items, "");
        int[]    charges = new int[10];

        if (hero != null) {
            health    = getIntSafe(hero, "m_iHealth", 0);
            maxHealth = Math.max(getIntSafe(hero, "m_iMaxHealth", 1), 1);
            mana      = (int) getFloatSafe(hero, "m_flMana", 0f);
            maxMana   = Math.max((int) getFloatSafe(hero, "m_flMaxMana", 1f), 1);
            xp        = getIntSafe(hero, "m_iCurrentXP", 0);
            isAlive   = (getIntSafe(hero, "m_lifeState", 0) == 0);
            respawnTime = isAlive ? 0f : getFloatSafe(hero, "m_flRespawnTime", 0f);

            for (int i = 0; i < 10; i++) {
                int h = getIntSafe(hero, f("m_hItems.%04d", i), -1);
                if (h > 0 && h != 16777215) {
                    items[i]   = itemName.getOrDefault(h, "");
                    charges[i] = itemCharges.getOrDefault(h, 0);
                }
            }
        }

        float xpm = xp / mins;
        HeroAccum ha = heroName.isEmpty() ? new HeroAccum() : accum.getOrDefault(heroName, new HeroAccum());

        // radiant_win: 1 если Radiant выиграл, 0 если Dire, -1 если неизвестно
        int radiantWin = (winner == 2) ? 1 : (winner == 3) ? 0 : -1;

        List<String> c = new ArrayList<>();
        c.add(matchId);
        c.add(String.valueOf(radiantWin));
        c.add(String.valueOf(slot));
        c.add(String.valueOf(teamSlot));
        c.add(String.valueOf(team));
        c.add(heroName);
        c.add(f2(gameTime));
        c.add(String.valueOf(tick));
        c.add(String.valueOf(health));
        c.add(String.valueOf(maxHealth));
        c.add(f2((float) health / maxHealth));
        c.add(String.valueOf(mana));
        c.add(String.valueOf(maxMana));
        c.add(f2((float) mana / maxMana));
        c.add(String.valueOf(level));
        c.add(String.valueOf(kills));
        c.add(String.valueOf(deaths));
        c.add(String.valueOf(assists));
        c.add(String.valueOf(lastHits));
        c.add(String.valueOf(denies));
        c.add(String.valueOf(netWorth));
        c.add(String.valueOf(totalGold));
        c.add(String.valueOf(reliableGold));
        c.add(String.valueOf(unreliableGold));
        c.add(String.valueOf(xp));
        c.add(f2(gpm));
        c.add(f2(xpm));
        c.add(isAlive ? "1" : "0");
        c.add(f2(respawnTime));
        for (int i = 0; i < 10; i++) { c.add(items[i]); c.add(String.valueOf(charges[i])); }
        c.add(String.valueOf(ha.heroDamage));
        c.add(String.valueOf(ha.towerDamage));
        c.add(String.valueOf(ha.healingDone));
        c.add(String.valueOf(ha.roshansKilled));
        c.add(String.valueOf(ha.courierKills));
        c.add(String.valueOf(ha.observerWards));
        c.add(String.valueOf(ha.sentryWards));
        c.add(String.valueOf(ha.smokesUsed));
        c.add(String.valueOf(ha.tpUsed));
        c.add(String.valueOf(ha.buybacks));
        return String.join(",", c);
    }

    // ----------------------------------------------------------------
    // CSV header
    // ----------------------------------------------------------------

    static String csvHeader() {
        List<String> h = new ArrayList<>(Arrays.asList(
            "match_id","radiant_win","player_slot","team_slot","team","hero_name","game_time","tick",
            "health","max_health","health_pct","mana","max_mana","mana_pct",
            "level","kills","deaths","assists","last_hits","denies",
            "net_worth","total_earned_gold","reliable_gold","unreliable_gold",
            "xp","gpm","xpm","is_alive","respawn_time"
        ));
        String[] slots = {"item0","item1","item2","item3","item4","item5",
                          "backpack0","backpack1","backpack2","neutral"};
        for (String s : slots) { h.add(s + "_name"); h.add(s + "_charges"); }
        h.addAll(Arrays.asList(
            "hero_damage","tower_damage","healing_done",
            "roshans_killed","courier_kills",
            "observer_wards","sentry_wards","smokes_used","tp_used","buybacks"
        ));
        return String.join(",", h);
    }

    // ----------------------------------------------------------------
    // Run
    // ----------------------------------------------------------------

    public void run(String demoPath, String outputPath, float interval) throws Exception {
        this.snapshotInterval = interval;
        try {
            CDemoFileInfo info = Clarity.infoForFile(demoPath);
            long matchIdLong = info.getGameInfo().getDota().getMatchId();
            this.matchId = String.valueOf(matchIdLong);
            this.winner  = info.getGameInfo().getDota().getGameWinner();
            System.err.println("Winner   : " + (winner == 2 ? "Radiant" : winner == 3 ? "Dire" : "unknown") + " (" + winner + ")");
        } catch (Exception e) {
            this.matchId = demoPath.replaceAll(".*[\\\\/]", "").replace(".dem", "");
        }
        System.err.println("Match ID : " + matchId);
        System.err.println("Output   : " + outputPath);
        System.err.println("Interval : " + interval + "s");

        long t0 = System.currentTimeMillis();
        try (MappedFileSource source = new MappedFileSource(demoPath)) {
            new SimpleRunner(source).runWith(this);
        }
        System.err.println("Parsed in " + (System.currentTimeMillis() - t0) + "ms, rows: " + rows.size());

        try (PrintWriter pw = new PrintWriter(new BufferedWriter(new FileWriter(outputPath)))) {
            pw.println(csvHeader());
            for (String r : rows) pw.println(r);
        }
        System.err.println("Done -> " + outputPath);
    }

    public static void main(String[] args) throws Exception {
        if (args.length == 0) {
            System.err.println("Usage: java -Xmx4g -cp \"clarity/build/libs/clarity-4.0.1-all.jar;.\" CombatLogDataset <replay.dem or folder> [interval_sec]");
            return;
        }

        String path     = args[0];
        float  interval = args.length > 1 ? Float.parseFloat(args[1]) : 30f;

        java.io.File input = new java.io.File(path);

        java.util.List<java.io.File> files = new java.util.ArrayList<>();
        if (input.isDirectory()) {
            java.io.File[] found = input.listFiles(
                f -> f.getName().toLowerCase().endsWith(".dem"));
            if (found != null) java.util.Arrays.sort(found);
            if (found != null) java.util.Collections.addAll(files, found);
        } else {
            files.add(input);
        }

        if (files.isEmpty()) {
            System.err.println("No .dem files found in: " + path);
            return;
        }

        System.err.println("Found replays: " + files.size());

        int ok = 0, fail = 0;
        for (int i = 0; i < files.size(); i++) {
            java.io.File dem = files.get(i);
            String outputPath = dem.getAbsolutePath()
                .replaceAll("\\.dem$", "") + "_dataset.csv";

            if (new java.io.File(outputPath).exists()) {
                System.err.printf("[%d/%d] SKIP (exists) %s%n",
                    i+1, files.size(), dem.getName());
                ok++;
                continue;
            }

            System.err.printf("[%d/%d] Parsing: %s%n",
                i+1, files.size(), dem.getName());

            try {
                CombatLogDataset parser = new CombatLogDataset();
                parser.snapshotInterval = interval;
                parser.run(dem.getAbsolutePath(), outputPath, interval);
                ok++;
            } catch (Exception e) {
                System.err.printf("  ERROR: %s%n", e.getMessage());
                fail++;
            }

            System.gc();
        }

        System.err.printf("%nDone! OK: %d | Errors: %d%n", ok, fail);
    }

    // ----------------------------------------------------------------
    // Helpers
    // ----------------------------------------------------------------

    private static String dtToNpc(String dt) {
        if (dt == null || !dt.startsWith("CDOTA_Unit_Hero_")) return "";
        return "npc_dota_hero_" + dt.substring("CDOTA_Unit_Hero_".length()).toLowerCase();
    }

    private static boolean isHero(String n)    { return n != null && n.startsWith("npc_dota_hero_"); }
    private static boolean isBuilding(String n) { return n != null && (n.contains("tower") || n.contains("barracks") || n.contains("ancient")); }
    private static String f(String p, Object... a) { return String.format(p, a); }
    private static String f2(float v) { return String.format(java.util.Locale.US, "%.2f", v); }

    private static int getInt(Entity e, String path) {
        FieldPath fp = e.getDtClass().getFieldPathForName(path);
        if (fp == null) throw new IllegalArgumentException("No field: " + path);
        return e.getPropertyForFieldPath(fp);
    }
    private static int getIntSafe(Entity e, String path, int def) {
        try { return getInt(e, path); } catch (Exception ex) { return def; }
    }
    private static float getFloatSafe(Entity e, String path, float def) {
        try {
            FieldPath fp = e.getDtClass().getFieldPathForName(path);
            return fp != null ? (float)(Object) e.getPropertyForFieldPath(fp) : def;
        } catch (Exception ex) { return def; }
    }
    private static boolean hasField(Entity e, String path) {
        try { return e.getDtClass().getFieldPathForName(path) != null; }
        catch (Exception ex) { return false; }
    }
}
