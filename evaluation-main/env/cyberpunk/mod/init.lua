-- ============================================================
-- CP2077 Bridge — 文件桥接 CET Mod
-- 位置: .../cyber_engine_tweaks/mods/cp2077_bridge/init.lua
-- ============================================================

local isReady = false
local deferredObserversRegistered = false
local deferredObserverReadyTimer = 0
local DEFERRED_OBSERVER_READY_SECONDS = 3.0
local startupStateTimer = 0
local STARTUP_STATE_INTERVAL = 1.0

-- 状态采集频率控制
local stateTimer = 0
local STATE_INTERVAL = 0.25  -- ~4Hz

-- 命令轮询频率控制
local cmdTimer = 0
local CMD_INTERVAL = 0.20  -- ~5Hz

-- 任务状态变化检测频率
local questTimer = 0
local QUEST_INTERVAL = 1.5   -- 1.5 秒扫一次足够（任务变化是低频事件）
local questStateCache = {}   -- hash -> state, 上一帧的快照

-- 当前追踪 objective 快速检测。只读 GetTrackedEntry()，避免高频遍历完整 journal tree。
local objectiveTimer = 0
local OBJECTIVE_INTERVAL = 0.35
local OBJECTIVE_WATCH_POLLS = 120
local trackedObjectiveCache = nil
local objectiveStateWatch = {}   -- objective hash -> last known state/context

-- UI menu open/close state via UI_System.IsInMenu blackboard.
local uiMenuTimer = 0
local UI_MENU_INTERVAL = 0.10
local uiMenuOpenCache = nil
local uiBlackboardWatchEnabled = false
local uiBlackboardWatchTimer = 0
local UI_BLACKBOARD_WATCH_INTERVAL = 0.20
local uiBlackboardWatchCache = {}
local uiBlackboardWatchProbes = nil
quickslotBlackboardWatchEnabled = false
quickslotBlackboardWatchTimer = 0
QUICK_SLOT_BLACKBOARD_WATCH_INTERVAL = 0.05
quickslotBlackboardWatchCache = {}
quickslotBlackboardWatchProbes = nil

-- inventory callback can fire duplicate rows for one purchase/pickup, especially after reloads.
local inventoryEventDedupe = {}
local INVENTORY_EVENT_DEDUPE_SECONDS = 1.0
local equipmentTimer = 0
local EQUIPMENT_INTERVAL = 0.50
local equipmentStateCache = nil
QUICK_SLOT_USE_EVENTS_ENABLED = false
QUICK_SLOT_STATUS_EFFECT_CONFIRM_ENABLED = true
QUICK_SLOT_STATUS_EFFECT_DIAGNOSTICS_ENABLED = true
quickslotStatusEffectObserversRegistered = false
quickslotCooldownObserversRegistered = false
QUICK_SLOT_COOLDOWN_DIAGNOSTICS_ENABLED = true
local quickslotUseDedupe = {}
local QUICK_SLOT_USE_DEDUPE_SECONDS = 0.75
local quickslotPendingAction = {}
local QUICK_SLOT_PENDING_SECONDS = 2.0
local quickslotConfirmTimer = 0
local QUICK_SLOT_CONFIRM_INTERVAL = 0.10
local QUICK_SLOT_HEAL_CONFIRM_SECONDS = 2.5
local QUICK_SLOT_HEAL_MIN_DELTA = 0.5
local QUICK_SLOT_GRENADE_SUPPRESS_SECONDS = 3.0
TIME_SKIP_POLL_ENABLED = false
timeSkipTimer = 0
timeSkipWallTime = 0
TIME_SKIP_INTERVAL = 0.25
TIME_SKIP_MIN_DELTA_SECONDS = 300
TIME_SKIP_FAST_RATE_SECONDS_PER_REAL_SECOND = 20
TIME_SKIP_WINDOW_IDLE_SECONDS = 0.75
TIME_SKIP_BRIDGE_SUPPRESS_SECONDS = 2.0
timeSkipLastSample = nil
timeSkipCandidate = nil
timeSkipSuppressUntil = 0
timeSkipLastDeltaSeconds = 0
timeSkipLastRealDeltaSeconds = 0
timeSkipLastRate = 0

-- Dialogue/scene detection. CP2077 raises the player restricted scene tier for
-- most NPC conversations and cinematic dialogue; we keep it as a dialogue-level
-- signal but include scene_tier/source so downstream code can audit it.
local dialogueTimer = 0
local DIALOGUE_INTERVAL = 0.15
local DIALOGUE_SCENE_TIER = 3
local dialogueSceneCache = nil
local dialogueLastSceneTier = nil
local dialogChoiceCache = nil

-- Phone calls do not enter the normal dialogue scene tier. They are driven by
-- UI_ComDevice.PhoneCallInformation and the PhoneSystem/HUD phone controller.
local phoneCallTimer = 0
local PHONE_CALL_INTERVAL = 0.15
local phoneCallStateCache = nil

-- Combat state detection. PlayerStateMachine.Combat is the primary source;
-- UI_Combat probes are fallbacks because blackboard fields differ across game
-- versions and UI contexts.
local combatTimer = 0
local COMBAT_INTERVAL = 0.15
local combatStateCache = nil

-- Vehicle mount detection. This mirrors GameUI.lua's IsVehicle() source.
local vehicleTimer = 0
local VEHICLE_INTERVAL = 0.15
local vehicleStateCache = nil
vehicleSummonDedupe = {}
VEHICLE_SUMMON_DEDUPE_SECONDS = 2.0

-- Scanner / quickhack UI detection. GameUI.lua already tracks UIGameContext:
-- Scanning is the long-Tab scanner overlay; QuickHack is the hack list overlay.
local hackingUiTimer = 0
local HACKING_UI_INTERVAL = 0.10
local hackingUiStateCache = nil
local hackingUiGameUI = nil
local hackingUiObserversRegistered = false
scannerTargetTimer = 0
SCANNER_TARGET_INTERVAL = 0.05
SCANNER_TARGET_GRACE_POLLS = 8
SCANNER_LOOK_AT_POLL_ENABLED = false
scannerTargetCache = nil
scannerTargetMissKey = nil
scannerTargetPollLastError = nil
scannerTargetGracePolls = 0
scannerTargetLastHackingState = nil
scannerTargetLastUiState = nil
scannerUiTextObserveRegistered = false
scannerUiTextObserveError = nil
scannerUiLastTargetName = nil
scannerUiLastTargetAt = 0
scannerUiLastQuickHackName = nil
scannerUiLastQuickHackAt = 0
scannerUiPrimaryQuickHackName = nil
scannerUiPendingTargetName = nil
scannerUiPendingTargetAt = 0
scannerUiScanResultArmedUntil = 0
scannerUiQuickHackArmedUntil = 0
scannerUiTargetCandidateUntil = 0
scannerUiTargetSuppressUntil = 0
scannerUiTextDedupe = {}
scannerUiActiveUntil = 0
scannerUiLastActivityAt = 0
scannerUiAvailableActionList = {}
scannerUiAvailableActionSet = {}
scannerUiAvailableActionsAt = 0
scannerUiActionTargetInfo = nil
scannerUiActionTargetAt = 0
scannerUiLastContextKey = nil
scannerUiLastContextAt = 0
scannerUiTextHistory = {}
scannerUiTextSequence = 0
scannerUiQuickHackAliasMap = {}
quickHackSemanticObserversRegistered = false
quickHackSemanticSelectedInfo = nil
quickHackSemanticSelectedAt = 0
quickHackSemanticLastUsedAt = 0
scannerInputHeld = false
quickHackActionDedupe = {}
quickHackActionCandidateDedupe = {}
QUICK_HACK_ACTION_DEDUPE_SECONDS = 0.50
QUICK_HACK_ACTION_CANDIDATE_DEDUPE_SECONDS = 0.35
QUICK_HACK_UI_GRACE_SECONDS = 2.0
SCANNER_UI_PENDING_TARGET_SECONDS = 2.0
SCANNER_UI_TARGET_BIND_SECONDS = 2.50
SCANNER_UI_TARGET_DEDUPE_SECONDS = 1.50
SCANNER_UI_ACTIVE_GRACE_SECONDS = 8.0
SCANNER_UI_AVAILABLE_ACTIONS_GRACE_SECONDS = 4.0
SCANNER_UI_ACTION_TARGET_GRACE_SECONDS = 8.0
SCANNER_UI_ACTION_TARGET_BIND_SLOP_SECONDS = 0.75
SCANNER_UI_TEXT_HISTORY_SECONDS = 4.0
SCANNER_UI_TEXT_HISTORY_MAX = 24
SCANNER_CONTEXT_DEDUPE_SECONDS = 0.75
HACKING_UI_CLOSED_EVENTS_ENABLED = false
SCANNER_INPUT_ACTION_EVENTS_ENABLED = false
QUICK_HACK_ACTION_CANDIDATE_EVENTS_ENABLED = true
QUICK_HACK_DATA_SELECTED_EVENTS_ENABLED = false
QUICK_HACK_LOOK_AT_TARGET_ENABLED = false

-- 战斗事件累计。
-- 注意：部分 CP2077/CET 版本里 PlayerPuppet.OnHitReceived / OnHitDealt 不存在；
-- 直接 Observe 会在 CET console 报错。当前阶段不依赖战斗事件，所以保留字段但不注册 hook。
local damageReceived = 0
local damageDealt = 0

-- Nearby NPC death detection. Enemy attitude APIs vary by CET/game version, so
-- the event records confidence and errs on capturing nearby deaths instead of
-- silently missing them.
local NEARBY_ENEMY_DEATH_RADIUS = 35.0
local NEARBY_ENEMY_DEATH_DEDUPE_SECONDS = 2.0
local nearbyDeathDedupe = {}
local nearbyKillCount = 0
local nearbyDeathObserversRegistered = false

-- Fast travel / large position jump detection.
local POSITION_JUMP_MIN_DISTANCE = 120.0
local BRIDGE_TELEPORT_SUPPRESS_SECONDS = 8.0
local FAST_TRAVEL_PENDING_SECONDS = 120.0
local bridgeTeleportSuppressUntil = 0
local fastTravelPendingUntil = 0
local fastTravelStartPointInfo = nil
local fastTravelPendingInfo = nil
local lastFastTravelArrivalInfo = nil
local lastFastTravelArrivalPosition = nil
local lastPositionSample = nil
local STATIC_FAST_TRAVEL_POINTS = {}

local function addFastTravelPoint(slug, displayName, district)
    if not slug then return end
    local id = tostring(slug)
    if not id:match("^FastTravelPoints%.") then
        id = "FastTravelPoints." .. id
    end
    STATIC_FAST_TRAVEL_POINTS[id] = {
        displayName = displayName,
        district = district,
    }
end

local function addFastTravelPointRange(prefix, firstLocKey, district, nums)
    for _, n in ipairs(nums or {}) do
        addFastTravelPoint(string.format("%s%02d", prefix, n), "LocKey#" .. tostring(firstLocKey + n - 1), district)
    end
end

addFastTravelPointRange("bls_nth_dataterm_", 44635, "Districts.NorthBadlands", {1, 2, 3, 4, 5, 6, 7, 8})
addFastTravelPointRange("bls_nth_dataterm_", 44640, "Districts.NorthBadlands", {9, 10, 11, 12, 13, 14})
addFastTravelPointRange("bls_nth_dataterm_", 52505, "Districts.NorthBadlands", {17})
addFastTravelPointRange("bls_nth_dataterm_", 52512, "Districts.NorthBadlands", {15, 16})
addFastTravelPointRange("bls_sth_dataterm_", 44643, "Districts.SouthBadlands", {1, 2, 3, 4, 5})
addFastTravelPointRange("bls_sth_dataterm_", 44649, "Districts.SouthBadlands", {6})
addFastTravelPointRange("bls_sth_dataterm_", 52514, "Districts.SouthBadlands", {11, 12})
addFastTravelPointRange("bls_sth_dataterm_", 52515, "Districts.SouthBadlands", {8, 9})
addFastTravelPointRange("bls_sth_dataterm_", 52581, "Districts.SouthBadlands", {10})
addFastTravelPointRange("cct_cpz_dataterm_", 44485, "Districts.CorpoPlaza", {1, 2, 3})
addFastTravelPointRange("cct_cpz_metro_ftp_", 44695, "Districts.CorpoPlaza", {1})
addFastTravelPointRange("cct_cpz_metro_ftp_", 52538, "Districts.CorpoPlaza", {4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16})
addFastTravelPointRange("cct_cpz_metro_ftp_", 52539, "Districts.CorpoPlaza", {2})
addFastTravelPointRange("cct_cpz_metro_ftp_", 52542, "Districts.CorpoPlaza", {3})
addFastTravelPointRange("cct_dtn_dataterm_", 44470, "Districts.Downtown", {1, 2, 3, 4, 5, 7})
addFastTravelPointRange("cct_dtn_metro_ftp_", 44699, "Districts.Downtown", {2, 3})
addFastTravelPointRange("combat_zone_golden_pacific_dataterm_", 92472, "Districts.Dogtown", {1})
addFastTravelPointRange("combat_zone_longshore_stacks_dataterm_", 87880, "Districts.Dogtown", {1})
addFastTravelPointRange("combat_zone_luxor_high_", 92471, "Districts.Dogtown", {1})
addFastTravelPointRange("combat_zone_squat_dataterm_", 92495, "Districts.Dogtown", {1})
addFastTravelPointRange("combat_zone_stadium_dataterm_", 87879, "Districts.Dogtown", {1})
addFastTravelPointRange("combat_zone_terra_cognita_dataterm_", 87710, "Districts.Dogtown", {1})
addFastTravelPointRange("hey_gle_dataterm_", 44515, "Districts.Glen", {1, 2, 3, 4, 5, 6, 7, 8})
addFastTravelPointRange("hey_gle_metro_ftp_", 44675, "Districts.Glen", {1, 2})
addFastTravelPointRange("hey_gle_metro_ftp_", 52525, "Districts.Glen", {9})
addFastTravelPointRange("hey_gle_metro_ftp_", 52526, "Districts.Glen", {4, 5, 6, 7, 8})
addFastTravelPointRange("hey_gle_metro_ftp_", 52530, "Districts.Glen", {3})
addFastTravelPointRange("hey_rey_dataterm_", 44530, "Districts.VistaDelRey", {1, 2, 3, 4, 5, 6, 7})
addFastTravelPointRange("hey_rey_metro_ftp_", 44683, "Districts.VistaDelRey", {1})
addFastTravelPointRange("hey_rey_metro_ftp_", 52536, "Districts.VistaDelRey", {2, 3, 4})
addFastTravelPointRange("hey_spr_dataterm_", 44500, "Districts.Wellsprings", {1, 2, 3, 4, 5, 6, 7})
addFastTravelPointRange("hey_spr_metro_ftp_", 44679, "Districts.Wellsprings", {1})
addFastTravelPointRange("hey_spr_metro_ftp_", 52533, "Districts.Wellsprings", {2, 3, 4})
addFastTravelPointRange("pac_cvi_dataterm_", 44615, "Districts.Coastview", {1, 2, 3, 4, 5})
addFastTravelPointRange("pac_cvi_metro_ftp_", 44687, "Districts.Coastview", {1, 2})
addFastTravelPointRange("pac_wwd_dataterm_", 44625, "Districts.WestWindEstate", {3})
addFastTravelPointRange("std_arr_dataterm_", 44585, "Districts.Arroyo", {1, 2, 3, 4, 5, 6, 7, 8})
addFastTravelPointRange("std_arr_dataterm_", 79210, "Districts.Arroyo", {9})
addFastTravelPointRange("std_arr_metro_ftp_", 44703, "Districts.Arroyo", {3})
addFastTravelPointRange("std_arr_metro_ftp_", 52553, "Districts.Arroyo", {4, 5, 6})
addFastTravelPointRange("std_arr_metro_ftp_", 52554, "Districts.Arroyo", {1, 2})
addFastTravelPointRange("std_rcr_dataterm_", 44600, "Districts.RanchoCoronado", {1, 2, 3, 5, 6, 7, 8, 9, 10})
addFastTravelPointRange("std_rcr_dataterm_", 79209, "Districts.RanchoCoronado", {11})
addFastTravelPointRange("std_rcr_metro_ftp_", 44707, "Districts.RanchoCoronado", {1})
addFastTravelPointRange("std_rcr_metro_ftp_", 52558, "Districts.RanchoCoronado", {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16})
addFastTravelPointRange("wat_awf_dataterm_", 44460, "Districts.ArasakaWaterfront", {1, 3})
addFastTravelPointRange("wat_kab_dataterm_", 44430, "Districts.Kabuki", {1, 2, 3, 4, 5, 6, 7, 8, 10})
addFastTravelPointRange("wat_kab_dataterm_", 79206, "Districts.Kabuki", {11, 12})
addFastTravelPointRange("wat_lch_dataterm_", 44445, "Districts.LittleChina", {1, 2, 3, 4, 5, 7, 8, 9, 10, 11})
addFastTravelPointRange("wat_lch_metro_ftp_", 44727, "Districts.LittleChina", {1, 2})
addFastTravelPointRange("wat_lch_metro_ftp_", 52578, "Districts.LittleChina", {11})
addFastTravelPointRange("wat_lch_metro_ftp_", 52579, "Districts.LittleChina", {5, 6, 7, 8, 9, 10})
addFastTravelPointRange("wat_lch_metro_ftp_", 52583, "Districts.LittleChina", {3})
addFastTravelPointRange("wat_lch_metro_ftp_", 52584, "Districts.LittleChina", {4})
addFastTravelPointRange("wat_nid_dataterm_", 44415, "Districts.Northside", {2, 3, 4, 5, 6, 7, 8})
addFastTravelPointRange("wat_nid_dataterm_", 79207, "Districts.Northside", {9})
addFastTravelPointRange("wat_nid_dataterm_", 44415, "Districts.Watson", {1})
addFastTravelPointRange("wat_nid_metro_ftp_", 44731, "Districts.Northside", {1})
addFastTravelPointRange("wat_nid_metro_ftp_", 52588, "Districts.Northside", {2})
addFastTravelPointRange("wbr_hil_dataterm_", 44560, "Districts.CharterHill", {1, 2, 3, 4, 5})
addFastTravelPointRange("wbr_hil_metro_ftp_", 44711, "Districts.CharterHill", {3})
addFastTravelPointRange("wbr_hil_metro_ftp_", 52573, "Districts.CharterHill", {4, 5, 6})
addFastTravelPointRange("wbr_hil_metro_ftp_", 52574, "Districts.CharterHill", {1, 2})
addFastTravelPointRange("wbr_jpn_dataterm_", 44545, "Districts.JapanTown", {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11})
addFastTravelPointRange("wbr_jpn_dataterm_", 79203, "Districts.JapanTown", {12})
addFastTravelPointRange("wbr_jpn_metro_ftp_", 44715, "Districts.JapanTown", {1, 2})
addFastTravelPointRange("wbr_jpn_metro_ftp_", 52577, "Districts.JapanTown", {3, 4, 5, 6})
addFastTravelPointRange("wbr_nok_dataterm_", 44575, "Districts.NorthOaks", {1, 2, 3, 4, 5})
addFastTravelPoint("WatsonMain", "LocKey#44409", "Districts.Watson")
addFastTravelPoint("WatsonSubway", "LocKey#44410", "Districts.Watson")
addFastTravelPoint("WatsonCentral", "LocKey#44411", "Districts.Watson")
addFastTravelPoint("KabukiLittleMacao", "LocKey#44412", "Districts.Watson")
addFastTravelPoint("Kabuki7Alley", "LocKey#44413", "Districts.Watson")
addFastTravelPoint("InlandAvenueGasStation", "LocKey#44414", "Districts.Badlands")
addFastTravelPoint("dlc6_apart_cct_dtn_dataterm", "LocKey#80746", "Districts.CorpoPlaza")
addFastTravelPoint("dlc6_apart_hey_gle_dataterm", "LocKey#80747", "Districts.Glen")
addFastTravelPoint("dlc6_apart_wat_nid_dataterm", "LocKey#80748", "Districts.Northside")
addFastTravelPoint("dlc6_apart_wbr_jpn_dataterm", "LocKey#80749", "Districts.Westbrook")
addFastTravelPoint("gym_tech_gmpl_spawn", "LocKey#44735", "Districts.Watson")
addFastTravelPoint("gym_tech_gmpl_doors", "LocKey#44736", "Districts.Watson")
addFastTravelPoint("gym_tech_gmpl_distracts", "LocKey#44737", "Districts.Watson")
addFastTravelPoint("gym_tech_gmpl_security", "LocKey#44738", "Districts.Watson")
addFastTravelPoint("gym_tech_gmpl_screens", "LocKey#44739", "Districts.Watson")

local function monotonicSeconds()
    if os and os.time then return os.time() end
    if os and os.clock then return os.clock() end
    return 0
end

local function distance3d(a, b)
    local dx = (a.x or 0) - (b.x or 0)
    local dy = (a.y or 0) - (b.y or 0)
    local dz = (a.z or 0) - (b.z or 0)
    return math.sqrt(dx * dx + dy * dy + dz * dz)
end

-- UI screen open request detection. This is request-level input/action signal,
-- not a high-confidence UI-opened state signal.
local UI_ACTION_DEDUPE_SECONDS = 1.0
local lastUiActionRequestByKey = {}
local uiCurrentMenu = nil
local uiCurrentSubmenu = nil

-- UI discovery mode captures raw UI-adjacent action data into a separate log.
-- It is intentionally opt-in because PlayerPuppet.OnAction can be noisy.
local uiDiscoveryEnabled = false
local UI_DISCOVERY_DEDUPE_SECONDS = 0.25
local lastUiDiscoveryActionByKey = {}

-- Optional cp2077-cet-kit verification stream. These modules are vendored next
-- to init.lua and logged separately from the bridge's hand-written signals.
local kitSignalsEnabled = false
local kitSignalsRegistered = false
local kitSignalsError = nil
local gameSessionSignalsRegistered = false
gameSessionActive = false
braindanceObserversRegistered = false
braindanceActiveCache = nil
braindanceModeCache = nil
braindanceLayerCache = nil
braindancePlaybackPausedCache = nil
braindanceLastActionByKey = {}
braindanceLastScanByKey = {}
BRAINDANCE_ACTION_DEDUPE_SECONDS = 0.35
BRAINDANCE_SCAN_DEDUPE_SECONDS = 0.75
developmentSignalObserversRegistered = false
developmentSignalBefore = {}
developmentSignalDedupe = {}
local developmentPerkPollTimer = 0
local DEVELOPMENT_PERK_POLL_INTERVAL = 0.50
DEVELOPMENT_PERK_POLL_ENABLED = true
developmentPerkPollUiActive = false
developmentLevelPollTimer = 0
DEVELOPMENT_LEVEL_POLL_INTERVAL = 3.00
DEVELOPMENT_LEVEL_POLL_ENABLED = true
developmentLevelCache = nil
local developmentNewPerkTypes = nil
local developmentNewPerkStateCache = nil

local EQUIPMENT_AREAS = {
    {area = "Weapon", count = 3},
    {area = "Head", count = 1},
    {area = "Face", count = 1},
    {area = "OuterChest", count = 1},
    {area = "InnerChest", count = 1},
    {area = "Legs", count = 1},
    {area = "Feet", count = 1},
    {area = "Outfit", count = 1},
    {area = "FrontalCortexCW", count = 3},
    {area = "EyesCW", count = 1},
    {area = "CardiovascularSystemCW", count = 3},
    {area = "ImmuneSystemCW", count = 2},
    {area = "NervousSystemCW", count = 2},
    {area = "IntegumentarySystemCW", count = 3},
    {area = "SystemReplacementCW", count = 1},
    {area = "MusculoskeletalSystemCW", count = 2},
    {area = "HandsCW", count = 2},
    {area = "ArmsCW", count = 2},
    {area = "LegsCW", count = 3},
    {area = "PersonalLink", count = 1},
    {area = "Splinter", count = 1},
    {area = "Consumable", count = 1},
    {area = "Gadget", count = 1},
    {area = "AbilityCW", count = 8},
}

local UI_ACTION_ALIASES = {
    {menu = "inventory", submenu = "backpack", aliases = {"backpack", "openbackpack", "togglebackpack", "inventorybackpack", "openinventorybackpack"}},
    {menu = "inventory", submenu = "crafting", aliases = {"crafting", "opencrafting", "togglecrafting", "craftingmenu", "opencraftingmenu"}},
    {menu = "inventory", submenu = "stats", aliases = {"stats", "statistics", "openstats", "togglestats", "statsmenu", "openstatsmenu"}},
    {menu = "cyberware", aliases = {"cyberware", "opencyberware", "togglecyberware", "cyberwaremenu", "opencyberwaremenu", "ripperdoc"}},
    {menu = "inventory", aliases = {"inventory", "openinventory", "toggleinventory", "inventorymenu", "openinventorymenu"}},
    {menu = "map", aliases = {"map", "openmap", "openmapmenu", "togglemap", "worldmap", "openworldmap", "toggleworldmap", "worldmapmenu", "openworldmapmenu"}},
    {menu = "character", submenu = "attributes", aliases = {"attributes", "openattributes"}},
    {menu = "character", submenu = "perks", aliases = {"perks", "openperks"}},
    {menu = "character", submenu = "skills", aliases = {"skills", "openskills"}},
    {menu = "character", aliases = {"character", "opencharacter", "togglecharacter", "charactermenu", "opencharactermenu"}},
    {menu = "journal", aliases = {"journal", "openjournal", "togglejournal", "journalmenu", "openjournalmenu", "questlog", "openquestlog", "quests", "openquests"}},
}

local UI_MENU_SCENARIOS = {
    MenuScenario_BodyTypeSelection = {menu = "new_game", submenu = "body_type"},
    MenuScenario_CharacterCustomization = {menu = "new_game", submenu = "customization"},
    MenuScenario_Credits = {menu = "main_menu", submenu = "credits"},
    MenuScenario_CreditsE1 = {menu = "main_menu", submenu = "credits"},
    MenuScenario_CreditsPicker = {menu = "main_menu", submenu = "credits"},
    MenuScenario_CreditsPickerPause = {menu = "pause_menu", submenu = "credits"},
    MenuScenario_DeathMenu = {menu = "death_menu"},
    MenuScenario_Difficulty = {menu = "new_game", submenu = "difficulty"},
    MenuScenario_FastTravel = {menu = "fast_travel", submenu = "map"},
    MenuScenario_HubMenu = {menu = "hub"},
    MenuScenario_Idle = {},
    MenuScenario_LifePathSelection = {menu = "new_game", submenu = "life_path"},
    MenuScenario_LoadGame = {menu = "main_menu", submenu = "load_game"},
    MenuScenario_NetworkBreach = {menu = "network_breach"},
    MenuScenario_NewGame = {menu = "new_game"},
    MenuScenario_PauseMenu = {menu = "pause_menu"},
    MenuScenario_Settings = {menu = "main_menu", submenu = "settings"},
    MenuScenario_SingleplayerMenu = {menu = "main_menu"},
    MenuScenario_StatsAdjustment = {menu = "new_game", submenu = "attributes"},
    MenuScenario_Storage = {menu = "stash"},
    MenuScenario_Summary = {menu = "new_game", submenu = "summary"},
    MenuScenario_Vendor = {menu = "vendor"},
}

local HUB_MENU_ITEM_ALIASES = {
    backpack = "backpack",
    inventory = "inventory",
    cyberware = "cyberware",
    character = "character",
    stats = "stats",
    map = "map",
    worldmap = "map",
    crafting = "crafting",
    journal = "journal",
    messages = "messages",
    shards = "shards",
    tarot = "tarot",
    database = "database",
}

local UI_INTERNAL_ACTION_ALIASES = {
    "worldmapmenufasttravel",
    "worldmapmenumovemouse",
    "worldmapfakemove",
    "craftitem",
}

local function normalizeActionName(name)
    return tostring(name or ""):lower():gsub("[^a-z0-9]", "")
end

local function isInternalUiAction(actionName)
    local normalized = normalizeActionName(actionName)
    for _, alias in ipairs(UI_INTERNAL_ACTION_ALIASES) do
        if normalized == normalizeActionName(alias) then return true end
    end
    return false
end

local function classifyUiAction(actionName)
    local normalized = normalizeActionName(actionName)
    if normalized == "" then return nil, nil end
    if isInternalUiAction(actionName) then return nil, nil end

    for _, row in ipairs(UI_ACTION_ALIASES) do
        for _, alias in ipairs(row.aliases or {}) do
            if normalized == normalizeActionName(alias) then
                return row.menu, row.submenu
            end
        end
    end

    return nil, nil
end

local function shouldRecordActionRequest(actionType, actionValue)
    local typeText = tostring(actionType or ""):lower()
    if typeText:find("release", 1, true) then return false end

    local value = tonumber(actionValue)
    if value ~= nil and value <= 0 and not typeText:find("press", 1, true) then
        return false
    end

    return true
end

local UI_DISCOVERY_IGNORED_ACTIONS = {
    mousex = true,
    mousey = true,
    cameramousex = true,
    cameramousey = true,
    uifakecamera = true,
    uitutorfakecamera = true,
    devicechanged = true,
}

local function shouldRecordDiscoveryAction(actionName, actionType)
    local typeText = tostring(actionType or ""):lower()
    if typeText:find("relative", 1, true) then return false end
    if typeText:find("hold_progress", 1, true) then return false end

    local normalized = normalizeActionName(actionName)
    if UI_DISCOVERY_IGNORED_ACTIONS[normalized] then return false end

    return true
end

-- ======================
-- 文件工具
-- ======================

function writeTextFile(path, content)
    local f = io.open(path, "w")
    if not f then return false end
    f:write(content)
    f:close()
    return true
end

function writeFileAtomic(path, content)
    local tmp = path .. ".tmp"
    local f = io.open(tmp, "w")
    if not f then return writeTextFile(path, content) end

    f:write(content)
    f:close()

    if not os or not os.rename then
        return writeTextFile(path, content)
    end

    local ok = os.rename(tmp, path)
    if not ok then
        if os.remove then os.remove(path) end
        ok = os.rename(tmp, path)
    end
    if ok then return true end

    return writeTextFile(path, content)
end

function clearEventLog()
    local f = io.open("events.jsonl", "w")
    if f then
        f:write("")
        f:close()
    end
    questStateCache = {}
    trackedObjectiveCache = nil
    objectiveStateWatch = {}
    inventoryEventDedupe = {}
    equipmentStateCache = nil
    quickslotUseDedupe = {}
    quickslotPendingAction = {}
    quickslotConfirmTimer = 0
    timeSkipTimer = 0
    timeSkipWallTime = 0
    timeSkipLastSample = nil
    timeSkipCandidate = nil
    timeSkipSuppressUntil = 0
    timeSkipLastDeltaSeconds = 0
    timeSkipLastRealDeltaSeconds = 0
    timeSkipLastRate = 0
    lastUiActionRequestByKey = {}
    lastUiDiscoveryActionByKey = {}
    uiMenuOpenCache = nil
    uiCurrentMenu = nil
    uiCurrentSubmenu = nil
    uiBlackboardWatchCache = {}
    uiBlackboardWatchProbes = nil
    kitSignalsEnabled = false
    braindanceActiveCache = nil
    braindanceModeCache = nil
    braindanceLayerCache = nil
    braindancePlaybackPausedCache = nil
    braindanceLastActionByKey = {}
    braindanceLastScanByKey = {}
    dialogueSceneCache = nil
    dialogueLastSceneTier = nil
    dialogChoiceCache = nil
    phoneCallStateCache = nil
    combatStateCache = nil
    vehicleStateCache = nil
    vehicleSummonDedupe = {}
    hackingUiStateCache = nil
    scannerTargetCache = nil
    scannerTargetMissKey = nil
    scannerTargetPollLastError = nil
    scannerTargetGracePolls = 0
    scannerTargetLastHackingState = nil
    scannerTargetLastUiState = nil
    scannerUiLastTargetName = nil
    scannerUiLastTargetAt = 0
    scannerUiLastQuickHackName = nil
    scannerUiLastQuickHackAt = 0
    scannerUiPrimaryQuickHackName = nil
    scannerUiPendingTargetName = nil
    scannerUiPendingTargetAt = 0
    scannerUiScanResultArmedUntil = 0
    scannerUiQuickHackArmedUntil = 0
    scannerUiTargetCandidateUntil = 0
    scannerUiTargetSuppressUntil = 0
    scannerUiTextDedupe = {}
    scannerUiActiveUntil = 0
    scannerUiLastActivityAt = 0
    scannerUiAvailableActionList = {}
    scannerUiAvailableActionSet = {}
    scannerUiAvailableActionsAt = 0
    scannerUiLastContextKey = nil
    scannerUiLastContextAt = 0
    scannerInputHeld = false
    quickHackActionDedupe = {}
    quickHackActionCandidateDedupe = {}
    developmentSignalBefore = {}
    developmentSignalDedupe = {}
    developmentNewPerkStateCache = nil
    developmentLevelCache = nil
    developmentLevelPollTimer = 0
    developmentPerkPollUiActive = false
    nearbyDeathDedupe = {}
    nearbyKillCount = 0
    return "OK"
end

function developmentUiAllowsPerkPoll()
    if not DEVELOPMENT_PERK_POLL_ENABLED then return false end
    local menu = tostring(uiCurrentMenu or "")
    local submenu = tostring(uiCurrentSubmenu or "")
    if menu == "character" then
        return true
    end
    if menu == "hub" then
        return submenu == "character"
            or submenu == "attributes"
            or submenu == "perks"
            or submenu == "skills"
    end
    return false
end

function updateDevelopmentPerkPollUiState()
    local active = developmentUiAllowsPerkPoll()
    if active and not developmentPerkPollUiActive then
        developmentPerkPollUiActive = true
        developmentPerkPollTimer = 0
        developmentNewPerkStateCache = nil
        pcall(pollDevelopmentPerkRefundEvents)
    elseif not active and developmentPerkPollUiActive then
        developmentPerkPollUiActive = false
        developmentPerkPollTimer = 0
        developmentNewPerkStateCache = nil
    end
    return active
end

-- ======================
-- 生命周期事件
-- ======================

local function isPreGameOrMainMenu()
    local ok, result = pcall(function()
        local scenario = GetSingleton and GetSingleton("inkMenuScenario") or nil
        if scenario then
            local handler = scenario:GetSystemRequestsHandler()
            if handler and handler:IsPreGame() then
                return true
            end
        end
        return false
    end)
    return ok and result == true
end

local function isGameplayReady(player)
    if not player then return false end
    local okAttached, attached = pcall(function()
        return player:IsAttached()
    end)
    if not okAttached or not attached then return false end
    return not isPreGameOrMainMenu()
end

local function registerDeferredStartupObservers()
    if deferredObserversRegistered then return true end
    deferredObserversRegistered = true

    local okInit, initErr = pcall(function()
    -- 背包变化事件：覆盖拾取、购买、奖励、移除等 inventory delta。
    local okInventoryObserve, inventoryObserveErr = pcall(function()
        ObserveAfter('gameInventoryScriptCallback', 'OnItemAdded', function(self, itemID, itemData, flaggedAsSilent)
            pcall(appendInventoryEvent, "add", itemID, itemData, flaggedAsSilent)
        end)

        ObserveAfter('gameInventoryScriptCallback', 'OnItemRemoved', function(self, itemID, itemData, flaggedAsSilent)
            pcall(appendInventoryEvent, "remove", itemID, itemData, flaggedAsSilent)
        end)
    end)
    if not okInventoryObserve then
        print("[CP2077 Bridge] inventory observers unavailable: " .. tostring(inventoryObserveErr))
    end

    local okStatusEffectObserve, statusEffectObserveErr = pcall(registerQuickslotStatusEffectObservers)
    if not okStatusEffectObserve then
        print("[CP2077 Bridge] quickslot status effect observers unavailable: " .. tostring(statusEffectObserveErr))
    end

    local okCooldownObserve, cooldownObserveErr = pcall(registerQuickslotCooldownObservers)
    if not okCooldownObserve then
        print("[CP2077 Bridge] quickslot cooldown observers unavailable: " .. tostring(cooldownObserveErr))
    end

    local okBraindanceObserve, braindanceObserveErr = pcall(registerBraindanceObservers)
    if not okBraindanceObserve then
        print("[CP2077 Bridge] braindance observers unavailable: " .. tostring(braindanceObserveErr))
    end

    local okFastTravelObserve, fastTravelObserveErr = pcall(function()
        Observe('FastTravelSystem', 'OnUpdateFastTravelPointRecordRequest', function(arg1, arg2)
            pcall(updateFastTravelStartPoint, arg2 or arg1)
        end)

        Observe('FastTravelSystem', 'OnPerformFastTravelRequest', function(arg1, arg2)
            pcall(appendFastTravelRequestEvent, arg1, arg2)
        end)
    end)
    if not okFastTravelObserve then
        print("[CP2077 Bridge] FastTravelSystem observer unavailable: " .. tostring(fastTravelObserveErr))
    end

    local okUiActionObserve, uiActionObserveErr = pcall(function()
        Observe('PlayerPuppet', 'OnAction', function(arg1, arg2)
            local action = arg2 or arg1
            pcall(appendUiDiscoveryAction, action)
            pcall(appendUiActionRequestEvent, action)
            pcall(appendVehicleSummonActionEvent, action)
            pcall(appendBraindanceActionEvent, action)
            pcall(appendQuickslotActionEvent, action)
            pcall(appendScannerInputActionEvent, action)
            pcall(appendQuickHackActionCandidateEvent, action)
            pcall(appendQuickHackActionEvent, action)
        end)
    end)
    if not okUiActionObserve then
        print("[CP2077 Bridge] PlayerPuppet.OnAction observer unavailable: " .. tostring(uiActionObserveErr))
    end

    local okScannerUiTextObserve, scannerUiTextObserveErr = pcall(registerScannerUiTextObservers)
    if not okScannerUiTextObserve then
        print("[CP2077 Bridge] scanner UI text observer registration failed: " .. tostring(scannerUiTextObserveErr))
    end

    local okQuickHackSemanticObserve, quickHackSemanticObserveResult, quickHackSemanticObserveErr = pcall(registerQuickHackSemanticObservers)
    if not okQuickHackSemanticObserve or not quickHackSemanticObserveResult then
        print("[CP2077 Bridge] quickhack semantic observers unavailable: " .. tostring(quickHackSemanticObserveErr or quickHackSemanticObserveResult))
    elseif quickHackSemanticObserveErr and quickHackSemanticObserveErr ~= "OK" then
        print("[CP2077 Bridge] quickhack semantic observer warnings: " .. tostring(quickHackSemanticObserveErr))
    end

    local okUiMenuObserve, uiMenuObserveErr = pcall(registerUiMenuScenarioObservers)
    if not okUiMenuObserve then
        print("[CP2077 Bridge] UI menu scenario observers unavailable: " .. tostring(uiMenuObserveErr))
    end

    local okDialogueObserve, dialogueObserveErr = pcall(registerDialogueSceneObservers)
    if not okDialogueObserve then
        print("[CP2077 Bridge] Dialogue scene observers unavailable: " .. tostring(dialogueObserveErr))
    end

    local okDialogueChoiceObserve, dialogueChoiceObserveErr = pcall(registerDialogueChoiceObservers)
    if not okDialogueChoiceObserve then
        print("[CP2077 Bridge] Dialogue choice observers unavailable: " .. tostring(dialogueChoiceObserveErr))
    end

    local okPhoneCallObserve, phoneCallObserveErr = pcall(registerPhoneCallObservers)
    if not okPhoneCallObserve then
        print("[CP2077 Bridge] Phone call observers unavailable: " .. tostring(phoneCallObserveErr))
    end

    local okDeathObserve, deathObserveErr = pcall(registerNearbyDeathObservers)
    if not okDeathObserve then
        print("[CP2077 Bridge] Nearby death observers unavailable: " .. tostring(deathObserveErr))
    end

    local okDevelopmentObserve, developmentObserveResult, developmentObserveErr = pcall(registerDevelopmentSignalObservers)
    if not okDevelopmentObserve or not developmentObserveResult then
        print("[CP2077 Bridge] Player development observers unavailable: " .. tostring(developmentObserveErr or developmentObserveResult))
    elseif developmentObserveErr and developmentObserveErr ~= "OK" then
        print("[CP2077 Bridge] Player development observer warnings: " .. tostring(developmentObserveErr))
    end

    local okGameSessionObserve, gameSessionObserveResult, gameSessionObserveErr = pcall(registerGameSessionSignalObservers)
    if not okGameSessionObserve or not gameSessionObserveResult then
        print("[CP2077 Bridge] GameSession observers unavailable: " .. tostring(gameSessionObserveErr or gameSessionObserveResult))
    end
    end)
    if not okInit then
        print("[CP2077 Bridge] deferred startup observers failed: " .. tostring(initErr))
        return false
    end

    print("[CP2077 Bridge] Deferred observers registered.")
    return true
end

registerForEvent('onInit', function()
    require('save_loader').init()
    -- Clear runtime bridge files before doing any game-object work so stale
    -- commands from a previous process cannot run during the next startup.
    writeTextFile("command.txt", "")
    writeTextFile("response.txt", "")
    writeTextFile("events.jsonl", "")
    writeTextFile("state.json", '{"ready":false,"phase":"startup"}')

    isReady = true
    print("[CP2077 Bridge] Initialized in safe startup mode. File bridge ready.")
end)

registerForEvent('onUpdate', function(dt)
    if not isReady then return end

    -- 定时检查外部命令
    cmdTimer = cmdTimer + dt
    if cmdTimer >= CMD_INTERVAL then
        cmdTimer = 0
        pcall(pollCommand)
    end

    local okPlayer, activePlayer = pcall(function() return Game.GetPlayer() end)
    if not okPlayer or activePlayer == nil then
        return
    end

    local gameplayReady = isGameplayReady(activePlayer)
    if not gameplayReady then
        deferredObserverReadyTimer = 0
        startupStateTimer = startupStateTimer + dt
        if startupStateTimer >= STARTUP_STATE_INTERVAL then
            startupStateTimer = 0
            writeTextFile("state.json", '{"ready":false,"phase":"pregame"}')
        end
        return
    end

    startupStateTimer = 0
    if not deferredObserversRegistered then
        deferredObserverReadyTimer = deferredObserverReadyTimer + dt
        if deferredObserverReadyTimer >= DEFERRED_OBSERVER_READY_SECONDS then
            local okDeferred, deferredErr = pcall(registerDeferredStartupObservers)
            if not okDeferred then
                print("[CP2077 Bridge] deferred observer registration error: " .. tostring(deferredErr))
            end
            gameSessionActive = true
        end
    end

    -- 定时写出游戏状态
    stateTimer = stateTimer + dt
    if stateTimer >= STATE_INTERVAL then
        stateTimer = 0
        pcall(writeState)
    end

    if TIME_SKIP_POLL_ENABLED then
        timeSkipTimer = timeSkipTimer + dt
        if timeSkipTimer >= TIME_SKIP_INTERVAL then
            timeSkipTimer = 0
            pcall(pollTimeSkipEvent)
        end
    end

    -- 定时扫描任务状态变化
    questTimer = questTimer + dt
    if questTimer >= QUEST_INTERVAL then
        questTimer = 0
        pcall(pollQuestEvents)
    end

    -- 高频只检查当前追踪 objective，用来生成低成本 objective 事件流
    objectiveTimer = objectiveTimer + dt
    if objectiveTimer >= OBJECTIVE_INTERVAL then
        objectiveTimer = 0
        pcall(pollTrackedObjectiveEvents)
    end

    -- UI_System.IsInMenu is a stable global menu-open signal.
    uiMenuTimer = uiMenuTimer + dt
    if uiMenuTimer >= UI_MENU_INTERVAL then
        uiMenuTimer = 0
        pcall(pollUiMenuStateEvent)
    end

    -- Conversation/cinematic scene changes are cheap to poll and sometimes do
    -- not arrive through PlayerVisionModeController after reloads.
    dialogueTimer = dialogueTimer + dt
    if dialogueTimer >= DIALOGUE_INTERVAL then
        dialogueTimer = 0
        pcall(pollDialogueSceneEvent)
    end

    phoneCallTimer = phoneCallTimer + dt
    if phoneCallTimer >= PHONE_CALL_INTERVAL then
        phoneCallTimer = 0
        pcall(pollPhoneCallEvent)
    end

    combatTimer = combatTimer + dt
    if combatTimer >= COMBAT_INTERVAL then
        combatTimer = 0
        pcall(pollCombatStateEvent)
    end

    vehicleTimer = vehicleTimer + dt
    if vehicleTimer >= VEHICLE_INTERVAL then
        vehicleTimer = 0
        pcall(pollVehicleStateEvent)
    end

    hackingUiTimer = hackingUiTimer + dt
    if hackingUiTimer >= HACKING_UI_INTERVAL then
        hackingUiTimer = 0
        pcall(pollHackingUiStateEvent)
    end

    if SCANNER_LOOK_AT_POLL_ENABLED then
        scannerTargetTimer = scannerTargetTimer + dt
        if scannerTargetTimer >= SCANNER_TARGET_INTERVAL then
            scannerTargetTimer = 0
            local okScannerTarget, scannerTargetErr = pcall(pollScannerTargetEvent)
            if okScannerTarget then
                scannerTargetPollLastError = nil
            else
                local errText = tostring(scannerTargetErr)
                if scannerTargetPollLastError ~= errText then
                    scannerTargetPollLastError = errText
                    print("[CP2077 Bridge] scanner target poll error: " .. errText)
                end
            end
        end
    end

    -- Opt-in probe for discovering finer menu/screen blackboard state.
    if uiBlackboardWatchEnabled then
        uiBlackboardWatchTimer = uiBlackboardWatchTimer + dt
        if uiBlackboardWatchTimer >= UI_BLACKBOARD_WATCH_INTERVAL then
            uiBlackboardWatchTimer = 0
            pcall(pollUiBlackboardWatch)
        end
    end

    if quickslotBlackboardWatchEnabled then
        quickslotBlackboardWatchTimer = quickslotBlackboardWatchTimer + dt
        if quickslotBlackboardWatchTimer >= QUICK_SLOT_BLACKBOARD_WATCH_INTERVAL then
            quickslotBlackboardWatchTimer = 0
            pcall(pollQuickslotBlackboardWatch)
        end
    end

    -- Equipped item slots are low-frequency enough to diff by snapshot.
    equipmentTimer = equipmentTimer + dt
    if equipmentTimer >= EQUIPMENT_INTERVAL then
        equipmentTimer = 0
        pcall(pollEquipmentEvents)
    end

    if DEVELOPMENT_LEVEL_POLL_ENABLED and gameSessionActive then
        developmentLevelPollTimer = developmentLevelPollTimer + dt
        if developmentLevelPollTimer >= DEVELOPMENT_LEVEL_POLL_INTERVAL then
            developmentLevelPollTimer = 0
            pcall(pollDevelopmentLevelEvents)
        end
    end

    local okPerkPollUiState, shouldPollDevelopmentPerks = pcall(updateDevelopmentPerkPollUiState)
    if okPerkPollUiState and shouldPollDevelopmentPerks then
        developmentPerkPollTimer = developmentPerkPollTimer + dt
        if developmentPerkPollTimer >= DEVELOPMENT_PERK_POLL_INTERVAL then
            developmentPerkPollTimer = 0
            pcall(pollDevelopmentPerkRefundEvents)
        end
    end
end)

registerForEvent('onShutdown', function()
    print("[CP2077 Bridge] Shutdown.")
end)

-- ======================
-- 状态采集与写出
-- ======================

local function stateJsonString(value)
    if value == nil then return "null" end
    return '"' .. tostring(value):gsub('\\', '\\\\'):gsub('"', '\\"'):gsub('\n', '\\n') .. '"'
end

local function stateJsonValue(value)
    if value == nil then return "null" end
    if type(value) == "number" then return tostring(value) end
    if type(value) == "boolean" then return value and "true" or "false" end
    return stateJsonString(value)
end

function writeState()
    local player = Game.GetPlayer()
    if not player then return end

    local pos = player:GetWorldPosition()
    local fwd = player:GetWorldForward()
    local pid = player:GetEntityID()
    local sps = Game.GetStatPoolsSystem()

    local health  = sps:GetStatPoolValue(pid, gamedataStatPoolType.Health, false)
    local stamina = sps:GetStatPoolValue(pid, gamedataStatPoolType.Stamina, false)

    local isDead = player:IsDead() and 1 or 0
    local isMoving = player:IsMoving() and 1 or 0

    local gameTime = Game.GetTimeSystem():GetGameTime()
    local totalSeconds = gameTime:Hours() * 3600 + gameTime:Minutes() * 60 + gameTime:Seconds()
    local okCombat, isInCombat, combatRaw, combatSource = pcall(readCombatState)
    if not okCombat then
        isInCombat, combatRaw, combatSource = false, nil, "error"
    end
    local isInCombatFlag = isInCombat and 1 or 0
    local okVehicle, isInVehicle, vehicleCamera, vehicleRole, vehicleCanControl, vehicleSource = pcall(readVehicleState)
    if not okVehicle then
        isInVehicle, vehicleCamera, vehicleRole, vehicleCanControl, vehicleSource = false, nil, nil, nil, "error"
    end
    local isInVehicleFlag = isInVehicle and 1 or 0
    local okHack, isScanner, isQuickHack, hackingContext, hackingSource = pcall(readHackingUiState)
    if not okHack then
        isScanner, isQuickHack, hackingContext, hackingSource = false, false, nil, "error"
    end
    local isScannerFlag = isScanner and 1 or 0
    local isQuickHackFlag = isQuickHack and 1 or 0
    local isHackingUiFlag = (isScanner or isQuickHack) and 1 or 0
    local isDialogueFlag = dialogueSceneCache and 1 or 0
    local okTimeSnapshot, timeSnapshot = pcall(gameTimeSnapshot)
    if not okTimeSnapshot then timeSnapshot = nil end
    if TIME_SKIP_POLL_ENABLED and timeSnapshot ~= nil then
        pcall(observeTimeSkipSnapshot, timeSnapshot, "GameTime.state_direct_set", "GameTime.state_accumulated")
    end

    local json = string.format(
        '{"x":%.4f,"y":%.4f,"z":%.4f,'
        .. '"fwd_x":%.4f,"fwd_y":%.4f,"fwd_z":%.4f,'
        .. '"health":%.2f,"stamina":%.2f,'
        .. '"is_dead":%d,"is_moving":%d,'
        .. '"is_dialogue":%d,"scene_tier":%s,'
        .. '"is_in_menu":%s,"menu":%s,"submenu":%s,'
        .. '"is_in_combat":%d,"combat_state":%s,"combat_source":%s,'
        .. '"is_in_vehicle":%d,"vehicle_camera":%s,"vehicle_role":%s,'
        .. '"vehicle_can_control":%s,"vehicle_source":%s,'
        .. '"is_hacking_ui":%d,"is_scanner":%d,"is_quick_hack":%d,'
        .. '"hacking_context":%s,"hacking_source":%s,'
        .. '"damage_received":%d,"damage_dealt":%d,'
        .. '"game_time":%d,'
        .. '"game_time_text":%s,"game_time_day":%s,'
        .. '"game_time_hour":%s,"game_time_minute":%s,"game_time_second":%s,'
        .. '"game_time_total_seconds":%s,'
        .. '"game_time_delta_seconds":%s,"real_time_delta_seconds":%s,'
        .. '"game_time_rate":%s}',
        pos.x, pos.y, pos.z,
        fwd.x, fwd.y, fwd.z,
        health, stamina,
        isDead, isMoving,
        isDialogueFlag, stateJsonValue(dialogueLastSceneTier),
        stateJsonValue(uiMenuOpenCache), stateJsonValue(uiCurrentMenu), stateJsonValue(uiCurrentSubmenu),
        isInCombatFlag, stateJsonValue(combatRaw), stateJsonString(combatSource),
        isInVehicleFlag, stateJsonValue(vehicleCamera), stateJsonValue(vehicleRole),
        stateJsonValue(vehicleCanControl), stateJsonString(vehicleSource),
        isHackingUiFlag, isScannerFlag, isQuickHackFlag,
        stateJsonValue(hackingContext), stateJsonString(hackingSource),
        damageReceived, damageDealt,
        totalSeconds,
        stateJsonValue(timeSnapshot and timeSnapshot.text),
        stateJsonValue(timeSnapshot and timeSnapshot.day),
        stateJsonValue(timeSnapshot and timeSnapshot.hour),
        stateJsonValue(timeSnapshot and timeSnapshot.minute),
        stateJsonValue(timeSnapshot and timeSnapshot.second),
        stateJsonValue(timeSnapshot and timeSnapshot.total_seconds),
        stateJsonValue(timeSkipLastDeltaSeconds),
        stateJsonValue(timeSkipLastRealDeltaSeconds),
        stateJsonValue(timeSkipLastRate)
    )

    writeFileAtomic("state.json", json)
    if pollPositionJump then
        pcall(pollPositionJump, pos, totalSeconds)
    end

    -- 写出后清零累计事件
    damageReceived = 0
    damageDealt = 0
end

function readPlayerHealthValue()
    local player = Game.GetPlayer()
    if not player then return nil end

    local okId, pid = pcall(function() return player:GetEntityID() end)
    if not okId or not pid then return nil end

    local okSystem, sps = pcall(function() return Game.GetStatPoolsSystem() end)
    if not okSystem or not sps then return nil end

    local okHealth, health = pcall(function()
        return sps:GetStatPoolValue(pid, gamedataStatPoolType.Health, false)
    end)
    if okHealth then return tonumber(health) end
    return nil
end

-- ======================
-- 命令轮询与执行
-- ======================

function pollCommand()
    local f = io.open("command.txt", "r")
    if not f then return end

    local cmd = f:read("*a")
    f:close()

    if not cmd or cmd == "" then return end

    -- 清空命令文件（防止重复执行）
    local fc = io.open("command.txt", "w")
    if fc then fc:write(""); fc:close() end

    -- 执行并写回结果
    local result = executeCommand(cmd)
    local fr = io.open("response.txt", "w")
    if fr then fr:write(result); fr:close() end
end

local function journalEntryState(value)
    local n = tonumber(value)
    if n == nil then return nil end
    if gameJournalEntryState then
        if n == 0 then return gameJournalEntryState.Undefined end
        if n == 1 then return gameJournalEntryState.Inactive end
        if n == 2 then return gameJournalEntryState.Active end
        if n == 3 then return gameJournalEntryState.Succeeded end
        if n == 4 then return gameJournalEntryState.Failed end
    end
    return n
end

local function journalNotifyOption(value)
    local n = tonumber(value)
    if n == nil then n = 1 end
    if gameJournalNotifyOption then
        if n == 0 then return gameJournalNotifyOption.Undefined end
        if n == 1 then return gameJournalNotifyOption.DoNotNotify end
        if n == 2 then return gameJournalNotifyOption.Notify end
    end
    return n
end

local function resetJournalCaches()
    questStateCache = {}
    trackedObjectiveCache = nil
    objectiveStateWatch = {}
end

local function setJournalStateCommand(cmd)
    local parts = split(cmd, ",")
    if #parts < 3 then return "ERROR:bad_args" end

    local hash = tonumber(parts[2])
    local state = journalEntryState(parts[3])
    local notify = journalNotifyOption(parts[4])
    if hash == nil then return "ERROR:bad_hash" end
    if state == nil then return "ERROR:bad_state" end

    local jm = Game.GetJournalManager()
    if not jm then return "ERROR:no_journal_manager" end

    local ok, err = pcall(function()
        jm:ChangeEntryStateByHash(hash, state, notify)
    end)
    if not ok then return "ERROR:" .. tostring(err) end

    resetJournalCaches()
    return string.format("OK:%d:%s", hash, tostring(parts[3]))
end

local function trackEntryCommand(cmd)
    local parts = split(cmd, ",")
    if #parts < 2 then return "ERROR:bad_args" end

    local hash = tonumber(parts[2])
    if hash == nil then return "ERROR:bad_hash" end

    local jm = Game.GetJournalManager()
    if not jm then return "ERROR:no_journal_manager" end

    local entry = jm:GetEntry(hash)
    if not entry then return "ERROR:no_entry:" .. tostring(hash) end

    local ok, err = pcall(function()
        jm:TrackEntry(entry)
    end)
    if not ok then return "ERROR:" .. tostring(err) end

    resetJournalCaches()
    return string.format("OK:%d", hash)
end

local function setFactCommand(cmd)
    local parts = split(cmd, ",")
    if #parts < 3 then return "ERROR:bad_args" end

    local name = parts[2]
    local value = tonumber(parts[3])
    if not name or name == "" then return "ERROR:bad_fact" end
    if value == nil then return "ERROR:bad_value" end

    local qs = Game.GetQuestsSystem()
    if not qs then return "ERROR:no_quests_system" end

    local ok, err = pcall(function()
        qs:SetFactStr(name, value)
    end)
    if not ok then return "ERROR:" .. tostring(err) end

    resetJournalCaches()
    return string.format("OK:%s:%d", name, value)
end

local function getFactCommand(cmd)
    local parts = split(cmd, ",")
    if #parts < 2 then return "ERROR:bad_args" end

    local name = parts[2]
    if not name or name == "" then return "ERROR:bad_fact" end

    local qs = Game.GetQuestsSystem()
    if not qs then return "ERROR:no_quests_system" end

    local ok, value = pcall(function()
        return qs:GetFactStr(name)
    end)
    if not ok then return "ERROR:" .. tostring(value) end

    return string.format("OK:%s:%s", name, tostring(value))
end

local function quicksaveCommand()
    local handler = Game.GetSystemRequestsHandler()
    if not handler then return "ERROR:no_system_requests_handler" end

    local ok, err = pcall(function()
        handler:QuickSave()
    end)
    if ok then return "OK" end

    local okWithArg, errWithArg = pcall(function()
        handler:QuickSave(false)
    end)
    if okWithArg then return "OK" end

    return "ERROR:" .. tostring(errWithArg or err)
end

function executeCommand(cmd)
    local saveResult = require('save_loader').command(cmd)
    if saveResult ~= nil then return saveResult end
    -- 这些命令不需要 player，允许在主菜单 / 读取菜单上下文执行。
    if cmd == "CLEAR_EVENTS" then
        return clearEventLog()
    elseif cmd == "UI_DISCOVERY_START" then
        return startUiDiscovery()
    elseif cmd == "UI_DISCOVERY_STOP" then
        return stopUiDiscovery()
    elseif cmd == "UI_BLACKBOARD_WATCH_START" then
        return startUiBlackboardWatch()
    elseif cmd == "UI_BLACKBOARD_WATCH_STOP" then
        return stopUiBlackboardWatch()
    elseif cmd == "QUICKSLOT_BLACKBOARD_WATCH_START" then
        return startQuickslotBlackboardWatch()
    elseif cmd == "QUICKSLOT_BLACKBOARD_WATCH_STOP" then
        return stopQuickslotBlackboardWatch()
    elseif cmd == "KIT_SIGNALS_START" then
        return startKitSignals()
    elseif cmd == "KIT_SIGNALS_STOP" then
        return stopKitSignals()
    elseif cmd == "DUMP_BLACKBOARD_DEFS" then
        return dumpBlackboardDefs()
    elseif cmd == "DUMP_UI_BLACKBOARD_SNAPSHOT" then
        return dumpUiBlackboardSnapshot()
    elseif cmd == "DUMP_QUICKSLOT_BLACKBOARD" then
        return dumpQuickslotBlackboardSnapshot()
    elseif cmd == "GET_UI_MENU_STATE" then
        return writeUiMenuState()
    elseif cmd == "GOTO_MAIN_MENU" then
        Game.GetSystemRequestsHandler():GotoMainMenu()
        return "OK"
    elseif cmd:sub(1, 15) == "LOAD_SAVE_INDEX" then
        local parts = split(cmd, ",")
        if #parts < 2 then return "ERROR:bad_args" end
        local index = tonumber(parts[2])
        if index == nil then return "ERROR:bad_index" end
        Game.GetSystemRequestsHandler():LoadSavedGame(index)
        return "OK:" .. tostring(index)
    elseif cmd == "LOAD_LAST" then
        Game.GetSystemRequestsHandler():LoadLastCheckpoint(false)
        return "OK"
    elseif cmd == "QUICKSAVE" then
        return quicksaveCommand()
    end

    local player = Game.GetPlayer()
    if not player then return "ERROR:no_player" end

    -- GET_STATE — 主动请求一次完整状态
    if cmd == "GET_STATE" then
        local pos = player:GetWorldPosition()
        local fwd = player:GetWorldForward()
        return string.format("%.4f,%.4f,%.4f,%.4f,%.4f,%.4f",
            pos.x, pos.y, pos.z, fwd.x, fwd.y, fwd.z)

    -- TELEPORT_ROT,x,y,z,yaw — 传送并设置朝向
    elseif cmd:sub(1, 12) == "TELEPORT_ROT" then
        local parts = split(cmd, ",")
        if #parts < 5 then return "ERROR:bad_args" end
        markBridgeTeleport()
        Game.GetTeleportationFacility():Teleport(
            player,
            ToVector4{x=tonumber(parts[2]), y=tonumber(parts[3]), z=tonumber(parts[4]), w=1},
            ToEulerAngles{roll=0, pitch=0, yaw=tonumber(parts[5])}
        )
        return "OK"

    -- TELEPORT,x,y,z — 传送玩家
    elseif cmd:sub(1, 9) == "TELEPORT," then
        local parts = split(cmd, ",")
        if #parts < 4 then return "ERROR:bad_args" end
        markBridgeTeleport()
        Game.GetTeleportationFacility():Teleport(
            player,
            ToVector4{x=tonumber(parts[2]), y=tonumber(parts[3]), z=tonumber(parts[4]), w=1},
            ToEulerAngles{roll=0, pitch=0, yaw=0}
        )
        return "OK"

    -- HEAL — 恢复满血满体力
    elseif cmd == "HEAL" then
        local sps = Game.GetStatPoolsSystem()
        local pid = player:GetEntityID()
        sps:RequestSettingStatPoolValue(pid, gamedataStatPoolType.Health, 100.0, nil, true)
        sps:RequestSettingStatPoolValue(pid, gamedataStatPoolType.Stamina, 100.0, nil, true)
        return "OK"

    -- SET_TIME,hours,minutes — 设置游戏时间
    elseif cmd == "GET_TIME" then
        local snapshot = gameTimeSnapshot()
        if snapshot == nil then return "ERROR:no_time" end
        return string.format(
            "OK,%s,%d,%d,%d,%d,%d",
            tostring(snapshot.text),
            snapshot.day or 0,
            snapshot.hour or 0,
            snapshot.minute or 0,
            snapshot.second or 0,
            snapshot.total_seconds or 0
        )

    elseif cmd:sub(1, 8) == "SET_TIME" then
        local parts = split(cmd, ",")
        if #parts < 3 then return "ERROR:bad_args" end
        pcall(markBridgeTimeChange)
        Game.GetTimeSystem():SetGameTimeByHMS(tonumber(parts[2]), tonumber(parts[3]), 0)
        pcall(markBridgeTimeChange)
        return "OK"

    -- SLOW,factor — 时间膨胀（0.0=暂停, 0.5=半速, 1.0=正常）
    elseif cmd:sub(1, 4) == "SLOW" then
        local parts = split(cmd, ",")
        if #parts < 2 then return "ERROR:bad_args" end
        local factor = tonumber(parts[2])
        if factor >= 1.0 then
            Game.GetTimeSystem():UnsetTimeDilation("cp2077_bridge")
        else
            Game.GetTimeSystem():SetTimeDilation("cp2077_bridge", factor)
        end
        return "OK"

    -- PAUSE / RESUME
    elseif cmd == "PAUSE" then
        Game.GetTimeSystem():SetTimeDilation("cp2077_bridge", 0.0)
        return "OK"
    elseif cmd == "RESUME" then
        Game.GetTimeSystem():UnsetTimeDilation("cp2077_bridge")
        return "OK"

    -- SET_JOURNAL_STATE,hash,state[,notify]
    -- state: 0 Undefined, 1 Inactive, 2 Active, 3 Succeeded, 4 Failed
    -- notify: 1 DoNotNotify (default), 2 Notify
    elseif cmd:sub(1, 17) == "SET_JOURNAL_STATE" then
        return setJournalStateCommand(cmd)

    -- TRACK_ENTRY,hash
    elseif cmd:sub(1, 12) == "TRACK_ENTRY," then
        return trackEntryCommand(cmd)

    -- SET_FACT,name,value / GET_FACT,name
    elseif cmd:sub(1, 9) == "SET_FACT," then
        return setFactCommand(cmd)

    elseif cmd:sub(1, 9) == "GET_FACT," then
        return getFactCommand(cmd)

    -- LIST_QUESTS — 列出 state==Active 的 gameJournalQuest 节点，写入 quests.json
    elseif cmd == "LIST_QUESTS" then
        local ok, result = pcall(listActiveQuests)
        if ok then return result end
        return "ERROR:" .. tostring(result)

    -- LIST_JOURNAL — 列出 active quest 的 quest/phase/objective subtree，写入 journal.json
    elseif cmd == "LIST_JOURNAL" then
        local ok, result = pcall(listJournalEntries)
        if ok then return result end
        return "ERROR:" .. tostring(result)

    -- LIST_JOURNAL_ALL — 列出完整 quest/phase/objective tree，写入 journal_all.json
    elseif cmd == "LIST_JOURNAL_ALL" then
        local ok, result = pcall(listAllJournalEntries)
        if ok then return result end
        return "ERROR:" .. tostring(result)

    -- LIST_TRACKED_OBJECTIVE — 轻量读取当前追踪 objective，写入 tracked_objective.json
    elseif cmd == "LIST_TRACKED_OBJECTIVE" then
        local ok, result = pcall(listTrackedObjective)
        if ok then return result end
        return "ERROR:" .. tostring(result)

    -- GET_INVENTORY — 写出 inventory.json，返回物品数量
    elseif cmd == "GET_INVENTORY" then
        local ok, result = pcall(listInventory)
        if ok then return result end
        return "ERROR:" .. tostring(result)

    -- GET_EQUIPMENT — 写出当前装备槽快照，返回非空槽数量
    elseif cmd == "GET_EQUIPMENT" then
        local ok, result = pcall(listEquipment)
        if ok then return result end
        return "ERROR:" .. tostring(result)

    -- GET_ITEM_QUANTITY,item_id — 查询单个 TweakDB item 当前数量，用于 pickup baseline
    elseif cmd:sub(1, 18) == "GET_ITEM_QUANTITY," then
        local parts = split(cmd, ",")
        if #parts < 2 then return "ERROR:bad_args" end
        local ok, result = pcall(function() return getItemQuantity(parts[2]) end)
        if ok then return result end
        return "ERROR:" .. tostring(result)

    -- DUMP_DEVELOPMENT_STATE — 写出当前可读专长状态，用于验证返还轮询
    elseif cmd == "DUMP_DEVELOPMENT_STATE" then
        local ok, result = pcall(dumpDevelopmentState)
        if ok then return result end
        return "ERROR:" .. tostring(result)

    -- ENABLE_DEVELOPMENT_POLL / DISABLE_DEVELOPMENT_POLL — 专长返还轮询开关
    elseif cmd == "ENABLE_DEVELOPMENT_POLL" then
        DEVELOPMENT_PERK_POLL_ENABLED = true
        developmentNewPerkStateCache = nil
        updateDevelopmentPerkPollUiState()
        return "OK"

    elseif cmd == "DISABLE_DEVELOPMENT_POLL" then
        DEVELOPMENT_PERK_POLL_ENABLED = false
        developmentPerkPollUiActive = false
        developmentPerkPollTimer = 0
        developmentNewPerkStateCache = nil
        return "OK"

    -- DUMP_ROOTS — 一次性诊断：列 root 下所有 PrimaryFolderEntry 的标题/状态/子节点数
    elseif cmd == "DUMP_ROOTS" then
        local ok, result = pcall(dumpJournalRoots)
        if ok then return result end
        return "ERROR:" .. tostring(result)

    else
        return "ERROR:unknown_command:" .. cmd
    end
end

-- ======================
-- 任务列表 (JournalManager)
-- ======================
-- 注意（CET 当前版本踩坑）：
--   * jm:GetQuests(ctx) 总是返回空，不可用
--   * jm:GetMetaQuests(ctx) 同上
--   * 可靠路径：GetTrackedEntry() -> 一路 GetParentEntry 到 RootFolder
--                -> 递归 GetChildren，过滤 class == "gameJournalQuest"
--   * GetEntryState/GetQuestType 返回 enum userdata，需 EnumInt 转 int
--   * GetTitle(jm) 必须传 JournalManager 自己作参数，返回 LocKey#NNNN
--   * LocKey 解析用 GetLocalizedText(string)，Game.GetLocalizedTextByKey 总返回空串

-- enum -> int
local function enumInt(v)
    if type(v) == "number" then return v end
    if EnumInt then return EnumInt(v) end
    return tonumber(tostring(v):match("(%d+)") or "0") or 0
end

local function classOf(e)
    local ok, cn = pcall(function()
        local c = e:GetClassName()
        return tostring(c.value or c)
    end)
    return ok and tostring(cn) or "?"
end

local function localize(s)
    if type(s) ~= "string" or not s:match("^LocKey#") then return s end
    local ok, t = pcall(function() return GetLocalizedText(s) end)
    if ok and t and t ~= "" then return t end
    return s
end

local function js(s)
    return tostring(s or ""):gsub('\\','\\\\'):gsub('"','\\"'):gsub('\n','\\n')
end

local function entryHash(jm, node)
    local ok, h = pcall(function() return jm:GetEntryHash(node) end)
    if ok and h then
        local n = tonumber(tostring(h))
        if n then return n end
        return h
    end
    return 0
end

local function entryState(jm, node)
    local ok, s = pcall(function() return jm:GetEntryState(node) end)
    if ok and s then return enumInt(s) end
    return 0
end

local function entryTracked(jm, node)
    local ok, tracked = pcall(function() return jm:IsEntryTracked(node) end)
    if ok and tracked then return 1 end
    return 0
end

local function entryTitle(jm, node)
    local r
    local ok = pcall(function() r = node:GetTitle(jm) end)
    if ok and r and r ~= "" then
        local raw = tostring(r)
        return localize(raw), raw
    end
    ok = pcall(function() r = node:GetTitle() end)
    if ok and r and r ~= "" then
        local raw = tostring(r)
        return localize(raw), raw
    end
    ok = pcall(function() r = node:GetDescription(jm) end)
    if ok and r and r ~= "" then
        local raw = tostring(r)
        return localize(raw), raw
    end
    ok = pcall(function() r = node:GetDescription() end)
    if ok and r and r ~= "" then
        local raw = tostring(r)
        return localize(raw), raw
    end
    ok = pcall(function() r = node.title end)
    if ok and r and r ~= "" then
        local raw = tostring(r)
        return localize(raw), raw
    end
    return "", ""
end

local function entryTitleText(jm, node)
    local r
    local ok = pcall(function() r = node:GetTitle(jm) end)
    if ok and r and r ~= "" then
        local raw = tostring(r)
        return localize(raw), raw
    end
    ok = pcall(function() r = node:GetTitle() end)
    if ok and r and r ~= "" then
        local raw = tostring(r)
        return localize(raw), raw
    end
    ok = pcall(function() r = node.title end)
    if ok and r and r ~= "" then
        local raw = tostring(r)
        return localize(raw), raw
    end
    return "", ""
end

local function entryDescriptionText(jm, node)
    local r
    local ok = pcall(function() r = node:GetDescription(jm) end)
    if ok and r and r ~= "" then
        local raw = tostring(r)
        return localize(raw), raw
    end
    ok = pcall(function() r = node:GetDescription() end)
    if ok and r and r ~= "" then
        local raw = tostring(r)
        return localize(raw), raw
    end
    return "", ""
end

local function entryTextFields(jm, node)
    local title, titleRaw = entryTitleText(jm, node)
    local description, descriptionRaw = entryDescriptionText(jm, node)
    if title == "" and description ~= "" then
        title = description
        titleRaw = descriptionRaw
    end
    return title, titleRaw, description, descriptionRaw
end

-- 走到 journal root（gameJournalRootFolderEntry）
-- root 节点 hash 固定是 0，可以直接用 GetEntry(0) 拿；没拿到再回退到 tracked 向上爬
local function findJournalRoot(jm)
    local _, byHash = pcall(function() return jm:GetEntry(0) end)
    if byHash then return byHash end

    local cur = jm:GetTrackedEntry()
    if not cur then return nil end
    for _ = 1, 16 do
        local _, p = pcall(function() return jm:GetParentEntry(cur) end)
        if not p then return cur end
        cur = p
    end
    return cur
end

-- 收集所有 gameJournalQuest 节点；可选 onlyActive=true 只要 state==Active
function collectQuests(opts)
    opts = opts or {}
    local onlyActive = opts.onlyActive
    local jm = Game.GetJournalManager()
    if not jm then return {} end
    local root = findJournalRoot(jm)
    if not root then return {} end

    local stateAny = gameJournalRequestStateFilter.new()
    stateAny.inactive, stateAny.active, stateAny.succeeded, stateAny.failed = true,true,true,true

    local out = {}
    local function walk(node, depth)
        if depth > 8 then return end
        local cls = classOf(node)
        if cls == "gameJournalQuest" then
            local state = enumInt(jm:GetEntryState(node))
            if (not onlyActive) or state == 2 then
                local _, raw = pcall(function() return node:GetTitle(jm) end)
                local rawTitle = tostring(raw or "")
                table.insert(out, {
                    hash      = jm:GetEntryHash(node),
                    state     = state,
                    qtype     = enumInt(jm:GetQuestType(node)),
                    title     = localize(rawTitle),
                    title_raw = rawTitle,
                })
            end
            return
        end
        local _, kids = pcall(function() return jm:GetChildren(node, stateAny) end)
        if kids then
            for _, k in ipairs(kids) do walk(k, depth + 1) end
        end
    end
    walk(root, 0)
    return out
end

-- 收集 active quest 下的 quest / phase / objective 节点，用来诊断子进度。
function collectJournalEntries(opts)
    opts = opts or {}
    local onlyActiveQuest = opts.onlyActiveQuest ~= false
    local jm = Game.GetJournalManager()
    if not jm then return {} end
    local root = findJournalRoot(jm)
    if not root then return {} end

    local stateAny = gameJournalRequestStateFilter.new()
    stateAny.inactive, stateAny.active, stateAny.succeeded, stateAny.failed = true,true,true,true

    local out = {}
    local function addEntry(node, depth, parent, quest, phase)
        local cls = classOf(node)
        local title, titleRaw, description, descriptionRaw = entryTextFields(jm, node)
        local _, kids = pcall(function() return jm:GetChildren(node, stateAny) end)
        kids = kids or {}
        local questType = quest and quest.type or nil
        if cls == "gameJournalQuest" then
            local ok, qtype = pcall(function() return jm:GetQuestType(node) end)
            if ok and qtype then questType = enumInt(qtype) end
        end
        table.insert(out, {
            hash = entryHash(jm, node),
            class = cls,
            state = entryState(jm, node),
            title = title,
            title_raw = titleRaw,
            description = description,
            description_raw = descriptionRaw,
            depth = depth,
            parent_hash = parent and parent.hash or nil,
            parent_class = parent and parent.class or nil,
            quest_type = questType,
            quest_hash = quest and quest.hash or nil,
            quest_title = quest and quest.title or nil,
            phase_hash = phase and phase.hash or nil,
            phase_title = phase and phase.title or nil,
            tracked = entryTracked(jm, node),
            child_count = #kids,
        })
        return kids
    end

    local function walk(node, depth, parent, quest, phase, includeSubtree)
        if depth > 10 then return end
        local cls = classOf(node)
        local state = entryState(jm, node)

        local nextQuest = quest
        local nextPhase = phase
        local nextInclude = includeSubtree

        if cls == "gameJournalQuest" then
            local title = entryTitle(jm, node)
            local qtype = nil
            local ok, rawType = pcall(function() return jm:GetQuestType(node) end)
            if ok and rawType then qtype = enumInt(rawType) end
            nextQuest = {hash = entryHash(jm, node), title = title, type = qtype}
            nextPhase = nil
            nextInclude = (not onlyActiveQuest) or state == 2
        elseif cls == "gameJournalQuestPhase" then
            local title = entryTitle(jm, node)
            nextPhase = {hash = entryHash(jm, node), title = title}
        end

        local parentInfo = nil
        if parent then
            parentInfo = {hash = parent.hash, class = parent.class}
        end

        local kids = nil
        if nextInclude and (
            cls == "gameJournalQuest"
            or cls == "gameJournalQuestPhase"
            or cls == "gameJournalQuestObjective"
        ) then
            kids = addEntry(node, depth, parentInfo, nextQuest, nextPhase)
        else
            local _, childRows = pcall(function() return jm:GetChildren(node, stateAny) end)
            kids = childRows or {}
        end

        local thisParent = {hash = entryHash(jm, node), class = cls}
        for _, k in ipairs(kids) do
            walk(k, depth + 1, thisParent, nextQuest, nextPhase, nextInclude)
        end
    end

    walk(root, 0, nil, nil, nil, false)
    return out
end

local function entryInfo(jm, node)
    if not node then return nil end
    local title, titleRaw = entryTitle(jm, node)
    return {
        hash = entryHash(jm, node),
        class = classOf(node),
        state = entryState(jm, node),
        title = title,
        title_raw = titleRaw,
        tracked = entryTracked(jm, node),
    }
end

-- 轻量读取当前追踪 entry，并向上补齐 objective/phase/quest context。
-- 这条路径不遍历整棵 journal tree，适合高频事件检测。
function collectTrackedObjective()
    local jm = Game.GetJournalManager()
    if not jm then return nil end

    local ok, tracked = pcall(function() return jm:GetTrackedEntry() end)
    if not ok or not tracked then return nil end

    local trackedInfo = entryInfo(jm, tracked)
    local objective = nil
    local phase = nil
    local quest = nil

    local cur = tracked
    for _ = 1, 16 do
        local info = entryInfo(jm, cur)
        if info.class == "gameJournalQuestObjective" and not objective then
            objective = info
        elseif info.class == "gameJournalQuestPhase" and not phase then
            phase = info
        elseif info.class == "gameJournalQuest" and not quest then
            quest = info
            break
        end

        local parentOk, parent = pcall(function() return jm:GetParentEntry(cur) end)
        if not parentOk or not parent then break end
        cur = parent
    end

    return {
        tracked = trackedInfo,
        objective = objective,
        phase = phase,
        quest = quest,
    }
end

local function jsonNumberOrNull(value)
    if value == nil then return "null" end
    local n = tonumber(value)
    if n then return tostring(n) end
    local digits = tostring(value):match("^(-?%d+)")
    if digits then return digits end
    return "null"
end

local function entryInfoJson(info)
    if not info then return "null" end
    return string.format(
        '{"hash":%s,"class":"%s","state":%s,"title":"%s","title_raw":"%s","tracked":%d}',
        jsonNumberOrNull(info.hash),
        js(info.class),
        jsonNumberOrNull(info.state),
        js(info.title),
        js(info.title_raw),
        info.tracked or 0
    )
end

local function trackedObjectiveJson(snapshot)
    return table.concat({
        '{"tracked":', entryInfoJson(snapshot and snapshot.tracked),
        ',"objective":', entryInfoJson(snapshot and snapshot.objective),
        ',"phase":', entryInfoJson(snapshot and snapshot.phase),
        ',"quest":', entryInfoJson(snapshot and snapshot.quest),
        '}',
    })
end

local function gameTimeSeconds()
    local gameTime = Game.GetTimeSystem():GetGameTime()
    return gameTime:Hours() * 3600 + gameTime:Minutes() * 60 + gameTime:Seconds()
end

function gameTimeSnapshot()
    local okTimeSystem, timeSystem = pcall(function()
        return Game.GetTimeSystem()
    end)
    if not okTimeSystem or timeSystem == nil then return nil end

    local okGameTime, gameTime = pcall(function()
        return timeSystem:GetGameTime()
    end)
    if not okGameTime or gameTime == nil then return nil end

    local days = 0
    local hours = 0
    local minutes = 0
    local seconds = 0
    local okDays, daysValue = pcall(function() return gameTime:Days() end)
    if okDays and daysValue ~= nil then days = tonumber(daysValue) or 0 end
    local okHours, hoursValue = pcall(function() return gameTime:Hours() end)
    if okHours and hoursValue ~= nil then hours = tonumber(hoursValue) or 0 end
    local okMinutes, minutesValue = pcall(function() return gameTime:Minutes() end)
    if okMinutes and minutesValue ~= nil then minutes = tonumber(minutesValue) or 0 end
    local okSeconds, secondsValue = pcall(function() return gameTime:Seconds() end)
    if okSeconds and secondsValue ~= nil then seconds = tonumber(secondsValue) or 0 end

    days = math.floor(days)
    hours = math.floor(hours)
    minutes = math.floor(minutes)
    seconds = math.floor(seconds)
    local total = days * 86400 + hours * 3600 + minutes * 60 + seconds
    local timeText = string.format("day%d %02d:%02d:%02d", days, hours, minutes, seconds)
    return {
        total_seconds = total,
        day = days,
        hour = hours,
        minute = minutes,
        second = seconds,
        text = timeText,
    }
end

function timeSkipRealSeconds()
    if os and os.clock then
        local okClock, clockValue = pcall(function() return os.clock() end)
        if okClock and clockValue ~= nil then return tonumber(clockValue) or 0 end
    end
    if os and os.time then
        local okTime, timeValue = pcall(function() return os.time() end)
        if okTime and timeValue ~= nil then return tonumber(timeValue) or 0 end
    end
    return 0
end

function resetTimeSkipSample()
    timeSkipTimer = 0
    timeSkipWallTime = timeSkipRealSeconds()
    timeSkipCandidate = nil
    timeSkipLastSample = gameTimeSnapshot()
    if timeSkipLastSample ~= nil then
        timeSkipLastSample.wall_time = timeSkipWallTime
    end
end

function markBridgeTimeChange()
    timeSkipSuppressUntil = monotonicSeconds() + TIME_SKIP_BRIDGE_SUPPRESS_SECONDS
    timeSkipWallTime = timeSkipRealSeconds()
    timeSkipCandidate = nil
    timeSkipLastSample = gameTimeSnapshot()
    if timeSkipLastSample ~= nil then
        timeSkipLastSample.wall_time = timeSkipWallTime
    end
end

function timeSkipDeltaSeconds(previous, current)
    if previous == nil or current == nil then return nil end
    local delta = (current.total_seconds or 0) - (previous.total_seconds or 0)
    if delta < 0 then
        delta = delta + 86400
    end
    return delta
end

function appendTimeSkipEvent(previous, current, delta, source, realDelta, rate)
    if previous == nil or current == nil or delta == nil then return false end
    if delta < TIME_SKIP_MIN_DELTA_SECONDS then return false end

    appendEventRows({
        {
            event = "time_skipped",
            from_time = previous.text,
            to_time = current.text,
            from_total_seconds = previous.total_seconds,
            to_total_seconds = current.total_seconds,
            delta_seconds = delta,
            delta_minutes = math.floor((delta / 60) + 0.5),
            real_delta_seconds = realDelta,
            time_rate = rate,
            source = source or "GameTime.poll",
        }
    }, "time-skip-events")
    return true
end

function updateTimeSkipCandidate(previous, current, delta)
    if previous == nil or current == nil or delta == nil or delta <= 0 then return end

    if timeSkipCandidate == nil then
        timeSkipCandidate = {
            from = previous,
            to = current,
            delta = delta,
            first_wall_time = previous.wall_time or timeSkipWallTime,
            last_wall_time = current.wall_time or timeSkipWallTime,
        }
        return
    end

    timeSkipCandidate.to = current
    timeSkipCandidate.delta = (timeSkipCandidate.delta or 0) + delta
    timeSkipCandidate.last_wall_time = current.wall_time or timeSkipWallTime
end

function flushTimeSkipCandidate(source)
    if timeSkipCandidate == nil then return false end

    local candidate = timeSkipCandidate
    timeSkipCandidate = nil
    local realDelta = nil
    local rate = nil
    if candidate.first_wall_time ~= nil and candidate.last_wall_time ~= nil then
        realDelta = candidate.last_wall_time - candidate.first_wall_time
        if realDelta and realDelta > 0 then
            rate = (candidate.delta or 0) / realDelta
        end
    end
    return appendTimeSkipEvent(candidate.from, candidate.to, candidate.delta, source or "GameTime.accumulated_poll", realDelta, rate)
end

function observeTimeSkipSnapshot(current, immediateSource, accumulatedSource)
    if current == nil then return end
    if current.wall_time == nil then
        timeSkipWallTime = timeSkipRealSeconds()
    else
        timeSkipWallTime = current.wall_time
    end
    current.wall_time = timeSkipWallTime

    if timeSkipLastSample == nil then
        timeSkipLastSample = current
        return
    end

    local previous = timeSkipLastSample
    timeSkipLastSample = current
    if monotonicSeconds() < (timeSkipSuppressUntil or 0) then
        timeSkipCandidate = nil
        return
    end

    local delta = timeSkipDeltaSeconds(previous, current)
    if delta == nil then return end

    local wallDelta = (current.wall_time or 0) - (previous.wall_time or 0)
    local rate = 0
    if wallDelta > 0 then
        rate = delta / wallDelta
    end
    timeSkipLastDeltaSeconds = delta
    timeSkipLastRealDeltaSeconds = wallDelta
    timeSkipLastRate = rate

    if delta >= TIME_SKIP_MIN_DELTA_SECONDS then
        timeSkipCandidate = nil
        appendTimeSkipEvent(
            previous,
            current,
            delta,
            immediateSource or "GameTime.direct_set",
            wallDelta,
            rate
        )
        return
    end

    local isFastForward = delta >= TIME_SKIP_MIN_DELTA_SECONDS
        or (delta > 0 and wallDelta > 0 and rate >= TIME_SKIP_FAST_RATE_SECONDS_PER_REAL_SECOND)

    if isFastForward then
        updateTimeSkipCandidate(previous, current, delta)
        if timeSkipCandidate ~= nil and (timeSkipCandidate.delta or 0) >= TIME_SKIP_MIN_DELTA_SECONDS then
            flushTimeSkipCandidate(accumulatedSource or immediateSource or "GameTime.wall_clock_accumulated_poll")
        end
        return
    end

    if timeSkipCandidate ~= nil then
        local idleSeconds = (current.wall_time or 0) - (timeSkipCandidate.last_wall_time or 0)
        if delta <= 0 or idleSeconds >= TIME_SKIP_WINDOW_IDLE_SECONDS then
            flushTimeSkipCandidate(accumulatedSource or "GameTime.wall_clock_accumulated_poll")
        end
    end
end

function pollTimeSkipEvent()
    local current = gameTimeSnapshot()
    observeTimeSkipSnapshot(current, "GameTime.wall_clock_poll", "GameTime.wall_clock_accumulated_poll")
end

local EVENT_FIELD_ORDER = {
    "event", "hash", "title", "class", "state",
    "module", "kit_event",
    "from", "to", "from_hash", "from_title", "from_class",
    "from_time", "to_time", "from_total_seconds", "to_total_seconds",
    "delta_seconds", "delta_minutes", "real_delta_seconds", "time_rate",
    "to_hash", "to_title", "to_class",
    "tracked_hash", "tracked_title", "tracked_class", "tracked_state",
    "objective_hash", "objective_title", "objective_class", "objective_state",
    "phase_hash", "phase_title", "quest_hash", "quest_title",
    "qtype", "type", "request",
    "is_in_menu",
    "menu", "submenu", "from_menu", "from_submenu", "scenario", "raw_item",
    "last_menu", "last_submenu", "context", "last_context", "camera", "last_camera",
    "braindance_mode", "braindance_layer", "braindance_action", "braindance_context",
    "is_loaded", "is_menu", "is_loading", "is_default", "is_scene",
    "is_scanner", "is_quick_hack", "is_popup", "is_wheel", "is_device",
    "is_vehicle", "is_fast_travel", "is_braindance", "is_cyberspace",
    "is_johnny", "is_possessed", "is_flashback", "is_photo", "is_shard",
    "is_tutorial", "is_editor", "is_paused", "is_blurred", "is_dead",
    "is_in_combat", "combat_state", "combat_source",
    "is_in_vehicle", "vehicle_camera", "vehicle_role", "vehicle_can_control", "vehicle_source",
    "is_hacking_ui", "hacking_context", "hacking_source",
    "ui_text_kind", "ui_text", "ui_text_raw", "ui_text_arg_index", "ui_text_source", "ui_text_object_debug",
    "ui_text_seq", "ui_text_history",
    "scan_name", "scan_kind",
    "available_actions", "available_action_count", "primary_action",
    "quickhack_action_confidence", "quickhack_action_source",
    "quickhack_data_name", "quickhack_data_action_id", "quickhack_data_record_id",
    "quickhack_data_action_record_id", "quickhack_data_target_id",
    "quickhack_data_target_name", "quickhack_data_debug",
    "target_id", "target_name", "target_class", "target_record_id", "target_groups",
    "target_x", "target_y", "target_z", "is_target_enemy", "target_confidence",
    "scene_tier",
    "choice_idx", "choice_global_idx", "choice_text", "choice_caption", "choice_tweakdb_name",
    "choice_tweakdb_id", "choice_type", "visualizer_type", "is_success",
    "choice_hub_id", "choice_hub_title", "choice_localized_name",
    "choice_input_action", "choice_source", "choice_resolved", "choice_is_dialog",
    "choice_debug_reason", "choice_debug_value_type", "choice_debug_value",
    "choice_debug_cache_source", "choice_debug_cache_hub_count",
    "choice_debug_cache_active_hub_id", "choice_debug_cache_selected_index",
    "choice_debug_cache_active_count", "choice_debug_cache_global_count",
    "choice_debug_state_has_data", "choice_debug_state_data_type",
    "call_phase", "call_phase_raw", "call_mode", "call_mode_raw",
    "call_visuals", "call_visuals_raw", "is_audio_call",
    "is_player_calling", "is_player_triggered", "is_rejectable", "show_avatar",
    "contact_id", "contact_name", "caller", "addressee",
    "is_phone_call_active", "phone_status_effect",
    "attribute_type", "perk_type", "level_type", "owner_id",
    "save_timestamp", "session_key", "is_temporary",
    "save_index", "save_name", "save_location", "save_quest",
    "entity_id", "entity_name", "entity_class", "is_enemy", "enemy_confidence",
    "kill_confirmed", "kill_number", "target_groups",
    "radius", "player_x", "player_y", "player_z", "npc_x", "npc_y", "npc_z",
    "timestamp",
    "slot", "slot_index", "from_item_id", "to_item_id",
    "item_kind", "item_id", "qty", "equipment_source",
    "action_name", "normalized_action", "action_type", "action_value", "action_object",
    "from_x", "from_y", "from_z", "to_x", "to_y", "to_z",
    "from_point_id", "from_point_name", "from_point_district",
    "to_point_id", "to_point_name", "to_point_district",
    "distance", "duration_ms", "source", "game_time",
}

local function appendJsonField(chunks, first, key, value)
    if not first then table.insert(chunks, ",") end
    table.insert(chunks, '"' .. key .. '":')
    if value == nil then
        table.insert(chunks, "null")
    elseif type(value) == "number" then
        table.insert(chunks, tostring(value))
    elseif type(value) == "boolean" then
        table.insert(chunks, value and "true" or "false")
    else
        table.insert(chunks, '"' .. js(value) .. '"')
    end
    return false
end

local function eventToJson(event)
    local chunks = {"{"}
    local first = true
    local seen = {}
    for _, key in ipairs(EVENT_FIELD_ORDER) do
        if event[key] ~= nil then
            first = appendJsonField(chunks, first, key, event[key])
            seen[key] = true
        end
    end
    for key, value in pairs(event) do
        if not seen[key] then
            first = appendJsonField(chunks, first, key, value)
        end
    end
    table.insert(chunks, "}")
    return table.concat(chunks)
end

local function appendEventRows(events, label)
    if #events == 0 then return end
    local gt = gameTimeSeconds()
    local f = io.open("events.jsonl", "a")
    if not f then return end
    for _, event in ipairs(events) do
        event.game_time = event.game_time or gt
        f:write(eventToJson(event))
        f:write("\n")
    end
    f:close()
    if label then
        print(string.format("[%s] %d events written", label, #events))
    end
end

local BLACKBOARD_DISCOVERY_TERMS = {
    "ui",
    "menu",
    "map",
    "journal",
    "inventory",
    "craft",
    "character",
    "cyberware",
    "backpack",
    "stats",
    "hub",
    "screen",
    "modal",
    "popup",
    "vendor",
    "radial",
    "vehicle",
    "mounted",
}

local BLACKBOARD_DEF_CANDIDATES = {
    "UI_System",
    "UI_Hud",
    "UI_Hub",
    "UI_HubMenu",
    "UI_Menu",
    "UI_MainMenu",
    "UI_InGameMenu",
    "UI_MenuScenario",
    "UI_GameContext",
    "UI_Input",
    "UI_Map",
    "UI_WorldMap",
    "UI_Inventory",
    "UI_Journal",
    "UI_Equipment",
    "UI_Crafting",
    "UI_Stats",
    "UI_Character",
    "UI_Cyberware",
    "UI_Vendor",
    "UI_Popup",
    "UI_RadialWheel",
    "UI_QuickSlotsData",
    "UI_Combat",
    "UI_ActiveVehicleData",
    "UI_Scanner",
    "UI_Notifications",
    "UI_Nameplate",
    "UI_Interactions",
    "UIGameContext",
    "MenuScenario",
    "PlayerStateMachine",
    "DeviceTakeControl",
    "VehicleSummonData",
    "FastTravel",
    "Phone",
    "PhotoMode",
    "RadialWheel",
    "HudManager",
    "Braindance",
    "Shard",
    "Tutorial",
}

local BLACKBOARD_FIELD_CANDIDATES = {
    "IsMenuOpen",
    "IsInMenu",
    "IsOpen",
    "IsEnabled",
    "IsVisible",
    "MenuName",
    "CurrentMenuName",
    "ActiveMenuName",
    "CurrentMenu",
    "ActiveMenu",
    "OpenedMenu",
    "OpenMenu",
    "MenuState",
    "MenuMode",
    "MenuEvent",
    "MenuScenario",
    "CurrentScreen",
    "ActiveScreen",
    "CurrentScreenName",
    "ActiveScreenName",
    "ScreenName",
    "ScreenState",
    "CurrentPage",
    "ActivePage",
    "PageName",
    "PageState",
    "CurrentTab",
    "ActiveTab",
    "SelectedTab",
    "TabName",
    "CurrentPanel",
    "ActivePanel",
    "PanelName",
    "Context",
    "GameContext",
    "Root",
    "CurrentRoot",
    "ActiveRoot",
    "Scene",
    "Popup",
    "ModalPopup",
    "RadialWheel",
    "WorldMap",
    "Inventory",
    "Journal",
    "Cyberware",
    "Character",
    "Crafting",
    "Stats",
    "Backpack",
    "Perks",
    "Skills",
    "HubMenu",
    "IsHubMenuOpen",
    "IsMapOpen",
    "IsInventoryOpen",
    "IsJournalOpen",
    "IsCharacterOpen",
    "IsCraftingOpen",
    "IsBackpackOpen",
    "IsCyberwareOpen",
    "LastMenuEvent",
    "IsInCombat",
    "InCombat",
    "Combat",
    "CombatState",
    "IsPlayerMounted",
    "IsTPPCameraOn",
    "SceneTier",
    "UpperBody",
    "Locomotion",
    "Stance",
}

local UI_BLACKBOARD_SNAPSHOT_FIELDS = {
    {def = "UI_System", field = "IsInMenu"},
}

local UI_BLACKBOARD_READER_METHODS = {
    "GetBool",
    "GetInt",
    "GetUint",
    "GetFloat",
    "GetString",
    "GetName",
    "GetVariant",
}

QUICK_SLOT_BLACKBOARD_DEF_CANDIDATES = {
    "UI_QuickSlotsData",
    "UI_Hud",
}

QUICK_SLOT_BLACKBOARD_FIELD_CANDIDATES = {
    "ActiveConsumable",
    "ActiveConsumableData",
    "ActiveConsumableItem",
    "ActiveConsumableItemData",
    "ActiveGadget",
    "ActiveGadgetData",
    "ActiveGadgetItem",
    "ActiveGadgetItemData",
    "CombatGadget",
    "CombatGadgetCharge",
    "CombatGadgetCharges",
    "CombatGadgetCooldown",
    "CombatGadgetCooldownDuration",
    "CombatGadgetCooldownEndTime",
    "CombatGadgetCooldownPercent",
    "CombatGadgetCooldownRemaining",
    "CombatGadgetCooldownStartTime",
    "CombatGadgetCooldownTime",
    "CombatGadgetData",
    "CombatGadgetReady",
    "Consumable",
    "ConsumableCharge",
    "ConsumableCharges",
    "ConsumableCooldown",
    "ConsumableCooldownDuration",
    "ConsumableCooldownEndTime",
    "ConsumableCooldownPercent",
    "ConsumableCooldownRemaining",
    "ConsumableCooldownStartTime",
    "ConsumableCooldownTime",
    "ConsumableData",
    "ConsumableItem",
    "ConsumableItemData",
    "ConsumableReady",
    "ConsumableSlot",
    "ConsumableSlotData",
    "CurrentCombatGadgetCooldown",
    "CurrentConsumableCooldown",
    "CurrentGadgetCooldown",
    "CurrentHealingItemCooldown",
    "CurrentQuickSlot",
    "CurrentQuickSlotData",
    "Gadget",
    "GadgetCharge",
    "GadgetCharges",
    "GadgetCooldown",
    "GadgetCooldownDuration",
    "GadgetCooldownEndTime",
    "GadgetCooldownPercent",
    "GadgetCooldownRemaining",
    "GadgetCooldownStartTime",
    "GadgetCooldownTime",
    "GadgetData",
    "GadgetItem",
    "GadgetItemData",
    "GadgetReady",
    "GadgetSlot",
    "GadgetSlotData",
    "Grenade",
    "GrenadeCharge",
    "GrenadeCharges",
    "GrenadeCooldown",
    "GrenadeCooldownDuration",
    "GrenadeCooldownEndTime",
    "GrenadeCooldownPercent",
    "GrenadeCooldownRemaining",
    "GrenadeCooldownStartTime",
    "GrenadeCooldownTime",
    "GrenadeData",
    "GrenadeReady",
    "HealingItem",
    "HealingItemCharge",
    "HealingItemCharges",
    "HealingItemCooldown",
    "HealingItemCooldownDuration",
    "HealingItemCooldownEndTime",
    "HealingItemCooldownPercent",
    "HealingItemCooldownRemaining",
    "HealingItemCooldownStartTime",
    "HealingItemCooldownTime",
    "HealingItemData",
    "HealingItemReady",
    "HasConsumable",
    "HasGadget",
    "HasHealingItem",
    "HasQuickSlotItem",
    "IsCombatGadgetAvailable",
    "IsCombatGadgetBlocked",
    "IsCombatGadgetReady",
    "IsConsumableAvailable",
    "IsConsumableBlocked",
    "IsConsumableEnabled",
    "IsConsumableReady",
    "IsGadgetAvailable",
    "IsGadgetBlocked",
    "IsGadgetEnabled",
    "IsGadgetReady",
    "IsGrenadeAvailable",
    "IsGrenadeBlocked",
    "IsGrenadeReady",
    "IsHealingItemAvailable",
    "IsHealingItemBlocked",
    "IsHealingItemReady",
    "QuickSlot",
    "QuickSlotData",
    "QuickSlotItem",
    "QuickSlots",
    "QuickSlotsData",
    "SelectedConsumable",
    "SelectedConsumableData",
    "SelectedGadget",
    "SelectedGadgetData",
    "SelectedHealingItem",
    "SelectedQuickSlot",
    "SelectedQuickSlotData",
    "activeConsumable",
    "activeGadget",
    "combatGadget",
    "combatGadgetCharge",
    "combatGadgetCharges",
    "combatGadgetCooldown",
    "combatGadgetCooldownRemaining",
    "consumable",
    "consumableCharge",
    "consumableCharges",
    "consumableCooldown",
    "consumableCooldownRemaining",
    "consumableData",
    "currentConsumableCooldown",
    "currentGadgetCooldown",
    "gadget",
    "gadgetCharge",
    "gadgetCharges",
    "gadgetCooldown",
    "gadgetCooldownRemaining",
    "gadgetData",
    "grenade",
    "grenadeCharge",
    "grenadeCharges",
    "grenadeCooldown",
    "grenadeCooldownRemaining",
    "healingItem",
    "healingItemCharge",
    "healingItemCharges",
    "healingItemCooldown",
    "healingItemCooldownRemaining",
    "quickSlot",
    "quickSlotData",
    "quickSlots",
    "quickSlotsData",
    "selectedConsumable",
    "selectedGadget",
}

local function discoveryTermMatches(text)
    local haystack = tostring(text or ""):lower()
    for _, term in ipairs(BLACKBOARD_DISCOVERY_TERMS) do
        if haystack:find(term, 1, true) then return true end
    end
    return false
end

local function appendUiDiscoveryRow(row)
    local okTime, gt = pcall(gameTimeSeconds)
    if okTime then row.game_time = row.game_time or gt end

    local f = io.open("ui_discovery.jsonl", "a")
    if not f then return end
    f:write(eventToJson(row))
    f:write("\n")
    f:close()
end

function startUiDiscovery()
    uiDiscoveryEnabled = true
    lastUiDiscoveryActionByKey = {}
    writeFileAtomic("ui_discovery.jsonl", "")
    appendUiDiscoveryRow({
        event = "ui_discovery_start",
        source = "command",
    })
    return "OK"
end

function stopUiDiscovery()
    appendUiDiscoveryRow({
        event = "ui_discovery_stop",
        source = "command",
    })
    uiDiscoveryEnabled = false
    return "OK"
end

function appendUiDiscoveryAction(action)
    if not uiDiscoveryEnabled or not action then return end

    local actionName = actionNameString(action)
    local actionType = actionTypeString(action)
    local actionValue = actionValueNumber(action)
    local menu, submenu = classifyUiAction(actionName)
    local normalizedAction = normalizeActionName(actionName)

    if not shouldRecordDiscoveryAction(actionName, actionType) then return end

    local dedupeKey = table.concat({
        tostring(actionName or ""),
        tostring(actionType or ""),
        tostring(actionValue or ""),
    }, "|")
    local now = monotonicSeconds()
    local previous = lastUiDiscoveryActionByKey[dedupeKey]
    if previous and (now - previous) < UI_DISCOVERY_DEDUPE_SECONDS then return end
    lastUiDiscoveryActionByKey[dedupeKey] = now

    appendUiDiscoveryRow({
        event = "ui_discovery_action",
        menu = menu,
        submenu = submenu,
        action_name = actionName,
        normalized_action = normalizedAction,
        action_type = actionType,
        action_value = actionValue,
        action_object = tostring(action),
        source = "PlayerPuppet.OnAction",
    })
end

local function kitSignalScalar(value)
    if value == nil then return nil end
    local valueType = type(value)
    if valueType == "number" or valueType == "boolean" or valueType == "string" then
        return value
    end

    if valueType == "userdata" or valueType == "table" then
        local okEnumValue, enumValue = pcall(function()
            return value.value
        end)
        if okEnumValue and enumValue ~= nil then return tostring(enumValue) end
    end

    return tostring(value)
end

local function appendKitSignalRawRow(row)
    local okTime, gt = pcall(gameTimeSeconds)
    if okTime then row.game_time = row.game_time or gt end

    local f = io.open("kit_signals.jsonl", "a")
    if f then
        f:write(eventToJson(row))
        f:write("\n")
        f:close()
    end
end

local function addKitField(row, targetKey, state, sourceKey)
    local value = kitSignalScalar(state[sourceKey or targetKey])
    if value ~= nil then row[targetKey] = value end
end

local function appendKitSignalState(moduleName, state)
    if not kitSignalsEnabled or type(state) ~= "table" then return end

    local row = {
        event = "kit_signal",
        module = moduleName,
        kit_event = kitSignalScalar(state.event),
        source = "cp2077-cet-kit",
    }

    addKitField(row, "menu", state, "menu")
    addKitField(row, "submenu", state, "submenu")
    addKitField(row, "last_menu", state, "lastMenu")
    addKitField(row, "last_submenu", state, "lastSubmenu")
    addKitField(row, "context", state, "context")
    addKitField(row, "last_context", state, "lastContext")
    addKitField(row, "camera", state, "camera")
    addKitField(row, "last_camera", state, "lastCamera")

    addKitField(row, "is_loaded", state, "isLoaded")
    addKitField(row, "is_menu", state, "isMenu")
    addKitField(row, "is_loading", state, "isLoading")
    addKitField(row, "is_default", state, "isDefault")
    addKitField(row, "is_scene", state, "isScene")
    addKitField(row, "is_scanner", state, "isScanner")
    addKitField(row, "is_quick_hack", state, "isQuickHack")
    addKitField(row, "is_popup", state, "isPopup")
    addKitField(row, "is_wheel", state, "isWheel")
    addKitField(row, "is_device", state, "isDevice")
    addKitField(row, "is_vehicle", state, "isVehicle")
    addKitField(row, "is_fast_travel", state, "isFastTravel")
    addKitField(row, "is_braindance", state, "isBraindance")
    addKitField(row, "is_cyberspace", state, "isCyberspace")
    addKitField(row, "is_johnny", state, "isJohnny")
    addKitField(row, "is_possessed", state, "isPossessed")
    addKitField(row, "is_flashback", state, "isFlashback")
    addKitField(row, "is_photo", state, "isPhoto")
    addKitField(row, "is_shard", state, "isShard")
    addKitField(row, "is_tutorial", state, "isTutorial")
    addKitField(row, "is_editor", state, "isEditor")
    addKitField(row, "is_paused", state, "isPaused")
    addKitField(row, "is_blurred", state, "isBlurred")
    addKitField(row, "is_dead", state, "isDead")
    addKitField(row, "timestamp", state, "timestamp")
    addKitField(row, "session_key", state, "sessionKey")

    appendKitSignalRawRow(row)
    appendEventRows({row})
end

local function addGameSessionField(row, targetKey, state, sourceKey)
    local value = kitSignalScalar(state[sourceKey or targetKey])
    if value ~= nil then row[targetKey] = value end
end

local function appendGameSessionSignal(eventName, state, source)
    state = state or {}
    local row = {
        event = eventName,
        source = source or "GameSession",
    }

    addGameSessionField(row, "save_timestamp", state, "timestamp")
    addGameSessionField(row, "session_key", state, "sessionKey")
    addGameSessionField(row, "is_temporary", state, "isTemporary")
    addGameSessionField(row, "save_index", state, "saveIndex")
    addGameSessionField(row, "save_name", state, "saveName")
    addGameSessionField(row, "save_location", state, "saveLocation")
    addGameSessionField(row, "save_quest", state, "saveQuest")
    addGameSessionField(row, "is_loaded", state, "isLoaded")
    addGameSessionField(row, "is_paused", state, "isPaused")
    addGameSessionField(row, "is_blurred", state, "isBlurred")
    addGameSessionField(row, "is_dead", state, "isDead")

    appendEventRows({row}, "game-session-events")
    if eventName == "game_session_started" or eventName == "save_loaded" then
        gameSessionActive = true
        developmentLevelCache = nil
        developmentLevelPollTimer = 0
        pcall(resetTimeSkipSample)
    elseif eventName == "game_session_ended" then
        gameSessionActive = false
        developmentLevelCache = nil
        developmentLevelPollTimer = 0
        timeSkipLastSample = nil
        timeSkipCandidate = nil
    end
end

function registerGameSessionSignalObservers()
    if gameSessionSignalsRegistered then return true, "OK" end

    local okSessionRequire, GameSession = pcall(require, "GameSession")
    if not okSessionRequire or not GameSession then
        return false, "GameSession require failed: " .. tostring(GameSession)
    end

    local function observeSessionEvent(sessionEvent, eventName)
        local okObserve, observeErr = pcall(function()
            GameSession.Observe(sessionEvent, function(state)
                pcall(appendGameSessionSignal, eventName, state, "GameSession." .. tostring(sessionEvent))
            end)
        end)
        if not okObserve then
            return false, tostring(observeErr)
        end
        return true, "OK"
    end

    local okStart, errStart = observeSessionEvent(GameSession.Event.Start, "game_session_started")
    if not okStart then return false, errStart end
    local okEnd, errEnd = observeSessionEvent(GameSession.Event.End, "game_session_ended")
    if not okEnd then return false, errEnd end
    local okLoad, errLoad = observeSessionEvent(GameSession.Event.Load, "save_loaded")
    if not okLoad then return false, errLoad end
    local okSave, errSave = observeSessionEvent(GameSession.Event.Save, "game_saved")
    if not okSave then return false, errSave end

    gameSessionSignalsRegistered = true
    return true, "OK"
end

function registerKitSignalObservers()
    if kitSignalsRegistered then return true, "OK" end

    local okUiRequire, GameUI = pcall(require, "GameUI")
    if not okUiRequire then
        kitSignalsError = "GameUI require failed: " .. tostring(GameUI)
        return false, kitSignalsError
    end

    local okUiListen, uiListenErr = pcall(function()
        GameUI.Listen(function(state)
            appendKitSignalState("GameUI", state)
        end)
    end)
    if not okUiListen then
        kitSignalsError = "GameUI listen failed: " .. tostring(uiListenErr)
        return false, kitSignalsError
    end

    local okSessionRequire, GameSession = pcall(require, "GameSession")
    if not okSessionRequire then
        kitSignalsError = "GameSession require failed: " .. tostring(GameSession)
        return false, kitSignalsError
    end

    local okSessionListen, sessionListenErr = pcall(function()
        GameSession.Listen(function(state)
            appendKitSignalState("GameSession", state)
        end)
    end)
    if not okSessionListen then
        kitSignalsError = "GameSession listen failed: " .. tostring(sessionListenErr)
        return false, kitSignalsError
    end

    kitSignalsRegistered = true
    kitSignalsError = nil
    return true, "OK"
end

function startKitSignals()
    kitSignalsEnabled = true
    writeFileAtomic("kit_signals.jsonl", "")

    local ok, message = registerKitSignalObservers()
    appendKitSignalRawRow({
        event = ok and "kit_signal_start" or "kit_signal_error",
        module = "kit",
        kit_event = ok and "start" or "error",
        source = "command",
        error = ok and nil or message,
    })

    if ok then return "OK" end
    return "ERROR:" .. tostring(message)
end

function stopKitSignals()
    appendKitSignalRawRow({
        event = "kit_signal_stop",
        module = "kit",
        kit_event = "stop",
        source = "command",
    })
    kitSignalsEnabled = false
    return "OK"
end

function braindanceStateFromGameUIState(state)
    if type(state) ~= "table" then return false, "none", nil, nil end

    local context = kitSignalScalar(state.context)
    local contextText = tostring(context or "")
    local isEditor = state.isEditor and true or false
    local active = state.isBraindance and true or false
    if contextText == "4" or contextText == "5" or contextText:find("Braindance", 1, true) then
        active = true
    end

    local mode = "none"
    if active then
        if isEditor or contextText == "4" or contextText:find("Editor", 1, true) then
            mode = "editor"
        else
            mode = "playback"
        end
    end

    return active, mode, context, kitSignalScalar(state.camera)
end

function currentBraindanceState()
    local okRequire, GameUI = pcall(require, "GameUI")
    if not okRequire or not GameUI then
        return {
            active = braindanceActiveCache and true or false,
            mode = braindanceModeCache or "unknown",
            source = "cache.require_failed",
        }
    end

    local okState, state = pcall(function()
        return GameUI.GetState()
    end)
    if not okState or type(state) ~= "table" then
        return {
            active = braindanceActiveCache and true or false,
            mode = braindanceModeCache or "unknown",
            source = "cache.state_failed",
        }
    end

    local active, mode, context, camera = braindanceStateFromGameUIState(state)
    return {
        active = active,
        mode = mode,
        context = context,
        camera = camera,
        source = "GameUI.GetState",
    }
end

function braindanceCurrentlyActive()
    local state = currentBraindanceState()
    return state.active and true or false, state
end

function appendBraindanceStateEvent(state, sourceEvent)
    local active, mode, context, camera = braindanceStateFromGameUIState(state)
    sourceEvent = sourceEvent or kitSignalScalar(state and state.event) or "GameUI.Braindance"
    if sourceEvent == "BraindanceExit" then
        active = false
        mode = "none"
    end

    local eventName = nil
    local fromValue = nil
    local toValue = nil
    if active and not braindanceActiveCache then
        eventName = "braindance_started"
        fromValue = false
        toValue = true
    elseif not active and braindanceActiveCache then
        eventName = "braindance_ended"
        fromValue = true
        toValue = false
    elseif active and mode ~= nil and mode ~= braindanceModeCache then
        eventName = "braindance_mode_changed"
        fromValue = braindanceModeCache
        toValue = mode
    end

    braindanceActiveCache = active and true or false
    braindanceModeCache = mode
    if eventName == "braindance_started" then
        braindancePlaybackPausedCache = false
    elseif eventName == "braindance_ended" then
        braindancePlaybackPausedCache = nil
    end
    if not active then
        braindanceLayerCache = nil
        braindancePlaybackPausedCache = nil
    end
    if not eventName then return false end

    appendEventRows({
        {
            event = eventName,
            from = fromValue,
            to = toValue,
            is_braindance = active,
            braindance_mode = mode,
            braindance_context = context,
            camera = camera,
            source = "GameUI." .. tostring(sourceEvent),
        }
    }, "braindance-events")
    return true
end

function registerBraindanceObservers()
    if braindanceObserversRegistered then return true end
    local okRequire, GameUI = pcall(require, "GameUI")
    if not okRequire or not GameUI then
        return false, "GameUI require failed: " .. tostring(GameUI)
    end

    local okObserve, observeErr = pcall(function()
        GameUI.Observe({
            GameUI.Event.BraindancePlay,
            GameUI.Event.BraindanceEdit,
            GameUI.Event.BraindanceExit,
        }, function(state)
            pcall(appendBraindanceStateEvent, state, state and state.event or nil)
        end)
    end)
    if not okObserve then
        return false, "GameUI braindance observe failed: " .. tostring(observeErr)
    end

    local okState, state = pcall(function()
        return GameUI.GetState()
    end)
    if okState and type(state) == "table" then
        pcall(appendBraindanceStateEvent, state, "initial")
    end

    braindanceObserversRegistered = true
    return true
end

function braindanceLayerFromText(text)
    local value = tostring(text or "")
    local normalized = normalizeActionName(value)
    if value == "视频" or normalized == "video" or normalized == "visual" then return "visual" end
    if value == "音频" or normalized == "audio" then return "audio" end
    if value == "热能" or normalized == "thermal" or normalized == "thermalvision" then return "thermal" end
    return nil
end

function braindanceModeFromText(text)
    local value = tostring(text or "")
    local normalized = normalizeActionName(value)
    if value:find("编辑模式", 1, true) or normalized:find("editor", 1, true) then return "editor" end
    if value:find("回放模式", 1, true) or normalized:find("playback", 1, true) then return "playback" end
    return nil
end

function braindanceActionFromText(text)
    local value = tostring(text or "")
    local normalized = normalizeActionName(value)
    if value:find("快进", 1, true) or normalized:find("fastforward", 1, true) then return "fast_forward" end
    if value:find("快退", 1, true) or normalized:find("rewind", 1, true) then return "rewind" end
    if value:find("从头", 1, true) or value:find("开头", 1, true) or value:find("重新开始", 1, true) or normalized:find("restart", 1, true) then return "restart" end
    if value:find("切换编码层", 1, true) or value:find("切换层", 1, true) or normalized:find("switchlayer", 1, true) then return "layer_switch" end
    if value:find("切换视角", 1, true) or value:find("切换摄像机", 1, true) or normalized:find("cameratoggle", 1, true) then return "camera_switch" end
    if value:find("播放/暂停", 1, true) or value:find("播放 / 暂停", 1, true) then return "play_pause" end
    if value:find("暂停", 1, true) or normalized:find("pause", 1, true) then return "pause" end
    if value:find("播放", 1, true) or normalized == "play" then return "play" end
    return nil
end

function braindanceActionFromName(actionName)
    local normalized = normalizeActionName(actionName)
    if normalized == "" then return nil end
    if UI_DISCOVERY_IGNORED_ACTIONS[normalized] then return nil end
    if normalized == "pause" or normalized == "playpause" or normalized == "toggleplaypause" then return "pause" end
    if normalized == "playforward" or normalized == "braindanceplayforward" then return "fast_forward" end
    if normalized == "playbackward" or normalized == "braindanceplaybackward" then return "rewind" end
    if normalized == "restart" or normalized == "braindancerestart" then return "restart" end
    if normalized == "bdcameratoggle" or normalized == "braindancecameratoggle" then return "camera_switch" end
    if normalized == "switchlayer" or normalized == "braindanceswitchlayer" then return "layer_switch" end
    return nil
end

function braindanceActionTypeIsConfirmed(bdAction, actionType, actionValue)
    local typeText = tostring(actionType or ""):lower()
    if typeText:find("release", 1, true) then return false end
    if typeText:find("axis", 1, true) then return false end
    if typeText:find("relative", 1, true) then return false end
    if typeText:find("hold_progress", 1, true) then return false end

    if bdAction == "restart" then
        return typeText:find("hold_complete", 1, true) ~= nil
    end

    local value = tonumber(actionValue)
    if value ~= nil and value <= 0 and not typeText:find("press", 1, true) then
        return false
    end
    return typeText:find("press", 1, true) ~= nil
        or typeText:find("hold_complete", 1, true) ~= nil
end

function braindanceTextLooksLikeSystemUi(text)
    local value = tostring(text or "")
    if value == "" then return true end
    if value:find("长按", 1, true) or value:find("短按", 1, true) then return true end
    if value:find("[", 1, true) or value:find("]", 1, true) then return true end
    if value:find("播放/暂停", 1, true) or value:find("播放 / 暂停", 1, true) then return true end
    if value:find("快进", 1, true) or value:find("快退", 1, true) then return true end
    if value:find("重新开始", 1, true) or value:find("从头开始", 1, true) then return true end
    if value:find("切换编码层", 1, true) or value:find("切换视角", 1, true) then return true end
    return false
end

function braindanceTextLooksLikeDialogue(text)
    local value = tostring(text or "")
    if value:find("？", 1, true) or value:find("?", 1, true) then return true end
    if value:find("。", 1, true) or value:find("！", 1, true) or value:find("!", 1, true) then return true end
    if value:find("，", 1, true) or value:find(",", 1, true) then return true end
    if value:find("：", 1, true) or value:find(":", 1, true) then return true end
    if value:find("“", 1, true) or value:find("”", 1, true) then return true end
    return false
end

function braindanceTextLooksLikeDistance(text)
    local value = tostring(text or "")
    local compact = value:gsub("%s+", "")
    if compact == "" then return false end
    if tonumber(compact) ~= nil then return true end
    local withoutUnit = compact:gsub("[mM米]$", "")
    return withoutUnit ~= compact and tonumber(withoutUnit) ~= nil
end

function braindanceTextLooksLikeMenuOption(text)
    local value = tostring(text or "")
    return value == "继续"
        or value == "保存游戏"
        or value == "读取游戏"
        or value == "加载游戏"
        or value == "设置"
        or value == "制作人员"
        or value == "退出到主菜单"
        or value == "退出游戏"
        or value == "快速保存"
        or value == "关闭"
        or value == "选择"
        or value == "返回"
end

function braindanceUiTextAllowed()
    if uiMenuOpenCache == true then return false end
    local okMenu, isInMenu = pcall(readUiIsInMenu)
    if okMenu and isInMenu == true then return false end
    return true
end

function braindanceScanKindFromText(text)
    local value = tostring(text or "")
    if value == "" then return nil end
    if braindanceLayerFromText(value) ~= nil then return nil end
    if braindanceModeFromText(value) ~= nil then return nil end
    if braindanceActionFromText(value) ~= nil then return nil end
    if braindanceTextLooksLikeSystemUi(value) then return nil end
    if braindanceTextLooksLikeDialogue(value) then return nil end
    if braindanceTextLooksLikeDistance(value) then return nil end
    if braindanceTextLooksLikeMenuOption(value) then return nil end
    if value:find("离开信号范围", 1, true) then return nil end
    if value:find("扫描结果", 1, true) or value:find("可用快速破解", 1, true) then return nil end
    if value:find("RES__", 1, true) then return nil end
    if value == "情报" then return "objective" end
    return "target"
end

function appendBraindanceLayerEvent(layer, rawText, source, bdState)
    if layer == nil or layer == "" then return false end
    bdState = bdState or currentBraindanceState()
    if not bdState.active then return false end
    if braindanceLayerCache == layer then return false end

    local previous = braindanceLayerCache
    braindanceLayerCache = layer
    appendEventRows({
        {
            event = "braindance_layer_changed",
            from = previous,
            to = layer,
            is_braindance = true,
            braindance_mode = bdState.mode,
            braindance_layer = layer,
            braindance_context = bdState.context,
            ui_text = rawText,
            source = source or "ScannerUI.Text.braindance_layer",
        }
    }, "braindance-events")
    return true
end

function appendBraindanceModeTextEvent(mode, rawText, source, bdState)
    if mode == nil or mode == "" then return false end
    bdState = bdState or currentBraindanceState()
    if not bdState.active then return false end
    if braindanceModeCache == mode then return false end

    local previous = braindanceModeCache
    braindanceModeCache = mode
    appendEventRows({
        {
            event = "braindance_mode_changed",
            from = previous,
            to = mode,
            is_braindance = true,
            braindance_mode = mode,
            braindance_layer = braindanceLayerCache,
            braindance_context = bdState.context,
            ui_text = rawText,
            source = source or "ScannerUI.Text.braindance_mode",
        }
    }, "braindance-events")
    return true
end

function appendBraindanceScanEvent(scanName, scanKind, source, bdState)
    if scanName == nil or scanName == "" then return false end
    bdState = bdState or currentBraindanceState()
    if not bdState.active then return false end

    local dedupeKey = table.concat({
        tostring(scanKind or "target"),
        tostring(scanName),
        tostring(braindanceLayerCache or ""),
    }, "|")
    local now = monotonicSeconds()
    local previous = braindanceLastScanByKey[dedupeKey]
    if previous and (now - previous) < BRAINDANCE_SCAN_DEDUPE_SECONDS then return false end
    braindanceLastScanByKey[dedupeKey] = now

    appendEventRows({
        {
            event = "braindance_scan",
            scan_name = scanName,
            scan_kind = scanKind or "target",
            target_id = scanName,
            target_name = scanName,
            target_class = "ui_text",
            is_braindance = true,
            braindance_mode = bdState.mode,
            braindance_layer = braindanceLayerCache,
            braindance_context = bdState.context,
            source = source or "ScannerUI.Text.braindance_scan",
        }
    }, "braindance-events")
    return true
end

function appendBraindanceUiTextEvent(kind, text, source)
    if text == nil or text == "" then return false end
    local active, bdState = braindanceCurrentlyActive()
    if not active then return false end
    if not braindanceUiTextAllowed() then return false end

    local layer = braindanceLayerFromText(text)
    if layer then
        return appendBraindanceLayerEvent(layer, text, source, bdState)
    end

    local mode = braindanceModeFromText(text)
    if mode then
        return appendBraindanceModeTextEvent(mode, text, source, bdState)
    end

    local action = braindanceActionFromText(text)
    if action then
        return appendBraindanceControlHintEvent(action, text, source, bdState)
    end

    local scanKind = braindanceScanKindFromText(text)
    if scanKind then
        return appendBraindanceScanEvent(text, scanKind, source, bdState)
    end
    return false
end

function appendBraindanceControlHintEvent(action, text, source, bdState)
    if action == nil or action == "" then return false end
    bdState = bdState or currentBraindanceState()
    if not bdState.active then return false end
    if action == "play" then
        braindancePlaybackPausedCache = true
    elseif action == "pause" then
        braindancePlaybackPausedCache = false
    end
    return false
end

function appendBraindanceActionEvent(action)
    if not action then return false end
    local active, bdState = braindanceCurrentlyActive()
    if not active then return false end

    local actionName = actionNameString(action)
    local actionType = actionTypeString(action)
    local actionValue = actionValueNumber(action)
    if not shouldRecordDiscoveryAction(actionName, actionType) then return false end

    local bdAction = braindanceActionFromName(actionName)
    if not bdAction then return false end
    if not braindanceActionTypeIsConfirmed(bdAction, actionType, actionValue) then return false end

    if bdAction == "camera_switch" or bdAction == "layer_switch" then
        return false
    end

    local emittedAction = bdAction
    local nextPausedState = nil
    if bdAction == "pause" then
        if braindancePlaybackPausedCache == true then
            emittedAction = "resume"
            nextPausedState = false
        else
            emittedAction = "pause"
            nextPausedState = true
        end
    end

    local dedupeKey = table.concat({
        tostring(actionName or ""),
        tostring(emittedAction or ""),
    }, "|")
    local now = monotonicSeconds()
    local previous = braindanceLastActionByKey[dedupeKey]
    if previous and (now - previous) < BRAINDANCE_ACTION_DEDUPE_SECONDS then return false end
    braindanceLastActionByKey[dedupeKey] = now
    if nextPausedState ~= nil then
        braindancePlaybackPausedCache = nextPausedState
    end

    appendEventRows({
        {
            event = "braindance_action",
            braindance_action = emittedAction,
            is_braindance = true,
            braindance_mode = bdState.mode,
            braindance_layer = braindanceLayerCache,
            braindance_context = bdState.context,
            action_name = actionName,
            normalized_action = normalizeActionName(actionName),
            action_type = actionType,
            action_value = actionValue,
            action_object = tostring(action),
            source = "PlayerPuppet.OnAction.braindance",
        }
    }, "braindance-events")
    return true
end

local function appendUiBlackboardWatchRow(row)
    local okTime, gt = pcall(gameTimeSeconds)
    if okTime then row.game_time = row.game_time or gt end

    local f = io.open("ui_blackboard_watch.jsonl", "a")
    if not f then return end
    f:write(eventToJson(row))
    f:write("\n")
    f:close()
end

local function addUiBlackboardAccessors(blackboards, blackboardSystem, defValue)
    local okGlobal, globalBlackboard = pcall(function()
        return blackboardSystem:Get(defValue)
    end)
    if okGlobal and globalBlackboard ~= nil then
        table.insert(blackboards, {access = "global", blackboard = globalBlackboard})
    end

    local player = Game.GetPlayer()
    if player then
        local okEntityId, entityId = pcall(function()
            return player:GetEntityID()
        end)
        if okEntityId and entityId then
            local okLocal, localBlackboard = pcall(function()
                return blackboardSystem:GetLocalInstanced(entityId, defValue)
            end)
            if okLocal and localBlackboard ~= nil then
                table.insert(blackboards, {access = "local_player", blackboard = localBlackboard})
            end
        end
    end
end

local function readUiBlackboardProbe(probe)
    local okValue, value = pcall(function()
        return probe.blackboard[probe.method](probe.blackboard, probe.field_value)
    end)
    if not okValue then return nil end

    local valueType = type(value)
    local rowValue = value
    if valueType ~= "number" and valueType ~= "boolean" then
        rowValue = tostring(value)
    end
    return rowValue, valueType
end

local function uiBlackboardProbeKey(probe)
    return table.concat({
        tostring(probe.def or ""),
        tostring(probe.field or ""),
        tostring(probe.access or ""),
        tostring(probe.method or ""),
    }, "|")
end

local function buildUiBlackboardWatchProbes()
    local okDefs, defs = pcall(function()
        return Game.GetAllBlackboardDefs()
    end)
    if not okDefs or not defs then return {} end

    local okSystem, blackboardSystem = pcall(function()
        return Game.GetBlackboardSystem()
    end)
    if not okSystem or not blackboardSystem then return {} end

    local probes = {}
    for _, defName in ipairs(BLACKBOARD_DEF_CANDIDATES) do
        local okDef, defValue = pcall(function()
            return defs[defName]
        end)
        if okDef and defValue ~= nil then
            for _, fieldName in ipairs(BLACKBOARD_FIELD_CANDIDATES) do
                local okField, fieldValue = pcall(function()
                    return defValue[fieldName]
                end)
                if okField and fieldValue ~= nil then
                    local blackboards = {}
                    addUiBlackboardAccessors(blackboards, blackboardSystem, defValue)
                    for _, blackboardInfo in ipairs(blackboards) do
                        for _, methodName in ipairs(UI_BLACKBOARD_READER_METHODS) do
                            local probe = {
                                def = defName,
                                field = fieldName,
                                access = blackboardInfo.access,
                                method = methodName,
                                blackboard = blackboardInfo.blackboard,
                                field_value = fieldValue,
                            }
                            local value = readUiBlackboardProbe(probe)
                            if value ~= nil then
                                table.insert(probes, probe)
                            end
                        end
                    end
                end
            end
        end
    end
    return probes
end

function startUiBlackboardWatch()
    uiBlackboardWatchEnabled = true
    uiBlackboardWatchTimer = 0
    uiBlackboardWatchCache = {}
    uiBlackboardWatchProbes = nil
    writeFileAtomic("ui_blackboard_watch.jsonl", "")
    appendUiBlackboardWatchRow({
        event = "ui_blackboard_watch_start",
        source = "command",
    })
    return "OK"
end

function stopUiBlackboardWatch()
    appendUiBlackboardWatchRow({
        event = "ui_blackboard_watch_stop",
        source = "command",
        probe_count = uiBlackboardWatchProbes and #uiBlackboardWatchProbes or 0,
    })
    uiBlackboardWatchEnabled = false
    return "OK"
end

function pollUiBlackboardWatch()
    if not uiBlackboardWatchEnabled then return end
    if uiBlackboardWatchProbes == nil then
        uiBlackboardWatchProbes = buildUiBlackboardWatchProbes()
        appendUiBlackboardWatchRow({
            event = "ui_blackboard_watch_ready",
            probe_count = #uiBlackboardWatchProbes,
            source = "blackboard",
        })
    end

    for _, probe in ipairs(uiBlackboardWatchProbes) do
        local value, valueType = readUiBlackboardProbe(probe)
        if value ~= nil then
            local key = uiBlackboardProbeKey(probe)
            local previous = uiBlackboardWatchCache[key]
            local valueKey = tostring(valueType) .. ":" .. tostring(value)
            if previous == nil then
                uiBlackboardWatchCache[key] = {
                    value = value,
                    value_type = valueType,
                    value_key = valueKey,
                }
            elseif previous.value_key ~= valueKey then
                appendUiBlackboardWatchRow({
                    event = "ui_blackboard_changed",
                    def = probe.def,
                    field = probe.field,
                    access = probe.access,
                    method = probe.method,
                    from = previous.value,
                    from_type = previous.value_type,
                    to = value,
                    to_type = valueType,
                    source = "blackboard",
                })
                uiBlackboardWatchCache[key] = {
                    value = value,
                    value_type = valueType,
                    value_key = valueKey,
                }
            end
        end
    end
end

function dumpBlackboardDefs()
    local okDefs, defs = pcall(function()
        return Game.GetAllBlackboardDefs()
    end)

    local rows = {}
    local errorText = nil
    if not okDefs or not defs then
        errorText = tostring(defs or "Game.GetAllBlackboardDefs unavailable")
    else
        for _, defName in ipairs(BLACKBOARD_DEF_CANDIDATES) do
            local okDef, defValue = pcall(function()
                return defs[defName]
            end)
            if okDef and defValue ~= nil then
                local fieldCount = 0
                for _, fieldName in ipairs(BLACKBOARD_FIELD_CANDIDATES) do
                    local okField, fieldValue = pcall(function()
                        return defValue[fieldName]
                    end)
                    if okField and fieldValue ~= nil then
                        fieldCount = fieldCount + 1
                        table.insert(rows, {
                            name = defName,
                            value = tostring(defValue),
                            field = fieldName,
                            field_value = tostring(fieldValue),
                        })
                    end
                end
                if fieldCount == 0 then
                    table.insert(rows, {
                        name = defName,
                        value = tostring(defValue),
                    })
                end
            end
        end
    end

    table.sort(rows, function(a, b)
        local left = tostring(a.name or "") .. "." .. tostring(a.field or "")
        local right = tostring(b.name or "") .. "." .. tostring(b.field or "")
        return left < right
    end)

    local chunks = {
        '{"count":', tostring(#rows),
        ',"root_type":"', js(type(defs)), '"',
        ',"root":"', js(defs), '"',
        ',"rows":[',
    }
    for index, row in ipairs(rows) do
        if index > 1 then table.insert(chunks, ",") end
        table.insert(chunks, eventToJson(row))
    end
    table.insert(chunks, "]")
    if errorText then
        table.insert(chunks, string.format(',"error":"%s"', js(errorText)))
    end
    table.insert(chunks, "}")

    writeFileAtomic("blackboard_defs.json", table.concat(chunks))
    if errorText then
        return "ERROR:" .. errorText
    end
    return "OK:" .. tostring(#rows)
end

local function addUiBlackboardRows(rows, defs, defName, fieldName)
    local okDef, defValue = pcall(function()
        return defs[defName]
    end)
    if not okDef or defValue == nil then
        table.insert(rows, {
            def = defName,
            field = fieldName,
            status = "missing_def",
        })
        return
    end

    local okField, fieldValue = pcall(function()
        return defValue[fieldName]
    end)
    if not okField or fieldValue == nil then
        table.insert(rows, {
            def = defName,
            field = fieldName,
            def_value = tostring(defValue),
            status = "missing_field",
        })
        return
    end

    local okSystem, blackboardSystem = pcall(function()
        return Game.GetBlackboardSystem()
    end)
    if not okSystem or not blackboardSystem then
        table.insert(rows, {
            def = defName,
            field = fieldName,
            def_value = tostring(defValue),
            field_value = tostring(fieldValue),
            status = "missing_blackboard_system",
        })
        return
    end

    local blackboards = {}
    local okGlobal, globalBlackboard = pcall(function()
        return blackboardSystem:Get(defValue)
    end)
    if okGlobal and globalBlackboard ~= nil then
        table.insert(blackboards, {access = "global", blackboard = globalBlackboard})
    end

    local player = Game.GetPlayer()
    if player then
        local okEntityId, entityId = pcall(function()
            return player:GetEntityID()
        end)
        if okEntityId and entityId then
            local okLocal, localBlackboard = pcall(function()
                return blackboardSystem:GetLocalInstanced(entityId, defValue)
            end)
            if okLocal and localBlackboard ~= nil then
                table.insert(blackboards, {access = "local_player", blackboard = localBlackboard})
            end
        end
    end

    if #blackboards == 0 then
        table.insert(rows, {
            def = defName,
            field = fieldName,
            def_value = tostring(defValue),
            field_value = tostring(fieldValue),
            status = "missing_blackboard",
        })
        return
    end

    local emitted = 0
    for _, blackboardInfo in ipairs(blackboards) do
        for _, methodName in ipairs(UI_BLACKBOARD_READER_METHODS) do
            local okValue, value = pcall(function()
                return blackboardInfo.blackboard[methodName](blackboardInfo.blackboard, fieldValue)
            end)
            if okValue then
                emitted = emitted + 1
                local valueType = type(value)
                local rowValue = value
                if valueType ~= "number" and valueType ~= "boolean" then
                    rowValue = tostring(value)
                end
                table.insert(rows, {
                    def = defName,
                    field = fieldName,
                    access = blackboardInfo.access,
                    method = methodName,
                    value_type = valueType,
                    value = rowValue,
                    blackboard = tostring(blackboardInfo.blackboard),
                    field_value = tostring(fieldValue),
                    status = "ok",
                })
            end
        end
    end

    if emitted == 0 then
        table.insert(rows, {
            def = defName,
            field = fieldName,
            def_value = tostring(defValue),
            field_value = tostring(fieldValue),
            status = "no_readers_succeeded",
        })
    end
end

function dumpUiBlackboardSnapshot()
    local okDefs, defs = pcall(function()
        return Game.GetAllBlackboardDefs()
    end)

    local rows = {}
    local errorText = nil
    if not okDefs or not defs then
        errorText = tostring(defs or "Game.GetAllBlackboardDefs unavailable")
    else
        for _, item in ipairs(UI_BLACKBOARD_SNAPSHOT_FIELDS) do
            addUiBlackboardRows(rows, defs, item.def, item.field)
        end
    end

    local chunks = {
        '{"count":', tostring(#rows),
        ',"game_time":', tostring(gameTimeSeconds()),
        ',"wall_time":', tostring(monotonicSeconds()),
        ',"rows":[',
    }
    for index, row in ipairs(rows) do
        if index > 1 then table.insert(chunks, ",") end
        table.insert(chunks, eventToJson(row))
    end
    table.insert(chunks, "]")
    if errorText then
        table.insert(chunks, string.format(',"error":"%s"', js(errorText)))
    end
    table.insert(chunks, "}")

    local json = table.concat(chunks)
    writeFileAtomic("ui_blackboard_snapshot.json", json)

    local f = io.open("ui_blackboard_snapshot.jsonl", "a")
    if f then
        f:write(json)
        f:write("\n")
        f:close()
    end

    if errorText then
        return "ERROR:" .. errorText
    end
    return "OK:" .. tostring(#rows)
end

function quickslotBlackboardFieldSortKey(row)
    return tostring(row.def or "") .. "." .. tostring(row.field or "")
end

function collectQuickslotBlackboardFields(defValue)
    local rows = {}
    local seen = {}

    local function addField(fieldName, fieldValue, source)
        if fieldName == nil or fieldName == "" or fieldValue == nil then return end
        local key = tostring(fieldName)
        if seen[key] then return end
        seen[key] = true
        table.insert(rows, {
            field = key,
            field_value = fieldValue,
            source = source,
        })
    end

    pcall(function()
        for key, value in pairs(defValue) do
            addField(key, value, "pairs")
        end
    end)

    for _, fieldName in ipairs(QUICK_SLOT_BLACKBOARD_FIELD_CANDIDATES) do
        local okField, fieldValue = pcall(function()
            return defValue[fieldName]
        end)
        if okField then
            addField(fieldName, fieldValue, "candidate")
        end
    end

    table.sort(rows, function(a, b)
        return tostring(a.field or "") < tostring(b.field or "")
    end)
    return rows
end

function buildQuickslotBlackboardProbes()
    local okDefs, defs = pcall(function()
        return Game.GetAllBlackboardDefs()
    end)
    if not okDefs or not defs then return {}, tostring(defs or "Game.GetAllBlackboardDefs unavailable") end

    local okSystem, blackboardSystem = pcall(function()
        return Game.GetBlackboardSystem()
    end)
    if not okSystem or not blackboardSystem then return {}, "Game.GetBlackboardSystem unavailable" end

    local probes = {}
    for _, defName in ipairs(QUICK_SLOT_BLACKBOARD_DEF_CANDIDATES) do
        local okDef, defValue = pcall(function()
            return defs[defName]
        end)
        if okDef and defValue ~= nil then
            local blackboards = {}
            addUiBlackboardAccessors(blackboards, blackboardSystem, defValue)

            local fields = collectQuickslotBlackboardFields(defValue)
            for _, fieldInfo in ipairs(fields) do
                for _, blackboardInfo in ipairs(blackboards) do
                    for _, methodName in ipairs(UI_BLACKBOARD_READER_METHODS) do
                        local probe = {
                            def = defName,
                            field = fieldInfo.field,
                            field_source = fieldInfo.source,
                            access = blackboardInfo.access,
                            method = methodName,
                            blackboard = blackboardInfo.blackboard,
                            field_value = fieldInfo.field_value,
                        }
                        local value = readUiBlackboardProbe(probe)
                        if value ~= nil then
                            table.insert(probes, probe)
                        end
                    end
                end
            end
        end
    end

    table.sort(probes, function(a, b)
        local left = quickslotBlackboardFieldSortKey(a) .. "." .. tostring(a.access or "") .. "." .. tostring(a.method or "")
        local right = quickslotBlackboardFieldSortKey(b) .. "." .. tostring(b.access or "") .. "." .. tostring(b.method or "")
        return left < right
    end)
    return probes, nil
end

function quickslotBlackboardProbeKey(probe)
    return table.concat({
        tostring(probe.def or ""),
        tostring(probe.field or ""),
        tostring(probe.access or ""),
        tostring(probe.method or ""),
    }, "|")
end

function collectQuickslotBlackboardRows()
    local probes, errorText = buildQuickslotBlackboardProbes()
    local rows = {}

    for _, probe in ipairs(probes) do
        local value, valueType = readUiBlackboardProbe(probe)
        if value ~= nil then
            table.insert(rows, {
                def = probe.def,
                field = probe.field,
                field_source = probe.field_source,
                access = probe.access,
                method = probe.method,
                value_type = valueType,
                value = value,
                blackboard = tostring(probe.blackboard),
                field_value = tostring(probe.field_value),
                status = "ok",
            })
        end
    end

    return rows, errorText, #probes
end

function appendQuickslotBlackboardWatchRow(row)
    local okTime, gt = pcall(gameTimeSeconds)
    if okTime then row.game_time = row.game_time or gt end

    local f = io.open("quickslot_blackboard_watch.jsonl", "a")
    if not f then return end
    f:write(eventToJson(row))
    f:write("\n")
    f:close()
end

function dumpQuickslotBlackboardSnapshot()
    local rows, errorText, probeCount = collectQuickslotBlackboardRows()
    local chunks = {
        '{"count":', tostring(#rows),
        ',"probe_count":', tostring(probeCount or 0),
        ',"game_time":', tostring(gameTimeSeconds()),
        ',"wall_time":', tostring(monotonicSeconds()),
        ',"rows":[',
    }
    for index, row in ipairs(rows) do
        if index > 1 then table.insert(chunks, ",") end
        table.insert(chunks, eventToJson(row))
    end
    table.insert(chunks, "]")
    if errorText then
        table.insert(chunks, string.format(',"error":"%s"', js(errorText)))
    end
    table.insert(chunks, "}")

    local json = table.concat(chunks)
    writeFileAtomic("quickslot_blackboard_snapshot.json", json)

    local f = io.open("quickslot_blackboard_snapshot.jsonl", "a")
    if f then
        f:write(json)
        f:write("\n")
        f:close()
    end

    if errorText then
        return "ERROR:" .. errorText
    end
    return "OK:" .. tostring(#rows)
end

function startQuickslotBlackboardWatch()
    quickslotBlackboardWatchEnabled = true
    quickslotBlackboardWatchTimer = 0
    quickslotBlackboardWatchCache = {}
    quickslotBlackboardWatchProbes = nil
    writeFileAtomic("quickslot_blackboard_watch.jsonl", "")
    appendQuickslotBlackboardWatchRow({
        event = "quickslot_blackboard_watch_start",
        source = "command",
    })
    return "OK"
end

function stopQuickslotBlackboardWatch()
    appendQuickslotBlackboardWatchRow({
        event = "quickslot_blackboard_watch_stop",
        source = "command",
        probe_count = quickslotBlackboardWatchProbes and #quickslotBlackboardWatchProbes or 0,
    })
    quickslotBlackboardWatchEnabled = false
    return "OK"
end

function pollQuickslotBlackboardWatch()
    if not quickslotBlackboardWatchEnabled then return end
    if quickslotBlackboardWatchProbes == nil then
        local probes, errorText = buildQuickslotBlackboardProbes()
        quickslotBlackboardWatchProbes = probes
        appendQuickslotBlackboardWatchRow({
            event = errorText and "quickslot_blackboard_watch_error" or "quickslot_blackboard_watch_ready",
            probe_count = #quickslotBlackboardWatchProbes,
            source = "blackboard",
            error = errorText,
        })
    end

    for _, probe in ipairs(quickslotBlackboardWatchProbes) do
        local value, valueType = readUiBlackboardProbe(probe)
        if value ~= nil then
            local key = quickslotBlackboardProbeKey(probe)
            local previous = quickslotBlackboardWatchCache[key]
            local valueKey = tostring(valueType) .. ":" .. tostring(value)
            if previous == nil then
                quickslotBlackboardWatchCache[key] = {
                    value = value,
                    value_type = valueType,
                    value_key = valueKey,
                }
                appendQuickslotBlackboardWatchRow({
                    event = "quickslot_blackboard_value",
                    def = probe.def,
                    field = probe.field,
                    field_source = probe.field_source,
                    access = probe.access,
                    method = probe.method,
                    value = value,
                    value_type = valueType,
                    source = "blackboard",
                })
            elseif previous.value_key ~= valueKey then
                appendQuickslotBlackboardWatchRow({
                    event = "quickslot_blackboard_changed",
                    def = probe.def,
                    field = probe.field,
                    field_source = probe.field_source,
                    access = probe.access,
                    method = probe.method,
                    from = previous.value,
                    from_type = previous.value_type,
                    to = value,
                    to_type = valueType,
                    source = "blackboard",
                })
                quickslotBlackboardWatchCache[key] = {
                    value = value,
                    value_type = valueType,
                    value_key = valueKey,
                }
            end
        end
    end
end

function readUiIsInMenu()
    local okDefs, defs = pcall(function()
        return Game.GetAllBlackboardDefs()
    end)
    if not okDefs or not defs then return nil end

    local okDef, uiSystemDef = pcall(function()
        return defs.UI_System
    end)
    if not okDef or uiSystemDef == nil then return nil end

    local okField, isInMenuField = pcall(function()
        return uiSystemDef.IsInMenu
    end)
    if not okField or isInMenuField == nil then return nil end

    local okSystem, blackboardSystem = pcall(function()
        return Game.GetBlackboardSystem()
    end)
    if not okSystem or not blackboardSystem then return nil end

    local okBlackboard, blackboard = pcall(function()
        return blackboardSystem:Get(uiSystemDef)
    end)
    if not okBlackboard or not blackboard then return nil end

    local okValue, value = pcall(function()
        return blackboard:GetBool(isInMenuField)
    end)
    if not okValue then return nil end

    return value and true or false
end

function pollUiMenuStateEvent()
    local isInMenu = readUiIsInMenu()
    if isInMenu == nil then return end

    if uiMenuOpenCache == nil then
        uiMenuOpenCache = isInMenu
        return
    end

    if uiMenuOpenCache == isInMenu then return end

    local previous = uiMenuOpenCache
    uiMenuOpenCache = isInMenu

    appendEventRows({
        {
            event = "ui_menu_state_changed",
            from = previous,
            to = isInMenu,
            is_in_menu = isInMenu,
            source = "UI_System.IsInMenu",
        }
    }, "ui-menu-events")
end

local function uiEventValue(value)
    if value == nil or value == false or value == "" then return nil end
    return value
end

local function normalizeHubMenuItem(value)
    local raw = tostring(value or "")
    local normalized = normalizeActionName(raw)
    return HUB_MENU_ITEM_ALIASES[normalized] or normalized or raw
end

local function appendUiMenuNavEvent(menu, submenu, source, scenario, rawItem)
    menu = uiEventValue(menu)
    submenu = uiEventValue(submenu)

    if uiCurrentMenu == menu and uiCurrentSubmenu == submenu then return end

    local previousMenu = uiCurrentMenu
    local previousSubmenu = uiCurrentSubmenu
    uiCurrentMenu = menu
    uiCurrentSubmenu = submenu

    appendEventRows({
        {
            event = "ui_menu_nav",
            menu = menu,
            submenu = submenu,
            from_menu = previousMenu,
            from_submenu = previousSubmenu,
            scenario = scenario,
            raw_item = rawItem,
            source = source,
        }
    }, "ui-menu-nav")

    writeUiMenuState()
end

local function updateUiMenuScenario(scenarioName, source)
    local scenario = UI_MENU_SCENARIOS[scenarioName] or UI_MENU_SCENARIOS.MenuScenario_Idle
    appendUiMenuNavEvent(scenario.menu, scenario.submenu, source, scenarioName, nil)
end

local function hubMenuItemName(menuItemData)
    local okIdentifier, identifier = pcall(function()
        return menuItemData.menuData.identifier
    end)
    if okIdentifier and identifier ~= nil and EnumValueToName then
        local okEnum, enumName = pcall(function()
            return EnumValueToName("HubMenuItems", identifier)
        end)
        if okEnum and enumName ~= nil then
            local okValue, value = pcall(function()
                return enumName.value
            end)
            if okValue and value ~= nil then return tostring(value) end
            return tostring(enumName)
        end
    end

    local okLabel, label = pcall(function()
        return menuItemData.menuData.label
    end)
    if okLabel and label ~= nil then return tostring(label) end

    return tostring(menuItemData)
end

function registerUiMenuScenarioObservers()
    local menuOpenListeners = {
        "MenuScenario_Idle",
        "MenuScenario_BaseMenu",
        "MenuScenario_PreGameSubMenu",
        "MenuScenario_SingleplayerMenu",
    }

    for _, menuScenario in ipairs(menuOpenListeners) do
        Observe(menuScenario, "OnLeaveScenario", function(arg1, arg2)
            local menuName = arg2
            if type(menuName) ~= "userdata" then menuName = arg1 end

            local okName, scenarioName = pcall(function()
                return Game.NameToString(menuName)
            end)
            if okName then
                updateUiMenuScenario(tostring(scenarioName), menuScenario .. ".OnLeaveScenario")
            end
        end)
    end

    Observe("MenuScenario_HubMenu", "OnSelectMenuItem", function(arg1, arg2)
        local menuItemData = arg2
        if type(menuItemData) ~= "userdata" then menuItemData = arg1 end

        local rawItem = hubMenuItemName(menuItemData)
        local submenu = normalizeHubMenuItem(rawItem)
        appendUiMenuNavEvent("hub", submenu, "MenuScenario_HubMenu.OnSelectMenuItem", "MenuScenario_HubMenu", rawItem)
    end)

    Observe("MenuScenario_HubMenu", "OnCloseHubMenu", function()
        appendUiMenuNavEvent("hub", nil, "MenuScenario_HubMenu.OnCloseHubMenu", "MenuScenario_HubMenu", nil)
    end)
end

function writeUiMenuState()
    local okInMenu, isInMenu = pcall(readUiIsInMenu)
    if not okInMenu then isInMenu = nil end

    local chunks = {
        '{"is_in_menu":',
        isInMenu == nil and "null" or (isInMenu and "true" or "false"),
        ',"menu":',
        uiCurrentMenu and ('"' .. js(uiCurrentMenu) .. '"') or "null",
        ',"submenu":',
        uiCurrentSubmenu and ('"' .. js(uiCurrentSubmenu) .. '"') or "null",
        ',"source":"MenuScenario observers"',
        '}',
    }
    writeFileAtomic("ui_menu_state.json", table.concat(chunks))
    return "OK"
end

function readPlayerSceneTier()
    local player = Game.GetPlayer()
    if not player then return nil end

    local okDefs, defs = pcall(function()
        return Game.GetAllBlackboardDefs()
    end)
    if not okDefs or not defs then return nil end

    local okDef, playerStateDef = pcall(function()
        return defs.PlayerStateMachine
    end)
    if not okDef or playerStateDef == nil then return nil end

    local okField, sceneTierField = pcall(function()
        return playerStateDef.SceneTier
    end)
    if not okField or sceneTierField == nil then return nil end

    local okSystem, blackboardSystem = pcall(function()
        return Game.GetBlackboardSystem()
    end)
    if not okSystem or not blackboardSystem then return nil end

    local okEntityId, entityId = pcall(function()
        return player:GetEntityID()
    end)
    if not okEntityId or not entityId then return nil end

    local okBlackboard, blackboard = pcall(function()
        return blackboardSystem:GetLocalInstanced(entityId, playerStateDef)
    end)
    if not okBlackboard or not blackboard then return nil end

    local okValue, value = pcall(function()
        return blackboard:GetInt(sceneTierField)
    end)
    if not okValue then return nil end

    return tonumber(value)
end

local function handleDialogueSceneTier(sceneTier, source)
    sceneTier = tonumber(sceneTier)
    if sceneTier == nil then return end

    local okInMenu, isInMenu = pcall(readUiIsInMenu)
    if not okInMenu or isInMenu == nil then isInMenu = false end

    local isDialogueScene = sceneTier >= DIALOGUE_SCENE_TIER and not isInMenu
    if dialogueSceneCache == nil then
        dialogueSceneCache = isDialogueScene
        dialogueLastSceneTier = sceneTier
        return
    end

    if dialogueSceneCache == isDialogueScene then
        dialogueLastSceneTier = sceneTier
        return
    end

    local previousTier = dialogueLastSceneTier
    dialogueSceneCache = isDialogueScene
    dialogueLastSceneTier = sceneTier

    appendEventRows({
        {
            event = isDialogueScene and "dialogue_started" or "dialogue_ended",
            from = previousTier,
            to = sceneTier,
            scene_tier = sceneTier,
            source = source or "PlayerStateMachine.SceneTier",
        }
    }, "dialogue-events")
end

function pollDialogueSceneEvent()
    local sceneTier = readPlayerSceneTier()
    if sceneTier == nil then return end
    handleDialogueSceneTier(sceneTier, "PlayerStateMachine.SceneTier")
end

function registerDialogueSceneObservers()
    Observe("PlayerVisionModeController", "OnRestrictedSceneChanged", function(arg1, arg2)
        local sceneTier = arg2
        if type(sceneTier) ~= "number" then sceneTier = arg1 end
        pcall(handleDialogueSceneTier, sceneTier, "PlayerVisionModeController.OnRestrictedSceneChanged")
    end)
end

function numberFromValue(value)
    if value == nil then return nil end
    if type(value) == "number" then return value end
    return tonumber(stringifyTweakValue(value))
end

function boolFromValue(value)
    if value == nil then return nil end
    if type(value) == "boolean" then return value end
    local text = stringifyTweakValue(value)
    text = text and text:lower()
    if text == "true" or text == "1" then return true end
    if text == "false" or text == "0" then return false end
    return nil
end

function textFromChoiceValue(value)
    local text = localizedRecordText(value)
    if text then return text end
    text = stringifyTweakValue(value)
    if not text or text == "" then return nil end
    return text
end

function normalizeVisualizerType(value)
    local text = stringifyTweakValue(value)
    local num = tonumber(text)
    if text == nil then return nil end
    local lower = tostring(text):lower()
    if num == 0 then return "Device" end
    if num == 1 then return "Dialog" end
    if num == 2 then return "Loot" end
    if num == 3 then return "Invalid" end
    if lower:find("device") then return "Device" end
    if lower:find("dialog") then return "Dialog" end
    if lower:find("loot") then return "Loot" end
    if lower:find("invalid") then return "Invalid" end
    return text
end

function objectArraySize(value)
    if not value then return nil end

    local ok, size = pcall(function()
        return value:Size()
    end)
    if ok and size ~= nil then return tonumber(size) end

    ok, size = pcall(function()
        local fn = value.Size
        if type(fn) == "function" then return fn(value) end
        return nil
    end)
    if ok and size ~= nil then return tonumber(size) end

    ok, size = pcall(function()
        return #value
    end)
    if ok and size ~= nil then return tonumber(size) end

    if objectUnwrapCandidates then
        for _, candidate in ipairs(objectUnwrapCandidates(value)) do
            local candidateSize = objectArraySize(candidate)
            if candidateSize ~= nil then return candidateSize end
        end
    end

    return nil
end

function objectArrayGet(value, index)
    if not value or index == nil then return nil end

    local directCandidates = {index, index + 1}
    if type(value) == "table" then
        directCandidates = {index + 1, index}
    end
    for _, candidate in ipairs(directCandidates) do
        local ok, item = pcall(function()
            return value[candidate]
        end)
        if ok and item ~= nil then return item end
    end

    local methodCandidates = {index, index + 1}
    for _, methodName in ipairs({"Get", "GetItem", "At"}) do
        for _, candidate in ipairs(methodCandidates) do
            local ok, item = pcall(function()
                local fn = value[methodName]
                if type(fn) ~= "function" then return nil end
                return fn(value, candidate)
            end)
            if ok and item ~= nil then return item end
        end
    end

    if objectUnwrapCandidates then
        for _, unwrapped in ipairs(objectUnwrapCandidates(value)) do
            local item = objectArrayGet(unwrapped, index)
            if item ~= nil then return item end
        end
    end

    return nil
end

function readUiInteractionsBlackboard()
    local okDefs, defs = pcall(function()
        return Game.GetAllBlackboardDefs()
    end)
    if not okDefs or not defs then return nil, nil end

    local okDef, interactionsDef = pcall(function()
        return defs.UIInteractions
    end)
    if not okDef or not interactionsDef then return nil, nil end

    local okSystem, blackboardSystem = pcall(function()
        return Game.GetBlackboardSystem()
    end)
    if not okSystem or not blackboardSystem then return nil, nil end

    local okBlackboard, blackboard = pcall(function()
        return blackboardSystem:Get(interactionsDef)
    end)
    if not okBlackboard or not blackboard then return nil, nil end
    return interactionsDef, blackboard
end

function normalizedDialogIndex(value)
    local index = numberFromValue(value)
    if index == nil or index < 0 then return nil end
    return index
end

function readDialogChoiceBlackboardState()
    local interactionsDef, blackboard = readUiInteractionsBlackboard()
    if not interactionsDef or not blackboard then return nil end

    local state = {}
    local okValue, data = pcall(function()
        return blackboard:GetVariant(interactionsDef.DialogChoiceHubs)
    end)
    if okValue then state.data = data end

    local okActive, activeHubId = pcall(function()
        return blackboard:GetInt(interactionsDef.ActiveChoiceHubID)
    end)
    if okActive then state.active_hub_id = normalizedDialogIndex(activeHubId) end

    local okSelected, selectedIndex = pcall(function()
        return blackboard:GetInt(interactionsDef.SelectedIndex)
    end)
    if okSelected then state.selected_index = normalizedDialogIndex(selectedIndex) end
    return state
end

function dialogChoiceTextFromData(choiceData)
    if not choiceData then return nil end
    local localizedName = readObjectMember(choiceData, {"localizedName", "LocalizedName", "GetLocalizedName"})
    local text = localizedRecordText(localizedName)
    if text then return text end
    return stringifyTweakValue(localizedName)
end

function dialogChoiceInfoFromData(choiceData, hubInfo, localIndex, globalIndex)
    if not choiceData then return nil end
    local localizedName = stringifyTweakValue(readObjectMember(choiceData, {"localizedName", "LocalizedName", "GetLocalizedName"}))
    local inputAction = stringifyTweakValue(readObjectMember(choiceData, {"inputActionName", "InputActionName", "inputAction", "InputAction"}))
    return {
        choice_idx = localIndex,
        choice_global_idx = globalIndex,
        hub_id = hubInfo and hubInfo.id or nil,
        hub_title = hubInfo and hubInfo.title or nil,
        text = dialogChoiceTextFromData(choiceData),
        localized_name = localizedName,
        input_action = inputAction,
        choice_type = stringifyTweakValue(readObjectMember(choiceData, {"type", "Type", "GetType"})),
    }
end

function dialogChoiceInfoFromInteractionChoice(choiceData, localIndex, globalIndex)
    if not choiceData then return nil end
    local caption = readObjectMember(choiceData, {"caption", "Caption", "GetCaption"})
    local meta = readObjectMember(choiceData, {"choiceMetaData", "ChoiceMetaData", "GetChoiceMetaData"})
    local tweakDBName = readObjectMember(meta, {"tweakDBName", "TweakDBName", "GetTweakDBName"})
    local tweakDBID = readObjectMember(meta, {"tweakDBID", "TweakDBID", "GetTweakDBID"})
    local choiceType = readObjectMember(meta, {"type", "Type", "GetType"})
    return {
        choice_idx = localIndex,
        choice_global_idx = globalIndex,
        text = textFromChoiceValue(caption),
        localized_name = stringifyTweakValue(caption),
        choice_type = stringifyTweakValue(choiceType),
        tweakdb_name = stringifyTweakValue(tweakDBName),
        tweakdb_id = stringifyTweakValue(tweakDBID),
    }
end

function updateDialogChoiceCacheFromInteractionChoices(choices, source)
    if not choices then return dialogChoiceCache end
    local choiceCount = objectArraySize(choices) or 0
    if choiceCount <= 0 then return dialogChoiceCache end

    local state = readDialogChoiceBlackboardState()
    local selectedIndex = state and state.selected_index or (dialogChoiceCache and dialogChoiceCache.selected_index)
    local activeHubId = state and state.active_hub_id or (dialogChoiceCache and dialogChoiceCache.active_hub_id)
    local cache = {
        active_hub_id = activeHubId,
        selected_index = selectedIndex,
        hub_count = 1,
        by_active_index = {},
        by_global_index = {},
        source = source,
    }

    for choiceIndex = 0, choiceCount - 1 do
        local choiceData = objectArrayGet(choices, choiceIndex)
        local info = dialogChoiceInfoFromInteractionChoice(choiceData, choiceIndex, choiceIndex)
        if info then
            cache.by_active_index[tostring(choiceIndex)] = info
            cache.by_global_index[tostring(choiceIndex)] = info
        end
    end
    dialogChoiceCache = cache
    return dialogChoiceCache
end

function updateDialogChoiceCacheFromSingleInteractionChoice(choice, source)
    if not choice then return dialogChoiceCache end
    local state = readDialogChoiceBlackboardState()
    local selectedIndex = state and state.selected_index or (dialogChoiceCache and dialogChoiceCache.selected_index) or 0
    local activeHubId = state and state.active_hub_id or (dialogChoiceCache and dialogChoiceCache.active_hub_id)
    local info = dialogChoiceInfoFromInteractionChoice(choice, selectedIndex, selectedIndex)
    if not info then return dialogChoiceCache end
    dialogChoiceCache = {
        active_hub_id = activeHubId,
        selected_index = selectedIndex,
        hub_count = 1,
        by_active_index = {[tostring(selectedIndex)] = info},
        by_global_index = {[tostring(selectedIndex)] = info},
        source = source,
    }
    return dialogChoiceCache
end

function rebuildDialogChoiceCache(data, activeHubId, selectedIndex, source)
    local hubs = readObjectMember(data, {"choiceHubs", "ChoiceHubs", "GetChoiceHubs"})
    if not hubs and objectArraySize(data) then
        hubs = data
    end
    local hubCount = objectArraySize(hubs)
    if not hubCount or hubCount <= 0 then
        if dialogChoiceCache and (dialogChoiceCache.by_active_index or dialogChoiceCache.by_global_index) then
            if activeHubId ~= nil then dialogChoiceCache.active_hub_id = activeHubId end
            if selectedIndex ~= nil then dialogChoiceCache.selected_index = selectedIndex end
            return dialogChoiceCache
        end
        dialogChoiceCache = {
            active_hub_id = activeHubId,
            selected_index = selectedIndex,
            hub_count = 0,
            source = source,
        }
        return dialogChoiceCache
    end

    local cache = {
        active_hub_id = activeHubId,
        selected_index = selectedIndex,
        hub_count = hubCount,
        by_active_index = {},
        by_global_index = {},
        source = source,
    }
    local globalIndex = 0
    local fallbackActiveHub = nil

    for hubIndex = 0, hubCount - 1 do
        local hub = objectArrayGet(hubs, hubIndex)
        local hubId = numberFromValue(readObjectMember(hub, {"id", "ID", "GetID", "GetId"}))
        local hubInfo = {
            id = hubId,
            title = stringifyTweakValue(readObjectMember(hub, {"title", "Title", "GetTitle"})),
        }
        local choices = readObjectMember(hub, {"choices", "Choices", "GetChoices"})
        local choiceCount = objectArraySize(choices) or 0
        local isActiveHub = activeHubId ~= nil and hubId == activeHubId
        if activeHubId == nil and fallbackActiveHub == nil and choiceCount > 0 then
            fallbackActiveHub = hubId
            isActiveHub = true
        end

        for choiceIndex = 0, choiceCount - 1 do
            local choiceData = objectArrayGet(choices, choiceIndex)
            local info = dialogChoiceInfoFromData(choiceData, hubInfo, choiceIndex, globalIndex)
            if info then
                cache.by_global_index[tostring(globalIndex)] = info
                if isActiveHub then
                    cache.by_active_index[tostring(choiceIndex)] = info
                end
            end
            globalIndex = globalIndex + 1
        end
    end

    if cache.active_hub_id == nil then
        cache.active_hub_id = fallbackActiveHub
    end
    dialogChoiceCache = cache
    return cache
end

function refreshDialogChoiceCache(source)
    local state = readDialogChoiceBlackboardState()
    if not state then return dialogChoiceCache end
    if state.data then
        return rebuildDialogChoiceCache(state.data, state.active_hub_id, state.selected_index, source or "UIInteractions.DialogChoiceHubs")
    end
    if dialogChoiceCache then
        if state.active_hub_id ~= nil then dialogChoiceCache.active_hub_id = state.active_hub_id end
        if state.selected_index ~= nil then dialogChoiceCache.selected_index = state.selected_index end
    end
    return dialogChoiceCache
end

function updateDialogChoiceCacheFromData(data, source)
    local state = readDialogChoiceBlackboardState()
    local activeHubId = state and state.active_hub_id or (dialogChoiceCache and dialogChoiceCache.active_hub_id)
    local selectedIndex = state and state.selected_index or (dialogChoiceCache and dialogChoiceCache.selected_index)
    return rebuildDialogChoiceCache(data, activeHubId, selectedIndex, source)
end

function updateDialogChoiceCacheFromHubData(hubData, isSelected, selectedIndex, currentNum, totalCount, source)
    if not hubData then return dialogChoiceCache end
    local hubId = numberFromValue(readObjectMember(hubData, {"id", "ID", "GetID", "GetId"}))
    local hubTitle = stringifyTweakValue(readObjectMember(hubData, {"title", "Title", "GetTitle"}))
    local choices = readObjectMember(hubData, {"choices", "Choices", "GetChoices"})
    local choiceCount = objectArraySize(choices) or 0
    local selected = normalizedDialogIndex(selectedIndex)
    local globalOffset = numberFromValue(currentNum) or 0

    if not dialogChoiceCache then
        dialogChoiceCache = {
            active_hub_id = hubId,
            selected_index = selected,
            hub_count = 1,
            by_active_index = {},
            by_global_index = {},
            source = source,
        }
    end

    if isSelected or dialogChoiceCache.active_hub_id == nil then
        dialogChoiceCache.active_hub_id = hubId
        dialogChoiceCache.selected_index = selected
        dialogChoiceCache.by_active_index = {}
    end
    dialogChoiceCache.by_global_index = dialogChoiceCache.by_global_index or {}
    dialogChoiceCache.source = source or dialogChoiceCache.source

    local hubInfo = {id = hubId, title = hubTitle}
    for choiceIndex = 0, choiceCount - 1 do
        local choiceData = objectArrayGet(choices, choiceIndex)
        local info = dialogChoiceInfoFromData(choiceData, hubInfo, choiceIndex, globalOffset + choiceIndex)
        if info then
            dialogChoiceCache.by_global_index[tostring(globalOffset + choiceIndex)] = info
            if isSelected or dialogChoiceCache.active_hub_id == hubId then
                dialogChoiceCache.by_active_index[tostring(choiceIndex)] = info
            end
        end
    end

    if totalCount ~= nil then
        dialogChoiceCache.total_count = numberFromValue(totalCount)
    end
    return dialogChoiceCache
end

function updateDialogChoiceActiveHub(activeHubId)
    local id = normalizedDialogIndex(activeHubId)
    local state = readDialogChoiceBlackboardState()
    if state and state.data then
        return rebuildDialogChoiceCache(state.data, id, state.selected_index, "UIInteractions.ActiveChoiceHubID")
    end
    if dialogChoiceCache then
        dialogChoiceCache.active_hub_id = id
    else
        refreshDialogChoiceCache("UIInteractions.ActiveChoiceHubID")
    end
end

function updateDialogChoiceSelectedIndex(selectedIndex)
    local index = normalizedDialogIndex(selectedIndex)
    if not dialogChoiceCache then
        refreshDialogChoiceCache("UIInteractions.SelectedIndex")
    end
    if dialogChoiceCache then
        dialogChoiceCache.selected_index = index
    end
end

function cachedDialogChoiceInfo(choiceIdx)
    local cache = refreshDialogChoiceCache("UIInteractions.DialogChoiceHubs")
    if not cache then return nil end

    if choiceIdx ~= nil then
        local key = tostring(choiceIdx)
        if cache.by_active_index and cache.by_active_index[key] then return cache.by_active_index[key] end
        if cache.by_global_index and cache.by_global_index[key] then return cache.by_global_index[key] end
    end
    if cache.selected_index ~= nil and cache.by_active_index then
        return cache.by_active_index[tostring(cache.selected_index)]
    end
    return nil
end

function tableEntryCount(value)
    if type(value) ~= "table" then return nil end
    local count = 0
    for _ in pairs(value) do
        count = count + 1
    end
    return count
end

function debugObjectType(value)
    if value == nil then return nil end
    local parts = {type(value)}
    local text = tostring(value)
    if text and text ~= "" then table.insert(parts, text) end

    for _, methodName in ipairs({"GetClassName", "GetType", "GetName", "ToString"}) do
        local methodValue = callObjectMemberAccessor(value, methodName)
        local methodText = stringifyTweakValue(methodValue)
        if methodText then
            table.insert(parts, methodName .. "=" .. methodText)
        end
    end
    return table.concat(parts, " ")
end

function dialogChoiceDebugState(value, cache)
    local state = readDialogChoiceBlackboardState()
    return {
        value_type = debugObjectType(value),
        value = tostring(value or ""),
        cache_source = cache and cache.source or nil,
        cache_hub_count = cache and cache.hub_count or nil,
        cache_active_hub_id = cache and cache.active_hub_id or nil,
        cache_selected_index = cache and cache.selected_index or nil,
        cache_active_count = cache and tableEntryCount(cache.by_active_index) or nil,
        cache_global_count = cache and tableEntryCount(cache.by_global_index) or nil,
        state_has_data = state ~= nil and state.data ~= nil or false,
        state_data_type = state and debugObjectType(state.data) or nil,
    }
end

function hasActiveDialogChoiceHub()
    local cache = refreshDialogChoiceCache("UIInteractions.DialogChoiceHubs")
    return cache ~= nil and (cache.hub_count or 0) > 0
end

function appendDialogueChoiceEvent(value)
    local attempted = value
    local choice = readObjectMember(attempted, {"choice", "Choice", "GetChoice"})
    local meta = readObjectMember(choice, {"choiceMetaData", "ChoiceMetaData", "GetChoiceMetaData"})
    local caption = readObjectMember(choice, {"caption", "Caption", "GetCaption"})
    local tweakDBName = readObjectMember(meta, {"tweakDBName", "TweakDBName", "GetTweakDBName"})
    local tweakDBID = readObjectMember(meta, {"tweakDBID", "TweakDBID", "GetTweakDBID"})
    local choiceType = readObjectMember(meta, {"type", "Type", "GetType"})
    local visualizerType = normalizeVisualizerType(readObjectMember(attempted, {"visualizerType", "VisualizerType", "GetVisualizerType"}))
    local choiceIdx = numberFromValue(readObjectMember(attempted, {"choiceIdx", "ChoiceIdx", "GetChoiceIdx", "index", "Index"}))
    local isSuccess = boolFromValue(readObjectMember(attempted, {"isSuccess", "IsSuccess", "GetIsSuccess"}))

    local isDialogChoice = dialogueSceneCache == true
        or visualizerType == "Dialog"
        or hasActiveDialogChoiceHub()
        or (phoneCallStateCache and phoneCallStateCache.is_phone_call_active == true)
    local choiceTypeText = stringifyTweakValue(choiceType)
    if choiceTypeText then
        local lowerType = choiceTypeText:lower()
        isDialogChoice = isDialogChoice or lowerType:find("dialog") ~= nil
    end
    local cachedChoice = cachedDialogChoiceInfo(choiceIdx)
    if choiceIdx == nil and cachedChoice and cachedChoice.choice_idx ~= nil then
        choiceIdx = cachedChoice.choice_idx
    end
    local choiceText = textFromChoiceValue(caption)
    local choiceSource = "attempted_choice"
    if (not choiceText or choiceText == "") and cachedChoice and cachedChoice.text then
        choiceText = cachedChoice.text
        choiceSource = "dialog_choice_hub"
    end
    local hasChoiceDetail = choiceIdx ~= nil
        or (choiceText ~= nil and choiceText ~= "")
        or caption ~= nil
        or tweakDBName ~= nil
        or tweakDBID ~= nil
        or choiceTypeText ~= nil
        or visualizerType ~= nil
        or isSuccess ~= nil
        or (cachedChoice ~= nil and (
            cachedChoice.hub_id ~= nil
            or cachedChoice.hub_title ~= nil
            or cachedChoice.localized_name ~= nil
            or cachedChoice.input_action ~= nil
            or cachedChoice.choice_type ~= nil
            or cachedChoice.tweakdb_name ~= nil
            or cachedChoice.tweakdb_id ~= nil
        ))
    local debugState = nil
    local debugReason = nil
    if not hasChoiceDetail then
        debugState = dialogChoiceDebugState(value, dialogChoiceCache)
        debugReason = "unresolved_attempted_choice"
    elseif not isDialogChoice then
        debugState = dialogChoiceDebugState(value, dialogChoiceCache)
        debugReason = "non_dialog_or_unknown_choice"
    end

    appendEventRows({
        {
            event = "dialogue_choice_selected",
            choice_idx = choiceIdx,
            choice_global_idx = cachedChoice and cachedChoice.choice_global_idx,
            choice_text = choiceText,
            choice_caption = stringifyTweakValue(caption) or (cachedChoice and cachedChoice.localized_name),
            choice_tweakdb_name = stringifyTweakValue(tweakDBName) or (cachedChoice and cachedChoice.tweakdb_name),
            choice_tweakdb_id = stringifyTweakValue(tweakDBID) or (cachedChoice and cachedChoice.tweakdb_id),
            choice_type = choiceTypeText or (cachedChoice and cachedChoice.choice_type),
            visualizer_type = visualizerType,
            is_success = isSuccess,
            choice_hub_id = cachedChoice and cachedChoice.hub_id,
            choice_hub_title = cachedChoice and cachedChoice.hub_title,
            choice_localized_name = cachedChoice and cachedChoice.localized_name,
            choice_input_action = cachedChoice and cachedChoice.input_action,
            choice_source = choiceSource,
            choice_resolved = hasChoiceDetail,
            choice_is_dialog = isDialogChoice,
            choice_debug_reason = debugReason,
            choice_debug_value_type = debugState and debugState.value_type,
            choice_debug_value = debugState and debugState.value,
            choice_debug_cache_source = debugState and debugState.cache_source,
            choice_debug_cache_hub_count = debugState and debugState.cache_hub_count,
            choice_debug_cache_active_hub_id = debugState and debugState.cache_active_hub_id,
            choice_debug_cache_selected_index = debugState and debugState.cache_selected_index,
            choice_debug_cache_active_count = debugState and debugState.cache_active_count,
            choice_debug_cache_global_count = debugState and debugState.cache_global_count,
            choice_debug_state_has_data = debugState and debugState.state_has_data,
            choice_debug_state_data_type = debugState and debugState.state_data_type,
            value = tostring(value or ""),
            source = "UIInteractions.LastAttemptedChoice",
        }
    }, "dialogue-choice-events")
end

function registerDialogueChoiceObservers()
    local function tryObserve(className, methodName, callback)
        local ok, err = pcall(function()
            Observe(className, methodName, callback)
        end)
        if not ok then
            print("[CP2077 Bridge] " .. className .. "." .. methodName .. " observer unavailable: " .. tostring(err))
        end
    end

    tryObserve("interactionWidgetGameController", "OnLastAttemptedChoice", function(_, value)
        pcall(appendDialogueChoiceEvent, value)
    end)

    tryObserve("gameinteractionsComponent", "SetChoices", function(_, choices)
        pcall(updateDialogChoiceCacheFromInteractionChoices, choices, "gameinteractionsComponent.SetChoices")
    end)

    tryObserve("gameinteractionsComponent", "SetSingleChoice", function(_, choice)
        pcall(updateDialogChoiceCacheFromSingleInteractionChoice, choice, "gameinteractionsComponent.SetSingleChoice")
    end)

    tryObserve("InteractionComponent", "SetChoices", function(_, choices)
        pcall(updateDialogChoiceCacheFromInteractionChoices, choices, "InteractionComponent.SetChoices")
    end)

    tryObserve("InteractionComponent", "SetSingleChoice", function(_, choice)
        pcall(updateDialogChoiceCacheFromSingleInteractionChoice, choice, "InteractionComponent.SetSingleChoice")
    end)

    tryObserve("InteractionUIBase", "OnDialogsData", function(_, value)
        pcall(updateDialogChoiceCacheFromData, value, "InteractionUIBase.OnDialogsData")
    end)

    tryObserve("dialogWidgetGameController", "OnDialogsData", function(_, value)
        pcall(updateDialogChoiceCacheFromData, value, "dialogWidgetGameController.OnDialogsData")
    end)

    tryObserve("dialogWidgetGameController", "OnDialogsActivateHub", function(_, activeHubId)
        pcall(updateDialogChoiceActiveHub, activeHubId)
    end)

    tryObserve("dialogWidgetGameController", "OnDialogsSelectIndex", function(_, selectedIndex)
        pcall(updateDialogChoiceSelectedIndex, selectedIndex)
    end)

    tryObserve("inkListController", "SetSelectedIndex", function(_, selectedIndex)
        if dialogueSceneCache == true or (phoneCallStateCache and phoneCallStateCache.is_phone_call_active == true) or hasActiveDialogChoiceHub() then
            pcall(updateDialogChoiceSelectedIndex, selectedIndex)
        end
    end)

    tryObserve("inkVirtualCompoundController", "ScrollToIndex", function(_, selectedIndex)
        if dialogueSceneCache == true or (phoneCallStateCache and phoneCallStateCache.is_phone_call_active == true) or hasActiveDialogChoiceHub() then
            pcall(updateDialogChoiceSelectedIndex, selectedIndex)
        end
    end)

    tryObserve("DialogHubLogicController", "SetData", function(_, hubData, isSelected, selectedIndex, hasAboveElements, hasBelowElements, currentNum, totalCount)
        pcall(updateDialogChoiceCacheFromHubData, hubData, isSelected, selectedIndex, currentNum, totalCount, "DialogHubLogicController.SetData")
    end)
end

PHONE_CALL_PHASE_NAMES = {
    [0] = "Undefined",
    [1] = "IncomingCall",
    [2] = "StartCall",
    [3] = "EndCall",
}

PHONE_CALL_MODE_NAMES = {
    [0] = "Undefined",
    [1] = "Audio",
    [2] = "Video",
}

PHONE_CALL_VISUAL_NAMES = {
    [0] = "Default",
    [1] = "Somi",
}

function normalizePhoneEnum(value, names)
    local raw = stringifyTweakValue(value)
    if raw == nil then return nil, nil end

    local numeric = tonumber(raw)
    if numeric == nil then
        local lower = raw:lower()
        if lower:find("questphone") or lower:find("enum") then
            local digits = raw:match("(%d+)")
            if digits then numeric = tonumber(digits) end
        end
    end
    if numeric ~= nil and names[numeric] then
        return names[numeric], raw
    end

    local lower = raw:lower()
    for _, name in pairs(names) do
        if lower == name:lower() or lower:find(name:lower(), 1, true) then
            return name, raw
        end
    end
    return raw, raw
end

function readPhoneMember(object, names)
    local value = readObjectMember(object, names)
    if value ~= nil then return value end

    for _, wrapperName in ipairs({"value", "Value", "data", "Data", "variant", "Variant"}) do
        local wrapped = readObjectMember(object, {wrapperName})
        if wrapped ~= nil and wrapped ~= object then
            value = readObjectMember(wrapped, names)
            if value ~= nil then return value end
        end
    end
    return nil
end

function phoneNameToString(value)
    if value == nil then return nil end
    if type(value) == "string" then
        if value == "" then return nil end
        return value
    end

    local ok, text = pcall(function()
        if NameToString then return NameToString(value) end
        return nil
    end)
    if ok and text and tostring(text) ~= "" then return tostring(text) end

    return stringifyTweakValue(value)
end

function isPlayerPhoneName(value)
    local text = phoneNameToString(value)
    if not text then return false end
    local lower = text:lower()
    return lower == "player" or lower == "v"
end

function phoneContactDisplayName(contactId)
    local text = humanizeToken(contactId)
    if not text then return nil end
    return text:gsub("(%a)([%w']*)", function(first, rest)
        return first:upper() .. rest
    end)
end

function readPhoneManagerActive()
    local ok, active = pcall(function()
        if Game.GetPhoneManager then
            local manager = Game.GetPhoneManager()
            if manager and manager.IsPhoneCallActive then
                return manager:IsPhoneCallActive()
            end
        end
        return nil
    end)
    if ok and type(active) == "boolean" then return active end
    return nil
end

function readPhoneCallStatusEffect()
    local player = Game.GetPlayer()
    if not player then return nil end

    local ok, active = pcall(function()
        if StatusEffectSystem and StatusEffectSystem.ObjectHasStatusEffectWithTag then
            return StatusEffectSystem.ObjectHasStatusEffectWithTag(player, "PhoneCall")
        end
        return nil
    end)
    if ok and type(active) == "boolean" then return active end

    ok, active = pcall(function()
        if StatusEffectSystem and StatusEffectSystem.ObjectHasStatusEffectWithTag and CName then
            return StatusEffectSystem.ObjectHasStatusEffectWithTag(player, CName.new("PhoneCall"))
        end
        return nil
    end)
    if ok and type(active) == "boolean" then return active end
    return nil
end

function inferPhoneContact(caller, addressee, contactName)
    local contactId = phoneNameToString(contactName)
    if contactId then return contactId end

    local callerText = phoneNameToString(caller)
    if callerText and not isPlayerPhoneName(callerText) then return callerText end

    local addresseeText = phoneNameToString(addressee)
    if addresseeText and not isPlayerPhoneName(addresseeText) then return addresseeText end

    return nil
end

function phoneCallInfoFromValue(value, source)
    if value == nil then return nil end

    local callPhase, callPhaseRaw = normalizePhoneEnum(
        readPhoneMember(value, {"callPhase", "CallPhase", "GetCallPhase"}),
        PHONE_CALL_PHASE_NAMES
    )
    local callMode, callModeRaw = normalizePhoneEnum(
        readPhoneMember(value, {"callMode", "CallMode", "GetCallMode"}),
        PHONE_CALL_MODE_NAMES
    )
    local callVisuals, callVisualsRaw = normalizePhoneEnum(
        readPhoneMember(value, {"visuals", "Visuals", "callVisuals", "CallVisuals", "GetVisuals"}),
        PHONE_CALL_VISUAL_NAMES
    )

    local caller = phoneNameToString(readPhoneMember(value, {"caller", "Caller", "GetCaller"}))
    local addressee = phoneNameToString(readPhoneMember(value, {"addressee", "Addressee", "GetAddressee"}))
    local contactId = inferPhoneContact(
        caller,
        addressee,
        readPhoneMember(value, {"contactName", "ContactName", "contact", "Contact", "GetContactName"})
    )
    local isPlayerCalling = boolFromValue(readPhoneMember(value, {"isPlayerCalling", "IsPlayerCalling", "GetIsPlayerCalling"}))
    if isPlayerCalling == nil then
        if caller and isPlayerPhoneName(caller) then
            isPlayerCalling = true
        elseif addressee and isPlayerPhoneName(addressee) then
            isPlayerCalling = false
        end
    end

    local isAudioCall = boolFromValue(readPhoneMember(value, {"isAudioCall", "IsAudioCall", "isAudio", "IsAudio", "GetIsAudioCall"}))
    if isAudioCall == nil and callMode then
        if callMode == "Audio" then isAudioCall = true end
        if callMode == "Video" then isAudioCall = false end
    end
    if callMode == nil and isAudioCall ~= nil then
        callMode = isAudioCall and "Audio" or "Video"
    end

    local managerActive = readPhoneManagerActive()
    local statusEffectActive = readPhoneCallStatusEffect()
    local isActive = managerActive
    if isActive == nil then isActive = statusEffectActive end
    if callPhase == "IncomingCall" or callPhase == "StartCall" then
        isActive = true
    elseif callPhase == "Undefined" or callPhase == "EndCall" then
        isActive = false
    end

    return {
        call_phase = callPhase,
        call_phase_raw = callPhaseRaw,
        call_mode = callMode,
        call_mode_raw = callModeRaw,
        call_visuals = callVisuals,
        call_visuals_raw = callVisualsRaw,
        is_audio_call = isAudioCall,
        is_player_calling = isPlayerCalling,
        is_player_triggered = boolFromValue(readPhoneMember(value, {"isPlayerTriggered", "IsPlayerTriggered", "GetIsPlayerTriggered"})),
        is_rejectable = boolFromValue(readPhoneMember(value, {"isRejectable", "IsRejectable", "GetIsRejectable"})),
        show_avatar = boolFromValue(readPhoneMember(value, {"showAvatar", "ShowAvatar", "GetShowAvatar"})),
        contact_id = contactId,
        contact_name = phoneContactDisplayName(contactId),
        caller = caller,
        addressee = addressee,
        is_phone_call_active = isActive,
        phone_status_effect = statusEffectActive,
        value = tostring(value or ""),
        source = source or "PhoneCallInformation",
    }
end

function phoneCallStateKey(info)
    return table.concat({
        tostring(info.call_phase or ""),
        tostring(info.call_mode or ""),
        tostring(info.call_visuals or ""),
        tostring(info.contact_id or ""),
        tostring(info.is_audio_call),
        tostring(info.is_phone_call_active),
        tostring(info.is_player_calling),
    }, "|")
end

function hasPhoneCallStrongDetail(info)
    return info.call_phase ~= nil
        or info.contact_id ~= nil
        or info.caller ~= nil
        or info.addressee ~= nil
end

function hasPhoneCallInfoDetail(info)
    return hasPhoneCallStrongDetail(info)
        or info.is_phone_call_active ~= nil
end

function phoneCallEventName(info, previous)
    if info.call_phase == "IncomingCall" then return "phone_call_incoming" end
    if info.call_phase == "StartCall" then return "phone_call_started" end
    if info.call_phase == "EndCall" then return "phone_call_ended" end
    if previous and previous.is_phone_call_active == true and info.is_phone_call_active == false then
        return "phone_call_ended"
    end
    if info.is_phone_call_active == true and (not previous or previous.is_phone_call_active ~= true) then
        return "phone_call_started"
    end
    return "phone_call_state_changed"
end

function appendPhoneCallInfoEvent(info, forceUnknown)
    if not info then return end
    if not hasPhoneCallInfoDetail(info) and not forceUnknown then return end

    local key = phoneCallStateKey(info)
    local previous = phoneCallStateCache
    if previous and previous.is_phone_call_active == false and info.is_phone_call_active == false then
        return
    end
    if not hasPhoneCallStrongDetail(info) and previous and previous.is_phone_call_active == info.is_phone_call_active then
        return
    end
    if previous and previous.key == key then return end

    local initiallyInactive = previous == nil
        and info.is_phone_call_active ~= true
        and (info.call_phase == nil or info.call_phase == "Undefined" or info.call_phase == "EndCall")
    phoneCallStateCache = {
        key = key,
        call_phase = info.call_phase,
        is_phone_call_active = info.is_phone_call_active,
    }
    if initiallyInactive and not forceUnknown then return end

    appendEventRows({
        {
            event = phoneCallEventName(info, previous),
            from = previous and previous.call_phase or nil,
            to = info.call_phase,
            call_phase = info.call_phase,
            call_phase_raw = info.call_phase_raw,
            call_mode = info.call_mode,
            call_mode_raw = info.call_mode_raw,
            call_visuals = info.call_visuals,
            call_visuals_raw = info.call_visuals_raw,
            is_audio_call = info.is_audio_call,
            is_player_calling = info.is_player_calling,
            is_player_triggered = info.is_player_triggered,
            is_rejectable = info.is_rejectable,
            show_avatar = info.show_avatar,
            contact_id = info.contact_id,
            contact_name = info.contact_name,
            caller = info.caller,
            addressee = info.addressee,
            is_phone_call_active = info.is_phone_call_active,
            phone_status_effect = info.phone_status_effect,
            value = info.value,
            source = info.source,
        }
    }, "phone-call-events")
end

function appendPhoneCallEventFromValue(value, source, forceUnknown)
    appendPhoneCallInfoEvent(phoneCallInfoFromValue(value, source), forceUnknown)
end

function readPhoneCallBlackboardValue()
    local okDefs, defs = pcall(function()
        return Game.GetAllBlackboardDefs()
    end)
    if not okDefs or not defs then return nil end

    local okDef, comDef = pcall(function()
        return defs.UI_ComDevice
    end)
    if not okDef or not comDef then return nil end

    local okField, field = pcall(function()
        return comDef.PhoneCallInformation
    end)
    if not okField or not field then return nil end

    local okSystem, blackboardSystem = pcall(function()
        return Game.GetBlackboardSystem()
    end)
    if not okSystem or not blackboardSystem then return nil end

    local okBlackboard, blackboard = pcall(function()
        return blackboardSystem:Get(comDef)
    end)
    if not okBlackboard or not blackboard then return nil end

    local okValue, value = pcall(function()
        return blackboard:GetVariant(field)
    end)
    if not okValue or not value then return nil end

    local okValid, valid = pcall(function()
        if value.IsValid then return value:IsValid() end
        return true
    end)
    if okValid and valid == false then return nil end
    return value
end

function pollPhoneCallEvent()
    local value = readPhoneCallBlackboardValue()
    if value then
        appendPhoneCallEventFromValue(value, "UI_ComDevice.PhoneCallInformation", false)
        return
    end

    local managerActive = readPhoneManagerActive()
    local statusEffectActive = readPhoneCallStatusEffect()
    local active = managerActive
    if active == nil then active = statusEffectActive end
    if phoneCallStateCache and phoneCallStateCache.is_phone_call_active == true and active == false then
        appendPhoneCallInfoEvent({
            call_phase = "EndCall",
            is_phone_call_active = false,
            phone_status_effect = statusEffectActive,
            source = "PhoneManager.IsPhoneCallActive",
        }, false)
    end
end

function registerPhoneCallObservers()
    local registered = false

    local function tryObserve(className, methodName, callback)
        local ok, err = pcall(function()
            Observe(className, methodName, callback)
        end)
        if ok then
            registered = true
        else
            print("[CP2077 Bridge] " .. className .. "." .. methodName .. " observer unavailable: " .. tostring(err))
        end
    end

    tryObserve("HudPhoneGameController", "OnTriggerCall", function(_, value)
        pcall(appendPhoneCallEventFromValue, value, "HudPhoneGameController.OnTriggerCall", true)
    end)

    tryObserve("PhoneSystem", "OnTriggerCall", function(_, request)
        pcall(appendPhoneCallEventFromValue, request, "PhoneSystem.OnTriggerCall", true)
    end)

    tryObserve("PhoneSystem", "TriggerCall", function(_, callMode, isAudioCall, contactName, isPlayerCalling, callPhase, isPlayerTriggered, isRejectable, showAvatar, visuals)
        pcall(appendPhoneCallEventFromValue, {
            callMode = callMode,
            isAudioCall = isAudioCall,
            contactName = contactName,
            isPlayerCalling = isPlayerCalling,
            callPhase = callPhase,
            isPlayerTriggered = isPlayerTriggered,
            isRejectable = isRejectable,
            showAvatar = showAvatar,
            visuals = visuals,
        }, "PhoneSystem.TriggerCall", true)
    end)

    if not registered then
        print("[CP2077 Bridge] Phone call observers unavailable: no hooks registered")
    end
    return registered
end

local COMBAT_BLACKBOARD_PROBES = {
    {def = "PlayerStateMachine", field = "Combat", access = "local_player", methods = {"GetInt", "GetUint", "GetBool"}},
    {def = "UI_Combat", field = "IsInCombat", access = "global", methods = {"GetBool", "GetInt", "GetUint"}},
    {def = "UI_Combat", field = "InCombat", access = "global", methods = {"GetBool", "GetInt", "GetUint"}},
    {def = "UI_Combat", field = "Combat", access = "global", methods = {"GetInt", "GetUint", "GetBool"}},
    {def = "UI_Combat", field = "CombatState", access = "global", methods = {"GetInt", "GetUint", "GetBool"}},
}

local function combatValueToState(value)
    local valueType = type(value)
    if valueType == "boolean" then return value, value end
    if valueType == "number" then return value == 1, value end

    local text = tostring(value or "")
    local lower = text:lower()
    if lower == "1" or lower == "true" or lower == "combat" or lower == "incombat" or lower == "active" then
        return true, text
    end
    if lower == "" or lower == "0" or lower == "2" or lower == "false" or lower == "none" or lower == "nil" then
        return false, text
    end
    return true, text
end

local function readCombatProbe(probe)
    local okDefs, defs = pcall(function()
        return Game.GetAllBlackboardDefs()
    end)
    if not okDefs or not defs then return nil end

    local okDef, defValue = pcall(function()
        return defs[probe.def]
    end)
    if not okDef or defValue == nil then return nil end

    local okField, fieldValue = pcall(function()
        return defValue[probe.field]
    end)
    if not okField or fieldValue == nil then return nil end

    local okSystem, blackboardSystem = pcall(function()
        return Game.GetBlackboardSystem()
    end)
    if not okSystem or not blackboardSystem then return nil end

    local blackboard = nil
    if probe.access == "local_player" then
        local player = Game.GetPlayer()
        if not player then return nil end
        local okEntityId, entityId = pcall(function()
            return player:GetEntityID()
        end)
        if not okEntityId or not entityId then return nil end
        local okBlackboard, localBlackboard = pcall(function()
            return blackboardSystem:GetLocalInstanced(entityId, defValue)
        end)
        if okBlackboard then blackboard = localBlackboard end
    else
        local okBlackboard, globalBlackboard = pcall(function()
            return blackboardSystem:Get(defValue)
        end)
        if okBlackboard then blackboard = globalBlackboard end
    end
    if not blackboard then return nil end

    for _, methodName in ipairs(probe.methods or {"GetBool", "GetInt", "GetUint"}) do
        local okValue, value = pcall(function()
            return blackboard[methodName](blackboard, fieldValue)
        end)
        if okValue and value ~= nil then
            local isInCombat, rawState = combatValueToState(value)
            local source = table.concat({probe.def, probe.field, probe.access, methodName}, ".")
            return isInCombat, rawState, source
        end
    end
    return nil
end

function readCombatState()
    for _, probe in ipairs(COMBAT_BLACKBOARD_PROBES) do
        local isInCombat, rawState, source = readCombatProbe(probe)
        if isInCombat ~= nil then
            return isInCombat, rawState, source
        end
    end
    return false, nil, "unavailable"
end

function pollCombatStateEvent()
    local isInCombat, rawState, source = readCombatState()
    if isInCombat == nil then return end

    local current = {
        is_in_combat = isInCombat and true or false,
        raw_state = rawState,
        source = source,
        raw_key = tostring(rawState),
    }

    if combatStateCache == nil then
        combatStateCache = current
        return
    end

    local previous = combatStateCache
    combatStateCache = current

    local eventName = nil
    if previous.is_in_combat ~= current.is_in_combat then
        eventName = current.is_in_combat and "combat_started" or "combat_ended"
    elseif previous.raw_key ~= current.raw_key then
        eventName = "combat_state_changed"
    end
    if not eventName then return end

    appendEventRows({
        {
            event = eventName,
            from = previous.raw_state,
            to = current.raw_state,
            is_in_combat = current.is_in_combat,
            combat_state = current.raw_state,
            combat_source = current.source,
            source = current.source,
        }
    }, "combat-events")
end

function callVehicleProbeMethod(object, methodName, ...)
    if object == nil or methodName == nil then return false, nil end
    local okMethod, method = pcall(function()
        return object[methodName]
    end)
    if not okMethod or method == nil then return false, nil end
    local okCall, value = pcall(function(...)
        return method(object, ...)
    end, ...)
    if okCall then return true, value end
    return false, nil
end

function vehicleBoolValue(value)
    if type(value) == "boolean" then return value end
    if type(value) == "number" then return value ~= 0 end
    if type(value) == "string" then
        local text = value:lower()
        if text == "true" or text == "1" then return true end
        if text == "false" or text == "0" then return false end
    end
    return nil
end

function vehicleObjectEntityIdText(object)
    if object == nil then return nil end
    local okId, entityId = pcall(function()
        return object:GetEntityID()
    end)
    if not okId or entityId == nil then return nil end
    local okHash, hash = pcall(function()
        return entityId.hash
    end)
    if okHash and hash ~= nil then return tostring(hash) end
    return tostring(entityId)
end

function vehicleSameEntity(left, right)
    local leftId = vehicleObjectEntityIdText(left)
    local rightId = vehicleObjectEntityIdText(right)
    return leftId ~= nil and rightId ~= nil and leftId == rightId
end

function readMountedVehicleObject(player)
    if player == nil then return nil, nil end

    for _, methodName in ipairs({"GetMountedVehicle", "GetVehicle", "GetMountedObject", "GetCurrentVehicle"}) do
        local okValue, value = callVehicleProbeMethod(player, methodName)
        if okValue and value ~= nil then
            return value, "PlayerPuppet." .. methodName
        end
    end

    local okSystem, vehicleSystem = pcall(function()
        return Game.GetVehicleSystem()
    end)
    if okSystem and vehicleSystem ~= nil then
        for _, methodName in ipairs({"GetMountedVehicle", "GetVehicle", "GetPlayerVehicle", "GetCurrentVehicle"}) do
            local okValue, value = callVehicleProbeMethod(vehicleSystem, methodName, player)
            if okValue and value ~= nil then
                return value, "VehicleSystem." .. methodName
            end
            okValue, value = callVehicleProbeMethod(vehicleSystem, methodName)
            if okValue and value ~= nil then
                return value, "VehicleSystem." .. methodName
            end
        end
    end

    return nil, nil
end

function readVehicleRole()
    local okPlayer, player = pcall(function()
        return Game.GetPlayer()
    end)
    if not okPlayer or player == nil then return "unknown", nil, "player_unavailable" end

    for _, methodName in ipairs({"IsPassenger", "IsVehiclePassenger", "IsInVehicleAsPassenger"}) do
        local okValue, value = callVehicleProbeMethod(player, methodName)
        local boolValue = okValue and vehicleBoolValue(value) or nil
        if boolValue == true then return "passenger", false, "PlayerPuppet." .. methodName end
    end

    for _, methodName in ipairs({"IsDriver", "IsVehicleDriver", "IsDriving", "IsPlayerDriver", "CanDrive", "CanControlVehicle", "IsControllingVehicle"}) do
        local okValue, value = callVehicleProbeMethod(player, methodName)
        local boolValue = okValue and vehicleBoolValue(value) or nil
        if boolValue == true then return "driver", true, "PlayerPuppet." .. methodName end
        if boolValue == false then return "passenger", false, "PlayerPuppet." .. methodName end
    end

    local vehicle, vehicleSource = readMountedVehicleObject(player)
    if vehicle ~= nil then
        for _, methodName in ipairs({"GetDriver", "GetDriverObject", "GetDriverSlotOccupant", "GetCurrentDriver"}) do
            local okValue, value = callVehicleProbeMethod(vehicle, methodName)
            if okValue and value ~= nil then
                if vehicleSameEntity(value, player) then
                    return "driver", true, tostring(vehicleSource or "vehicle") .. "." .. methodName
                end
                return "passenger", false, tostring(vehicleSource or "vehicle") .. "." .. methodName
            end
        end

        for _, methodName in ipairs({"IsPlayerDriver", "IsDriver", "IsControlledByPlayer", "IsPlayerControlling", "CanPlayerControl"}) do
            local okValue, value = callVehicleProbeMethod(vehicle, methodName, player)
            local boolValue = okValue and vehicleBoolValue(value) or nil
            if boolValue == nil then
                okValue, value = callVehicleProbeMethod(vehicle, methodName)
                boolValue = okValue and vehicleBoolValue(value) or nil
            end
            if boolValue == true then return "driver", true, tostring(vehicleSource or "vehicle") .. "." .. methodName end
            if boolValue == false then return "passenger", false, tostring(vehicleSource or "vehicle") .. "." .. methodName end
        end
    end

    return "unknown", nil, "vehicle_role_probe_unavailable"
end

function readVehicleState()
    local okDefs, defs = pcall(function()
        return Game.GetAllBlackboardDefs()
    end)
    if not okDefs or not defs then return false, nil, "none", false, "unavailable" end

    local okDef, vehicleDef = pcall(function()
        return defs.UI_ActiveVehicleData
    end)
    if not okDef or vehicleDef == nil then return false, nil, "none", false, "unavailable" end

    local okSystem, blackboardSystem = pcall(function()
        return Game.GetBlackboardSystem()
    end)
    if not okSystem or not blackboardSystem then return false, nil, "none", false, "unavailable" end

    local okBlackboard, blackboard = pcall(function()
        return blackboardSystem:Get(vehicleDef)
    end)
    if not okBlackboard or not blackboard then return false, nil, "none", false, "unavailable" end

    local mounted = false
    local camera = nil
    local role = nil
    local canControl = nil
    local roleSource = nil
    local okMountedField, mountedField = pcall(function()
        return vehicleDef.IsPlayerMounted
    end)
    if okMountedField and mountedField ~= nil then
        local okMounted, mountedValue = pcall(function()
            return blackboard:GetBool(mountedField)
        end)
        if okMounted then mounted = mountedValue and true or false end
    end

    local okCameraField, cameraField = pcall(function()
        return vehicleDef.IsTPPCameraOn
    end)
    if okCameraField and cameraField ~= nil then
        local okCamera, cameraValue = pcall(function()
            return blackboard:GetBool(cameraField)
        end)
        if okCamera then
            camera = cameraValue and "third_person" or "first_person"
        end
    end

    if mounted then
        role, canControl, roleSource = readVehicleRole()
        if role == "unknown" then
            role = "passenger"
            canControl = false
            roleSource = tostring(roleSource or "unknown") .. ".as_passenger"
        end
    else
        role = "none"
        canControl = false
        roleSource = "not_mounted"
    end

    local source = "UI_ActiveVehicleData.IsPlayerMounted"
    if roleSource ~= nil then
        source = source .. "+" .. tostring(roleSource)
    end
    return mounted, camera, role, canControl, source
end

function pollVehicleStateEvent()
    local isInVehicle, camera, role, canControl, source = readVehicleState()
    if isInVehicle == nil then return end

    local current = {
        is_in_vehicle = isInVehicle and true or false,
        camera = camera,
        role = role,
        can_control = canControl,
        source = source,
        camera_key = tostring(camera),
        role_key = tostring(role),
    }

    if vehicleStateCache == nil then
        vehicleStateCache = current
        return
    end

    local previous = vehicleStateCache
    vehicleStateCache = current

    local eventName = nil
    if previous.is_in_vehicle ~= current.is_in_vehicle then
        eventName = current.is_in_vehicle and "vehicle_entered" or "vehicle_exited"
    elseif current.is_in_vehicle and previous.camera_key ~= current.camera_key then
        eventName = "vehicle_camera_changed"
    elseif current.is_in_vehicle and previous.role_key ~= current.role_key then
        eventName = "vehicle_seat_changed"
    end
    if not eventName then return end

    local eventFrom = previous.is_in_vehicle
    local eventTo = current.is_in_vehicle
    if eventName == "vehicle_camera_changed" then
        eventFrom = previous.camera
        eventTo = current.camera
    elseif eventName == "vehicle_seat_changed" then
        eventFrom = previous.role
        eventTo = current.role
    end

    appendEventRows({
        {
            event = eventName,
            from = eventFrom,
            to = eventTo,
            is_in_vehicle = current.is_in_vehicle,
            vehicle_camera = current.camera,
            vehicle_role = current.role,
            vehicle_can_control = current.can_control,
            vehicle_source = current.source,
            source = current.source,
        }
    }, "vehicle-events")
end

local function hackingScalar(value)
    if value == nil then return nil end
    local valueType = type(value)
    if valueType == "number" or valueType == "boolean" or valueType == "string" then
        return value
    end
    local okEnumValue, enumValue = pcall(function()
        return value.value
    end)
    if okEnumValue and enumValue ~= nil then return tostring(enumValue) end
    return tostring(value)
end

function ensureHackingUiGameUI()
    if hackingUiGameUI and hackingUiObserversRegistered then
        return true, hackingUiGameUI
    end

    local okRequire, GameUI = pcall(require, "GameUI")
    if not okRequire or not GameUI then
        return false, "GameUI require failed: " .. tostring(GameUI)
    end

    if not hackingUiObserversRegistered then
        local okObserve, observeErr = pcall(function()
            GameUI.Observe({GameUI.Event.Scanner, GameUI.Event.QuickHack}, function()
                -- Polling below writes the canonical event rows; this observer
                -- only initializes GameUI's context tracking hooks.
            end)
        end)
        if not okObserve then
            return false, "GameUI observe failed: " .. tostring(observeErr)
        end
        hackingUiObserversRegistered = true
    end

    hackingUiGameUI = GameUI
    return true, GameUI
end

function readHackingUiState()
    local okGameUI, GameUI = ensureHackingUiGameUI()
    if not okGameUI then return false, false, nil, tostring(GameUI) end

    local okState, state = pcall(function()
        return GameUI.GetState()
    end)
    if not okState or type(state) ~= "table" then
        return false, false, nil, "GameUI.GetState unavailable"
    end

    local isScanner = state.isScanner and true or false
    local isQuickHack = state.isQuickHack and true or false
    local context = hackingScalar(state.context)
    return isScanner, isQuickHack, context, "GameUI.GetState", state
end

function scannerUiNow()
    if os and os.clock then return os.clock() end
    if os and os.time then return os.time() end
    return 0
end

function scannerUiTextFromValue(value)
    if value == nil then return nil end
    local raw = tostring(value)
    local okLocalized, localized = pcall(function()
        return localize(raw)
    end)
    local text = okLocalized and localized or raw
    if text == nil then return nil end
    text = tostring(text)
    text = text:gsub("^%s+", ""):gsub("%s+$", "")
    if text == "" then return nil end
    if text:find("userdata:", 1, true) or text:find("function:", 1, true) then return nil end
    return text, raw
end

function scannerUiExtractText(...)
    for index = 1, select("#", ...) do
        local value = select(index, ...)
        local text, raw = scannerUiTextFromValue(value)
        if text ~= nil then return text, raw, index, type(value) end
    end
    return nil
end

function scannerUiObjectDebugPart(value, index)
    if value == nil then return nil end
    local valueType = type(value)
    if valueType ~= "userdata" and valueType ~= "table" and valueType ~= "function" then return nil end

    local parts = {"arg" .. tostring(index) .. ":" .. valueType}
    local function add(label, fn)
        local ok, result = pcall(fn)
        if ok and result ~= nil and type(result) ~= "function" then
            local text = scannerUiHistoryClean(result)
            if text ~= "" and not text:find("userdata:", 1, true) then
                table.insert(parts, label .. "=" .. text)
            end
        end
    end

    if valueType ~= "function" then
        add("class", function() return value:GetClassName() end)
        add("name", function() return value:GetName() end)
        add("path", function() return value:GetPath() end)
        add("id", function() return value:GetID() end)
        add("entity", function() return value:GetEntityID() end)
        add("record", function()
            local record = value:GetRecord()
            if record ~= nil and record.GetID ~= nil then return record:GetID() end
            return record
        end)
    else
        table.insert(parts, scannerUiHistoryClean(tostring(value)))
    end
    return table.concat(parts, ",")
end

function scannerUiObjectDebugSummary(...)
    local parts = {}
    for index = 1, select("#", ...) do
        local part = scannerUiObjectDebugPart(select(index, ...), index)
        if part ~= nil and part ~= "" then
            table.insert(parts, part)
        end
    end
    if #parts == 0 then return nil end
    local text = table.concat(parts, " | ")
    if text:len() > 240 then
        text = text:sub(1, 237) .. "..."
    end
    return text
end

function scannerUiHistoryClean(value)
    if value == nil then return "" end
    local text = tostring(value)
    text = text:gsub("[\r\n\t|]", " ")
    text = text:gsub("^%s+", ""):gsub("%s+$", "")
    if text:len() > 48 then
        text = text:sub(1, 45) .. "..."
    end
    return text
end

function rememberScannerUiObservedText(text, raw, argIndex, source, now, objectDebug)
    if text == nil or text == "" then return nil end
    now = now or scannerUiNow()
    scannerUiTextSequence = scannerUiTextSequence + 1
    local item = {
        seq = scannerUiTextSequence,
        at = now,
        text = scannerUiHistoryClean(text),
        raw = scannerUiHistoryClean(raw),
        arg = argIndex,
        source = scannerUiHistoryClean(source),
        object_debug = objectDebug,
    }
    table.insert(scannerUiTextHistory, item)
    while #scannerUiTextHistory > SCANNER_UI_TEXT_HISTORY_MAX do
        table.remove(scannerUiTextHistory, 1)
    end
    return item
end

function scannerUiRecentTextHistory(now)
    now = now or scannerUiNow()
    local parts = {}
    for _, item in ipairs(scannerUiTextHistory) do
        if item.at ~= nil and (now - item.at) <= SCANNER_UI_TEXT_HISTORY_SECONDS then
            local age = now - item.at
            local raw = item.raw or ""
            local rawSuffix = ""
            if raw ~= "" and raw ~= item.text then
                rawSuffix = "<" .. raw .. ">"
            end
            table.insert(parts, tostring(item.seq or "?")
                .. "@" .. string.format("%.2f", age)
                .. ":" .. tostring(item.source or "")
                .. "#" .. tostring(item.arg or "")
                .. ":" .. tostring(item.text or "")
                .. rawSuffix)
        end
    end
    return table.concat(parts, " | ")
end

function scannerUiTextLooksUseful(text)
    if text == nil or text == "" then return false end
    if text:len() > 80 then return false end
    local lower = text:lower()
    for _, token in ipairs({
        "userdata", "function", "ink", "lockey", "ram", "debug",
        "扫描结果", "可用快速破解", "数据", "破解", "缺陷", "就绪",
        "传输", "故障", "开", "关闭", "帮助", "标记", "更改目标", "黑客",
    }) do
        if lower == token:lower() then return false end
    end
    return true
end

function scannerUiTextIsPanelLabel(text)
    if text == nil or text == "" then return true end
    local lower = text:lower()
    if lower == "x" then return true end
    if text:match("^%s*%[%s*[%d%.]+%s*%]%s*$") then return true end
    if text:match("^%s*ToCName%s*{") then return true end
    if lower:find("gameplay-", 1, true) then return true end
    if lower:find("displaynames", 1, true) then return true end
    if lower:find("loc_key", 1, true) then return true end
    if lower:find("lockey", 1, true) then return true end
    if lower:find("ram", 1, true) then return true end
    for _, token in ipairs({
        "快速破解", "设备类型", "战斗类型", "扫描结果", "可用快速破解",
        "经验值", "伤害", "缺陷", "传输", "故障", "不足", "接管", "劫持载具",
        "黑客", "数据", "破解", "上传", "协议", "类别",
    }) do
        if text:find(token, 1, true) then return true end
    end
    if text:find("/", 1, true) or text:find("-", 1, true) then return true end
    if text:find("秒", 1, true) then return true end
    if text:match("^%s*[%d%.]+%s*$") then return true end
    return false
end

function scannerUiTextIsHackingRelevant(text)
    if text == nil then return false end
    if text:find("扫描结果", 1, true) then return true end
    if text:find("可用快速破解", 1, true) then return true end
    if text:find("破解", 1, true) then return true end
    if text:find("快速", 1, true) then return true end
    if text:find("RAM", 1, true) then return true end
    return scannerUiTextLooksUseful(text)
end

function scannerUiTextLooksLikeQuickHackName(text)
    if text == nil then return false end
    if text:find("，", 1, true) or text:find("。", 1, true)
        or text:find(",", 1, true) or text:find(".", 1, true)
        or text:find("；", 1, true) or text:find(";", 1, true) then
        return false
    end
    if text:len() > 48 then return false end
    for _, token in ipairs({
        "引开", "故障", "短路", "过热", "传染", "感染", "义眼", "重启",
        "系统重置", "赛博精神病", "电磁", "音波", "自杀", "移动",
        "摄像头控制", "控制摄像头", "远程解除", "远程关闭", "远程停用",
        "远程激活", "启动过载", "过载", "友好模式", "协助模式", "辅助模式",
        "请求支援", "请求后援", "呼叫支援", "自毁", "紧急制动", "急刹车",
        "reboot", "overheat", "short circuit", "contagion", "ping",
        "weapon glitch", "cyberpsychosis", "suicide", "turn off",
        "remote deactivation", "initiate overload", "friendly mode",
        "assist mode", "request backup", "distract enemies", "self-destruct",
        "emergency brake", "floor it",
    }) do
        if text:lower():find(token:lower(), 1, true) then return true end
    end
    return false
end

function scannerUiTextLooksLikeContextualQuickHackName(text)
    if text == nil then return false end
    local value = tostring(text):gsub("^%s+", ""):gsub("%s+$", "")
    local lower = value:lower()
    for _, token in ipairs({
        "打开", "开启", "关闭", "停用", "禁用", "接管", "控制",
        "activate", "deactivate", "take control",
    }) do
        if lower == token:lower() then return true end
    end
    return false
end

function scannerUiTextLooksLikeDeviceInternalQuickHackName(text)
    if text == nil then return false end
    local value = tostring(text):gsub("^%s+", ""):gsub("%s+$", "")
    local lower = value:lower()
    for _, token in ipairs({
        "远程解除", "远程关闭", "远程停用", "remote deactivation",
    }) do
        if lower == token:lower() then return true end
    end
    return false
end

function scannerUiRecentHistoryHasText(text, now)
    if text == nil or text == "" then return false end
    now = now or scannerUiNow()
    for _, item in ipairs(scannerUiTextHistory) do
        if item.at ~= nil
            and (now - item.at) <= SCANNER_UI_TEXT_HISTORY_SECONDS
            and item.text == text then
            return true
        end
    end
    return false
end

function scannerUiRememberQuickHackAlias(internalName, aliasName)
    if internalName == nil or internalName == "" then return false end
    if aliasName == nil or aliasName == "" then return false end
    if not scannerUiTextLooksLikeDeviceInternalQuickHackName(internalName) then return false end
    if not scannerUiTextLooksLikeContextualQuickHackName(aliasName) then return false end
    scannerUiQuickHackAliasMap[internalName] = aliasName
    return true
end

function scannerUiPreferredAliasForQuickHackAction(actionName, now)
    if actionName == nil or actionName == "" then return nil end
    now = now or scannerUiNow()
    local value = tostring(actionName):gsub("^%s+", ""):gsub("%s+$", "")
    local learnedAlias = scannerUiQuickHackAliasMap[value]
    if learnedAlias ~= nil and learnedAlias ~= "" then
        return learnedAlias
    end
    local lower = value:lower()
    if lower == "远程解除" or lower == "远程关闭" or lower == "远程停用"
        or lower == "remote deactivation" then
        for _, alias in ipairs({ "关闭", "停用", "禁用", "turn off", "deactivate" }) do
            if scannerUiAvailableActionSet[alias] ~= nil
                or scannerUiRecentHistoryHasText(alias, now) then
                return alias
            end
        end
    end
    if lower == "远程激活" or lower == "remote activation" then
        for _, alias in ipairs({ "打开", "开启", "activate" }) do
            if scannerUiAvailableActionSet[alias] ~= nil
                or scannerUiRecentHistoryHasText(alias, now) then
                return alias
            end
        end
    end
    return nil
end

function scannerUiTextLooksLikeQuickHackDisplayAlias(text, now)
    if not scannerUiTextLooksLikeContextualQuickHackName(text) then return false end
    now = now or scannerUiNow()
    if now <= scannerUiQuickHackArmedUntil then return true end
    if scannerUiLastQuickHackName ~= nil
        and scannerUiLastQuickHackName ~= ""
        and (now - scannerUiLastQuickHackAt) <= 0.35
        and scannerUiTextLooksLikeDeviceInternalQuickHackName(scannerUiLastQuickHackName) then
        return true
    end
    return false
end

function scannerUiTextLooksLikeDeviceTargetName(text)
    if text == nil or text == "" then return false end
    if not scannerUiTextLooksUseful(text) then return false end
    if scannerUiTextIsPanelLabel(text) then return false end
    if scannerUiTextLooksLikeQuickHackName(text) then return false end
    if scannerUiTextLooksLikeContextualQuickHackName(text) then return false end
    if text:match("^%s*%[%s*[%d%.]+%s*%]%s*$") then return false end
    if text:match("^%s*ToCName%s*{") then return false end
    if text:len() > 64 then return false end
    for _, token in ipairs({
        "控制权", "操纵设备", "基本功能", "经验值", "网络接入仓",
        "RAM", "快速破解", "设备类型",
    }) do
        if text:find(token, 1, true) then return false end
    end
    local lower = text:lower()
    for _, token in ipairs({
        "监控探头", "摄像头", "炮塔", "无人机", "接入点", "终端",
        "camera", "turret", "drone", "access point", "terminal",
    }) do
        if lower:find(token:lower(), 1, true) then return true end
    end
    return false
end

function scannerUiTextLooksLikeTargetName(text)
    if not scannerUiTextLooksUseful(text) then return false end
    if scannerUiTextIsPanelLabel(text) then return false end
    if scannerUiTextLooksLikeQuickHackName(text) then return false end
    if scannerUiTextLooksLikeContextualQuickHackName(text) then return false end
    if text:find("…", 1, true) or text:find("...", 1, true) then return false end
    if text:match("^%s*%[%s*[%d%.]+%s*%]%s*$") then return false end
    if text:match("^%s*ToCName%s*{") then return false end
    if scannerUiTextLooksLikeDeviceTargetName(text) then return true end
    if text:find("，", 1, true) or text:find("。", 1, true)
        or text:find(",", 1, true) or text:find(".", 1, true)
        or text:find("：", 1, true) or text:find(":", 1, true)
        or text:find("！", 1, true) or text:find("!", 1, true) then
        return false
    end
    if text:len() > 48 then return false end
    if tonumber(text) ~= nil then return false end
    return true
end

function touchScannerUiActive(now, seconds)
    now = now or scannerUiNow()
    scannerUiLastActivityAt = now
    local untilTime = now + (seconds or SCANNER_UI_ACTIVE_GRACE_SECONDS)
    if untilTime > scannerUiActiveUntil then
        scannerUiActiveUntil = untilTime
    end
end

function resetScannerUiAvailableActions()
    scannerUiAvailableActionList = {}
    scannerUiAvailableActionSet = {}
    scannerUiAvailableActionsAt = 0
    scannerUiPrimaryQuickHackName = nil
    scannerUiActionTargetInfo = nil
    scannerUiActionTargetAt = 0
end

function scannerUiAvailableActionsText()
    if #scannerUiAvailableActionList == 0 then return "" end
    return table.concat(scannerUiAvailableActionList, "、")
end

function scannerUiAvailableActionsLookDeviceScoped()
    for _, actionName in ipairs(scannerUiAvailableActionList) do
        local action = tostring(actionName or "")
        for _, token in ipairs({
            "启动过载", "摄像头控制", "关闭", "打开", "远程解除", "远程激活",
            "自毁", "友好模式", "协助模式", "引开敌人",
            "overload", "camera", "turn off", "activate", "remote",
            "self-destruct", "friendly mode", "distract",
        }) do
            if action:lower():find(token:lower(), 1, true) then return true end
        end
    end
    return false
end

function scannerUiTargetInfoFromName(targetName, confidence, source, seenAt)
    if targetName == nil or targetName == "" then return nil end
    return {
        id = targetName,
        name = targetName,
        class = "ui_text",
        confidence = confidence or "ui_text",
        seen_at = seenAt or scannerUiNow(),
        source = source or "ScannerUI.Text",
    }
end

function rememberScannerUiActionTarget(now, source)
    if #scannerUiAvailableActionList == 0 then return false end
    if scannerUiLastTargetName == nil or scannerUiLastTargetName == "" then return false end
    now = now or scannerUiNow()

    local targetIsDevice = scannerUiTextLooksLikeDeviceTargetName(scannerUiLastTargetName)
    local actionsLookDeviceScoped = scannerUiAvailableActionsLookDeviceScoped()
    if actionsLookDeviceScoped and not targetIsDevice then
        return false
    end

    if scannerUiAvailableActionsAt > 0
        and scannerUiLastTargetAt > scannerUiAvailableActionsAt + SCANNER_UI_ACTION_TARGET_BIND_SLOP_SECONDS then
        return false
    end

    scannerUiActionTargetInfo = scannerUiTargetInfoFromName(
        scannerUiLastTargetName,
        "ui_text_action_binding",
        source or "ScannerUI.Text.action_target",
        scannerUiLastTargetAt
    )
    scannerUiActionTargetAt = now
    return true
end

function freshScannerUiActionTargetInfo(now)
    now = now or scannerUiNow()
    if scannerUiActionTargetInfo == nil then return nil end
    if #scannerUiAvailableActionList == 0 then return nil end
    if (now - scannerUiActionTargetAt) > SCANNER_UI_ACTION_TARGET_GRACE_SECONDS then return nil end
    return scannerUiActionTargetInfo
end

function rememberScannerUiAvailableAction(actionName, now)
    if actionName == nil or actionName == "" then return false end
    now = now or scannerUiNow()
    if scannerUiAvailableActionSet[actionName] == nil then
        table.insert(scannerUiAvailableActionList, actionName)
        scannerUiAvailableActionSet[actionName] = true
        if scannerUiPrimaryQuickHackName == nil or scannerUiPrimaryQuickHackName == "" then
            scannerUiPrimaryQuickHackName = actionName
        end
    end
    scannerUiAvailableActionsAt = now
    rememberScannerUiActionTarget(now, "ScannerUI.Text.action")
    return true
end

function scannerUiReplaceLastAvailableAction(newActionName, now)
    if newActionName == nil or newActionName == "" then return false end
    if #scannerUiAvailableActionList == 0 then return false end
    now = now or scannerUiNow()
    local oldActionName = scannerUiAvailableActionList[#scannerUiAvailableActionList]
    if oldActionName == newActionName then return true end
    scannerUiAvailableActionSet[oldActionName] = nil
    if scannerUiAvailableActionSet[newActionName] ~= nil then
        table.remove(scannerUiAvailableActionList, #scannerUiAvailableActionList)
    else
        scannerUiAvailableActionList[#scannerUiAvailableActionList] = newActionName
        scannerUiAvailableActionSet[newActionName] = true
    end
    if scannerUiPrimaryQuickHackName == oldActionName then
        scannerUiPrimaryQuickHackName = newActionName
    end
    scannerUiAvailableActionsAt = now
    return true
end

function rememberScannerUiQuickHackActionText(actionName, now, isDisplayAlias)
    if actionName == nil or actionName == "" then return nil end
    now = now or scannerUiNow()
    if isDisplayAlias
        and scannerUiLastQuickHackName ~= nil
        and scannerUiLastQuickHackName ~= ""
        and (now - scannerUiLastQuickHackAt) <= 0.75 then
        scannerUiRememberQuickHackAlias(scannerUiLastQuickHackName, actionName)
    end
    local aliasName = scannerUiPreferredAliasForQuickHackAction(actionName, now)
    if aliasName ~= nil and aliasName ~= "" then
        actionName = aliasName
        isDisplayAlias = true
    end
    local replacedInternalName = false
    if isDisplayAlias
        and scannerUiLastQuickHackName ~= nil
        and scannerUiLastQuickHackName ~= ""
        and (now - scannerUiLastQuickHackAt) <= 0.35
        and scannerUiTextLooksLikeDeviceInternalQuickHackName(scannerUiLastQuickHackName) then
        replacedInternalName = scannerUiReplaceLastAvailableAction(actionName, now)
    end
    scannerUiLastQuickHackName = actionName
    scannerUiLastQuickHackAt = now
    if not replacedInternalName then
        rememberScannerUiAvailableAction(actionName, now)
    end
    return actionName
end

function appendScannerContextEvent(source)
    if scannerUiLastTargetName == nil or scannerUiLastTargetName == "" then return false end
    local now = scannerUiNow()
    if #scannerUiAvailableActionList > 0
        and (now - scannerUiAvailableActionsAt) > SCANNER_UI_AVAILABLE_ACTIONS_GRACE_SECONDS then
        resetScannerUiAvailableActions()
    end
    local actionsText = scannerUiAvailableActionsText()
    local actionTargetInfo = nil
    if actionsText ~= "" then
        rememberScannerUiActionTarget(now, source or "ScannerUI.Text.context")
        actionTargetInfo = freshScannerUiActionTargetInfo(now)
    end
    local contextTargetName = (actionTargetInfo and actionTargetInfo.name) or scannerUiLastTargetName
    local contextKey = tostring(contextTargetName) .. "|" .. tostring(actionsText)
    if scannerUiLastContextKey == contextKey then
        return false
    end
    scannerUiLastContextKey = contextKey
    scannerUiLastContextAt = now
    appendEventRows({
        {
            event = "scanner_context",
            target_id = (actionTargetInfo and actionTargetInfo.id) or scannerUiLastTargetName,
            target_name = contextTargetName,
            target_class = (actionTargetInfo and actionTargetInfo.class) or "ui_text",
            target_confidence = (actionTargetInfo and actionTargetInfo.confidence) or "ui_text_context",
            available_actions = actionsText,
            available_action_count = #scannerUiAvailableActionList,
            primary_action = scannerUiPrimaryQuickHackName,
            ui_text_history = scannerUiRecentTextHistory(now),
            is_scanner = true,
            is_quick_hack = #scannerUiAvailableActionList > 0,
            hacking_context = "Scanning",
            hacking_source = source or "ScannerUI.Text.context",
            source = source or "ScannerUI.Text.context",
        }
    })
    return true
end

function appendScannerUiTextEvent(kind, text, source, debugInfo)
    if text == nil or text == "" then return end
    local dedupeKey = tostring(kind or "text") .. "|" .. tostring(text)
    if scannerUiTextDedupe[dedupeKey] ~= nil then return false end
    scannerUiTextDedupe[dedupeKey] = scannerUiNow()
    touchScannerUiActive(nil, SCANNER_UI_ACTIVE_GRACE_SECONDS)
    local info = debugInfo or {}
    appendEventRows({
        {
            event = "scanner_ui_text",
            ui_text_kind = kind or "text",
            ui_text = text,
            ui_text_raw = info.raw,
            ui_text_arg_index = info.arg,
            ui_text_source = info.source or source,
            ui_text_object_debug = info.object_debug,
            ui_text_seq = info.seq,
            ui_text_history = scannerUiRecentTextHistory(),
            is_scanner = true,
            is_quick_hack = (kind == "quickhack" or kind == "quickhack_header") and true or false,
            hacking_context = "Scanning",
            hacking_source = source or "ScannerUI.Text",
            source = source or "ScannerUI.Text",
        }
    })
    pcall(appendBraindanceUiTextEvent, kind or "text", text, source or "ScannerUI.Text")
    return true
end

function rememberScannerUiPendingTarget(text, now)
    if not scannerUiTextLooksLikeTargetName(text) then return false end
    scannerUiPendingTargetName = text
    scannerUiPendingTargetAt = now or scannerUiNow()
    return true
end

function flushScannerUiPendingTarget(now, source)
    if scannerUiPendingTargetName == nil or scannerUiPendingTargetName == "" then return false end
    now = now or scannerUiNow()
    if (now - scannerUiPendingTargetAt) > SCANNER_UI_PENDING_TARGET_SECONDS then return false end
    local targetName = scannerUiPendingTargetName
    scannerUiPendingTargetName = nil
    scannerUiPendingTargetAt = 0
    appendScannerUiTargetEvent(targetName, source or "ScannerUI.Text.pending", "ui_text_pending")
    return true
end

function appendScannerUiTargetEvent(targetName, source, confidence)
    if targetName == nil or targetName == "" then return end
    local now = scannerUiNow()
    local isSameTarget = scannerUiLastTargetName == targetName
    scannerUiScanResultArmedUntil = 0
    scannerUiTargetCandidateUntil = 0
    scannerUiTargetSuppressUntil = now + 0.75
    scannerUiLastTargetName = targetName
    scannerUiLastTargetAt = now
    if scannerUiPendingTargetName == targetName then
        scannerUiPendingTargetName = nil
        scannerUiPendingTargetAt = 0
    end
    scannerTargetCache = {
        key = "ui|" .. tostring(targetName),
        info = {
            id = targetName,
            name = targetName,
            class = "ui_text",
            confidence = confidence or "ui_text",
            seen_at = now,
            source = source or "ScannerUI.Text",
        },
    }
    if isSameTarget then
        appendScannerContextEvent(source or "ScannerUI.Text")
        return false
    end
    appendEventRows({
        {
            event = "scanner_target_changed",
            target_id = targetName,
            target_name = targetName,
            target_class = "ui_text",
            target_confidence = confidence or "ui_text",
            is_scanner = true,
            is_quick_hack = false,
            hacking_context = "Scanning",
            hacking_source = source or "ScannerUI.Text",
            source = source or "ScannerUI.Text",
        }
    })
    appendScannerUiTextEvent("target", targetName, source or "ScannerUI.Text")
    appendScannerContextEvent(source or "ScannerUI.Text")
    return true
end

function freshScannerUiTargetInfo(now)
    now = now or scannerUiNow()
    if scannerUiLastTargetName == nil or scannerUiLastTargetName == "" then return nil end
    if (now - scannerUiLastTargetAt) > SCANNER_UI_TARGET_BIND_SECONDS then return nil end
    return {
        id = scannerUiLastTargetName,
        name = scannerUiLastTargetName,
        class = "ui_text",
        confidence = "ui_text_recent",
        seen_at = scannerUiLastTargetAt,
        source = "ScannerUI.Text.recent",
    }
end

function unknownQuickHackTargetInfo()
    return {
        id = "unknown",
        name = "未知目标",
        class = "unknown",
        confidence = "missing_scanner_target",
        source = "ScannerUI.Text.missing_target",
    }
end

function recentScannerUiDeviceTargetInfo(now)
    now = now or scannerUiNow()
    for i = #scannerUiTextHistory, 1, -1 do
        local item = scannerUiTextHistory[i]
        if item ~= nil
            and item.at ~= nil
            and (now - item.at) <= SCANNER_UI_TEXT_HISTORY_SECONDS
            and scannerUiTextLooksLikeDeviceTargetName(item.text) then
            return {
                id = item.text,
                name = item.text,
                class = "ui_text",
                confidence = "ui_text_history_device",
                seen_at = item.at,
                source = item.source or "ScannerUI.Text.history",
            }
        end
    end
    return nil
end

function clearScannerUiTargetBinding()
    scannerUiLastTargetName = nil
    scannerUiLastTargetAt = 0
    scannerUiPendingTargetName = nil
    scannerUiPendingTargetAt = 0
    scannerUiScanResultArmedUntil = 0
    scannerUiTargetCandidateUntil = 0
    scannerUiTargetSuppressUntil = 0
    scannerTargetCache = nil
    resetScannerUiAvailableActions()
    scannerUiTextDedupe = {}
    scannerUiLastContextKey = nil
    scannerUiLastContextAt = 0
    scannerUiTextHistory = {}
end

function scannerInputLooksRelevant(actionName)
    local normalized = normalizeActionName(actionName)
    if normalized == "" then return false end
    for _, token in ipairs({
        "scanner", "scan", "vision", "focus", "quickhack", "quickhackmode",
        "cyberdeck", "cyberscanner", "kiroshi",
    }) do
        if normalized:find(token, 1, true) then return true end
    end
    return false
end

function scannerInputPhase(actionType, actionValue)
    local typeText = tostring(actionType or ""):lower()
    local value = tonumber(actionValue)
    if typeText:find("release", 1, true) then return "release" end
    if typeText:find("press", 1, true) then return "press" end
    if value ~= nil then
        if value <= 0 then return "release" end
        return "press"
    end
    return "unknown"
end

function scannerUiCurrentlyOpen()
    if hackingUiStateCache and hackingUiStateCache.is_scanner then return true end
    if scannerUiLastActivityAt ~= nil and scannerUiLastActivityAt > 0 then return true end
    return false
end

function appendScannerClosedFromInput(actionName, actionType, actionValue, force)
    if not force and not scannerUiCurrentlyOpen() then return false end
    local source = "PlayerPuppet.OnAction.scanner_input"
    appendEventRows({
        {
            event = "scanner_closed",
            from = true,
            to = false,
            is_hacking_ui = false,
            is_scanner = false,
            is_quick_hack = false,
            hacking_context = "Default",
            hacking_source = source,
            action_name = actionName,
            normalized_action = normalizeActionName(actionName),
            action_type = actionType,
            action_value = actionValue,
            source = source,
        }
    })
    clearScannerUiTargetBinding()
    scannerUiActiveUntil = 0
    scannerUiLastActivityAt = 0
    hackingUiStateCache = {
        is_scanner = false,
        is_quick_hack = false,
        is_hacking_ui = false,
        context = "Default",
        source = source,
    }
    return true
end

function appendScannerInputActionEvent(action)
    if not action then return end
    local actionName = actionNameString(action)
    if not scannerInputLooksRelevant(actionName) then return end
    local actionType = actionTypeString(action)
    local actionValue = actionValueNumber(action)
    local phase = scannerInputPhase(actionType, actionValue)
    if SCANNER_INPUT_ACTION_EVENTS_ENABLED then
        appendEventRows({
            {
                event = "scanner_input_action",
                action_name = actionName,
                normalized_action = normalizeActionName(actionName),
                action_type = actionType,
                action_value = actionValue,
                source = "PlayerPuppet.OnAction.scanner_input",
            }
        })
    end
    if phase == "press" then
        scannerInputHeld = true
        touchScannerUiActive(nil, SCANNER_UI_ACTIVE_GRACE_SECONDS)
    elseif phase == "release" then
        local forceClose = scannerInputHeld
        scannerInputHeld = false
        appendScannerClosedFromInput(actionName, actionType, actionValue, forceClose)
    end
end

function scannerUiHandleText(text, source, debugInfo)
    if text == nil or text == "" then return end

    local now = scannerUiNow()
    local isDisplayAliasQuickHackName = scannerUiTextLooksLikeQuickHackDisplayAlias(text, now)
    local isContextualQuickHackName = (now <= scannerUiQuickHackArmedUntil
        and scannerUiTextLooksLikeContextualQuickHackName(text))
        or isDisplayAliasQuickHackName
    if not scannerUiTextIsHackingRelevant(text) and not isContextualQuickHackName then return end

    local dedupeKey = tostring(source or "") .. "|" .. tostring(text)
    local previous = scannerUiTextDedupe[dedupeKey]
    if previous ~= nil and (now - previous) < 0.20 then return end
    scannerUiTextDedupe[dedupeKey] = now

    if text:find("扫描结果", 1, true) then
        scannerUiScanResultArmedUntil = now + 1.50
        appendScannerUiTextEvent("scan_result_header", text, source or "ScannerUI.Text", debugInfo)
        return
    end
    if text:find("可用快速破解", 1, true) then
        scannerUiQuickHackArmedUntil = now + 1.50
        scannerUiTargetCandidateUntil = now + 1.50
        appendScannerUiTextEvent("quickhack_header", text, source or "ScannerUI.Text", debugInfo)
        flushScannerUiPendingTarget(now, source or "ScannerUI.Text")
        return
    end
    if scannerUiTextLooksLikeQuickHackUpload(text) then
        appendQuickHackUploadEventFromScannerUi(source or "ScannerUI.Text")
        return
    end

    if not scannerUiTextLooksUseful(text) and not isContextualQuickHackName then return end

    if now <= scannerUiActiveUntil
        and now > scannerUiTargetSuppressUntil
        and not isContextualQuickHackName
        and scannerUiTextLooksLikeTargetName(text) then
        appendScannerUiTargetEvent(text, source or "ScannerUI.Text")
        return
    end

    if now <= scannerUiScanResultArmedUntil
        and now > scannerUiTargetSuppressUntil
        and not isContextualQuickHackName
        and scannerUiTextLooksLikeTargetName(text) then
        appendScannerUiTargetEvent(text, source or "ScannerUI.Text")
        return
    end

    if (now <= scannerUiQuickHackArmedUntil or isDisplayAliasQuickHackName)
        and (scannerUiTextLooksLikeQuickHackName(text) or isContextualQuickHackName) then
        local quickHackText = rememberScannerUiQuickHackActionText(text, now, isDisplayAliasQuickHackName) or text
        scannerUiTargetCandidateUntil = now + 1.50
        appendScannerUiTextEvent("quickhack", quickHackText, source or "ScannerUI.Text", debugInfo)
        flushScannerUiPendingTarget(now, source or "ScannerUI.Text")
        appendScannerContextEvent(source or "ScannerUI.Text")
        return
    end

    if scannerUiTextLooksLikeQuickHackName(text) or isDisplayAliasQuickHackName then
        local quickHackText = rememberScannerUiQuickHackActionText(text, now, isDisplayAliasQuickHackName) or text
        scannerUiTargetCandidateUntil = now + 1.50
        appendScannerUiTextEvent("quickhack", quickHackText, source or "ScannerUI.Text", debugInfo)
        flushScannerUiPendingTarget(now, source or "ScannerUI.Text")
        appendScannerContextEvent(source or "ScannerUI.Text")
        return
    end

    if now <= scannerUiTargetCandidateUntil
        and now > scannerUiTargetSuppressUntil
        and not isContextualQuickHackName
        and scannerUiTextLooksLikeTargetName(text) then
        appendScannerUiTargetEvent(text, source or "ScannerUI.Text")
        return
    end
end

function scannerUiObserveTextCallback(arg1, arg2, arg3, arg4, source)
    local text, raw, argIndex, rawType = scannerUiExtractText(arg4, arg3, arg2, arg1)
    if text == nil then return end
    local objectDebug = nil
    if braindanceActiveCache == true and braindanceUiTextAllowed() and (
        braindanceLayerFromText(text) ~= nil
        or braindanceModeFromText(text) ~= nil
        or braindanceActionFromText(text) ~= nil
        or braindanceScanKindFromText(text) ~= nil
    ) then
        pcall(appendBraindanceUiTextEvent, "bd_text", text, source or "ScannerUI.Text")
    end
    local isScannerHeader = text:find("扫描结果", 1, true) ~= nil
    local isQuickHackHeader = text:find("可用快速破解", 1, true) ~= nil
    local now = scannerUiNow()
    local isQuickHackName = scannerUiTextLooksLikeQuickHackName(text)
        or (now <= scannerUiQuickHackArmedUntil and scannerUiTextLooksLikeContextualQuickHackName(text))
        or scannerUiTextLooksLikeQuickHackDisplayAlias(text, now)
    local isTargetName = scannerUiTextLooksLikeTargetName(text) and not isQuickHackName
    local isScannerUiActive = now <= scannerUiActiveUntil
    local shouldRememberText = isScannerHeader
        or isQuickHackHeader
        or isQuickHackName
        or isScannerUiActive
        or now <= scannerUiQuickHackArmedUntil
        or now <= scannerUiTargetCandidateUntil
        or scannerUiTextIsHackingRelevant(text)
    local debugInfo = nil
    if shouldRememberText then
        objectDebug = scannerUiObjectDebugSummary(arg4, arg3, arg2, arg1)
        debugInfo = rememberScannerUiObservedText(text, raw, argIndex, source or "ScannerUI.Text", now, objectDebug)
        if debugInfo then
            debugInfo.raw_type = rawType
        end
    end
    if isScannerHeader or isQuickHackHeader or isQuickHackName or (isTargetName and isScannerUiActive) then
        touchScannerUiActive(now, SCANNER_UI_ACTIVE_GRACE_SECONDS)
    end
    if isTargetName and isScannerUiActive then
        rememberScannerUiPendingTarget(text, now)
    end
    if not isScannerHeader and not isQuickHackHeader and not isQuickHackName
        and not (isTargetName and isScannerUiActive)
        and now > scannerUiScanResultArmedUntil
        and now > scannerUiQuickHackArmedUntil
        and now > scannerUiTargetCandidateUntil then
        return
    end
    scannerUiHandleText(text, source or "ScannerUI.Text", debugInfo)
end

function registerScannerUiTextObservers()
    if scannerUiTextObserveRegistered then return true end
    local registered = 0
    for _, target in ipairs({
        {"inkTextRef", "SetText"},
        {"inkTextWidget", "SetText"},
        {"inkTextRef", "SetLocalizedText"},
        {"inkTextWidget", "SetLocalizedText"},
    }) do
        local source = "ScannerUI.Text." .. target[2]
        local okObserve = pcall(function()
            ObserveAfter(target[1], target[2], function(arg1, arg2, arg3, arg4)
                pcall(scannerUiObserveTextCallback, arg1, arg2, arg3, arg4, source)
            end)
        end)
        if okObserve then registered = registered + 1 end
    end
    scannerUiTextObserveRegistered = registered > 0
    if not scannerUiTextObserveRegistered then
        scannerUiTextObserveError = "no text observer registered"
        print("[CP2077 Bridge] scanner UI text observers unavailable")
    else
        print("[CP2077 Bridge] scanner UI text observers registered: " .. tostring(registered))
    end
    return scannerUiTextObserveRegistered
end

function rememberScannerTargetWindow(hackingState, uiState)
    if not hackingState then return end
    if hackingState.is_hacking_ui then
        if not tostring(hackingState.source or ""):find(".debounced", 1, true) then
            touchScannerUiActive(nil, SCANNER_UI_ACTIVE_GRACE_SECONDS)
        end
        scannerTargetGracePolls = SCANNER_TARGET_GRACE_POLLS
        scannerTargetLastHackingState = hackingState
        scannerTargetLastUiState = uiState or scannerTargetLastUiState
        if scannerUiNow() > scannerUiTargetSuppressUntil then
            scannerUiTargetCandidateUntil = scannerUiNow() + 1.50
        end
    end
end

function pollHackingUiStateEvent()
    local isScanner, isQuickHack, context, source, uiState = readHackingUiState()
    if isScanner == nil or isQuickHack == nil then return end

    local current = {
        is_scanner = isScanner and true or false,
        is_quick_hack = isQuickHack and true or false,
        is_hacking_ui = (isScanner or isQuickHack) and true or false,
        context = context,
        source = source,
    }

    if hackingUiStateCache == nil then
        rememberScannerTargetWindow(current, uiState)
        hackingUiStateCache = current
        return
    end

    local previous = hackingUiStateCache
    hackingUiStateCache = current
    rememberScannerTargetWindow(current, uiState)
    if previous.is_scanner ~= current.is_scanner and current.is_scanner then
        clearScannerUiTargetBinding()
    end
    if SCANNER_LOOK_AT_POLL_ENABLED and previous.is_hacking_ui and not current.is_hacking_ui then
        scannerTargetGracePolls = SCANNER_TARGET_GRACE_POLLS
        scannerTargetLastHackingState = previous
        scannerTargetLastUiState = scannerTargetLastUiState or uiState
        if type(pollScannerTargetEvent) == "function" then
            local okScannerTarget, scannerTargetErr = pcall(pollScannerTargetEvent)
            if not okScannerTarget then
                local errText = tostring(scannerTargetErr)
                if scannerTargetPollLastError ~= errText then
                    scannerTargetPollLastError = errText
                    print("[CP2077 Bridge] scanner target poll error: " .. errText)
                end
            end
        end
    end

    local events = {}
    local function addEvent(name, fromValue, toValue)
        table.insert(events, {
            event = name,
            from = fromValue,
            to = toValue,
            is_hacking_ui = current.is_hacking_ui,
            is_scanner = current.is_scanner,
            is_quick_hack = current.is_quick_hack,
            hacking_context = current.context,
            hacking_source = current.source,
            source = current.source,
        })
    end

    if previous.is_scanner ~= current.is_scanner then
        if current.is_scanner or HACKING_UI_CLOSED_EVENTS_ENABLED then
            addEvent(current.is_scanner and "scanner_opened" or "scanner_closed", previous.is_scanner, current.is_scanner)
        end
    end
    if previous.is_quick_hack ~= current.is_quick_hack then
        if current.is_quick_hack or HACKING_UI_CLOSED_EVENTS_ENABLED then
            addEvent(current.is_quick_hack and "quickhack_opened" or "quickhack_closed", previous.is_quick_hack, current.is_quick_hack)
        end
    end

    appendEventRows(events)
    if previous.is_hacking_ui and not current.is_hacking_ui then
        clearScannerUiTargetBinding()
        scannerUiActiveUntil = 0
        scannerUiLastActivityAt = 0
    end
end

function developmentScalar(value)
    if value == nil then return nil end
    local valueType = type(value)
    if valueType == "number" or valueType == "boolean" or valueType == "string" then
        return value
    end
    local okEnumValue, enumValue = pcall(function()
        return value.value
    end)
    if okEnumValue and enumValue ~= nil then return tostring(enumValue) end
    return tostring(value)
end

function developmentOwnerKey(owner)
    if owner == nil then return "nil" end
    local okEntityId, entityId = pcall(function()
        return owner:GetEntityID()
    end)
    if okEntityId and entityId ~= nil then
        local okHash, hash = pcall(function()
            return entityId.hash
        end)
        if okHash and hash ~= nil then return tostring(hash) end
        return tostring(entityId)
    end
    return tostring(owner)
end

function developmentRequestArg(arg1, arg2)
    if arg2 ~= nil then return arg1, arg2 end
    return nil, arg1
end

function developmentDataArg(arg1, arg2)
    if arg2 ~= nil then return arg1, arg2 end
    return nil, arg1
end

function developmentPlayer()
    local okPlayer, player = pcall(function()
        return Game.GetPlayer()
    end)
    if okPlayer then return player end
    return nil
end

function developmentSystem()
    local okContainer, container = pcall(function()
        return Game.GetScriptableSystemsContainer()
    end)
    if not okContainer or not container then return nil end

    local okName, systemName = pcall(function()
        return CName.new("PlayerDevelopmentSystem")
    end)
    if not okName or not systemName then systemName = "PlayerDevelopmentSystem" end

    local okSystem, system = pcall(function()
        return container:Get(systemName)
    end)
    if okSystem and system then return system end

    if systemName ~= "PlayerDevelopmentSystem" then
        okSystem, system = pcall(function()
            return container:Get("PlayerDevelopmentSystem")
        end)
        if okSystem and system then return system end
    end
    return nil
end

function developmentKey(kind, request, value)
    local ownerKey = developmentOwnerKey(request and request.owner or nil)
    return table.concat({kind or "", ownerKey, tostring(value or "")}, "|")
end

function developmentDataKey(kind, data, value)
    return table.concat({kind or "", tostring(data or "nil"), tostring(value or "")}, "|")
end

function readAttributeLevel(owner, statType)
    if owner == nil or statType == nil then return nil end
    local okStats, statsSystem = pcall(function()
        return Game.GetStatsSystem()
    end)
    if not okStats or not statsSystem then return nil end
    local okEntityId, entityId = pcall(function()
        return owner:GetEntityID()
    end)
    if not okEntityId or entityId == nil then return nil end
    local okValue, value = pcall(function()
        return statsSystem:GetStatValue(entityId, statType)
    end)
    if okValue and value ~= nil then
        local numberValue = tonumber(value)
        if numberValue ~= nil then
            return math.floor(numberValue + 0.5)
        end
    end
    return nil
end

function developmentStatTypeVariants(statType)
    local out = {}
    local seen = {}
    developmentAddVariant(out, seen, statType)

    local scalar = developmentScalar(statType)
    if scalar ~= nil and scalar ~= "" then
        if Enum and Enum.new then
            local okEnum, enumValue = pcall(function()
                return Enum.new("gamedataStatType", tostring(scalar))
            end)
            if okEnum then developmentAddVariant(out, seen, enumValue) end
        end

        if gamedataStatType then
            local okGlobal, globalValue = pcall(function()
                return gamedataStatType[tostring(scalar)]
            end)
            if okGlobal then developmentAddVariant(out, seen, globalValue) end
        end
    end

    return out
end

function readPlayerStatValue(owner, statType)
    if owner == nil or statType == nil then return nil end
    local okStats, statsSystem = pcall(function()
        return Game.GetStatsSystem()
    end)
    if not okStats or not statsSystem then return nil end
    local okEntityId, entityId = pcall(function()
        return owner:GetEntityID()
    end)
    if not okEntityId or entityId == nil then return nil end

    for _, candidate in ipairs(developmentStatTypeVariants(statType)) do
        local okValue, value = pcall(function()
            return statsSystem:GetStatValue(entityId, candidate)
        end)
        if okValue and value ~= nil then
            local numberValue = tonumber(value)
            if numberValue ~= nil then
                return math.floor(numberValue + 0.5)
            end
        end
    end
    return nil
end

function readPlayerLevel(owner)
    return readPlayerStatValue(owner, "Level")
end

function developmentAddVariant(out, seen, value)
    if value == nil then return end
    local key = type(value) .. "|" .. tostring(value)
    if key == "" or seen[key] then return end
    seen[key] = true
    table.insert(out, value)
end

function developmentNewPerkVariants(perkType)
    local out = {}
    local seen = {}
    developmentAddVariant(out, seen, perkType)

    local scalar = developmentScalar(perkType)
    if scalar ~= nil and scalar ~= "" then
        if Enum and Enum.new then
            local okEnum, enumValue = pcall(function()
                return Enum.new("gamedataNewPerkType", tostring(scalar))
            end)
            if okEnum then developmentAddVariant(out, seen, enumValue) end
        end

        if gamedataNewPerkType then
            local okGlobal, globalValue = pcall(function()
                return gamedataNewPerkType[tostring(scalar)]
            end)
            if okGlobal then developmentAddVariant(out, seen, globalValue) end
        end
    end

    return out
end

function readNewPerkLevel(system, owner, perkType)
    if system == nil or owner == nil or perkType == nil then return nil end
    for _, candidate in ipairs(developmentNewPerkVariants(perkType)) do
        local okLevel, level = pcall(function()
            return system:IsNewPerkBought(owner, candidate)
        end)
        if okLevel and level ~= nil then
            if type(level) == "boolean" then return level and 1 or 0 end
            return tonumber(level)
        end
    end
    return nil
end

function readLegacyPerkLevel(system, owner, perkType)
    if system == nil or owner == nil or perkType == nil then return nil end
    local okData, data = pcall(function()
        return system:GetDevelopmentData(owner)
    end)
    if not okData or data == nil then return nil end
    local okLevel, level = pcall(function()
        return data:GetPerkLevel(perkType)
    end)
    if okLevel and level ~= nil then return tonumber(level) end
    return nil
end

function readDataAttributeLevel(data, statType)
    if data == nil or statType == nil then return nil end
    local okValue, value = pcall(function()
        return data:GetAttributeValue(statType)
    end)
    if okValue and value ~= nil then
        local numberValue = tonumber(value)
        if numberValue ~= nil then
            return math.floor(numberValue + 0.5)
        end
    end
    return nil
end

function readDataNewPerkLevel(data, perkType)
    if data == nil or perkType == nil then return nil end
    for _, candidate in ipairs(developmentNewPerkVariants(perkType)) do
        local okLevel, level = pcall(function()
            return data:IsNewPerkBought(candidate)
        end)
        if okLevel and level ~= nil then
            if type(level) == "boolean" then return level and 1 or 0 end
            return tonumber(level)
        end
    end
    return nil
end

function readDataLegacyPerkLevel(data, perkType)
    if data == nil or perkType == nil then return nil end
    local okLevel, level = pcall(function()
        return data:GetPerkLevel(perkType)
    end)
    if okLevel and level ~= nil then return tonumber(level) end
    return nil
end

function developmentLoadNewPerkTypes()
    if developmentNewPerkTypes ~= nil then return developmentNewPerkTypes end
    local out = {}
    local okRecords, records = pcall(function()
        return TweakDB:GetRecords("gamedataNewPerk_Record")
    end)
    if okRecords and records then
        for _, rec in ipairs(records) do
            local enum = nil
            local okEnum = pcall(function()
                enum = rec:EnumName()
            end)
            local scalar = developmentScalar(enum)
            if okEnum and scalar ~= nil and scalar ~= "" and scalar ~= "None" then
                table.insert(out, scalar)
            end
        end
    end
    developmentNewPerkTypes = out
    return developmentNewPerkTypes
end

function pollDevelopmentPerkRefundEvents()
    local player = developmentPlayer()
    if player == nil then
        developmentNewPerkStateCache = nil
        return
    end

    local system = developmentSystem()
    if system == nil then return end

    local perkTypes = developmentLoadNewPerkTypes()
    if perkTypes == nil or #perkTypes == 0 then return end

    local nextCache = {}
    local events = {}
    local firstScan = developmentNewPerkStateCache == nil
    local ownerId = developmentOwnerKey(player)

    for _, perkType in ipairs(perkTypes) do
        local key = tostring(developmentScalar(perkType) or "")
        if key ~= "" then
            local level = readNewPerkLevel(system, player, perkType)
            if level ~= nil then
                nextCache[key] = level
                if not firstScan then
                    local previous = developmentNewPerkStateCache[key]
                    if previous ~= nil and level < previous then
                        table.insert(events, {
                            event = "new_perk_refunded",
                            perk_type = key,
                            from = previous,
                            to = level,
                            owner_id = ownerId,
                            source = "PlayerDevelopmentSystem.pollNewPerks",
                        })
                    end
                end
            end
        end
    end

    developmentNewPerkStateCache = nextCache
    if #events > 0 then
        appendEventRows(events, "development-poll-events")
    end
end

function pollDevelopmentLevelEvents()
    if not DEVELOPMENT_LEVEL_POLL_ENABLED then return end
    if not gameSessionActive then return end

    local player = developmentPlayer()
    if player == nil then
        developmentLevelCache = nil
        return
    end

    local level = readPlayerLevel(player)
    if level == nil then return end

    local ownerId = developmentOwnerKey(player)
    local previous = developmentLevelCache
    developmentLevelCache = level

    if previous == nil or level == previous then return end
    if level < previous then return end

    appendDevelopmentEvent(
        "level_changed",
        ownerId,
        "level_type",
        "Level",
        previous,
        level,
        "StatsSystem.pollLevel"
    )
end

function dumpDevelopmentState()
    local player = developmentPlayer()
    local system = developmentSystem()
    local perkTypes = developmentLoadNewPerkTypes()
    local total = perkTypes and #perkTypes or 0
    local readable = 0
    local bought = 0
    local cacheSize = 0
    local samples = {}

    if developmentNewPerkStateCache then
        for _ in pairs(developmentNewPerkStateCache) do
            cacheSize = cacheSize + 1
        end
    end

    if player ~= nil and system ~= nil and perkTypes ~= nil then
        for _, perkType in ipairs(perkTypes) do
            local key = tostring(developmentScalar(perkType) or "")
            local level = readNewPerkLevel(system, player, perkType)
            if level ~= nil then
                readable = readable + 1
                if level > 0 then
                    bought = bought + 1
                    if #samples < 30 then
                        table.insert(samples, {perk_type = key, level = level})
                    end
                elseif #samples < 10 then
                    table.insert(samples, {perk_type = key, level = level})
                end
            end
        end
    end

    local chunks = {
        '{"has_player":',
        player ~= nil and "true" or "false",
        ',"has_system":',
        system ~= nil and "true" or "false",
        ',"total":',
        tostring(total),
        ',"readable":',
        tostring(readable),
        ',"bought":',
        tostring(bought),
        ',"cache_size":',
        tostring(cacheSize),
        ',"samples":[',
    }
    for i, sample in ipairs(samples) do
        if i > 1 then table.insert(chunks, ",") end
        table.insert(chunks, string.format(
            '{"perk_type":"%s","level":%s}',
            js(sample.perk_type),
            tostring(sample.level)
        ))
    end
    table.insert(chunks, "]}")

    writeFileAtomic("development_state.json", table.concat(chunks))
    return string.format("OK:total=%d readable=%d bought=%d", total, readable, bought)
end

function cacheDevelopmentBefore(kind, key, level)
    developmentSignalBefore[key] = {
        kind = kind,
        level = level,
        t = monotonicSeconds(),
    }
end

function popDevelopmentBefore(key)
    local row = developmentSignalBefore[key]
    developmentSignalBefore[key] = nil
    return row
end

function appendDevelopmentEvent(eventName, ownerId, valueField, value, fromValue, toValue, source)
    local dedupeKey = table.concat({
        eventName or "",
        tostring(valueField or ""),
        tostring(developmentScalar(value) or ""),
        tostring(toValue or ""),
    }, "|")
    local now = monotonicSeconds()
    local previous = developmentSignalDedupe[dedupeKey]
    if previous and (now - previous) < 1.0 then return end
    developmentSignalDedupe[dedupeKey] = now

    local row = {
        event = eventName,
        from = fromValue,
        to = toValue,
        source = source,
        owner_id = ownerId,
    }
    row[valueField] = developmentScalar(value)
    appendEventRows({row}, "development-events")
end

function appendDevelopmentBoughtEvent(eventName, request, valueField, value, fromValue, toValue, source)
    appendDevelopmentEvent(
        eventName,
        developmentOwnerKey(request and request.owner or nil),
        valueField,
        value,
        fromValue,
        toValue,
        source
    )
end

function developmentEventClassName(event)
    if event == nil then return "" end
    local okClass, className = pcall(function()
        local c = event:GetClassName()
        return tostring(c.value or c)
    end)
    if okClass and className ~= nil and tostring(className) ~= "" then
        return tostring(className)
    end
    return tostring(event)
end

function developmentClassMatches(className, expected)
    return className == expected or string.find(className or "", expected, 1, true) ~= nil
end

function developmentClassLooksLikeRefund(className)
    local text = tostring(className or "")
    return string.find(text, "Refund", 1, true) ~= nil
        or string.find(text, "Unbuy", 1, true) ~= nil
        or string.find(text, "Remove", 1, true) ~= nil
end

function developmentEventField(event, ...)
    local fields = {...}
    for _, field in ipairs(fields) do
        local okValue, value = pcall(function()
            return event[field]
        end)
        if okValue and value ~= nil then return value end

        local getter = "Get" .. string.upper(string.sub(field, 1, 1)) .. string.sub(field, 2)
        local okGetter, getterFn = pcall(function()
            return event[getter]
        end)
        if okGetter and type(getterFn) == "function" then
            local okResult, result = pcall(function()
                return getterFn(event)
            end)
            if okResult and result ~= nil then return result end
        end
    end
    return nil
end

function appendDevelopmentUiEvent(event)
    if event == nil then return end

    local className = developmentEventClassName(event)
    local player = developmentPlayer()
    local system = nil
    local ownerId = developmentOwnerKey(player)

    if developmentClassMatches(className, "AttributeBoughtEvent") then
        local statType = developmentEventField(event, "attributeType", "m_attributeType")
        local toValue = readAttributeLevel(player, statType)
        appendDevelopmentEvent(
            "attribute_bought",
            ownerId,
            "attribute_type",
            statType,
            nil,
            toValue,
            "UISystem.QueueEvent." .. className
        )
    elseif developmentClassMatches(className, "NewPerkBoughtEvent") then
        local perkType = developmentEventField(event, "perkType", "m_perkType")
        system = developmentSystem()
        local toValue = readNewPerkLevel(system, player, perkType)
        appendDevelopmentEvent(
            "new_perk_bought",
            ownerId,
            "perk_type",
            perkType,
            nil,
            toValue,
            "UISystem.QueueEvent." .. className
        )
    elseif developmentClassMatches(className, "NewPerk") and developmentClassLooksLikeRefund(className) then
        local perkType = developmentEventField(event, "perkType", "m_perkType")
        if perkType == nil then return end
        system = developmentSystem()
        local toValue = readNewPerkLevel(system, player, perkType)
        appendDevelopmentEvent(
            "new_perk_refunded",
            ownerId,
            "perk_type",
            perkType,
            nil,
            toValue,
            "UISystem.QueueEvent." .. className
        )
    elseif developmentClassMatches(className, "PerkBoughtEvent") then
        local perkType = developmentEventField(event, "perkType", "m_perkType")
        system = developmentSystem()
        local toValue = readLegacyPerkLevel(system, player, perkType)
        appendDevelopmentEvent(
            "perk_bought",
            ownerId,
            "perk_type",
            perkType,
            nil,
            toValue,
            "UISystem.QueueEvent." .. className
        )
    elseif developmentClassMatches(className, "Perk") and developmentClassLooksLikeRefund(className) then
        local perkType = developmentEventField(event, "perkType", "m_perkType")
        if perkType == nil then return end
        system = developmentSystem()
        local toValue = readLegacyPerkLevel(system, player, perkType)
        appendDevelopmentEvent(
            "perk_refunded",
            ownerId,
            "perk_type",
            perkType,
            nil,
            toValue,
            "UISystem.QueueEvent." .. className
        )
    end
end

function appendDevelopmentDeltaEvent(boughtEventName, refundedEventName, ownerId, valueField, value, fromValue, toValue, source)
    if toValue == nil then return end
    if fromValue == nil or toValue > fromValue then
        appendDevelopmentEvent(boughtEventName, ownerId, valueField, value, fromValue, toValue, source)
    elseif toValue < fromValue then
        appendDevelopmentEvent(refundedEventName, ownerId, valueField, value, fromValue, toValue, source)
    end
end

function appendDevelopmentRequestDeltaEvent(boughtEventName, refundedEventName, request, valueField, value, fromValue, toValue, source)
    appendDevelopmentDeltaEvent(
        boughtEventName,
        refundedEventName,
        developmentOwnerKey(request and request.owner or nil),
        valueField,
        value,
        fromValue,
        toValue,
        source
    )
end

function onAttributeBuyBefore(system, request)
    if request == nil then return end
    local statType = request.m_attributeType
    local key = developmentKey("attribute", request, developmentScalar(statType))
    cacheDevelopmentBefore("attribute", key, readAttributeLevel(request.owner, statType))
end

function onAttributeBuyAfter(system, request)
    if request == nil then return end
    local statType = request.m_attributeType
    local key = developmentKey("attribute", request, developmentScalar(statType))
    local before = popDevelopmentBefore(key)
    local fromValue = before and before.level or nil
    local toValue = readAttributeLevel(request.owner, statType)
    if toValue ~= nil and (fromValue == nil or toValue > fromValue) then
        appendDevelopmentBoughtEvent(
            "attribute_bought",
            request,
            "attribute_type",
            statType,
            fromValue,
            toValue,
            "PlayerDevelopmentSystem.OnAttributeBuy"
        )
    end
end

function onNewPerkBuyBefore(system, request)
    if system == nil or request == nil then return end
    local perkType = request.m_perkType
    local key = developmentKey("new_perk", request, developmentScalar(perkType))
    cacheDevelopmentBefore("new_perk", key, readNewPerkLevel(system, request.owner, perkType))
end

function onNewPerkBuyAfter(system, request, source)
    if system == nil or request == nil then return end
    local perkType = request.m_perkType
    local key = developmentKey("new_perk", request, developmentScalar(perkType))
    local before = popDevelopmentBefore(key)
    local fromValue = before and before.level or nil
    local toValue = readNewPerkLevel(system, request.owner, perkType)
    appendDevelopmentRequestDeltaEvent(
        "new_perk_bought",
        "new_perk_refunded",
        request,
        "perk_type",
        perkType,
        fromValue,
        toValue,
        source or "PlayerDevelopmentSystem.OnBuyNewPerk"
    )
end

function onPerkBuyBefore(system, request)
    if system == nil or request == nil then return end
    local perkType = request.m_perkType
    local key = developmentKey("perk", request, developmentScalar(perkType))
    cacheDevelopmentBefore("perk", key, readLegacyPerkLevel(system, request.owner, perkType))
end

function onPerkBuyAfter(system, request, source)
    if system == nil or request == nil then return end
    local perkType = request.m_perkType
    local key = developmentKey("perk", request, developmentScalar(perkType))
    local before = popDevelopmentBefore(key)
    local fromValue = before and before.level or nil
    local toValue = readLegacyPerkLevel(system, request.owner, perkType)
    appendDevelopmentRequestDeltaEvent(
        "perk_bought",
        "perk_refunded",
        request,
        "perk_type",
        perkType,
        fromValue,
        toValue,
        source or "PlayerDevelopmentSystem.OnPerkBought"
    )
end

function onDataAttributeBuyBefore(data, statType)
    if statType == nil then return end
    local key = developmentDataKey("data_attribute", data, developmentScalar(statType))
    cacheDevelopmentBefore("data_attribute", key, readDataAttributeLevel(data, statType))
end

function onDataAttributeBuyAfter(data, statType)
    if statType == nil then return end
    local key = developmentDataKey("data_attribute", data, developmentScalar(statType))
    local before = popDevelopmentBefore(key)
    local fromValue = before and before.level or nil
    local toValue = readDataAttributeLevel(data, statType)
    if toValue ~= nil and (fromValue == nil or toValue > fromValue) then
        appendDevelopmentEvent(
            "attribute_bought",
            tostring(data or "nil"),
            "attribute_type",
            statType,
            fromValue,
            toValue,
            "PlayerDevelopmentData.BuyAttribute"
        )
    end
end

function onDataNewPerkBuyBefore(data, perkType)
    if perkType == nil then return end
    local key = developmentDataKey("data_new_perk", data, developmentScalar(perkType))
    cacheDevelopmentBefore("data_new_perk", key, readDataNewPerkLevel(data, perkType))
end

function onDataNewPerkBuyAfter(data, perkType, source)
    if perkType == nil then return end
    local key = developmentDataKey("data_new_perk", data, developmentScalar(perkType))
    local before = popDevelopmentBefore(key)
    local fromValue = before and before.level or nil
    local toValue = readDataNewPerkLevel(data, perkType)
    appendDevelopmentDeltaEvent(
        "new_perk_bought",
        "new_perk_refunded",
        tostring(data or "nil"),
        "perk_type",
        perkType,
        fromValue,
        toValue,
        source or "PlayerDevelopmentData.BuyNewPerk"
    )
end

function onDataPerkBuyBefore(data, perkType)
    if perkType == nil then return end
    local key = developmentDataKey("data_perk", data, developmentScalar(perkType))
    cacheDevelopmentBefore("data_perk", key, readDataLegacyPerkLevel(data, perkType))
end

function onDataPerkBuyAfter(data, perkType, source)
    if perkType == nil then return end
    local key = developmentDataKey("data_perk", data, developmentScalar(perkType))
    local before = popDevelopmentBefore(key)
    local fromValue = before and before.level or nil
    local toValue = readDataLegacyPerkLevel(data, perkType)
    appendDevelopmentDeltaEvent(
        "perk_bought",
        "perk_refunded",
        tostring(data or "nil"),
        "perk_type",
        perkType,
        fromValue,
        toValue,
        source or "PlayerDevelopmentData.BuyPerk"
    )
end

function registerDevelopmentSignalObservers()
    if developmentSignalObserversRegistered then return true, "OK" end

    local failures = {}
    local function observePair(methodName, beforeCallback, afterCallback, optional)
        local okBefore, beforeErr = pcall(function()
            Observe("PlayerDevelopmentSystem", methodName, function(arg1, arg2)
                local system, request = developmentRequestArg(arg1, arg2)
                pcall(beforeCallback, system, request, "PlayerDevelopmentSystem." .. methodName)
            end)
        end)
        if not okBefore and not optional then table.insert(failures, methodName .. ".before:" .. tostring(beforeErr)) end

        local okAfter, afterErr = pcall(function()
            ObserveAfter("PlayerDevelopmentSystem", methodName, function(arg1, arg2)
                local system, request = developmentRequestArg(arg1, arg2)
                pcall(afterCallback, system, request, "PlayerDevelopmentSystem." .. methodName)
            end)
        end)
        if not okAfter and not optional then table.insert(failures, methodName .. ".after:" .. tostring(afterErr)) end
    end

    observePair("OnAttributeBuy", onAttributeBuyBefore, onAttributeBuyAfter)
    observePair("OnBuyNewPerk", onNewPerkBuyBefore, onNewPerkBuyAfter)
    observePair("OnPerkBought", onPerkBuyBefore, onPerkBuyAfter)

    local function observeDataPair(methodName, beforeCallback, afterCallback, optional)
        local okBefore, beforeErr = pcall(function()
            Observe("PlayerDevelopmentData", methodName, function(arg1, arg2)
                local data, value = developmentDataArg(arg1, arg2)
                pcall(beforeCallback, data, value, "PlayerDevelopmentData." .. methodName)
            end)
        end)
        if not okBefore and not optional then table.insert(failures, "PlayerDevelopmentData." .. methodName .. ".before:" .. tostring(beforeErr)) end

        local okAfter, afterErr = pcall(function()
            ObserveAfter("PlayerDevelopmentData", methodName, function(arg1, arg2)
                local data, value = developmentDataArg(arg1, arg2)
                pcall(afterCallback, data, value, "PlayerDevelopmentData." .. methodName)
            end)
        end)
        if not okAfter and not optional then table.insert(failures, "PlayerDevelopmentData." .. methodName .. ".after:" .. tostring(afterErr)) end
    end

    observeDataPair("BuyAttribute", onDataAttributeBuyBefore, onDataAttributeBuyAfter)
    observeDataPair("BuyNewPerk", onDataNewPerkBuyBefore, onDataNewPerkBuyAfter)
    observeDataPair("BuyPerk", onDataPerkBuyBefore, onDataPerkBuyAfter)

    local okUi, uiErr = pcall(function()
        Observe("UISystem", "QueueEvent", function(arg1, arg2)
            local _, event = developmentDataArg(arg1, arg2)
            pcall(appendDevelopmentUiEvent, event)
        end)
    end)
    if not okUi then table.insert(failures, "UISystem.QueueEvent:" .. tostring(uiErr)) end

    developmentSignalObserversRegistered = true
    if #failures > 0 then
        return true, table.concat(failures, "; ")
    end
    return true, "OK"
end

local function entityPosition(entity)
    if not entity then return nil end
    local ok, pos = pcall(function()
        return entity:GetWorldPosition()
    end)
    if ok and pos ~= nil then
        return {x = pos.x or 0, y = pos.y or 0, z = pos.z or 0}
    end
    return nil
end

local function entityIdText(entity)
    if not entity then return nil end
    local entityType = type(entity)
    if entityType ~= "userdata" and entityType ~= "table" then return nil end
    local ok, entityId = pcall(function()
        return entity:GetEntityID()
    end)
    if ok and entityId ~= nil then
        local okHash, hash = pcall(function()
            return entityId.hash
        end)
        if okHash and hash ~= nil then return tostring(hash) end
        return tostring(entityId)
    end
    return nil
end

local function entityDisplayName(entity)
    if not entity then return nil end
    local entityType = type(entity)
    if entityType ~= "userdata" and entityType ~= "table" then return nil end

    local attempts = {
        function() return entity:GetDisplayName() end,
        function() return entity:GetResolvedName() end,
        function() return entity:GetName() end,
    }
    for _, attempt in ipairs(attempts) do
        local ok, value = pcall(attempt)
        if ok and value ~= nil and type(value) ~= "function" then
            local text = tostring(value)
            if text ~= "" and not text:match("^function:") then
                return text
            end
        end
    end
    return nil
end

local function entityClassName(entity)
    if not entity then return nil end
    local ok, value = pcall(function()
        return entity:GetClassName()
    end)
    if ok and value ~= nil then return tostring(value) end
    return nil
end

local function optionalBooleanMethod(entity, methodName, arg)
    if not entity then return nil end
    local okMethod, method = pcall(function()
        return entity[methodName]
    end)
    if not okMethod or type(method) ~= "function" then return nil end

    local okValue, value
    if arg ~= nil then
        okValue, value = pcall(function()
            return method(entity, arg)
        end)
    else
        okValue, value = pcall(function()
            return method(entity)
        end)
    end
    if okValue and type(value) == "boolean" then return value end
    return nil
end

local function enumLikeText(value)
    if value == nil then return nil end
    local okEnumValue, enumValue = pcall(function()
        return value.value
    end)
    if okEnumValue and enumValue ~= nil then return tostring(enumValue) end

    if EnumValueToName then
        for _, enumType in ipairs({"EAIAttitude", "gamedataNPCAttitude"}) do
            local okName, enumName = pcall(function()
                return EnumValueToName(enumType, value)
            end)
            if okName and enumName ~= nil then
                local okValue, enumText = pcall(function()
                    return enumName.value
                end)
                if okValue and enumText ~= nil then return tostring(enumText) end
                return tostring(enumName)
            end
        end
    end

    return tostring(value)
end

local function attitudeEnemyValue(value)
    local text = enumLikeText(value)
    if not text then return nil end
    local lower = text:lower()
    if lower:find("hostile", 1, true) or lower:find("enemy", 1, true) then return true, text end
    if lower:find("friendly", 1, true) or lower:find("ally", 1, true) then return false, text end
    if lower:find("neutral", 1, true) then return false, text end
    return nil, text
end

local function attitudeSystemEnemyCheck(victim, player)
    local okSystem, attitudeSystem = pcall(function()
        return Game.GetAttitudeSystem()
    end)
    if not okSystem or not attitudeSystem then return nil, nil end

    local okVictimId, victimId = pcall(function()
        return victim:GetEntityID()
    end)
    local okPlayerId, playerId = pcall(function()
        return player:GetEntityID()
    end)

    local attempts = {
        {
            source = "AttitudeSystem.GetAttitude",
            call = function()
                return attitudeSystem:GetAttitude(victim, player)
            end,
        },
        {
            source = "AttitudeSystem.GetAttitudeTowards",
            call = function()
                return attitudeSystem:GetAttitudeTowards(victim, player)
            end,
        },
        {
            source = "AttitudeSystem.GetAttitudeRelation",
            call = function()
                return attitudeSystem:GetAttitudeRelation(victim, player)
            end,
        },
    }

    if okVictimId and okPlayerId and victimId ~= nil and playerId ~= nil then
        table.insert(attempts, {
            source = "AttitudeSystem.GetAttitude(entityId)",
            call = function()
                return attitudeSystem:GetAttitude(victimId, playerId)
            end,
        })
        table.insert(attempts, {
            source = "AttitudeSystem.GetAttitudeRelation(entityId)",
            call = function()
                return attitudeSystem:GetAttitudeRelation(victimId, playerId)
            end,
        })
    end

    for _, attempt in ipairs(attempts) do
        local okValue, value = pcall(attempt.call)
        if okValue and value ~= nil then
            local isEnemy, text = attitudeEnemyValue(value)
            if isEnemy ~= nil then
                return isEnemy, attempt.source .. ":" .. tostring(text)
            end
        end
    end

    return nil, nil
end

local function isEnemyPuppet(victim, player)
    for _, methodName in ipairs({
        "IsHostile",
        "IsEnemy",
        "IsAggressive",
    }) do
        local value = optionalBooleanMethod(victim, methodName, nil)
        if value ~= nil then return value, methodName end
    end

    for _, methodName in ipairs({
        "IsHostileTo",
        "IsHostileTowards",
        "IsEnemyTowards",
    }) do
        local value = optionalBooleanMethod(victim, methodName, player)
        if value ~= nil then return value, methodName end
    end

    local attitudeValue, attitudeSource = attitudeSystemEnemyCheck(victim, player)
    if attitudeValue ~= nil then return attitudeValue, attitudeSource end

    return nil, "unknown"
end

local function isPlayerEntity(entity)
    local player = Game.GetPlayer()
    if not entity or not player then return false end

    local okEntityId, entityId = pcall(function()
        return entity:GetEntityID()
    end)
    local okPlayerId, playerId = pcall(function()
        return player:GetEntityID()
    end)
    if okEntityId and okPlayerId and entityId ~= nil and playerId ~= nil then
        local okEntityHash, entityHash = pcall(function() return entityId.hash end)
        local okPlayerHash, playerHash = pcall(function() return playerId.hash end)
        if okEntityHash and okPlayerHash and entityHash ~= nil and playerHash ~= nil then
            return tostring(entityHash) == tostring(playerHash)
        end
        return tostring(entityId) == tostring(playerId)
    end

    return false
end

local function boolProperty(entity, propertyName)
    if not entity then return nil end
    local ok, value = pcall(function()
        return entity[propertyName]
    end)
    if ok and type(value) == "boolean" then return value end
    return nil
end

local function killConfirmedByGame(target)
    if not target then return false, "missing_target" end

    local shouldDie = boolProperty(target, "shouldDie")
    if shouldDie == false then return false, "shouldDie=false" end

    local okKiller, killer = pcall(function()
        return target.myKiller
    end)
    if okKiller and killer and isPlayerEntity(killer) then
        return true, "myKiller=player"
    end

    local wasKilledOrDefeated = boolProperty(target, "wasJustKilledOrDefeated")
    if wasKilledOrDefeated == true then
        return true, "wasJustKilledOrDefeated"
    end

    return false, "not_player_kill"
end

local function targetGroupsText(target)
    if not target then return nil end

    local groups = {}
    local seen = {}
    local function addGroup(value)
        if value == nil then return end
        local text = tostring(value)
        if text == "" or seen[text] then return end
        table.insert(groups, text)
        seen[text] = true
    end

    local okStim, stim = pcall(function()
        return target:GetStimReactionComponent()
    end)
    if okStim and stim then
        local okGroup, reactionGroup = pcall(function()
            return stim:GetReactionPreset():ReactionGroup()
        end)
        if okGroup then addGroup(reactionGroup) end
    end

    local okRecord, record = pcall(function()
        return target:GetRecord()
    end)
    if okRecord and record then
        local okCharacterType, characterType = pcall(function()
            return record:CharacterType():Type().value
        end)
        if okCharacterType then addGroup(characterType) end

        local okTags, tags = pcall(function()
            return record:Tags()
        end)
        if okTags and tags then
            for _, tag in ipairs(tags) do
                local okName, name = pcall(function()
                    return Game.NameToString(tag)
                end)
                addGroup(okName and name or tag)
            end
        end

        local okVisualTags, visualTags = pcall(function()
            return record:VisualTags()
        end)
        if okVisualTags and visualTags then
            for _, tag in ipairs(visualTags) do
                local okName, name = pcall(function()
                    return Game.NameToString(tag)
                end)
                addGroup(okName and name or tag)
            end
        end
    end

    if #groups == 0 then return nil end
    return table.concat(groups, ",")
end

function unwrapTargetObject(value)
    if value == nil then return nil end
    local valueType = type(value)
    if valueType == "function" then return value end
    if valueType ~= "userdata" and valueType ~= "table" then return nil end

    local functionHandle = nil

    for _, name in ipairs({
        "target", "Target", "object", "Object", "entity", "Entity",
        "hitObject", "HitObject", "lookAtObject", "LookAtObject",
    }) do
        local candidate = readObjectMember(value, {name})
        if candidate ~= nil and candidate ~= value and type(candidate) == "function" then
            functionHandle = functionHandle or candidate
        elseif candidate ~= nil and candidate ~= value then
            return candidate
        end
    end

    for _, methodName in ipairs({
        "GetTarget", "GetObject", "GetEntity", "GetHitObject", "GetLookAtObject",
    }) do
        local candidate = callObjectMemberAccessor(value, methodName)
        if candidate ~= nil and candidate ~= value and type(candidate) == "function" then
            functionHandle = functionHandle or candidate
        elseif candidate ~= nil and candidate ~= value then
            return candidate
        end

        -- Some scanner target wrappers expose the target as a callable handle
        -- field. Calling it may fail or return nil, but the handle itself is
        -- still stable enough to distinguish targets.
        local methodHandle = readRecordField(value, methodName)
        if methodHandle ~= nil and methodHandle ~= value and type(methodHandle) == "function" then
            functionHandle = functionHandle or methodHandle
        end
    end

    if functionHandle ~= nil then return functionHandle end
    return value
end

function usableScannerTarget(value)
    if value == nil then return false end
    local valueType = type(value)
    if valueType == "function" then return true end
    if valueType ~= "userdata" and valueType ~= "table" then return false end
    if isPlayerEntity(value) then return false end
    if entityPosition(value) ~= nil then return true end
    if entityIdText(value) ~= nil then return true end
    if entityClassName(value) ~= nil then return true end
    local okRecord, record = pcall(function()
        return value:GetRecord()
    end)
    if okRecord and record ~= nil then return true end
    if entityDisplayName(value) ~= nil then return true end
    return false
end

function addGameUiStateTargetAttempts(attempts, state)
    if state == nil then return end
    local stateType = type(state)
    if stateType ~= "userdata" and stateType ~= "table" then return end

    for _, name in ipairs({
        "target", "Target", "currentTarget", "CurrentTarget",
        "object", "Object", "currentObject", "CurrentObject",
        "entity", "Entity", "currentEntity", "CurrentEntity",
        "puppet", "Puppet", "currentPuppet", "CurrentPuppet",
        "device", "Device", "currentDevice", "CurrentDevice",
        "hitObject", "HitObject", "lookAtObject", "LookAtObject",
        "selectedObject", "SelectedObject", "scannedObject", "ScannedObject",
    }) do
        local memberName = name
        table.insert(attempts, {
            source = "GameUI.GetState." .. memberName,
            call = function() return readObjectMember(state, {memberName}) end,
        })
    end

    for _, name in ipairs({
        "GetTarget", "GetCurrentTarget", "GetObject", "GetCurrentObject",
        "GetEntity", "GetCurrentEntity", "GetHitObject", "GetLookAtObject",
    }) do
        local methodName = name
        table.insert(attempts, {
            source = "GameUI.GetState." .. methodName,
            call = function()
                local value = callObjectMemberAccessor(state, methodName)
                if value ~= nil then return value end
                local handle = readRecordField(state, methodName)
                if type(handle) == "function" then return handle end
                return nil
            end,
        })
    end
end

function currentLookAtTarget(uiState)
    local player = Game.GetPlayer()
    if not player then return nil, "no_player" end

    local attempts = {}
    addGameUiStateTargetAttempts(attempts, uiState)

    local okTargeting, targetingSystem = pcall(function()
        return Game.GetTargetingSystem()
    end)
    if okTargeting and targetingSystem then
        table.insert(attempts, {
            source = "TargetingSystem.GetLookAtObject(player,false,false)",
            call = function() return targetingSystem:GetLookAtObject(player, false, false) end,
        })
        table.insert(attempts, {
            source = "TargetingSystem.GetLookAtObject(player)",
            call = function() return targetingSystem:GetLookAtObject(player) end,
        })
        table.insert(attempts, {
            source = "TargetingSystem.GetLookAtObject()",
            call = function() return targetingSystem:GetLookAtObject() end,
        })
        table.insert(attempts, {
            source = "TargetingSystem.GetLookAtObjectFromCursor(player)",
            call = function() return targetingSystem:GetLookAtObjectFromCursor(player) end,
        })
        table.insert(attempts, {
            source = "TargetingSystem.GetCurrentTarget(player)",
            call = function() return targetingSystem:GetCurrentTarget(player) end,
        })
    end

    table.insert(attempts, {
        source = "Player.GetLookAtObject",
        call = function() return player:GetLookAtObject() end,
    })
    table.insert(attempts, {
        source = "Player.GetTarget",
        call = function() return player:GetTarget() end,
    })

    local lastSource = "unavailable"
    for _, attempt in ipairs(attempts) do
        local ok, target = pcall(attempt.call)
        lastSource = attempt.source
        if ok and target ~= nil then
            local unwrapped = unwrapTargetObject(target)
            local candidate = unwrapped or target
            if not usableScannerTarget(candidate) and type(target) == "function" then
                candidate = target
            end
            if usableScannerTarget(candidate) then
                return candidate, attempt.source
            end
        end
    end
    return nil, lastSource
end

function scannerTargetInfo(target, source)
    if not usableScannerTarget(target) then return nil end

    local player = Game.GetPlayer()
    local isHandleOnly = type(target) == "function"
    local targetPos = (not isHandleOnly) and entityPosition(target) or nil
    local playerPos = entityPosition(player)
    local record = nil
    if not isHandleOnly then
        local okRecord = pcall(function()
            record = target:GetRecord()
        end)
        if not okRecord then record = nil end
    end

    local recordId = recordIdText(record)
    local handle = isHandleOnly and tostring(target) or nil
    local targetId = entityIdText(target) or recordId or handle
    local targetName = (not isHandleOnly and entityDisplayName(target) or nil)
        or (not isHandleOnly and recordDisplayText(record, recordId, target) or nil)
        or (not isHandleOnly and displayTextFromObject(target) or nil)
        or recordId
        or (handle and ("未知目标 " .. handle) or nil)
    local isEnemy, confidence = nil, nil
    if not isHandleOnly then
        isEnemy, confidence = isEnemyPuppet(target, player)
    end

    return {
        id = targetId,
        name = targetName,
        class = isHandleOnly and "function" or entityClassName(target),
        record_id = recordId,
        groups = targetGroupsText(target),
        is_enemy = isEnemy,
        confidence = confidence,
        distance = (targetPos and playerPos) and distance3d(playerPos, targetPos) or nil,
        x = targetPos and targetPos.x or nil,
        y = targetPos and targetPos.y or nil,
        z = targetPos and targetPos.z or nil,
        source = source,
    }
end

function scannerTargetKey(info)
    if not info then return "" end
    return tostring(info.id or "") .. "|" .. tostring(info.record_id or "") .. "|" .. tostring(info.name or "")
end

function pollScannerTargetEvent()
    local isScanner, isQuickHack, context, uiSource, uiState = readHackingUiState()
    local currentHackingState = {
        is_scanner = isScanner and true or false,
        is_quick_hack = isQuickHack and true or false,
        is_hacking_ui = (isScanner or isQuickHack) and true or false,
        context = context,
        source = uiSource,
    }
    rememberScannerTargetWindow(currentHackingState, uiState)

    local effectiveState = currentHackingState
    local activeOrGrace = currentHackingState.is_hacking_ui
    if not activeOrGrace and scannerTargetGracePolls > 0 and scannerTargetLastHackingState then
        scannerTargetGracePolls = scannerTargetGracePolls - 1
        effectiveState = scannerTargetLastHackingState
        activeOrGrace = true
    end

    if not activeOrGrace then
        scannerTargetCache = nil
        scannerTargetMissKey = nil
        scannerTargetLastHackingState = nil
        scannerTargetLastUiState = nil
        return
    end

    local target, source = currentLookAtTarget(uiState)
    if not usableScannerTarget(target) and scannerTargetLastUiState and scannerTargetLastUiState ~= uiState then
        local previousTarget, previousSource = currentLookAtTarget(scannerTargetLastUiState)
        if usableScannerTarget(previousTarget) then
            target = previousTarget
            source = tostring(previousSource or "GameUI.GetState") .. ".previous"
        end
    end
    local info = scannerTargetInfo(target, source)
    local key = scannerTargetKey(info)
    if key == "" then
        local missKey = tostring(source or "unknown") .. "|" .. tostring(type(target)) .. "|" .. tostring(target)
        if scannerTargetMissKey ~= missKey then
            scannerTargetMissKey = missKey
            print(string.format(
                "[scanner-target-events] no target source=%s type=%s value=%s",
                tostring(source or "unknown"),
                tostring(type(target)),
                tostring(target)
            ))
        end
        scannerTargetCache = nil
        return
    end

    scannerTargetMissKey = nil
    if scannerTargetCache and scannerTargetCache.key == key then
        scannerTargetCache.info = info
        return
    end

    scannerTargetCache = {key = key, info = info}
    pcall(appendBraindanceScanEvent, info.name or info.id, "target", info.source or "scanner_target_poll")
    appendEventRows({
        {
            event = "scanner_target_changed",
            target_id = info.id,
            target_name = info.name,
            target_class = info.class,
            target_record_id = info.record_id,
            target_groups = info.groups,
            target_x = info.x,
            target_y = info.y,
            target_z = info.z,
            is_target_enemy = info.is_enemy,
            target_confidence = info.confidence,
            distance = info.distance,
            is_scanner = effectiveState.is_scanner,
            is_quick_hack = effectiveState.is_quick_hack,
            hacking_context = effectiveState.context,
            hacking_source = effectiveState.source,
            source = info.source or "scanner_target_poll",
        }
    })
end

function quickHackCandidateActionLooksRelevant(actionName, actionType, actionValue)
    local normalized = normalizeActionName(actionName)
    if normalized == "" then return false end
    if normalized == "visionhold" then return false end
    if UI_DISCOVERY_IGNORED_ACTIONS[normalized] then return false end
    if not quickHackActionLooksLikeExecute(actionName, actionType, actionValue) then return false end

    local typeText = tostring(actionType or ""):lower()
    if typeText:find("relative", 1, true) then return false end
    if typeText:find("hold_progress", 1, true) then return false end
    if typeText:find("release", 1, true) then return false end

    local value = tonumber(actionValue)
    if value ~= nil and value <= 0 and not typeText:find("press", 1, true) then return false end
    return true
end

function quickHackActionTargetInfo(uiNow, uiState)
    local targetInfo = freshScannerUiActionTargetInfo(uiNow)
    if not targetInfo then
        targetInfo = freshScannerUiTargetInfo(uiNow)
    end
    if not targetInfo and scannerTargetCache and scannerTargetCache.info then
        targetInfo = scannerTargetCache.info
    end
    if not targetInfo then
        targetInfo = recentScannerUiDeviceTargetInfo(uiNow)
    end
    if not targetInfo and QUICK_HACK_LOOK_AT_TARGET_ENABLED then
        local target, targetSource = currentLookAtTarget(uiState)
        local lookedInfo = scannerTargetInfo(target, targetSource)
        if lookedInfo and lookedInfo.class ~= "function" then
            targetInfo = lookedInfo
        end
    end
    return targetInfo
end

function quickHackSemanticText(value)
    if value == nil then return nil end
    local valueType = type(value)
    if valueType == "string" then
        if value == "" then return nil end
        local text = scannerUiTextFromValue(value)
        return text or value
    end
    if valueType == "number" or valueType == "boolean" then return tostring(value) end

    local text = stringifyTweakValue(value)
    if text and text ~= "" and text ~= "nil" then
        local localized = scannerUiTextFromValue(text)
        return localized or text
    end

    if valueType == "userdata" or valueType == "table" then
        local recordText = recordIdText(value)
        if recordText and recordText ~= "" then
            local localized = scannerUiTextFromValue(recordText)
            return localized or recordText
        end
    end
    return scannerUiHistoryClean(tostring(value))
end

function quickHackSemanticRead(data, names)
    local value = readObjectMember(data, names)
    if value == nil then return nil end
    return quickHackSemanticText(value), value
end

function quickHackSemanticTargetInfo(data, uiNow, uiState)
    for _, names in ipairs({
        {"m_actionOwner", "actionOwner", "ActionOwner", "GetActionOwner"},
        {"target", "Target", "m_target", "quickHackTarget", "m_quickHackTarget"},
        {"object", "Object", "gameObject", "GameObject", "m_object", "m_gameObject"},
        {"device", "Device", "m_device", "owner", "Owner", "m_owner"},
        {"puppet", "Puppet", "m_puppet", "entity", "Entity", "m_entity"},
    }) do
        local target = readObjectMember(data, names)
        local info = scannerTargetInfo(target, "QuickhackData")
        if info and info.class ~= "function" then return info end
    end

    local ownerName = quickHackSemanticRead(data, {
        "m_actionOwnerName", "actionOwnerName", "ActionOwnerName", "targetName", "TargetName",
        "m_targetName", "GetActionOwnerName", "GetTargetName",
    })
    if ownerName ~= nil and ownerName ~= "" then
        return {
            id = "quickhack_data_owner:" .. tostring(ownerName),
            name = ownerName,
            class = "quickhack_data_owner",
            confidence = "quickhack_data_owner_name",
        }
    end
    return quickHackActionTargetInfo(uiNow or scannerUiNow(), uiState)
end

function quickHackSemanticInfo(data, uiNow, uiState)
    if data == nil then return nil end
    uiNow = uiNow or scannerUiNow()

    local name = quickHackSemanticRead(data, {
        "m_title", "m_titleAlternative", "title", "Title", "name", "Name", "label", "Label",
        "displayName", "DisplayName", "quickHackName", "quickhackName",
        "GetName", "GetTitle", "GetDisplayName", "GetCurrentDisplayName",
    })
    local actionId = quickHackSemanticRead(data, {
        "m_itemID", "itemID", "itemId", "ItemID",
        "m_type", "type", "Type", "category", "m_category",
        "actionID", "actionId", "m_actionID", "m_actionId",
        "quickhackActionID", "quickHackActionID", "quickhackActionId", "quickHackActionId",
        "m_quickhackObjectActionID", "m_quickhackActionID",
        "GetActionID", "GetActionId", "GetQuickHackActionID",
    })
    local recordId = quickHackSemanticRead(data, {
        "m_itemID", "itemRecord", "itemRecordID", "m_itemRecordID",
        "quickHackRecordID", "quickhackRecordID", "quickHackID", "quickhackID",
        "recordID", "recordId", "tweakDBID", "TweakDBID",
        "m_quickHackRecordID", "m_quickhackRecordID",
        "GetQuickHackRecordID", "GetQuickhackRecordID", "GetRecordID",
    })
    local actionRecordText, actionRecord = quickHackSemanticRead(data, {
        "quickhackActionRecord", "quickHackActionRecord", "selectedQuickhackActionRecord",
        "m_quickhackObjectActionRecord", "m_quickhackActionRecord", "actionRecord",
        "GetQuickHackActionRecord", "GetActionRecord", "GetObjectActionRecord",
    })
    if actionRecordText == nil and actionRecord ~= nil then
        actionRecordText = recordIdText(actionRecord)
    end

    local targetInfo = quickHackSemanticTargetInfo(data, uiNow, uiState)
    return {
        data = data,
        name = name,
        action_id = actionId,
        record_id = recordId,
        action_record_id = actionRecordText,
        target = targetInfo,
        debug = scannerUiObjectDebugPart(data, 1),
    }
end

function quickHackSemanticSelectedDataFromController(controller)
    if controller == nil then return nil end

    local data = readObjectMember(controller, {
        "m_selectedData", "selectedData", "SelectedData",
        "quickHackDataSelected", "m_quickHackDataSelected", "m_quickhackDataSelected",
        "GetSelectedData", "GetCurrentQuickHackData", "GetCurrrentQuickHackData",
    })
    if data ~= nil then return data, "controller.selected_data" end

    local listController = readObjectMember(controller, {
        "m_listController", "ListController", "listController", "GetListController",
    })
    if listController == nil then return nil end

    local selectedIndex = readObjectMember(listController, {
        "GetSelectedIndex", "selectedIndex", "m_selectedIndex",
    })
    if selectedIndex == nil then return nil end

    local item = callObjectMemberAccessor(listController, "GetItemAt", selectedIndex)
    if item == nil then return nil end

    data = readObjectMember(item, {
        "GetData", "m_data", "data", "Data", "m_itemData", "itemData",
    })
    if data ~= nil then return data, "controller.selected_item_data" end

    return item, "controller.selected_item"
end

function quickHackSemanticInfoFromController(controller, uiNow, uiState)
    local data, source = quickHackSemanticSelectedDataFromController(controller)
    if data == nil then return nil, nil end
    return quickHackSemanticInfo(data, uiNow, uiState), source
end

function quickHackSemanticActionName(info)
    if not info then return nil end
    local name = info.name or info.action_record_id or info.record_id or info.action_id
    if name ~= nil and name ~= "" then
        local alias = scannerUiPreferredAliasForQuickHackAction(name, scannerUiNow())
        if alias ~= nil and alias ~= "" then return alias end
        return name
    end
    return scannerUiLastQuickHackName or scannerUiPrimaryQuickHackName
end

function appendQuickHackSemanticUsed(info, source)
    if not info then return false end
    local uiNow = scannerUiNow()
    local _, _, context, uiSource, uiState = readHackingUiState()
    local targetInfo = info.target or quickHackActionTargetInfo(uiNow, uiState) or unknownQuickHackTargetInfo()
    local actionName = quickHackSemanticActionName(info) or "快速破解"

    local dedupeKey = table.concat({
        tostring(actionName or ""),
        tostring(targetInfo.id or ""),
        tostring(targetInfo.record_id or ""),
        tostring(info.action_id or ""),
        tostring(info.record_id or ""),
        "semantic",
    }, "|")
    local now = monotonicSeconds()
    local previous = quickHackActionDedupe[dedupeKey]
    if previous and (now - previous) < QUICK_HACK_ACTION_DEDUPE_SECONDS then return false end
    quickHackActionDedupe[dedupeKey] = now
    quickHackSemanticLastUsedAt = uiNow

    appendEventRows({
        {
            event = "quickhack_used",
            action_name = actionName,
            quickhack_action_confidence = "quickhack_data",
            quickhack_action_source = source or "QuickhacksListGameController.ApplyQuickHack",
            quickhack_data_name = info.name,
            quickhack_data_action_id = info.action_id,
            quickhack_data_record_id = info.record_id,
            quickhack_data_action_record_id = info.action_record_id,
            quickhack_data_target_id = targetInfo.id,
            quickhack_data_target_name = targetInfo.name,
            quickhack_data_debug = info.debug,
            normalized_action = "quickhackdataapply",
            action_type = "QUICKHACK_DATA_APPLY",
            action_value = 1,
            target_id = targetInfo.id,
            target_name = targetInfo.name,
            target_class = targetInfo.class,
            target_record_id = targetInfo.record_id,
            target_groups = targetInfo.groups,
            target_x = targetInfo.x,
            target_y = targetInfo.y,
            target_z = targetInfo.z,
            is_target_enemy = targetInfo.is_enemy,
            target_confidence = targetInfo.confidence,
            distance = targetInfo.distance,
            is_scanner = true,
            is_quick_hack = true,
            hacking_context = context or "QuickHack",
            hacking_source = source or uiSource or "QuickhackData",
            source = source or "QuickhackData",
        }
    })
    return true
end

function appendQuickHackSemanticSelectedEvent(info, source)
    if not QUICK_HACK_DATA_SELECTED_EVENTS_ENABLED then return false end
    if not info then return false end
    local targetInfo = info.target or {}
    appendEventRows({
        {
            event = "quickhack_data_selected",
            action_name = quickHackSemanticActionName(info),
            quickhack_action_confidence = "quickhack_data_selected",
            quickhack_action_source = source or "QuickhackData.selection",
            quickhack_data_name = info.name,
            quickhack_data_action_id = info.action_id,
            quickhack_data_record_id = info.record_id,
            quickhack_data_action_record_id = info.action_record_id,
            quickhack_data_target_id = targetInfo.id,
            quickhack_data_target_name = targetInfo.name,
            quickhack_data_debug = info.debug,
            target_id = targetInfo.id,
            target_name = targetInfo.name,
            target_class = targetInfo.class,
            target_record_id = targetInfo.record_id,
            target_confidence = targetInfo.confidence,
            is_scanner = true,
            is_quick_hack = true,
            hacking_context = "QuickHack",
            hacking_source = source or "QuickhackData.selection",
            source = source or "QuickhackData.selection",
        }
    })
    return true
end

function rememberQuickHackSemanticSelection(data, source)
    local uiNow = scannerUiNow()
    local _, _, _, _, uiState = readHackingUiState()
    local info = quickHackSemanticInfo(data, uiNow, uiState)
    if not info then return false end
    quickHackSemanticSelectedInfo = info
    quickHackSemanticSelectedAt = uiNow
    appendQuickHackSemanticSelectedEvent(info, source)
    return true
end

function rememberQuickHackSemanticSelectionFromController(controller, source)
    local uiNow = scannerUiNow()
    local _, _, _, _, uiState = readHackingUiState()
    local info, selectedSource = quickHackSemanticInfoFromController(controller, uiNow, uiState)
    if not info then return false end
    quickHackSemanticSelectedInfo = info
    quickHackSemanticSelectedAt = uiNow
    local emittedSource = source or "QuickhacksListGameController"
    if selectedSource ~= nil and selectedSource ~= "" then
        emittedSource = emittedSource .. "." .. selectedSource
    end
    appendQuickHackSemanticSelectedEvent(info, emittedSource)
    return true
end

function rememberQuickHackSemanticSelectionFromItem(item, source)
    if item == nil then return false end
    local data = readObjectMember(item, {
        "GetData", "m_data", "data", "Data", "m_itemData", "itemData",
    })
    if data == nil then return false end
    return rememberQuickHackSemanticSelection(data, source)
end

function freshQuickHackSemanticSelection(now)
    now = now or scannerUiNow()
    if quickHackSemanticSelectedInfo == nil then return nil end
    if (now - quickHackSemanticSelectedAt) > SCANNER_UI_ACTIVE_GRACE_SECONDS then return nil end
    return quickHackSemanticSelectedInfo
end

function quickHackSemanticOwnsQuickHackInput(now)
    if not quickHackSemanticObserversRegistered then return false end
    return freshQuickHackSemanticSelection(now or scannerUiNow()) ~= nil
end

function registerQuickHackSemanticObservers()
    if quickHackSemanticObserversRegistered then return true, "OK" end
    local failures = {}

    local function tryObserve(className, methodName, after, callback)
        local ok, err = pcall(function()
            local wrapped = function(arg1, arg2, arg3, arg4)
                pcall(callback, arg1, arg2, arg3, arg4, className .. "." .. methodName)
            end
            if after then
                ObserveAfter(className, methodName, wrapped)
            else
                Observe(className, methodName, wrapped)
            end
        end)
        if not ok then table.insert(failures, className .. "." .. methodName .. ":" .. tostring(err)) end
    end

    tryObserve("QuickhacksListGameController", "OnItemSelected", true, function(self, _, _, _, source)
        rememberQuickHackSemanticSelectionFromController(self, source)
    end)
    tryObserve("QuickhacksListItemController", "OnSelected", true, function(self, _, _, _, source)
        rememberQuickHackSemanticSelectionFromItem(self, source)
    end)
    tryObserve("QuickhacksListGameController", "ApplyQuickHack", false, function(self, apply, _, _, source)
        local uiNow = scannerUiNow()
        local _, _, _, _, uiState = readHackingUiState()
        local info, selectedSource = quickHackSemanticInfoFromController(self, uiNow, uiState)
        if info then source = source .. "." .. selectedSource end
        if not info then info = freshQuickHackSemanticSelection(uiNow) end
        if info then appendQuickHackSemanticUsed(info, source) end
    end)
    tryObserve("QuickhacksListGameController", "ApplyQuickHack", true, function(self, apply, _, _, source)
        local uiNow = scannerUiNow()
        local _, _, _, _, uiState = readHackingUiState()
        local info, selectedSource = quickHackSemanticInfoFromController(self, uiNow, uiState)
        local emittedSource = source .. ".after"
        if info then emittedSource = emittedSource .. "." .. selectedSource end
        if not info then info = freshQuickHackSemanticSelection(uiNow) end
        if info then appendQuickHackSemanticUsed(info, emittedSource) end
    end)

    quickHackSemanticObserversRegistered = true
    if #failures > 0 then return true, table.concat(failures, "; ") end
    return true, "OK"
end

function scannerUiTextLooksLikeQuickHackUpload(text)
    if text == nil then return false end
    local lower = tostring(text):lower()
    if text:find("正在上传快速破解", 1, true) then return true end
    if lower:find("upload", 1, true) and lower:find("quickhack", 1, true) then return true end
    return false
end

function appendQuickHackUploadEventFromScannerUi(source)
    local uiNow = scannerUiNow()
    if quickHackSemanticOwnsQuickHackInput(uiNow) then return false end
    if quickHackSemanticLastUsedAt ~= nil
        and quickHackSemanticLastUsedAt > 0
        and (uiNow - quickHackSemanticLastUsedAt) <= 0.75 then
        return false
    end
    local _, _, context, uiSource, uiState = readHackingUiState()
    local targetInfo = quickHackActionTargetInfo(uiNow, uiState)
    targetInfo = targetInfo or unknownQuickHackTargetInfo()

    local emittedActionName = scannerUiLastQuickHackName or scannerUiPrimaryQuickHackName or "快速破解"
    local emittedActionAlias = scannerUiPreferredAliasForQuickHackAction(emittedActionName, uiNow)
    if emittedActionAlias ~= nil and emittedActionAlias ~= "" then
        emittedActionName = emittedActionAlias
    end

    local dedupeKey = table.concat({
        tostring(emittedActionName or ""),
        tostring(targetInfo.id or ""),
        tostring(targetInfo.record_id or ""),
        "scanner_ui_upload",
    }, "|")
    local now = monotonicSeconds()
    local previous = quickHackActionDedupe[dedupeKey]
    if previous and (now - previous) < QUICK_HACK_ACTION_DEDUPE_SECONDS then return false end
    quickHackActionDedupe[dedupeKey] = now

    appendEventRows({
        {
            event = "quickhack_used",
            action_name = emittedActionName,
            quickhack_action_confidence = "ui_text_upload",
            quickhack_action_source = "ScannerUI.Text.upload",
            ui_text_history = scannerUiRecentTextHistory(uiNow),
            normalized_action = "scanneruiupload",
            action_type = "UI_TEXT_UPLOAD",
            action_value = 1,
            target_id = targetInfo.id,
            target_name = targetInfo.name,
            target_class = targetInfo.class,
            target_record_id = targetInfo.record_id,
            target_groups = targetInfo.groups,
            target_x = targetInfo.x,
            target_y = targetInfo.y,
            target_z = targetInfo.z,
            is_target_enemy = targetInfo.is_enemy,
            target_confidence = targetInfo.confidence,
            distance = targetInfo.distance,
            is_scanner = true,
            is_quick_hack = true,
            hacking_context = context or "QuickHack",
            hacking_source = source or uiSource or "ScannerUI.Text.upload",
            source = source or "ScannerUI.Text.upload",
        }
    })
    return true
end

function appendQuickHackActionCandidateEvent(action)
    if not QUICK_HACK_ACTION_CANDIDATE_EVENTS_ENABLED then return end
    if not action then return end

    local actionName = actionNameString(action)
    local actionType = actionTypeString(action)
    local actionValue = actionValueNumber(action)
    if not quickHackCandidateActionLooksRelevant(actionName, actionType, actionValue) then return end

    local uiNow = scannerUiNow()
    if quickHackSemanticOwnsQuickHackInput(uiNow) then return end
    local isScanner, isQuickHack, context, uiSource, uiState = readHackingUiState()
    local recentQuickHackUi = scannerUiLastQuickHackName ~= nil
        and scannerUiLastQuickHackName ~= ""
        and (uiNow - scannerUiLastQuickHackAt) <= SCANNER_UI_ACTIVE_GRACE_SECONDS
    local scannerTextActive = scannerInputHeld
        or (scannerUiLastActivityAt ~= nil and scannerUiLastActivityAt > 0 and uiNow <= scannerUiActiveUntil)
    if not isQuickHack and not recentQuickHackUi and not scannerTextActive then return end

    local targetInfo = quickHackActionTargetInfo(uiNow, uiState)
    local actionsText = scannerUiAvailableActionsText()
    if targetInfo == nil or actionsText == "" then return end
    local dedupeKey = table.concat({
        tostring(targetInfo.id or ""),
        tostring(actionsText or ""),
        tostring(scannerUiPrimaryQuickHackName or ""),
        tostring(actionType or ""),
        tostring(actionValue or ""),
    }, "|")
    local now = monotonicSeconds()
    local previous = quickHackActionCandidateDedupe[dedupeKey]
    if previous and (now - previous) < QUICK_HACK_ACTION_CANDIDATE_DEDUPE_SECONDS then return end
    quickHackActionCandidateDedupe[dedupeKey] = now

    local emittedContext = context
    local emittedSource = uiSource
    if recentQuickHackUi and (emittedContext == nil or emittedContext == "" or emittedContext == "Default") then
        emittedContext = "QuickHack"
        emittedSource = "ScannerUI.Text.recent"
    end
    local candidatePrimaryAction = scannerUiPrimaryQuickHackName
    local candidateActionConfidence = "ui_text_primary_unverified"
    local candidateActionSource = "ScannerUI.Text.primary"
    if recentQuickHackUi and scannerUiLastQuickHackName ~= nil and scannerUiLastQuickHackName ~= "" then
        candidatePrimaryAction = scannerUiLastQuickHackName
        local candidateAlias = scannerUiPreferredAliasForQuickHackAction(candidatePrimaryAction, uiNow)
        if candidateAlias ~= nil and candidateAlias ~= "" then
            candidatePrimaryAction = candidateAlias
        end
        candidateActionConfidence = "ui_text_recent_unverified"
        candidateActionSource = "ScannerUI.Text.recent"
    end

    appendEventRows({
        {
            event = "quickhack_action_candidate",
            action_name = actionName,
            normalized_action = normalizeActionName(actionName),
            action_type = actionType,
            action_value = actionValue,
            action_object = tostring(action),
            available_actions = actionsText,
            available_action_count = #scannerUiAvailableActionList,
            primary_action = candidatePrimaryAction,
            quickhack_action_confidence = candidateActionConfidence,
            quickhack_action_source = candidateActionSource,
            ui_text_history = scannerUiRecentTextHistory(uiNow),
            target_id = targetInfo.id,
            target_name = targetInfo.name,
            target_class = targetInfo.class,
            target_record_id = targetInfo.record_id,
            target_groups = targetInfo.groups,
            target_x = targetInfo.x,
            target_y = targetInfo.y,
            target_z = targetInfo.z,
            is_target_enemy = targetInfo.is_enemy,
            target_confidence = targetInfo.confidence,
            distance = targetInfo.distance,
            is_scanner = isScanner,
            is_quick_hack = isQuickHack or recentQuickHackUi,
            hacking_context = emittedContext,
            hacking_source = emittedSource,
            source = "PlayerPuppet.OnAction.quickhack_candidate",
        }
    })
end

function quickHackActionLooksLikeExecute(actionName, actionType, actionValue)
    local normalized = normalizeActionName(actionName)
    local typeText = tostring(actionType or ""):lower()
    local value = tonumber(actionValue)
    if normalized == "" then return false end
    if value ~= nil and value <= 0 then return false end
    if typeText ~= "" and not typeText:find("button", 1, true) and not typeText:find("press", 1, true) then
        return false
    end
    for _, token in ipairs({
        "mouse", "zoom", "worldmap", "world_map", "mapmenu", "map_menu",
        "scroll", "pan", "move", "look", "camera",
    }) do
        if normalized:find(token, 1, true) then return false end
    end
    for _, exact in ipairs({
        "uiapplyandclose", "uiapply", "applyandclose",
    }) do
        if normalized == exact then return true end
    end
    if normalized:find("quickhack", 1, true)
        and (normalized:find("execute", 1, true)
            or normalized:find("upload", 1, true)
            or normalized:find("apply", 1, true)
            or normalized:find("confirm", 1, true)) then
        return true
    end
    for _, token in ipairs({
        "execute", "upload", "apply",
    }) do
        if normalized:find(token, 1, true) then return true end
    end
    return false
end

function appendQuickHackActionEvent(action)
    if not action then return end
    local isScanner, isQuickHack, context, uiSource, uiState = readHackingUiState()

    local actionName = actionNameString(action)
    local actionType = actionTypeString(action)
    local actionValue = actionValueNumber(action)
    local uiQuickHackName = scannerUiLastQuickHackName
    local uiNow = scannerUiNow()
    if quickHackSemanticOwnsQuickHackInput(uiNow) then
        return
    end
    if quickHackSemanticLastUsedAt ~= nil
        and quickHackSemanticLastUsedAt > 0
        and (uiNow - quickHackSemanticLastUsedAt) <= 0.75 then
        return
    end
    local actionLooksExecute = quickHackActionLooksLikeExecute(actionName, actionType, actionValue)
    local recentQuickHackUi = uiQuickHackName ~= nil
        and uiQuickHackName ~= ""
        and (uiNow - scannerUiLastQuickHackAt) <= QUICK_HACK_UI_GRACE_SECONDS

    if not isQuickHack and not (recentQuickHackUi and actionLooksExecute) then return end

    if not actionLooksExecute then
        local typeText = tostring(actionType or ""):lower()
        if uiQuickHackName == nil or uiQuickHackName == "" then return end
        if actionValue ~= nil and tonumber(actionValue) ~= nil and tonumber(actionValue) <= 0 then return end
        if typeText ~= "" and not typeText:find("button", 1, true) and not typeText:find("press", 1, true) then return end
    end

    local targetInfo = quickHackActionTargetInfo(uiNow, uiState)
    targetInfo = targetInfo or unknownQuickHackTargetInfo()

    local emittedActionName = uiQuickHackName or scannerUiPrimaryQuickHackName or actionName
    local emittedActionAlias = scannerUiPreferredAliasForQuickHackAction(emittedActionName, uiNow)
    if emittedActionAlias ~= nil and emittedActionAlias ~= "" then
        emittedActionName = emittedActionAlias
    end
    local emittedActionConfidence = "input_action_only"
    local emittedActionSource = "PlayerPuppet.OnAction"
    if uiQuickHackName ~= nil and uiQuickHackName ~= "" then
        emittedActionConfidence = "ui_text_recent_unverified"
        emittedActionSource = "ScannerUI.Text.recent"
    elseif scannerUiPrimaryQuickHackName ~= nil and scannerUiPrimaryQuickHackName ~= "" then
        emittedActionConfidence = "ui_text_primary_unverified"
        emittedActionSource = "ScannerUI.Text.primary"
    end
    local emittedIsQuickHack = isQuickHack or recentQuickHackUi
    local emittedContext = context
    local emittedSource = uiSource
    if emittedIsQuickHack and (emittedContext == nil or emittedContext == "" or emittedContext == "Default") then
        emittedContext = "QuickHack"
    end
    if not isQuickHack and recentQuickHackUi then
        emittedSource = "ScannerUI.Text.recent"
    end

    local dedupeKey = table.concat({
        tostring(emittedActionName or ""),
        tostring(targetInfo.id or ""),
        tostring(targetInfo.record_id or ""),
    }, "|")
    local now = monotonicSeconds()
    local previous = quickHackActionDedupe[dedupeKey]
    if previous and (now - previous) < QUICK_HACK_ACTION_DEDUPE_SECONDS then return end
    quickHackActionDedupe[dedupeKey] = now

    appendEventRows({
        {
            event = "quickhack_used",
            action_name = emittedActionName,
            quickhack_action_confidence = emittedActionConfidence,
            quickhack_action_source = emittedActionSource,
            ui_text_history = scannerUiRecentTextHistory(uiNow),
            normalized_action = normalizeActionName(actionName),
            action_type = actionType,
            action_value = actionValue,
            action_object = tostring(action),
            target_id = targetInfo.id,
            target_name = targetInfo.name,
            target_class = targetInfo.class,
            target_record_id = targetInfo.record_id,
            target_groups = targetInfo.groups,
            target_x = targetInfo.x,
            target_y = targetInfo.y,
            target_z = targetInfo.z,
            is_target_enemy = targetInfo.is_enemy,
            target_confidence = targetInfo.confidence,
            distance = targetInfo.distance,
            is_scanner = isScanner,
            is_quick_hack = emittedIsQuickHack,
            hacking_context = emittedContext,
            hacking_source = emittedSource,
            source = "PlayerPuppet.OnAction.quickhack",
        }
    })
end

local function nearbyDeathDedupeHit(keys, now)
    for _, key in ipairs(keys) do
        if key and key ~= "" then
            local previous = nearbyDeathDedupe[key]
            if previous and (now - previous) < NEARBY_ENEMY_DEATH_DEDUPE_SECONDS then
                return true
            end
        end
    end

    for _, key in ipairs(keys) do
        if key and key ~= "" then
            nearbyDeathDedupe[key] = now
        end
    end
    return false
end

function appendNearbyEnemyDeathEvent(arg1, arg2, source)
    local victim = arg1
    local deathEvent = arg2
    if entityPosition(victim) == nil and entityPosition(arg2) ~= nil then
        victim = arg2
        deathEvent = arg1
    end

    local player = Game.GetPlayer()
    if not player or not victim then return end

    local playerId = entityIdText(player)
    local victimId = entityIdText(victim)
    if playerId and victimId and playerId == victimId then return end

    local playerPos = entityPosition(player)
    local victimPos = entityPosition(victim)
    if not playerPos or not victimPos then return end

    local dist = distance3d(playerPos, victimPos)
    if dist > NEARBY_ENEMY_DEATH_RADIUS then return end

    local isEnemy, confidence = isEnemyPuppet(victim, player)
    local killConfirmed, killConfidence = killConfirmedByGame(victim)
    if not killConfirmed then return end
    if isEnemy == nil then
        isEnemy = false
        confidence = killConfidence
    end

    local victimName = entityDisplayName(victim)
    local victimClass = entityClassName(victim)
    local victimGroups = targetGroupsText(victim)
    local now = monotonicSeconds()
    local coarsePositionKey = table.concat({
        tostring(math.floor(victimPos.x * 2)),
        tostring(math.floor(victimPos.y * 2)),
        tostring(math.floor(victimPos.z * 2)),
    }, ",")
    local dedupeKeys = {
        victimId and ("id:" .. tostring(victimId)) or nil,
        table.concat({
            "spatial",
            tostring(victimName or ""),
            tostring(victimClass or ""),
            tostring(victimGroups or ""),
            coarsePositionKey,
        }, "|"),
    }
    if nearbyDeathDedupeHit(dedupeKeys, now) then
        return
    end
    nearbyKillCount = nearbyKillCount + 1

    appendEventRows({
        {
            event = isEnemy and "nearby_enemy_died" or "nearby_unit_died",
            entity_id = victimId,
            entity_name = victimName,
            entity_class = victimClass,
            is_enemy = isEnemy,
            enemy_confidence = confidence,
            kill_confirmed = killConfirmed,
            kill_number = nearbyKillCount,
            target_groups = victimGroups,
            distance = dist,
            radius = NEARBY_ENEMY_DEATH_RADIUS,
            player_x = playerPos.x,
            player_y = playerPos.y,
            player_z = playerPos.z,
            npc_x = victimPos.x,
            npc_y = victimPos.y,
            npc_z = victimPos.z,
            action_object = tostring(deathEvent or ""),
            source = source or "OnDeath",
        }
    }, "nearby-death-events")
end

function registerNearbyDeathObservers()
    if nearbyDeathObserversRegistered then return true, "OK" end

    local hooks = {
        {class = "NPCPuppet", method = "SendAfterDeathOrDefeatEvent", after = false},
    }

    for _, hook in ipairs(hooks) do
        local className = hook.class
        local methodName = hook.method
        local ok, err = pcall(function()
            local callback = function(arg1, arg2)
                pcall(appendNearbyEnemyDeathEvent, arg1, arg2, className .. "." .. methodName)
            end
            if hook.after then
                ObserveAfter(className, methodName, callback)
            else
                Observe(className, methodName, callback)
            end
        end)
        if not ok then
            print("[CP2077 Bridge] " .. className .. "." .. methodName .. " observer unavailable: " .. tostring(err))
        end
    end
    nearbyDeathObserversRegistered = true
    return true, "OK"
end

function markBridgeTeleport()
    bridgeTeleportSuppressUntil = monotonicSeconds() + BRIDGE_TELEPORT_SUPPRESS_SECONDS
    fastTravelPendingUntil = 0
    fastTravelPendingInfo = nil
    lastPositionSample = nil
end

function stringifyTweakValue(value)
    if value == nil then return nil end
    if type(value) == "string" then
        if value == "" then return nil end
        return value
    end

    local ok, text = pcall(function()
        if TDBID and TDBID.ToStringDEBUG then return TDBID.ToStringDEBUG(value) end
        return nil
    end)
    if ok and text and tostring(text) ~= "" then return tostring(text) end

    text = tostring(value or "")
    if text == "" or text == "nil" then return nil end
    local comment = text:match("%-%-%[%[%s*(.-)%s*%-%-%]%]")
    if comment and comment ~= "" then return comment end
    return text
end

function callRecordAccessor(record, name)
    if not record or not name then return nil end
    local ok, value = pcall(function()
        local fn = record[name]
        if type(fn) ~= "function" then return nil end
        return fn(record)
    end)
    if ok and value ~= nil then return value end

    ok, value = pcall(function()
        local fn = record[name]
        if type(fn) ~= "function" then return nil end
        return fn()
    end)
    if ok and value ~= nil then return value end
    return nil
end

function readRecordField(record, name)
    if not record or not name then return nil end
    local ok, value = pcall(function() return record[name] end)
    if ok then return value end
    return nil
end

function callObjectMemberAccessor(object, methodName, arg)
    if not object or not methodName then return nil end
    local ok, value = pcall(function()
        local fn = object[methodName]
        if type(fn) ~= "function" then return nil end
        if arg ~= nil then return fn(object, arg) end
        return fn(object)
    end)
    if ok and value ~= nil then return value end

    ok, value = pcall(function()
        local fn = object[methodName]
        if type(fn) ~= "function" then return nil end
        if arg ~= nil then return fn(arg) end
        return fn()
    end)
    if ok and value ~= nil then return value end
    return nil
end

function readObjectMemberDirect(object, names)
    if not object then return nil end
    for _, name in ipairs(names or {}) do
        local value = readRecordField(object, name)
        if value ~= nil then return value end

        value = callRecordAccessor(object, name)
        if value ~= nil then return value end

        for _, methodName in ipairs({"GetProperty", "GetField", "GetMember", "GetValue", "GetValueRaw"}) do
            value = callObjectMemberAccessor(object, methodName, name)
            if value ~= nil then return value end
        end
    end
    return nil
end

function objectUnwrapCandidates(object)
    local candidates = {}
    if not object then return candidates end

    for _, methodName in ipairs({"GetValue", "GetValueRaw", "GetObject", "GetData", "GetVariant"}) do
        local value = callObjectMemberAccessor(object, methodName)
        if value ~= nil and value ~= object then
            table.insert(candidates, value)
        end
    end

    for _, fieldName in ipairs({"value", "Value", "data", "Data", "variant", "Variant"}) do
        local value = readObjectMemberDirect(object, {fieldName})
        if value ~= nil and value ~= object then
            table.insert(candidates, value)
        end
    end

    for _, fnName in ipairs({"FromVariant", "VariantToValue", "GetVariantValue"}) do
        local fn = _G and _G[fnName] or nil
        if type(fn) == "function" then
            local ok, value = pcall(function() return fn(object) end)
            if ok and value ~= nil and value ~= object then
                table.insert(candidates, value)
            end
        end
    end

    return candidates
end

function readObjectMember(object, names)
    local value = readObjectMemberDirect(object, names)
    if value ~= nil then return value end

    for _, candidate in ipairs(objectUnwrapCandidates(object)) do
        value = readObjectMemberDirect(candidate, names)
        if value ~= nil then return value end
    end
    return nil
end

function tdbFlat(recordId, flatName)
    if not recordId or not flatName then return nil end
    local path = recordId .. "." .. flatName
    local ok, value = pcall(function()
        if TweakDB and TweakDB.GetFlat then return TweakDB.GetFlat(path) end
        return nil
    end)
    if ok and value ~= nil then return value end

    ok, value = pcall(function()
        if TweakDB and TweakDB.GetFlat then return TweakDB:GetFlat(path) end
        return nil
    end)
    if ok and value ~= nil then return value end

    ok, value = pcall(function()
        if TweakDB and TweakDB.GetFlat and TweakDBID then return TweakDB.GetFlat(TweakDBID.new(path)) end
        return nil
    end)
    if ok and value ~= nil then return value end

    ok, value = pcall(function()
        if TweakDB and TweakDB.GetFlat and TweakDBID then return TweakDB:GetFlat(TweakDBID.new(path)) end
        return nil
    end)
    if ok and value ~= nil then return value end
    return nil
end

function recordIdText(record)
    if not record then return nil end
    local candidates = {
        callRecordAccessor(record, "ID"),
        callRecordAccessor(record, "GetID"),
        callRecordAccessor(record, "GetRecordID"),
        callRecordAccessor(record, "RecordID"),
        callRecordAccessor(record, "Record"),
        callRecordAccessor(record, "TweakDBID"),
        readRecordField(record, "id"),
        readRecordField(record, "ID"),
        readRecordField(record, "recordID"),
        readRecordField(record, "recordId"),
        readRecordField(record, "tweakDBID"),
    }
    for _, value in ipairs(candidates) do
        local text = stringifyTweakValue(value)
        if text then return text end
    end
    return stringifyTweakValue(record)
end

function localizedRecordText(value)
    local text = stringifyTweakValue(value)
    if not text then return nil end
    text = localize(text)
    if not text or text == "" then return nil end
    return text
end

function staticFastTravelPointInfo(pointId)
    local id = stringifyTweakValue(pointId)
    if not id then return nil end
    if not id:match("^FastTravelPoints%.") then
        id = "FastTravelPoints." .. id
    end
    local static = STATIC_FAST_TRAVEL_POINTS[id]
    if not static then return nil end

    return {
        id = id,
        name = localizedRecordText(static.displayName),
        district = humanizeToken(static.district),
    }
end

function humanizeToken(value)
    local text = stringifyTweakValue(value)
    if not text then return nil end
    local token = text:match("%.([^%.]+)$") or text
    token = token:gsub("_", " ")
    token = token:gsub("(%l)(%u)", "%1 %2")
    token = token:gsub("(%a)(%d)", "%1 %2")
    token = token:gsub("(%d)(%a)", "%1 %2")
    token = token:gsub("%s+", " ")
    token = token:gsub("^%s+", ""):gsub("%s+$", "")
    if token == "" then return nil end
    return token
end

function displayTextFromObject(object)
    if not object then return nil end
    local candidates = {
        readObjectMember(object, {
            "DisplayName", "GetDisplayName",
            "LocalizedName", "GetLocalizedName",
            "PointName", "GetPointName",
            "Name", "GetName",
            "label", "Label",
            "title", "Title",
            "text", "Text",
        }),
        readObjectMember(object, {
            "displayName", "localizedName", "localizedDescription",
            "pointName", "name", "uiName", "mappinName", "mapPinName",
        }),
    }
    for _, value in ipairs(candidates) do
        local text = localizedRecordText(value)
        if text then return text end
    end
    return nil
end

function recordDisplayText(record, recordId, contextObject)
    local candidates = {
        displayTextFromObject(contextObject),
        displayTextFromObject(record),
        callRecordAccessor(record, "DisplayName"),
        callRecordAccessor(record, "GetDisplayName"),
        callRecordAccessor(record, "GetLocalizedName"),
        callRecordAccessor(record, "LocalizedName"),
        callRecordAccessor(record, "PointName"),
        callRecordAccessor(record, "GetPointName"),
        callRecordAccessor(record, "GetName"),
        callRecordAccessor(record, "Name"),
        readRecordField(record, "displayName"),
        readRecordField(record, "localizedName"),
        readRecordField(record, "localizedDescription"),
        readRecordField(record, "pointName"),
        readRecordField(record, "name"),
        tdbFlat(recordId, "display_name"),
        tdbFlat(recordId, "displayName"),
        tdbFlat(recordId, "localizedName"),
        tdbFlat(recordId, "localizedDescription"),
        tdbFlat(recordId, "pointName"),
        tdbFlat(recordId, "uiName"),
        tdbFlat(recordId, "mappinName"),
        tdbFlat(recordId, "mapPinName"),
        tdbFlat(recordId, "friendlyName"),
        tdbFlat(recordId, "loc_name"),
        tdbFlat(recordId, "locName"),
        tdbFlat(recordId, "locNameKey"),
        tdbFlat(recordId, "displayNameKey"),
        tdbFlat(recordId, "name"),
    }
    for _, value in ipairs(candidates) do
        local text = localizedRecordText(value)
        if text then return text end
    end
    return nil
end

function fastTravelPointInfo(record, contextObject)
    if not record and not contextObject then return nil end
    local pointId = recordIdText(record)
    if not pointId then pointId = recordIdText(contextObject) end
    local staticPoint = staticFastTravelPointInfo(pointId)
    local district = readObjectMember(record, {"District", "GetDistrict", "district", "districtRecord"})
        or readObjectMember(contextObject, {"District", "GetDistrict", "district", "districtRecord"})
        or tdbFlat(pointId, "district")
    local districtId = recordIdText(district)
    local districtName = recordDisplayText(district, districtId)
        or (staticPoint and staticPoint.district)
        or humanizeToken(districtId)
        or humanizeToken(district)

    return {
        id = pointId or (staticPoint and staticPoint.id),
        name = recordDisplayText(record, pointId, contextObject) or (staticPoint and staticPoint.name),
        district = districtName,
    }
end

function fastTravelDestinationInfo(request)
    if not request then return nil end
    local pointData = readObjectMember(request, {"pointData", "PointData", "GetPointData"})
    local record = readObjectMember(pointData, {"pointRecord", "PointRecord", "GetPointRecord", "record", "Record"})
    if record then return fastTravelPointInfo(record, pointData) end

    record = readObjectMember(request, {
        "destinationPointRecord", "DestinationPointRecord", "GetDestinationPointRecord",
        "pointRecord", "PointRecord", "GetPointRecord",
    })
    return fastTravelPointInfo(record, request)
end

function fastTravelStartInfo(request)
    if not request then return nil end
    local pointData = readObjectMember(request, {"pointData", "PointData", "GetPointData"})
    local record = readObjectMember(request, {
        "pointRecord", "PointRecord", "GetPointRecord",
        "startPointRecord", "StartPointRecord", "GetStartPointRecord",
    })
    if record then return fastTravelPointInfo(record, request) end

    record = readObjectMember(pointData, {"pointRecord", "PointRecord", "GetPointRecord", "record", "Record"})
    return fastTravelPointInfo(record, pointData)
end

function currentPlayerPosition()
    local ok, player = pcall(function() return Game.GetPlayer() end)
    if not ok or not player then return nil end

    local posOk, pos = pcall(function() return player:GetWorldPosition() end)
    if posOk and pos then
        return {x = pos.x, y = pos.y, z = pos.z}
    end
    return nil
end

function inferredFastTravelStartInfo()
    if not lastFastTravelArrivalInfo or not lastFastTravelArrivalPosition then return nil end

    local current = currentPlayerPosition()
    if not current then return nil end

    if distance3d(current, lastFastTravelArrivalPosition) <= 80.0 then
        return lastFastTravelArrivalInfo
    end
    return nil
end

function addFastTravelPointFields(row, route)
    if not row or not route then return end
    local fromPoint = route.from
    local toPoint = route.to
    if fromPoint then
        row.from_point_id = fromPoint.id
        row.from_point_name = fromPoint.name
        row.from_point_district = fromPoint.district
    end
    if toPoint then
        row.to_point_id = toPoint.id
        row.to_point_name = toPoint.name
        row.to_point_district = toPoint.district
    end
end

function updateFastTravelStartPoint(request)
    fastTravelStartPointInfo = fastTravelStartInfo(request)
end

function appendFastTravelRequestEvent(system, request)
    if request == nil then
        request = system
        system = nil
    end
    fastTravelPendingUntil = monotonicSeconds() + FAST_TRAVEL_PENDING_SECONDS
    local destination = fastTravelDestinationInfo(request)
    fastTravelPendingInfo = {
        from = fastTravelStartPointInfo or inferredFastTravelStartInfo(),
        to = destination,
    }

    local row = {
        event = "fast_travel_requested",
        request = tostring(request or ""),
    }
    addFastTravelPointFields(row, fastTravelPendingInfo)
    appendEventRows({row}, "fast-travel-events")
end

function actionNameString(action)
    local ok, name = pcall(function()
        return Game.NameToString(action:GetName(action))
    end)
    if ok and name and tostring(name) ~= "" then return tostring(name) end

    ok, name = pcall(function()
        return tostring(action:GetName(action))
    end)
    if ok and name then return tostring(name) end

    return ""
end

function actionTypeString(action)
    local ok, actionType = pcall(function()
        return action:GetType(action)
    end)
    if not ok or not actionType then return "" end

    local valueOk, value = pcall(function() return actionType.value end)
    if valueOk and value then return tostring(value) end
    return tostring(actionType)
end

function actionValueNumber(action)
    local ok, value = pcall(function()
        return action:GetValue(action)
    end)
    if ok then return tonumber(value) end
    return nil
end

function appendUiActionRequestEvent(action)
    if not action then return end

    local actionName = actionNameString(action)
    local actionType = actionTypeString(action)
    local actionValue = actionValueNumber(action)

    if not shouldRecordActionRequest(actionType, actionValue) then return end

    local menu, submenu = classifyUiAction(actionName)
    if not menu then return end

    local dedupeKey = table.concat({
        tostring(menu or ""),
        tostring(submenu or ""),
        tostring(actionName or ""),
        tostring(actionType or ""),
    }, "|")
    local now = monotonicSeconds()
    local previous = lastUiActionRequestByKey[dedupeKey]
    if previous and (now - previous) < UI_ACTION_DEDUPE_SECONDS then return end
    lastUiActionRequestByKey[dedupeKey] = now

    appendUiMenuNavEvent(menu, submenu, "PlayerPuppet.OnAction.ui_action", "UIActionRequest", actionName)

    appendEventRows({
        {
            event = "ui_action_requested",
            menu = menu,
            submenu = submenu,
            action_name = actionName,
            action_type = actionType,
            action_value = actionValue,
        }
    }, "ui-action-events")
end

function isVehicleSummonActionName(actionName)
    local normalized = normalizeActionName(actionName)
    if normalized == "" then return false end

    if normalized == "callvehicle"
        or normalized == "vehiclecall"
        or normalized == "summonvehicle"
        or normalized == "vehiclesummon"
        or normalized == "calllastvehicle"
        or normalized == "vehiclecalllastvehicle"
    then
        return true
    end

    if normalized:find("vehicle", 1, true) then
        return normalized:find("call", 1, true) ~= nil
            or normalized:find("summon", 1, true) ~= nil
            or normalized:find("garage", 1, true) ~= nil
    end

    if normalized:find("call", 1, true) then
        return normalized:find("car", 1, true) ~= nil
            or normalized:find("bike", 1, true) ~= nil
    end

    return false
end

function shouldRecordVehicleSummonAction(actionType, actionValue)
    local typeText = tostring(actionType or ""):lower()
    if typeText:find("relative", 1, true) then return false end
    if typeText:find("hold_progress", 1, true) then return false end

    if typeText:find("complete", 1, true)
        or typeText:find("press", 1, true)
        or typeText:find("hold", 1, true)
        or typeText:find("release", 1, true)
        or typeText:find("tap", 1, true)
    then
        return true
    end

    local value = tonumber(actionValue)
    return value ~= nil and value > 0
end

function appendVehicleSummonActionEvent(action)
    if not action then return end

    local actionName = actionNameString(action)
    if not isVehicleSummonActionName(actionName) then return end

    local actionType = actionTypeString(action)
    local actionValue = actionValueNumber(action)
    if not shouldRecordVehicleSummonAction(actionType, actionValue) then return end

    local normalizedAction = normalizeActionName(actionName)
    local dedupeKey = table.concat({
        tostring(normalizedAction or ""),
        tostring(actionType or ""),
    }, "|")
    local now = monotonicSeconds()
    local previous = vehicleSummonDedupe[dedupeKey]
    if previous and (now - previous) < VEHICLE_SUMMON_DEDUPE_SECONDS then return end
    vehicleSummonDedupe[dedupeKey] = now

    appendEventRows({
        {
            event = "vehicle_summon_requested",
            action_name = actionName,
            normalized_action = normalizedAction,
            action_type = actionType,
            action_value = actionValue,
            action_object = tostring(action),
            source = "PlayerPuppet.OnAction.vehicle_summon",
        }
    }, "vehicle-events")
end

function pollPositionJump(pos, gameTime)
    if not pos then return end

    local now = monotonicSeconds()
    local current = {
        x = pos.x,
        y = pos.y,
        z = pos.z,
        t = now,
        game_time = gameTime,
    }

    local previous = lastPositionSample
    lastPositionSample = current
    if not previous then return end

    local dist = distance3d(previous, current)
    if dist < POSITION_JUMP_MIN_DISTANCE then return end

    if now < bridgeTeleportSuppressUntil then
        return
    end

    local eventName = "position_jump"
    local source = "unknown"
    if fastTravelPendingUntil ~= 0 and now > fastTravelPendingUntil then
        fastTravelPendingUntil = 0
        fastTravelPendingInfo = nil
    end
    if fastTravelPendingUntil ~= 0 and now <= fastTravelPendingUntil then
        eventName = "fast_travel_completed"
        source = "fast_travel"
        fastTravelPendingUntil = 0
    end

    local row = {
        event = eventName,
        from_x = previous.x,
        from_y = previous.y,
        from_z = previous.z,
        to_x = current.x,
        to_y = current.y,
        to_z = current.z,
        distance = dist,
        duration_ms = math.floor(math.max(now - (previous.t or now), 0) * 1000),
        source = source,
        game_time = gameTime,
    }
    if eventName == "fast_travel_completed" then
        addFastTravelPointFields(row, fastTravelPendingInfo)
        if fastTravelPendingInfo and fastTravelPendingInfo.to then
            lastFastTravelArrivalInfo = fastTravelPendingInfo.to
            lastFastTravelArrivalPosition = {x = current.x, y = current.y, z = current.z}
        end
        fastTravelPendingInfo = nil
    end
    appendEventRows({row}, "position-events")
end

local function intLike(v, default)
    if type(v) == "number" then return math.floor(v) end
    local s = tostring(v or "")
    local n = tonumber(s:match("[+-]%d+")) or tonumber(s:match("%d+"))
    if n then return n end
    return default
end

local function itemIDName(itemID)
    if not itemID then return "" end

    local id = nil
    local ok, value = pcall(function() return itemID.id end)
    if ok and value then id = value end

    if not id then
        ok, value = pcall(function() return itemID:GetID() end)
        if ok and value then id = value end
    end

    if id then
        local nameOk, name = pcall(function() return TDBID.ToStringDEBUG(id) end)
        if nameOk and name and tostring(name) ~= "" then
            return tostring(name)
        end
    end

    return tostring(itemID)
end

local function itemDataQuantity(itemData, default)
    default = default or 1
    if not itemData then return default end
    local ok, qty = pcall(function() return itemData:GetQuantity() end)
    if ok then return intLike(qty, default) end
    return default
end

function appendInventoryEvent(kind, itemID, itemData, flaggedAsSilent)
    local itemName = itemIDName(itemID)
    if itemName == "" then return end
    local qty = itemDataQuantity(itemData, 1)
    local now = os.clock and os.clock() or gameTimeSeconds()
    local dedupeKey = kind .. "|" .. itemName .. "|" .. tostring(qty) .. "|" .. tostring(flaggedAsSilent and 1 or 0)
    local previous = inventoryEventDedupe[dedupeKey]
    if previous and (now - previous) < INVENTORY_EVENT_DEDUPE_SECONDS then
        return
    end
    inventoryEventDedupe[dedupeKey] = now

    appendEventRows({
        {
            event = kind,
            id = itemName,
            qty = qty,
            silent = flaggedAsSilent and 1 or 0,
        }
    }, "inventory-events")

    if kind == "remove" and flaggedAsSilent then
        if quickslotCategoryFromItemId(itemName) == "healing_item" then
            appendQuickslotUseEvent("healing_item", {
                item_id = itemName,
                qty = qty,
                action_name = "inventory_remove",
                normalized_action = "inventoryremove",
                source = "gameInventoryScriptCallback.OnItemRemoved",
            })
        elseif quickslotCategoryFromItemId(itemName) == "grenade" then
            appendQuickslotUseEvent("grenade", {
                item_id = itemName,
                qty = qty,
                action_name = "inventory_remove",
                normalized_action = "inventoryremove",
                source = "gameInventoryScriptCallback.OnItemRemoved",
            })
        end
    end
end

function listInventory()
    local player = Game.GetPlayer()
    if not player then return "ERROR:no_player" end

    local ts = Game.GetTransactionSystem()
    if not ts then return "ERROR:no_transaction_system" end

    local items, source, diagnostics = collectInventoryItems(ts, player)

    local rows = {}
    local seen = {}

    local function addItem(itemID, forcedName)
        if not itemID then return end
        local name = forcedName or itemIDName(itemID)
        if not name or name == "" or seen[name] then return end
        local qtyOk, qty = pcall(function() return ts:GetItemQuantity(player, itemID) end)
        if not qtyOk then qty = 0 end
        table.insert(rows, {id = name, qty = intLike(qty, 0)})
        seen[name] = true
    end

    for _, item in ipairs(items) do
        local idOk, itemID = pcall(function() return item:GetID() end)
        if idOk and itemID then addItem(itemID, nil) end
    end

    local moneyOk, moneyID = pcall(function()
        return ItemID.FromTDBID(TweakDBID.new("Items.money"))
    end)
    if moneyOk and moneyID then addItem(moneyID, "Items.money") end

    table.sort(rows, function(a, b) return tostring(a.id) < tostring(b.id) end)

    local chunks = {
        '{"source":"',
        js(source),
        '","diagnostics":"',
        js(diagnostics),
        '","items":['
    }
    for i, item in ipairs(rows) do
        if i > 1 then table.insert(chunks, ",") end
        table.insert(chunks, string.format(
            '{"id":"%s","qty":%d}',
            js(item.id),
            intLike(item.qty, 0)
        ))
    end
    table.insert(chunks, "]}")
    writeFileAtomic("inventory.json", table.concat(chunks))

    print(string.format("[inventory] source=%s items=%d", source, #rows))
    return string.format("OK:%d", #rows)
end

function itemIDFromName(itemName)
    local ok, itemID = pcall(function()
        return ItemID.FromTDBID(TweakDBID.new(itemName))
    end)
    if ok and itemID then return itemID end
    return nil
end

function getItemQuantityValue(itemName)
    local player = Game.GetPlayer()
    if not player then return nil, "ERROR:no_player" end

    local ts = Game.GetTransactionSystem()
    if not ts then return nil, "ERROR:no_transaction_system" end

    local ok, itemData = pcall(function()
        return ts:GetItemDataByTDBID(player, itemName)
    end)
    if ok and itemData then
        local qtyOk, qty = pcall(function() return itemData:GetQuantity() end)
        if qtyOk then return intLike(qty, 0), "GetItemDataByTDBID" end
    end

    local itemID = itemIDFromName(itemName)
    if itemID then
        local qtyOk, qty = pcall(function() return ts:GetItemQuantity(player, itemID) end)
        if qtyOk then return intLike(qty, 0), "GetItemQuantity" end
    end

    return 0, "not_found"
end

function getItemQuantity(itemName)
    local qty, source = getItemQuantityValue(itemName)
    if type(source) == "string" and source:sub(1, 6) == "ERROR:" then
        return source
    end

    writeFileAtomic("item_quantity.json", string.format(
        '{"id":"%s","qty":%d,"source":"%s"}',
        js(itemName),
        intLike(qty, 0),
        js(source)
    ))
    print(string.format("[item-quantity] %s qty=%d source=%s", itemName, intLike(qty, 0), source))
    return string.format("OK:%d", intLike(qty, 0))
end

function collectInventoryItems(ts, player)
    local diagnostics = {}

    local ok, result = pcall(function() return ts:GetItemList(player) end)
    table.insert(diagnostics, "player_return=" .. tostring(ok) .. ":" .. type(result))
    if ok and type(result) == "table" then
        return result, "GetItemList(player)->table", table.concat(diagnostics, ";")
    end

    local out = {}
    ok, result = pcall(function()
        local callResult = ts:GetItemList(out)
        return callResult
    end)
    table.insert(diagnostics, "out_only=" .. tostring(ok) .. ":" .. type(result) .. ":count=" .. tostring(#out))
    if ok and #out > 0 then
        return out, "GetItemList(out)", table.concat(diagnostics, ";")
    end

    out = {}
    ok, result = pcall(function()
        local callResult = ts:GetItemList(player, out)
        return callResult
    end)
    table.insert(diagnostics, "player_out=" .. tostring(ok) .. ":" .. type(result) .. ":count=" .. tostring(#out))
    if ok and #out > 0 then
        return out, "GetItemList(player,out)", table.concat(diagnostics, ";")
    end

    return {}, "money_only", table.concat(diagnostics, ";")
end

local function equipmentAreaArgs(area)
    local args = {area}

    if Enum and Enum.new then
        local okEnum, enumValue = pcall(function()
            return Enum.new("gamedataEquipmentArea", area)
        end)
        if okEnum and enumValue ~= nil then table.insert(args, enumValue) end
    end

    if gamedataEquipmentArea then
        local okArea, areaValue = pcall(function()
            return gamedataEquipmentArea[area]
        end)
        if okArea and areaValue ~= nil then table.insert(args, areaValue) end
    end

    return args
end

local function itemIDIsEmpty(itemID)
    if itemID == nil then return true end

    local okHash, hash = pcall(function()
        return itemID.tdbid.hash
    end)
    if okHash and hash ~= nil then
        local hashText = tostring(hash)
        if hashText == "0" or hashText == "0ULL" then return true end
    end

    local okTdbid, tdbid = pcall(function()
        return itemID.tdbid
    end)
    if okTdbid and tdbid ~= nil then
        local okTdbidText, tdbidText = pcall(function()
            return TDBID.ToStringDEBUG(tdbid)
        end)
        if okTdbidText and tostring(tdbidText or "") == "" then return true end
    end

    return false
end

local function equipmentPlayerData(player)
    local okContainer, container = pcall(function()
        return Game.GetScriptableSystemsContainer()
    end)
    if not okContainer or not container then return nil, "no_scriptable_systems_container" end

    local okName, systemName = pcall(function()
        return CName.new("EquipmentSystem")
    end)
    if not okName or not systemName then systemName = "EquipmentSystem" end

    local okSystem, equipmentSystem = pcall(function()
        return container:Get(systemName)
    end)
    if (not okSystem or not equipmentSystem) and systemName ~= "EquipmentSystem" then
        okSystem, equipmentSystem = pcall(function()
            return container:Get("EquipmentSystem")
        end)
    end
    if not okSystem or not equipmentSystem then return nil, "no_equipment_system" end

    local okData, playerData = pcall(function()
        return equipmentSystem:GetPlayerData(player)
    end)
    if not okData or not playerData then return nil, "no_equipment_player_data" end

    return playerData, "EquipmentSystem.GetPlayerData"
end

local function readEquipmentSlot(playerData, area, index)
    local attempts = {}

    local okOverload, overload = pcall(function()
        return playerData["GetItemInEquipSlot;gamedataEquipmentAreaInt32"]
    end)
    if okOverload and overload ~= nil then
        table.insert(attempts, {
            source = "GetItemInEquipSlot;gamedataEquipmentAreaInt32",
            call = function(areaArg)
                return overload(playerData, areaArg, index)
            end,
        })
    end

    table.insert(attempts, {
        source = "GetItemInEquipSlot",
        call = function(areaArg)
            return playerData:GetItemInEquipSlot(areaArg, index)
        end,
    })

    local errors = {}
    for _, areaArg in ipairs(equipmentAreaArgs(area)) do
        for _, attempt in ipairs(attempts) do
            local okSlot, itemID = pcall(function()
                return attempt.call(areaArg)
            end)
            if okSlot and itemID ~= nil then
                return itemID, attempt.source
            end
            table.insert(errors, attempt.source .. ":" .. tostring(itemID))
        end
    end

    return nil, table.concat(errors, "|")
end

function collectEquipmentSnapshot()
    local player = Game.GetPlayer()
    if not player then return {}, "no_player", "no_player" end

    local playerData, source = equipmentPlayerData(player)
    if not playerData then return {}, source, source end

    local rows = {}
    local diagnostics = {}

    for _, areaInfo in ipairs(EQUIPMENT_AREAS) do
        for index = 0, areaInfo.count - 1 do
            local itemID, slotSource = readEquipmentSlot(playerData, areaInfo.area, index)
            local empty = itemIDIsEmpty(itemID)
            local itemName = nil
            if not empty then
                itemName = itemIDName(itemID)
                if itemName == "" then itemName = tostring(itemID) end
            end

            table.insert(rows, {
                slot = areaInfo.area,
                slot_index = index,
                id = itemName,
                empty = empty,
                source = slotSource,
            })

            if slotSource and slotSource:find(":", 1, true) then
                table.insert(diagnostics, areaInfo.area .. "[" .. tostring(index) .. "]=" .. slotSource)
            end
        end
    end

    return rows, source, table.concat(diagnostics, ";")
end

local function equipmentSlotKey(row)
    return tostring(row.slot or "") .. "[" .. tostring(row.slot_index or 0) .. "]"
end

local function equipmentItemValue(row)
    return tostring(row and row.id or "")
end

function recordTagList(record, prefix)
    local tags = {}
    local seen = {}
    if not record or not prefix then return tags end

    local count = numberFromValue(callRecordAccessor(record, "Get" .. prefix .. "Count"))
    if count and count > 0 then
        for index = 0, math.min(count - 1, 64) do
            local value = callRecordAccessor(record, "Get" .. prefix .. "Item")
            if value == nil then
                local okItem, item = pcall(function()
                    return record["Get" .. prefix .. "Item"](record, index)
                end)
                if okItem then value = item end
            end
            local text = stringifyTweakValue(value)
            if text and text ~= "" and not seen[text] then
                seen[text] = true
                table.insert(tags, text)
            end
        end
    end

    local values = callRecordAccessor(record, prefix)
    local size = objectArraySize(values)
    if size and size > 0 then
        for index = 0, math.min(size - 1, 64) do
            local text = stringifyTweakValue(objectArrayGet(values, index))
            if text and text ~= "" and not seen[text] then
                seen[text] = true
                table.insert(tags, text)
            end
        end
    end
    return tags
end

function statusEffectRecordInfo(record)
    local info = {
        status_effect_id = recordIdText(record),
        status_effect_class = record and tostring(record) or nil,
    }
    if not record then return info end

    local typeRecord = callRecordAccessor(record, "StatusEffectType")
        or callRecordAccessor(record, "StatusEffectTypeHandle")
    info.status_effect_type = recordIdText(typeRecord) or stringifyTweakValue(typeRecord)
    info.status_effect_duration = numberFromValue(callRecordAccessor(record, "Duration"))

    local uiData = callRecordAccessor(record, "UiData") or callRecordAccessor(record, "UiDataHandle")
    info.status_effect_name = localizedRecordText(callRecordAccessor(uiData, "DisplayName"))
        or localizedRecordText(callRecordAccessor(uiData, "Description"))

    local tags = recordTagList(record, "GameplayTags")
    local debugTags = recordTagList(record, "DebugTags")
    for _, tag in ipairs(debugTags) do
        table.insert(tags, tag)
    end
    if #tags > 0 then
        info.status_effect_tags = table.concat(tags, ",")
    end
    return info
end

function quickslotStatusEffectMatches(category, info)
    if not category or not info then return false end
    local text = normalizeActionName(table.concat({
        tostring(info.status_effect_id or ""),
        tostring(info.status_effect_type or ""),
        tostring(info.status_effect_name or ""),
        tostring(info.status_effect_tags or ""),
    }, "|"))
    if text == "" then return false end

    if text:find("playercooldown", 1, true)
        or text:find("cooldown", 1, true)
        or text:find("consumable", 1, true)
        or text:find("quickslot", 1, true) then
        return true
    end

    if category == "healing_item" then
        for _, token in ipairs({"healing", "health", "firstaid", "bonesmccoy", "injector", "inhaler", "heal"}) do
            if text:find(token, 1, true) then return true end
        end
    elseif category == "grenade" then
        for _, token in ipairs({"grenade", "gadget", "frag", "flashbang", "incendiary", "emp", "biohazard", "recon"}) do
            if text:find(token, 1, true) then return true end
        end
    end
    return false
end

function appendQuickslotStatusEffectRow(row)
    local okTime, gt = pcall(gameTimeSeconds)
    if okTime then row.game_time = row.game_time or gt end
    local f = io.open("quickslot_status_effects.jsonl", "a")
    if not f then return end
    f:write(eventToJson(row))
    f:write("\n")
    f:close()
end

function confirmQuickslotUseFromStatusEffect(kind, evt)
    local info = statusEffectRecordInfo(evt and evt.staticData or nil)
    info.event = "quickslot_status_effect_" .. tostring(kind or "unknown")
    info.stack_count = evt and numberFromValue(evt.stackCount) or nil
    info.source = "PlayerPuppet.OnStatusEffect" .. tostring(kind or "")

    local now = monotonicSeconds()
    local matchedCategory = nil
    local matchedPending = nil
    for _, category in ipairs({"healing_item", "grenade"}) do
        local pending = quickslotPendingAction[category]
        if pending and pending.t and (now - pending.t) <= QUICK_SLOT_PENDING_SECONDS then
            if quickslotStatusEffectMatches(category, info) then
                matchedCategory = category
                matchedPending = pending
                break
            end
        end
    end

    if matchedPending then
        info.pending_action_name = matchedPending.action_name
        info.pending_item_id = matchedPending.item_id
        info.pending_item_kind = matchedCategory
    end

    if QUICK_SLOT_STATUS_EFFECT_DIAGNOSTICS_ENABLED and (matchedPending or kind == "applied") then
        appendQuickslotStatusEffectRow(info)
    end

    if kind ~= "applied" or not QUICK_SLOT_STATUS_EFFECT_CONFIRM_ENABLED or not matchedPending then return end
    appendQuickslotUseEvent(matchedCategory, {
        force = true,
        row = matchedPending.row,
        item_id = matchedPending.item_id,
        slot = matchedPending.slot,
        slot_index = matchedPending.slot_index,
        action_name = matchedPending.action_name,
        normalized_action = matchedPending.normalized_action,
        action_type = matchedPending.action_type,
        action_value = matchedPending.action_value,
        action_object = matchedPending.action_object,
        equipment_source = matchedPending.equipment_source,
        status_effect_id = info.status_effect_id,
        status_effect_type = info.status_effect_type,
        status_effect_name = info.status_effect_name,
        status_effect_tags = info.status_effect_tags,
        source = "PlayerPuppet.OnStatusEffectApplied.quickslot_confirmed",
    })
end

function registerQuickslotStatusEffectObservers()
    if quickslotStatusEffectObserversRegistered then return true end
    Observe('PlayerPuppet', 'OnStatusEffectApplied', function(_, evt)
        pcall(confirmQuickslotUseFromStatusEffect, "applied", evt)
    end)
    Observe('PlayerPuppet', 'OnStatusEffectRemoved', function(_, evt)
        pcall(confirmQuickslotUseFromStatusEffect, "removed", evt)
    end)
    quickslotStatusEffectObserversRegistered = true
    print("[CP2077 Bridge] quickslot status effect observers registered")
    return true
end

function appendQuickslotCooldownRow(row)
    local okTime, gt = pcall(gameTimeSeconds)
    if okTime then row.game_time = row.game_time or gt end
    local f = io.open("quickslot_cooldowns.jsonl", "a")
    if not f then return end
    f:write(eventToJson(row))
    f:write("\n")
    f:close()
end

function quickslotCooldownRequestInfo(kind, request)
    local ownerItemId = readObjectMember(request, {"ownerItemId", "OwnerItemId", "OwnerItemID", "itemID", "ItemID"})
    local ownerRecord = readObjectMember(request, {"ownerRecord", "OwnerRecord", "record", "Record"})
    local cooldownRecord = readObjectMember(request, {"cooldownRecord", "CooldownRecord"})
    local cooldownName = readObjectMember(request, {"cooldownName", "CooldownName", "name", "Name"})
    local duration = readObjectMember(request, {"duration", "Duration", "cooldownTime", "CooldownTime"})

    local ownerItemText = nil
    if ownerItemId ~= nil then
        ownerItemText = itemIDName(ownerItemId)
        if ownerItemText == "" then ownerItemText = stringifyTweakValue(ownerItemId) end
    end

    local cooldownRecordText = recordIdText(cooldownRecord)
    local cooldownType = nil
    local cooldownDuration = numberFromValue(duration)
    if cooldownRecord then
        cooldownType = recordIdText(callRecordAccessor(cooldownRecord, "Type"))
            or stringifyTweakValue(callRecordAccessor(cooldownRecord, "Type"))
        cooldownDuration = cooldownDuration or numberFromValue(callRecordAccessor(cooldownRecord, "Duration"))
    end

    return {
        event = "quickslot_cooldown_" .. tostring(kind or "unknown"),
        owner_item_id = ownerItemText,
        owner_record = stringifyTweakValue(ownerRecord),
        cooldown_record = cooldownRecordText,
        cooldown_name = stringifyTweakValue(cooldownName),
        cooldown_type = cooldownType,
        duration = cooldownDuration,
        source = "CooldownSystem." .. tostring(kind or "unknown"),
    }
end

function quickslotCooldownMatches(category, info)
    if not category or not info then return false end
    local itemId = tostring(info.owner_item_id or "")
    if itemId ~= "" and quickslotCategoryFromItemId(itemId) == category then return true end

    local text = normalizeActionName(table.concat({
        tostring(info.owner_item_id or ""),
        tostring(info.owner_record or ""),
        tostring(info.cooldown_record or ""),
        tostring(info.cooldown_name or ""),
        tostring(info.cooldown_type or ""),
    }, "|"))
    if text == "" then return false end

    if category == "grenade" then
        for _, token in ipairs({"grenade", "gadget", "combatgadget", "frag", "flashbang", "incendiary", "emp", "biohazard", "recon"}) do
            if text:find(token, 1, true) then return true end
        end
    elseif category == "healing_item" then
        for _, token in ipairs({"consumable", "healing", "health", "firstaid", "bonesmccoy", "injector", "inhaler"}) do
            if text:find(token, 1, true) then return true end
        end
    end
    return false
end

function confirmQuickslotUseFromCooldown(kind, request)
    local info = quickslotCooldownRequestInfo(kind, request)
    local now = monotonicSeconds()
    local matchedCategory = nil
    local matchedPending = nil

    for _, category in ipairs({"grenade", "healing_item"}) do
        local pending = quickslotPendingAction[category]
        if pending and pending.t and (now - pending.t) <= QUICK_SLOT_PENDING_SECONDS then
            if quickslotCooldownMatches(category, info) then
                matchedCategory = category
                matchedPending = pending
                break
            end
        end
    end

    if matchedPending then
        info.pending_action_name = matchedPending.action_name
        info.pending_item_id = matchedPending.item_id
        info.pending_item_kind = matchedCategory
    end

    if QUICK_SLOT_COOLDOWN_DIAGNOSTICS_ENABLED and (matchedPending or tostring(kind or ""):find("Register", 1, true)) then
        appendQuickslotCooldownRow(info)
    end

    if not matchedPending then return end
    appendQuickslotUseEvent(matchedCategory, {
        force = true,
        row = matchedPending.row,
        item_id = matchedPending.item_id,
        slot = matchedPending.slot,
        slot_index = matchedPending.slot_index,
        action_name = matchedPending.action_name,
        normalized_action = matchedPending.normalized_action,
        action_type = matchedPending.action_type,
        action_value = matchedPending.action_value,
        action_object = matchedPending.action_object,
        equipment_source = matchedPending.equipment_source,
        status_effect_id = info.cooldown_record,
        status_effect_type = info.cooldown_type,
        status_effect_name = info.cooldown_name,
        status_effect_tags = info.owner_record,
        source = "CooldownSystem." .. tostring(kind or "unknown") .. ".quickslot_confirmed",
    })
end

function registerQuickslotCooldownObservers()
    if quickslotCooldownObserversRegistered then return true end
    local registered = 0
    for _, methodName in ipairs({"Register", "RegisterAbility", "RegisterFromRecord"}) do
        local okObserve = pcall(function()
            ObserveAfter("gameCooldownSystem", methodName, function(arg1, arg2, arg3)
                pcall(confirmQuickslotUseFromCooldown, methodName, arg3 or arg2 or arg1)
            end)
        end)
        if okObserve then registered = registered + 1 end
    end
    quickslotCooldownObserversRegistered = registered > 0
    print("[CP2077 Bridge] quickslot cooldown observers registered: " .. tostring(registered))
    return true
end

function quickslotCategoryFromSlot(slot)
    local slotText = tostring(slot or "")
    if slotText == "Consumable" then return "healing_item" end
    if slotText == "Gadget" then return "grenade" end
    return nil
end

function quickslotChangedEventForSlot(slot)
    local category = quickslotCategoryFromSlot(slot)
    if category == "healing_item" then return "healing_item_changed", category end
    if category == "grenade" then return "grenade_changed", category end
    return nil, nil
end

function quickslotCategoryFromItemId(itemId)
    local normalized = normalizeActionName(itemId)
    if normalized == "" then return nil end

    for _, token in ipairs({
        "firstaidwhiff", "bonesmccoy", "healthbooster", "injector",
        "inhaler", "healing", "heal",
    }) do
        if normalized:find(token, 1, true) then return "healing_item" end
    end

    for _, token in ipairs({
        "grenade", "gadget", "claymore", "mine", "c4", "frag",
        "flashbang", "incendiary", "recon", "emp", "biohazard",
    }) do
        if normalized:find(token, 1, true) then return "grenade" end
    end

    return nil
end

function quickslotUseCategoryFromAction(actionName)
    local normalized = normalizeActionName(actionName)
    if normalized == "" then return nil end

    for _, token in ipairs({"cycle", "switch", "next", "previous", "prev", "select"}) do
        if normalized:find(token, 1, true) then return nil end
    end

    local healingAliases = {
        useconsumable = true,
        usehealthitem = true,
        usehealingitem = true,
        useinhaler = true,
        useinjector = true,
        usemed = true,
        usemedicine = true,
        healthitem = true,
        consumable = true,
    }
    if healingAliases[normalized] then return "healing_item" end
    if normalized:find("consumable", 1, true)
        and (normalized:find("use", 1, true) or normalized:find("quickslot", 1, true)) then
        return "healing_item"
    end
    if normalized:find("health", 1, true)
        and (normalized:find("use", 1, true) or normalized:find("item", 1, true)) then
        return "healing_item"
    end

    local grenadeAliases = {
        usecombatgadget = true,
        combatgadget = true,
        usegadget = true,
        throwgadget = true,
        throwgrenade = true,
        usegrenade = true,
        grenade = true,
        gadget = true,
    }
    if grenadeAliases[normalized] then return "grenade" end
    if normalized:find("combatgadget", 1, true) then return "grenade" end
    if normalized:find("grenade", 1, true)
        and (normalized:find("use", 1, true) or normalized:find("throw", 1, true)) then
        return "grenade"
    end
    if normalized:find("gadget", 1, true)
        and (normalized:find("use", 1, true) or normalized:find("throw", 1, true)) then
        return "grenade"
    end

    return nil
end

function findEquippedQuickslotItem(category)
    local rows, source = collectEquipmentSnapshot()
    local fallback = nil
    for _, row in ipairs(rows) do
        local rowCategory = quickslotCategoryFromSlot(row.slot)
        local itemCategory = quickslotCategoryFromItemId(row.id)
        if row.id and row.id ~= "" and not row.empty then
            if rowCategory == category then
                return row, source
            end
            if itemCategory == category and not fallback then
                fallback = row
            end
        end
    end
    return fallback, source
end

function appendQuickslotUseEvent(category, info)
    info = info or {}
    if not QUICK_SLOT_USE_EVENTS_ENABLED and not info.force then return false end

    local eventName = nil
    if category == "healing_item" then
        eventName = "healing_item_used"
    elseif category == "grenade" then
        eventName = "grenade_used"
    else
        return false
    end

    local now = monotonicSeconds()
    local pending = quickslotPendingAction[category]
    if pending and pending.t and (now - pending.t) <= QUICK_SLOT_PENDING_SECONDS then
        if info.row == nil then info.row = pending.row end
        if info.slot == nil then info.slot = pending.slot end
        if info.slot_index == nil then info.slot_index = pending.slot_index end
        if info.action_name == nil or info.action_name == "" or info.action_name == "inventory_remove" then
            info.action_name = pending.action_name
            info.normalized_action = pending.normalized_action
            info.action_type = pending.action_type
            info.action_value = pending.action_value
            info.action_object = pending.action_object
        end
        if info.equipment_source == nil then info.equipment_source = pending.equipment_source end
    end

    local itemName = info.item_name
    if (itemName == nil or itemName == "") and category == "healing_item" then
        itemName = info.status_effect_name
    end

    local itemId = info.item_id
    if (itemId == nil or itemId == "") and info.row then
        itemId = info.row.id
    end
    if itemId == nil or itemId == "" then
        itemId = "unknown"
    end

    local dedupeSeconds = QUICK_SLOT_USE_DEDUPE_SECONDS
    if category == "grenade" then
        dedupeSeconds = QUICK_SLOT_GRENADE_SUPPRESS_SECONDS
    end
    local dedupeKey = tostring(category) .. "|" .. tostring(itemId)
    local previous = quickslotUseDedupe[dedupeKey]
    if previous and (now - previous) < dedupeSeconds then return false end
    quickslotUseDedupe[dedupeKey] = now
    quickslotPendingAction[category] = nil

    local row = info.row or {}
    appendEventRows({
        {
            event = eventName,
            item_kind = category,
            item_id = itemId,
            item_name = itemName,
            qty = info.qty,
            slot = info.slot or row.slot,
            slot_index = info.slot_index or row.slot_index,
            action_name = info.action_name,
            normalized_action = info.normalized_action,
            action_type = info.action_type,
            action_value = info.action_value,
            action_object = info.action_object,
            equipment_source = info.equipment_source,
            status_effect_id = info.status_effect_id,
            status_effect_type = info.status_effect_type,
            status_effect_name = info.status_effect_name,
            status_effect_tags = info.status_effect_tags,
            source = info.source or "quickslot",
        }
    }, "quickslot-events")
    return true
end

function appendQuickslotActionEvent(action)
    if not action then return end

    local actionName = actionNameString(action)
    local actionType = actionTypeString(action)
    local actionValue = actionValueNumber(action)
    if not shouldRecordActionRequest(actionType, actionValue) then return end

    local category = quickslotUseCategoryFromAction(actionName)
    if not category then return end

    local row, equipmentSource = findEquippedQuickslotItem(category)
    local now = monotonicSeconds()
    quickslotPendingAction[category] = {
        t = now,
        row = row,
        slot = row and row.slot or nil,
        slot_index = row and row.slot_index or nil,
        item_id = row and row.id or nil,
        health_before = category == "healing_item" and readPlayerHealthValue() or nil,
        action_name = actionName,
        normalized_action = normalizeActionName(actionName),
        action_type = actionType,
        action_value = actionValue,
        action_object = tostring(action),
        equipment_source = equipmentSource,
        source = "PlayerPuppet.OnAction.quickslot",
    }

end

function pollQuickslotPendingEvents()
    local now = monotonicSeconds()
    local pending = quickslotPendingAction["healing_item"]
    if pending then
        if pending.t == nil or (now - pending.t) > QUICK_SLOT_HEAL_CONFIRM_SECONDS then
            quickslotPendingAction["healing_item"] = nil
        else
            local healthNow = readPlayerHealthValue()
            local healthBefore = tonumber(pending.health_before)
            if healthNow ~= nil and healthBefore ~= nil
                and healthNow > (healthBefore + QUICK_SLOT_HEAL_MIN_DELTA) then
                appendQuickslotUseEvent("healing_item", {
                    force = true,
                    row = pending.row,
                    item_id = pending.item_id,
                    slot = pending.slot,
                    slot_index = pending.slot_index,
                    action_name = pending.action_name,
                    normalized_action = pending.normalized_action,
                    action_type = pending.action_type,
                    action_value = pending.action_value,
                    action_object = pending.action_object,
                    equipment_source = pending.equipment_source,
                    source = "PlayerPuppet.OnAction.quickslot.health_confirmed",
                })
            end
        end
    end

    local grenadePending = quickslotPendingAction["grenade"]
    if grenadePending and grenadePending.t and (now - grenadePending.t) > QUICK_SLOT_PENDING_SECONDS then
        quickslotPendingAction["grenade"] = nil
    end
end

function pollEquipmentEvents()
    local rows, source = collectEquipmentSnapshot()
    if #rows == 0 then return end

    local nextCache = {}
    local events = {}
    local firstScan = equipmentStateCache == nil

    for _, row in ipairs(rows) do
        local key = equipmentSlotKey(row)
        local itemValue = equipmentItemValue(row)
        nextCache[key] = {
            id = itemValue,
            slot = row.slot,
            slot_index = row.slot_index,
        }

        if not firstScan then
            local previous = equipmentStateCache[key]
            local previousId = previous and previous.id or ""
            if previousId ~= itemValue then
                local changeEvent, itemKind = quickslotChangedEventForSlot(row.slot)
                table.insert(events, {
                    event = changeEvent or "equipment_changed",
                    item_kind = itemKind,
                    slot = row.slot,
                    slot_index = row.slot_index,
                    from_item_id = previousId,
                    to_item_id = itemValue,
                    source = source,
                })
            end
        end
    end

    equipmentStateCache = nextCache
    if #events > 0 then
        appendEventRows(events, "equipment-events")
    end
end

function listEquipment()
    local rows, source, diagnostics = collectEquipmentSnapshot()
    local equippedCount = 0

    local chunks = {
        '{"source":"',
        js(source),
        '","diagnostics":"',
        js(diagnostics),
        '","items":['
    }

    for i, item in ipairs(rows) do
        if i > 1 then table.insert(chunks, ",") end
        if item.id and item.id ~= "" then equippedCount = equippedCount + 1 end
        table.insert(chunks, string.format(
            '{"slot":"%s","slot_index":%d,"id":%s,"empty":%s,"source":"%s"}',
            js(item.slot),
            intLike(item.slot_index, 0),
            item.id and ('"' .. js(item.id) .. '"') or "null",
            item.empty and "true" or "false",
            js(item.source)
        ))
    end

    table.insert(chunks, "]}")
    writeFileAtomic("equipment.json", table.concat(chunks))
    print(string.format("[equipment] source=%s equipped=%d slots=%d", source, equippedCount, #rows))
    return string.format("OK:%d", equippedCount)
end

local function compactTrackedSnapshot(snapshot)
    if not snapshot or not snapshot.tracked then
        return {has_value = false}
    end

    local tracked = snapshot.tracked
    local objective = snapshot.objective
    local phase = snapshot.phase
    local quest = snapshot.quest

    return {
        has_value = true,
        tracked_hash = tracked.hash,
        tracked_title = tracked.title,
        tracked_class = tracked.class,
        tracked_state = tracked.state,
        objective_hash = objective and objective.hash or nil,
        objective_title = objective and objective.title or nil,
        objective_class = objective and objective.class or nil,
        objective_state = objective and objective.state or nil,
        phase_hash = phase and phase.hash or nil,
        phase_title = phase and phase.title or nil,
        quest_hash = quest and quest.hash or nil,
        quest_title = quest and quest.title or nil,
    }
end

local function trackedEventBase(name, current)
    return {
        event = name,
        hash = current.objective_hash or current.tracked_hash,
        title = current.objective_title or current.tracked_title,
        class = current.objective_class or current.tracked_class,
        state = current.objective_state or current.tracked_state,
        tracked_hash = current.tracked_hash,
        tracked_title = current.tracked_title,
        tracked_class = current.tracked_class,
        tracked_state = current.tracked_state,
        objective_hash = current.objective_hash,
        objective_title = current.objective_title,
        objective_class = current.objective_class,
        objective_state = current.objective_state,
        phase_hash = current.phase_hash,
        phase_title = current.phase_title,
        quest_hash = current.quest_hash,
        quest_title = current.quest_title,
    }
end

local function objectiveStateEvent(cached, state)
    return {
        event = "objective_state_changed",
        hash = cached.objective_hash,
        title = cached.objective_title,
        class = cached.objective_class,
        state = state,
        from = cached.objective_state,
        to = state,
        tracked_hash = cached.tracked_hash,
        tracked_title = cached.tracked_title,
        tracked_class = cached.tracked_class,
        tracked_state = cached.tracked_state,
        objective_hash = cached.objective_hash,
        objective_title = cached.objective_title,
        objective_class = cached.objective_class,
        objective_state = state,
        phase_hash = cached.phase_hash,
        phase_title = cached.phase_title,
        quest_hash = cached.quest_hash,
        quest_title = cached.quest_title,
    }
end

local function refreshWatchedObjectiveEvents()
    local jm = Game.GetJournalManager()
    if not jm then return {} end

    local events = {}
    for key, cached in pairs(objectiveStateWatch) do
        local ok, node = pcall(function() return jm:GetEntry(cached.objective_hash) end)
        if ok and node then
            local info = entryInfo(jm, node)
            if cached.objective_state ~= nil and info.state ~= cached.objective_state then
                table.insert(events, objectiveStateEvent(cached, info.state))
            end
            cached.objective_state = info.state
            cached.objective_title = info.title
            cached.objective_class = info.class
            if info.state == 3 or info.state == 4 then
                cached.terminal_seen = (cached.terminal_seen or 0) + 1
                if cached.terminal_seen > 20 then
                    objectiveStateWatch[key] = nil
                end
            else
                cached.terminal_seen = 0
            end
            cached.polls_left = (cached.polls_left or OBJECTIVE_WATCH_POLLS) - 1
            if cached.polls_left <= 0 then
                objectiveStateWatch[key] = nil
            end
        end
    end
    return events
end

local function rememberCurrentObjective(current)
    if not current or not current.has_value or not current.objective_hash then return end
    objectiveStateWatch[tostring(current.objective_hash)] = {
        objective_hash = current.objective_hash,
        objective_title = current.objective_title,
        objective_class = current.objective_class,
        objective_state = current.objective_state,
        phase_hash = current.phase_hash,
        phase_title = current.phase_title,
        quest_hash = current.quest_hash,
        quest_title = current.quest_title,
        tracked_hash = current.tracked_hash,
        tracked_title = current.tracked_title,
        tracked_class = current.tracked_class,
        tracked_state = current.tracked_state,
        terminal_seen = 0,
        polls_left = OBJECTIVE_WATCH_POLLS,
    }
end

-- LIST_TRACKED_OBJECTIVE 命令 / 写出当前追踪 objective 快照
function listTrackedObjective()
    local snapshot = collectTrackedObjective()
    writeFileAtomic("tracked_objective.json", trackedObjectiveJson(snapshot))
    if snapshot and snapshot.tracked then
        print(string.format(
            "[tracked-objective] hash=%s state=%d title=%s",
            tostring(snapshot.tracked.hash),
            snapshot.tracked.state,
            snapshot.tracked.title
        ))
        return "OK:1"
    end
    return "OK:0"
end

-- 高频 objective 事件流：只比较当前追踪目标，不做完整 subtree diff。
function pollTrackedObjectiveEvents()
    local current = compactTrackedSnapshot(collectTrackedObjective())

    if trackedObjectiveCache == nil then
        trackedObjectiveCache = current
        rememberCurrentObjective(current)
        return
    end

    local previous = trackedObjectiveCache
    trackedObjectiveCache = current

    local events = refreshWatchedObjectiveEvents()
    if not current.has_value then
        if previous.has_value then
            table.insert(events, {
                event = "tracked_objective_cleared",
                from_hash = previous.tracked_hash,
                from_title = previous.tracked_title,
                from_class = previous.tracked_class,
            })
        end
    elseif not previous.has_value or previous.tracked_hash ~= current.tracked_hash then
        local event = trackedEventBase("tracked_objective_changed", current)
        event.from_hash = previous.tracked_hash
        event.from_title = previous.tracked_title
        event.from_class = previous.tracked_class
        event.to_hash = current.tracked_hash
        event.to_title = current.tracked_title
        event.to_class = current.tracked_class
        table.insert(events, event)
    elseif not current.objective_hash and previous.tracked_state ~= current.tracked_state then
        local event = trackedEventBase("tracked_objective_state_changed", current)
        event.from = previous.tracked_state
        event.to = current.tracked_state
        table.insert(events, event)
    end

    rememberCurrentObjective(current)
    appendEventRows(events, "objective-events")
end


-- 诊断：列出 root 下所有 PrimaryFolderEntry，再向下挖一层看第一个子节点标题
function dumpJournalRoots()
    local jm = Game.GetJournalManager()
    if not jm then return "ERROR:no_jm" end
    local root = findJournalRoot(jm)
    if not root then return "ERROR:no_root" end

    local stateAny = gameJournalRequestStateFilter.new()
    stateAny.inactive, stateAny.active, stateAny.succeeded, stateAny.failed =
        true, true, true, true

    -- 试多种方法拿一个 entry 的标题
    local function tryTitle(node)
        local r
        local ok = pcall(function() r = node:GetTitle(jm) end)
        if ok and r and r ~= "" then return localize(tostring(r)), tostring(r) end
        ok = pcall(function() r = node:GetTitle() end)
        if ok and r and r ~= "" then return localize(tostring(r)), tostring(r) end
        ok = pcall(function() r = node.title end)
        if ok and r and r ~= "" then return localize(tostring(r)), tostring(r) end
        return "", ""
    end

    local _, primaries = pcall(function() return jm:GetChildren(root, stateAny) end)
    primaries = primaries or {}

    local function js(s) return tostring(s or ""):gsub('\\','\\\\'):gsub('"','\\"'):gsub('\n','\\n') end
    local rows = {}
    for idx, p in ipairs(primaries) do
        local cls = classOf(p)
        local _, kids = pcall(function() return jm:GetChildren(p, stateAny) end)
        kids = kids or {}

        -- 抓前 3 个 child 的标题作为分类标识
        local samples = {}
        for i = 1, math.min(3, #kids) do
            local k = kids[i]
            local kCls = classOf(k)
            local title, raw = tryTitle(k)
            local kKidCount = 0
            local _, kk = pcall(function() return jm:GetChildren(k, stateAny) end)
            if kk then kKidCount = #kk end
            table.insert(samples, {cls = kCls, title = title, title_raw = raw, kids = kKidCount})
        end

        local entry = {
            primary_idx = idx,
            class = cls,
            hash = jm:GetEntryHash(p),
            state = enumInt(jm:GetEntryState(p)),
            kid_count = #kids,
            samples = samples,
        }
        table.insert(rows, entry)

        print(string.format("[primary#%d] cls=%s state=%d kids=%d",
            idx, cls, entry.state, #kids))
        for _, s in ipairs(samples) do
            print(string.format("    sample: cls=%-30s kids=%-3d  %s (raw=%s)",
                s.cls, s.kids, s.title, s.title_raw))
        end
    end

    local f = io.open("journal_roots.json", "w")
    if f then
        f:write('[')
        for i, r in ipairs(rows) do
            if i > 1 then f:write(',') end
            f:write(string.format(
                '{"primary_idx":%d,"class":"%s","hash":%d,"state":%d,"kid_count":%d,"samples":[',
                r.primary_idx, js(r.class), r.hash, r.state, r.kid_count))
            for j, s in ipairs(r.samples) do
                if j > 1 then f:write(',') end
                f:write(string.format(
                    '{"class":"%s","kids":%d,"title":"%s","title_raw":"%s"}',
                    js(s.cls), s.kids, js(s.title), js(s.title_raw)))
            end
            f:write(']}')
        end
        f:write(']')
        f:close()
    end
    return string.format("OK:%d", #rows)
end

-- LIST_QUESTS 命令 / 控制台调用入口
function listActiveQuests()
    local quests = collectQuests({ onlyActive = true })
    local jm = Game.GetJournalManager()
    local trackedHash = nil
    if jm then
        local t = jm:GetTrackedEntry()
        if t then trackedHash = jm:GetEntryHash(t) end
    end

    local chunks = {'{"tracked_hash":' .. tostring(trackedHash or "null") .. ',"active":['}
    for i, q in ipairs(quests) do
        if i > 1 then table.insert(chunks, ',') end
        table.insert(chunks, string.format(
            '{"hash":%d,"state":%d,"type":%d,"title":"%s","title_raw":"%s"}',
            q.hash, q.state, q.qtype, js(q.title), js(q.title_raw)))
    end
    table.insert(chunks, ']}')
    writeFileAtomic("quests.json", table.concat(chunks))

    print(string.format("[quests] active=%d", #quests))
    for _, q in ipairs(quests) do
        print(string.format("  hash=%d type=%d  %s", q.hash, q.qtype, q.title))
    end
    return string.format("OK:%d", #quests)
end

local function writeJournalEntriesSnapshot(filename, label, entries)
    local jm = Game.GetJournalManager()
    local trackedHash = nil
    if jm then
        local t = jm:GetTrackedEntry()
        if t then trackedHash = entryHash(jm, t) end
    end

    local chunks = {'{"tracked_hash":' .. tostring(trackedHash or "null") .. ',"entries":['}
    for i, e in ipairs(entries) do
        if i > 1 then table.insert(chunks, ',') end
        table.insert(chunks, string.format(
            '{"hash":%d,"class":"%s","state":%d,"title":"%s","title_raw":"%s",'
            .. '"description":"%s","description_raw":"%s",'
            .. '"depth":%d,"parent_hash":%s,"parent_class":%s,'
            .. '"quest_type":%s,"quest_hash":%s,"quest_title":"%s",'
            .. '"phase_hash":%s,"phase_title":"%s",'
            .. '"tracked":%d,"child_count":%d}',
            e.hash, js(e.class), e.state, js(e.title), js(e.title_raw),
            js(e.description), js(e.description_raw),
            e.depth,
            e.parent_hash and tostring(e.parent_hash) or "null",
            e.parent_class and ('"' .. js(e.parent_class) .. '"') or "null",
            jsonNumberOrNull(e.quest_type),
            e.quest_hash and tostring(e.quest_hash) or "null",
            js(e.quest_title),
            e.phase_hash and tostring(e.phase_hash) or "null",
            js(e.phase_title),
            e.tracked, e.child_count
        ))
    end
    table.insert(chunks, ']}')
    writeFileAtomic(filename, table.concat(chunks))

    print(string.format("[%s] entries=%d", label, #entries))
    for _, e in ipairs(entries) do
        print(string.format("  %-28s state=%d tracked=%d hash=%d title=%s",
            e.class, e.state, e.tracked, e.hash, e.title))
    end
    return string.format("OK:%d", #entries)
end

-- LIST_JOURNAL 命令 / 写出 active quest 的 phase/objective snapshot
function listJournalEntries()
    local entries = collectJournalEntries({ onlyActiveQuest = true })
    return writeJournalEntriesSnapshot("journal.json", "journal", entries)
end

-- LIST_JOURNAL_ALL 命令 / 写出完整 quest/phase/objective snapshot
function listAllJournalEntries()
    local entries = collectJournalEntries({ onlyActiveQuest = false })
    return writeJournalEntriesSnapshot("journal_all.json", "journal-all", entries)
end

-- 周期扫描：diff 上一帧的 hash->state 表，发现状态变化就追加到 events.jsonl
-- 对应 onUpdate 里 1.5s 一次的 questTimer
function pollQuestEvents()
    local quests = collectQuests({ onlyActive = false })
    if #quests == 0 then return end   -- handle 失效 / 无任务，下次再试

    local newCache = {}
    local events = {}
    local firstScan = next(questStateCache) == nil

    for _, q in ipairs(quests) do
        newCache[q.hash] = q.state
        local prev = questStateCache[q.hash]
        if prev ~= nil and prev ~= q.state then
            local evt
            if q.state == 3 then evt = "quest_succeeded"
            elseif q.state == 4 then evt = "quest_failed"
            elseif q.state == 2 then evt = "quest_started"
            else evt = "quest_state_changed"
            end
            table.insert(events, {
                event = evt, hash = q.hash, title = q.title,
                qtype = q.qtype, from = prev, to = q.state,
            })
        end
    end
    questStateCache = newCache
    if firstScan then return end   -- 第一次只填 cache，不发事件

    if #events > 0 then
        local function js(s)
            return tostring(s or ""):gsub('\\','\\\\'):gsub('"','\\"'):gsub('\n','\\n')
        end
        local gameTime = Game.GetTimeSystem():GetGameTime()
        local gt = gameTime:Hours() * 3600 + gameTime:Minutes() * 60 + gameTime:Seconds()
        local f = io.open("events.jsonl", "a")
        if f then
            for _, e in ipairs(events) do
                f:write(string.format(
                    '{"event":"%s","hash":%d,"title":"%s","type":%d,"from":%d,"to":%d,"game_time":%d}\n',
                    e.event, e.hash, js(e.title), e.qtype, e.from, e.to, gt))
            end
            f:close()
            print(string.format("[quest-events] %d events written", #events))
            for _, e in ipairs(events) do
                print(string.format("  %s: %s (%d->%d)", e.event, e.title, e.from, e.to))
            end
        end
    end
end

-- ======================
-- 工具函数
-- ======================

function split(str, sep)
    local result = {}
    for part in str:gmatch("[^" .. sep .. "]+") do
        table.insert(result, part)
    end
    return result
end
