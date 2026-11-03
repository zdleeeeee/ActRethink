-- item_dump / init.lua  (CET mod) —— 全量版
-- 导出【所有】物品详细信息，按分类分组到 items_zh.json（mod 目录）。能拿多少拿多少。
-- 每条值：{ name, type, slot, quality, quality_raw, tier, description }（空字段省略）
-- 用法：游戏切【简体中文】-> CET「Reload all mods」自动导出。

local OUT = "items_zh.json"

local function json_escape(s)
    s = tostring(s)
    return (s:gsub("\\", "\\\\"):gsub('"', '\\"'):gsub("\n", "\\n"):gsub("\r", ""))
end
local function cname_str(cn)
    if cn == nil then return "" end
    local ok, v = pcall(function() return cn.value end)
    if ok and v ~= nil and v ~= "" then return tostring(v) end
    return (tostring(cn):match("%-%-%[%[%s*(.-)%s*%-%-%]%]")) or ""
end
local function id_comment(rec)
    local s = ""; pcall(function() s = tostring(rec:GetID()) end)
    return s:match("%-%-%[%[%s*(.-)%s*%-%-%]%]") or s
end
local function last_seg(s) return (s:match("([^%.]+)$")) or s end
local function strip_markup(s) return (tostring(s):gsub("<[^>]*>", "")) end

local function resolve_cname(cn)
    if cn == nil then return "" end
    local zh = ""
    pcall(function() zh = GetLocalizedTextByKey(cn) end); if zh and zh ~= "" then return strip_markup(zh) end
    local s = cname_str(cn)
    pcall(function() zh = GetLocalizedTextByKey(s) end);  if zh and zh ~= "" then return strip_markup(zh) end
    pcall(function() zh = GetLocalizedText(s) end)
    return strip_markup(zh or "")
end
local function item_name(rec)
    local zh = ""
    pcall(function() zh = rec:LocalizedName() end); if zh and zh ~= "" then return strip_markup(zh) end
    local dn; pcall(function() dn = rec:DisplayName() end)
    zh = resolve_cname(dn); if zh ~= "" then return zh end
    pcall(function() zh = rec:FriendlyName() end)
    return strip_markup(zh or "")
end
local function inline_obj(fields)
    local parts = {}
    for _, kv in ipairs(fields) do
        if kv[2] ~= nil and kv[2] ~= "" then
            parts[#parts + 1] = string.format('"%s": "%s"', kv[1], json_escape(kv[2]))
        end
    end
    return "{ " .. table.concat(parts, ", ") .. " }"
end

local QMAP = { Common = "普通", Uncommon = "罕见", Rare = "稀有", Epic = "史诗", Legendary = "传说", Iconic = "传奇" }
local function tier_of(id)
    if id:match("PlusPlus") then return "++" end
    if id:match("Plus") then return "+" end
    return ""
end

-- 全部分类，按此顺序输出
local CATS = {
    { "ranged_weapons",    "远程武器" },
    { "melee_weapons",     "近战武器" },
    { "cyberware_weapons", "义体武器" },
    { "cyberware",         "义体" },
    { "grenades",          "手雷" },
    { "clothing",          "服装" },
    { "consumables",       "消耗品" },
    { "attachments_mods",  "配件和插件" },
    { "quickhacks",        "黑客程序" },
    { "crafting",          "制作材料" },
    { "keycard",           "门禁卡" },
    { "jewellery",         "首饰" },
    { "money",             "金钱" },
    { "readable",          "可读物" },
    { "junk",              "杂物" },
    { "other",             "其他" },
}
local CAT_ZH = {}; for _, c in ipairs(CATS) do CAT_ZH[c[1]] = c[2] end

local function weapon_cat(t)
    if t:match("^Cyb_") then return "cyberware_weapons" end
    if t:match("Katana") or t:match("Knife") or t:match("Sword") or t:match("Hammer")
        or t:match("Club") or t:match("Machete") or t:match("Fist") or t:match("Blade")
        or t:match("Blunt") or t:match("Axe") or t:match("Chainsword") or t:match("Bat")
        or t:match("Melee") then return "melee_weapons" end
    return "ranged_weapons"
end
local function item_cat(t)
    if t == "Cyberware" or t:match("^Cyb_") or t == "CyberwareStatsShard" then return "cyberware" end
    if t == "Prt_Program" then return "quickhacks" end
    if t:match("^Prt_") then return "attachments_mods" end
    if t:match("^Con_") then return "consumables" end
    if t == "Gen_CraftingMaterial" then return "crafting" end
    if t == "Gen_Junk" or t == "Gen_Misc" then return "junk" end
    if t == "Gen_Readable" then return "readable" end
    if t == "Gen_Keycard" then return "keycard" end
    if t == "Gen_Jewellery" then return "jewellery" end
    if t == "Gen_MoneyShard" then return "money" end
    return "other"
end

local function nz(s) if s == nil or s == "None" then return "" end return s end  -- "None" 视为空

local function make_entry(rec)
    local id = id_comment(rec)
    local name = nz(item_name(rec))
    if name == "" or id == "" then return nil end   -- 没真实名字的模板直接丢弃
    local itype = ""; pcall(function() itype = last_seg(id_comment(rec:ItemType())) end)
    local slot = ""; pcall(function() local a = rec:EquipArea(); if a then slot = last_seg(id_comment(a)) end end)
    local qraw = ""; pcall(function() qraw = last_seg(id_comment(rec:Quality())) end)
    qraw = qraw:gsub("PlusPlus$", ""):gsub("Plus$", "")
    local desc = ""; pcall(function() desc = nz(resolve_cname(rec:LocalizedDescription())) end)
    return { id = id, name = name, type = itype, slot = slot,
        quality = QMAP[qraw] or qraw, quality_raw = qraw, tier = tier_of(id), desc = desc }
end

local function dumpItemsZh()
    local by_cat, total = {}, 0
    local function add(cat, e) by_cat[cat] = by_cat[cat] or {}; table.insert(by_cat[cat], e); total = total + 1 end

    local function sweep(rectype, classify)
        for _, rec in ipairs(TweakDB:GetRecords(rectype) or {}) do
            local dep = false; pcall(function() dep = rec:Deprecated() end)
            if not dep then
                local e = make_entry(rec)
                if e then add(classify(e.type), e) end
            end
        end
    end

    sweep("gamedataWeaponItem_Record",     weapon_cat)
    sweep("gamedataClothing_Record",       function() return "clothing" end)
    sweep("gamedataConsumableItem_Record", function() return "consumables" end)
    sweep("gamedataGadget_Record",         function() return "grenades" end)
    sweep("gamedataItem_Record",           item_cat)

    local function group_json(gkey, gzh, list)
        table.sort(list, function(a, b) return a.id < b.id end)
        local items = {}
        for _, e in ipairs(list) do
            items[#items + 1] = string.format('            "%s": %s', json_escape(e.id),
                inline_obj({ { "name", e.name }, { "type", e.type }, { "slot", e.slot },
                    { "quality", e.quality }, { "quality_raw", e.quality_raw },
                    { "tier", e.tier }, { "description", e.desc } }))
        end
        return string.format('    "%s": {\n        "name": "%s",\n        "items": {\n%s\n        }\n    }',
            gkey, json_escape(gzh), table.concat(items, ",\n"))
    end

    local groups, summary = {}, {}
    for _, c in ipairs(CATS) do
        local list = by_cat[c[1]]
        if list and #list > 0 then
            groups[#groups + 1] = group_json(c[1], c[2], list)
            summary[#summary + 1] = c[2] .. "=" .. #list
        end
    end

    local f = io.open(OUT, "w")
    if not f then print("[item_dump] X 写不了 " .. OUT); return end
    f:write("{\n" .. table.concat(groups, ",\n") .. "\n}\n")
    f:close()
    print(string.format("[item_dump] OK 导出 %d 件 -> mods/item_dump/%s\n  [%s]",
        total, OUT, table.concat(summary, " ")))
end

registerForEvent("onInit", function()
    print("[item_dump] 全量版加载，开始导出（确保已切简体中文）...")
    local ok, err = pcall(dumpItemsZh)
    if not ok then print("[item_dump] X 出错: " .. tostring(err)) end
end)
registerHotkey("dump_items_zh", "Dump Items ZH", function()
    local ok, err = pcall(dumpItemsZh)
    if not ok then print("[item_dump] X 出错: " .. tostring(err)) end
end)
return {}
