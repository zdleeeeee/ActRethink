-- cyberware_dump / init.lua  (CET mod) —— 详细版
-- 导出义体，按义体区域分组到 cyberware_zh.json（mod 目录）。
-- 每条值为对象：{ name, quality, quality_raw, tier, description }（空字段省略）。
--
-- 接口（Dump 反射 + 诊断验证）：
--   筛选 rec:ItemType()==ItemType.Cyberware
--   名字 rec:DisplayName()(CName)->解析；回退 LocalizedName/FriendlyName
--   描述 rec:LocalizedDescription()(CName)->解析
--   品质 rec:Quality() 记录末段；区域 rec:EquipArea() 末段；强化等级从 id 解析
-- 用法：游戏切【简体中文】-> CET「Reload all mods」自动导出。

local OUT = "cyberware_zh.json"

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

local function inline_obj(fields)
    local parts = {}
    for _, kv in ipairs(fields) do
        if kv[2] ~= nil and kv[2] ~= "" then
            parts[#parts + 1] = string.format('"%s": "%s"', kv[1], json_escape(kv[2]))
        end
    end
    return "{ " .. table.concat(parts, ", ") .. " }"
end

local function strip_markup(s)        -- 去掉 <Rich .../> </> 等游戏富文本标签，保留文字
    return (tostring(s):gsub("<[^>]*>", ""))
end
-- CName loc key -> 当前语言文本（多重回退）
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
    pcall(function() zh = rec:LocalizedName() end); if zh and zh ~= "" then return zh end
    local dn; pcall(function() dn = rec:DisplayName() end)
    zh = resolve_cname(dn); if zh ~= "" then return zh end
    pcall(function() zh = rec:FriendlyName() end)
    return zh or ""
end

local QMAP = {
    Common = "普通", Uncommon = "罕见", Rare = "稀有",
    Epic = "史诗", Legendary = "传说", Iconic = "传奇",
}

local AREAS = {
    { "FrontalCortexCW",        "frontal_cortex",   "额叶皮层" },
    { "EyesCW",                 "eyes",             "眼部" },
    { "SystemReplacementCW",    "operating_system", "操作系统" },
    { "CardiovascularSystemCW", "cardiovascular",   "循环系统" },
    { "ImmuneSystemCW",         "immune",           "免疫系统" },
    { "NervousSystemCW",        "nervous",          "神经系统" },
    { "IntegumentarySystemCW",  "integumentary",    "皮下系统" },
    { "MusculoskeletalSystemCW","musculoskeletal",  "肌骨系统" },
    { "HandsCW",                "hands",            "手部" },
    { "ArmsCW",                 "arms",             "手臂" },
    { "LegsCW",                 "legs",             "腿部" },
    { "RightArm",               "right_arm",        "手臂义肢" },
    { "SilverhandArm",          "silverhand_arm",   "银手义肢" },
    { "PersonalLink",           "personal_link",    "个人链接" },
    { "Splinter",               "splinter",         "裂片" },
}
local NO_AREA = { "other", "其他" }

local function tier_of(id)
    if id:match("PlusPlus") then return "++" end
    if id:match("Plus") then return "+" end
    return ""
end

local function dumpCyberwareZh()
    local recs = TweakDB:GetRecords("gamedataItem_Record")
    if not recs or #recs == 0 then print("[cw_dump] X 没拿到 gamedataItem_Record"); return end

    local by_area, total, noname = {}, 0, 0
    for _, rec in ipairs(recs) do
        local dep = false; pcall(function() dep = rec:Deprecated() end)
        local itype = ""; pcall(function() itype = id_comment(rec:ItemType()) end)
        if not dep and itype == "ItemType.Cyberware" then
            local id = id_comment(rec)
            local name = item_name(rec)
            if name ~= "" and id ~= "" then
                local area; pcall(function() area = rec:EquipArea() end)
                local aname = area and last_seg(id_comment(area)) or "__none__"
                local qraw = ""; pcall(function() qraw = last_seg(id_comment(rec:Quality())) end)
                qraw = qraw:gsub("PlusPlus$", ""):gsub("Plus$", "")   -- 剥掉强化后缀，tier 已单独记
                local desc = ""; pcall(function() desc = resolve_cname(rec:LocalizedDescription()) end)
                by_area[aname] = by_area[aname] or {}
                table.insert(by_area[aname], {
                    id = id, name = name,
                    quality = QMAP[qraw] or qraw, quality_raw = qraw,
                    tier = tier_of(id), desc = desc,
                })
                total = total + 1
            else
                noname = noname + 1
            end
        end
    end

    local function group_json(gkey, gzh, list)
        table.sort(list, function(a, b) return a.id < b.id end)
        local items = {}
        for _, e in ipairs(list) do
            items[#items + 1] = string.format('            "%s": %s', json_escape(e.id),
                inline_obj({ { "name", e.name }, { "quality", e.quality },
                    { "quality_raw", e.quality_raw }, { "tier", e.tier }, { "description", e.desc } }))
        end
        return string.format('    "%s": {\n        "name": "%s",\n        "items": {\n%s\n        }\n    }',
            gkey, json_escape(gzh), table.concat(items, ",\n"))
    end

    local known, groups = {}, {}
    for _, a in ipairs(AREAS) do known[a[1]] = true end
    for _, a in ipairs(AREAS) do
        local list = by_area[a[1]]
        if list and #list > 0 then groups[#groups + 1] = group_json(a[2], a[3], list) end
    end
    local extras = {}
    for an in pairs(by_area) do if not known[an] and an ~= "__none__" then extras[#extras + 1] = an end end
    table.sort(extras)
    for _, an in ipairs(extras) do groups[#groups + 1] = group_json(an:lower(), an, by_area[an]) end
    if by_area["__none__"] then groups[#groups + 1] = group_json(NO_AREA[1], NO_AREA[2], by_area["__none__"]) end

    local f = io.open(OUT, "w")
    if not f then print("[cw_dump] X 写不了 " .. OUT); return end
    f:write("{\n" .. table.concat(groups, ",\n") .. "\n}\n")
    f:close()
    print(string.format("[cw_dump] OK 导出 %d 件（%d 无名跳过）分 %d 组 -> mods/cyberware_dump/%s%s",
        total, noname, #groups, OUT, (#extras > 0 and ("  未知区域: " .. table.concat(extras, ",")) or "")))
end

registerForEvent("onInit", function()
    print("[cw_dump] 详细版加载，开始导出（确保已切简体中文）...")
    local ok, err = pcall(dumpCyberwareZh)
    if not ok then print("[cw_dump] X 出错: " .. tostring(err)) end
end)
registerHotkey("dump_cyberware_zh", "Dump Cyberware ZH", function()
    local ok, err = pcall(dumpCyberwareZh)
    if not ok then print("[cw_dump] X 出错: " .. tostring(err)) end
end)
return {}
