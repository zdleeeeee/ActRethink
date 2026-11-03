-- perk_dump / init.lua  (CET mod) —— 详细版
-- 导出 gamedataNewPerkType 专长，按树分组到 perk_zh.json（mod 目录）。
-- 每条值为对象：{ name, tier, description }（空字段省略）。
--
-- 接口（Dump 反射验证）：
--   rec:EnumName()      枚举名（CName）         rec:Loc_name_key()  名字 loc key（String）
--   rec:Loc_desc_key()  描述 loc key（String）  rec:Tier()          层级记录
--   GetLocalizedTextByKey / GetLocalizedText 解析当前语言文本
-- 用法：游戏切【简体中文】-> CET「Reload all mods」自动导出。

local OUT = "perk_zh.json"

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

local function strip_markup(s)        -- 去掉 <Rich .../> </> 等游戏富文本标签，保留文字
    return (tostring(s):gsub("<[^>]*>", ""))
end
local function localize(key)
    if key == nil or key == "" then return "" end
    local zh = ""
    pcall(function() zh = GetLocalizedTextByKey(key) end)
    if zh == nil or zh == "" then pcall(function() zh = GetLocalizedText(tostring(key)) end) end
    return strip_markup(zh or "")
end

-- 单行 JSON 对象，空值字段省略；fields = { {key, val}, ... }
local function inline_obj(fields)
    local parts = {}
    for _, kv in ipairs(fields) do
        if kv[2] ~= nil and kv[2] ~= "" then
            parts[#parts + 1] = string.format('"%s": "%s"', kv[1], json_escape(kv[2]))
        end
    end
    return "{ " .. table.concat(parts, ", ") .. " }"
end

local TREES = {
    { "Body",         "body",         "肉体" },
    { "Reflexes",     "reflexes",     "反应" },
    { "Tech",         "tech",         "技术能力" },
    { "Cool",         "cool",         "镇定" },
    { "Intelligence", "intelligence", "智力" },
    { "Espionage",    "espionage",    "遗物" },
}

local function dumpPerksZh()
    local recs = TweakDB:GetRecords("gamedataNewPerk_Record")
    if not recs or #recs == 0 then print("[perk_dump] X 没拿到 gamedataNewPerk_Record"); return end

    local out, n, miss = {}, 0, 0   -- out[枚举名] = {name, tier, desc}
    for _, rec in ipairs(recs) do
        local enum = ""; pcall(function() enum = cname_str(rec:EnumName()) end)
        local nkey; pcall(function() nkey = rec:Loc_name_key() end)
        local name = localize(nkey)
        if enum ~= "" and enum ~= "None" and name ~= "" then
            local dkey; pcall(function() dkey = rec:Loc_desc_key() end)
            local desc = localize(dkey)
            local tier = ""; pcall(function() tier = last_seg(id_comment(rec:Tier())):gsub("NewPerkTier", "") end)
            out[enum] = { name = name, tier = tier, desc = desc }
            n = n + 1
        else
            miss = miss + 1
        end
    end

    local groups = {}
    for _, t in ipairs(TREES) do
        local prefix, gkey, gzh = t[1], t[2], t[3]
        local keys = {}
        for k in pairs(out) do if k:match("^" .. prefix .. "_") then keys[#keys + 1] = k end end
        if #keys > 0 then
            table.sort(keys)
            local items = {}
            for _, k in ipairs(keys) do
                local e = out[k]
                items[#items + 1] = string.format('            "%s": %s', json_escape(k),
                    inline_obj({ { "name", e.name }, { "tier", e.tier }, { "description", e.desc } }))
            end
            groups[#groups + 1] = string.format(
                '    "%s": {\n        "name": "%s",\n        "items": {\n%s\n        }\n    }',
                gkey, json_escape(gzh), table.concat(items, ",\n"))
        end
    end

    local f = io.open(OUT, "w")
    if not f then print("[perk_dump] X 写不了 " .. OUT); return end
    f:write("{\n" .. table.concat(groups, ",\n") .. "\n}\n")
    f:close()
    print(string.format("[perk_dump] OK 导出 %d 条（%d 跳过）分 %d 组 -> mods/perk_dump/%s", n, miss, #groups, OUT))
end

registerForEvent("onInit", function()
    print("[perk_dump] 详细版加载，开始导出（确保已切简体中文）...")
    local ok, err = pcall(dumpPerksZh)
    if not ok then print("[perk_dump] X 出错: " .. tostring(err)) end
end)
registerHotkey("dump_perks_zh", "Dump Perks ZH", function()
    local ok, err = pcall(dumpPerksZh)
    if not ok then print("[perk_dump] X 出错: " .. tostring(err)) end
end)
return {}
