-- Resolve names using the engine's asynchronous save list, never file dates.
local M = {}
local saves
local generation = 0
local enteredWorld = false
local menuReady = false

function M.init()
    Observe('QuestTrackerGameController', 'OnInitialize', function() enteredWorld = true end)
    Observe('QuestTrackerGameController', 'OnUninitialize', function() enteredWorld = false end)
    Observe('SingleplayerMenuGameController', 'OnInitialize', function() menuReady = true end)
    Observe('SingleplayerMenuGameController', 'OnUninitialize', function() menuReady = false end)
    local function collect(self, names)
        saves = {}
        for i, name in ipairs(names) do
            saves[#saves + 1] = {index = i - 1, name = name}
        end
    end
    Observe('SingleplayerMenuGameController', 'OnSavesForLoadReady', collect)
    Observe('LoadGameMenuGameController', 'OnSavesForLoadReady', collect)
end

function M.command(cmd)
    local handler = Game.GetSystemRequestsHandler()
    if cmd == 'SAVE_LIST_REQUEST' then
        generation = generation + 1
        saves = nil
        handler:RequestSavesForLoad()
        return 'OK:' .. tostring(generation)
    elseif cmd == 'SAVE_LIST_GET' then
        return json.encode({generation = generation, ready = saves ~= nil, saves = saves or {}})
    elseif cmd:sub(1, 10) == 'SAVE_LOAD,' then
        local token, name = cmd:match('^SAVE_LOAD,(%d+),(.+)$')
        if not token or tonumber(token) ~= generation or not saves then
            return 'ERROR:stale_save_list'
        end
        for _, entry in ipairs(saves) do
            if entry.name == name then
                enteredWorld = false
                handler:LoadSavedGame(entry.index)
                return 'OK:requested:' .. tostring(entry.index)
            end
        end
        return 'ERROR:save_not_found:' .. name
    elseif cmd == 'SAVE_LOAD_STATE' then
        local player = Game.GetPlayer()
        local pregame = handler:IsPreGame()
        local ready = enteredWorld and not pregame and player ~= nil
        local result = {ready = ready, pregame = pregame, menuReady = menuReady}
        if ready then
            local pos = player:GetWorldPosition()
            result.x, result.y, result.z = pos.x, pos.y, pos.z
        end
        return json.encode(result)
    end
end

return M
