import json
from pathlib import Path


ASSETS_DIR = Path(__file__).parent / "assets"

ATTRIBUTE_ZH = {
    "Strength": "肉体",
    "Body": "肉体",
    "Reflexes": "反应",
    "TechnicalAbility": "技术能力",
    "Tech": "技术能力",
    "Cool": "镇定",
    "Intelligence": "智力",
    "Espionage": "遗物",
}


def load_detail_zh(filename):
    """Load a grouped zh asset map and flatten it to {id: detail}."""
    path = ASSETS_DIR / filename
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}

    flat = {}
    for group_key, group in data.items():
        if not isinstance(group, dict):
            continue
        category = group.get("name")
        for item_id, detail in group.get("items", {}).items():
            entry = dict(detail) if isinstance(detail, dict) else {"name": detail}
            entry["category"] = category
            entry["category_key"] = group_key
            flat[item_id] = entry
    return flat


ITEMS_DETAIL = load_detail_zh("items_zh.json")
CYBERWARE_DETAIL = load_detail_zh("cyberware_zh.json")
PERK_DETAIL = load_detail_zh("perk_zh.json")


def detail_copy(detail):
    return dict(detail) if isinstance(detail, dict) else None


def resolve_item(item_id, prefer_cyberware=False):
    if not item_id:
        return None
    tables = (CYBERWARE_DETAIL, ITEMS_DETAIL) if prefer_cyberware else (ITEMS_DETAIL, CYBERWARE_DETAIL)
    for table in tables:
        hit = table.get(item_id)
        if hit:
            return detail_copy(hit)
    return None


def resolve_perk(perk_type):
    if not perk_type:
        return None
    return detail_copy(PERK_DETAIL.get(perk_type))


def detail_name(detail):
    return detail.get("name") if isinstance(detail, dict) else None


def _raw_value(body, field, raw_field):
    return body.get(raw_field) or body.get(field)


def _promote_name(body, field, raw_field, name):
    raw = body.get(raw_field) or body.get(field)
    if raw is not None and raw != "":
        body[raw_field] = raw
    if name:
        body[field] = name
    return raw


def enrich_item_body(
    body,
    id_field,
    detail_field,
    name_field,
    raw_field=None,
    prefer_cyberware=False,
):
    if not isinstance(body, dict):
        return False
    raw_field = raw_field or f"{id_field}Raw"
    detail = resolve_item(_raw_value(body, id_field, raw_field), prefer_cyberware=prefer_cyberware)
    if not detail:
        return False
    body[detail_field] = detail
    name = detail_name(detail)
    if name:
        body[name_field] = name
        _promote_name(body, id_field, raw_field, name)
    return True


def enrich_normalized_event(event):
    if not isinstance(event, dict):
        return False
    body = event.get("eventBody")
    if not isinstance(body, dict):
        return False

    name = event.get("eventName")
    enriched = False

    if name in {"ItemAdded", "ItemRemoved"}:
        enriched = enrich_item_body(body, "itemId", "itemDetail", "itemName", raw_field="itemIdRaw")
    elif name == "EquipmentChanged":
        prefer_cyberware = str(body.get("slot") or "").endswith("CW")
        enriched = enrich_item_body(
            body,
            "fromItemId",
            "fromItemDetail",
            "fromItemName",
            raw_field="fromItemIdRaw",
            prefer_cyberware=prefer_cyberware,
        )
        enriched = (
            enrich_item_body(
                body,
                "toItemId",
                "toItemDetail",
                "toItemName",
                raw_field="toItemIdRaw",
                prefer_cyberware=prefer_cyberware,
            )
            or enriched
        )
    elif name in {"HealingItemUsed", "GrenadeUsed"}:
        enriched = enrich_item_body(body, "itemId", "itemDetail", "itemName", raw_field="itemIdRaw")
    elif name in {"HealingItemChanged", "GrenadeChanged"}:
        enriched = enrich_item_body(
            body,
            "fromItemId",
            "fromItemDetail",
            "fromItemName",
            raw_field="fromItemIdRaw",
        )
        enriched = (
            enrich_item_body(
                body,
                "toItemId",
                "toItemDetail",
                "toItemName",
                raw_field="toItemIdRaw",
            )
            or enriched
        )
    elif name in {"NewPerkBought", "PerkBought", "NewPerkRefunded", "PerkRefunded"}:
        detail = resolve_perk(_raw_value(body, "perkType", "perkTypeRaw"))
        if detail:
            body["perkDetail"] = detail
            perk_name = detail_name(detail)
            if perk_name:
                body["perkName"] = perk_name
                _promote_name(body, "perkType", "perkTypeRaw", perk_name)
            enriched = True
    elif name in {"AttributeBought", "AttributeRefunded"}:
        attribute_type = _raw_value(body, "attributeType", "attributeTypeRaw")
        attribute_name = ATTRIBUTE_ZH.get(attribute_type)
        if attribute_name:
            body["attributeName"] = attribute_name
            _promote_name(body, "attributeType", "attributeTypeRaw", attribute_name)
            enriched = True

    return enriched


def enrich_inventory_item(row):
    if not isinstance(row, dict):
        return False
    detail = resolve_item(_raw_value(row, "id", "idRaw"))
    if not detail:
        return False
    row["detail"] = detail
    name = detail_name(detail)
    if name:
        row["name"] = name
        _promote_name(row, "id", "idRaw", name)
    return True


def enrich_equipment_item(row):
    if not isinstance(row, dict):
        return False
    prefer_cyberware = str(row.get("slot") or "").endswith("CW")
    detail = resolve_item(_raw_value(row, "id", "idRaw"), prefer_cyberware=prefer_cyberware)
    if not detail:
        return False
    row["detail"] = detail
    name = detail_name(detail)
    if name:
        row["name"] = name
        _promote_name(row, "id", "idRaw", name)
    return True


def enrich_inventory_snapshot(snapshot):
    if not isinstance(snapshot, dict):
        return snapshot
    for row in snapshot.get("items") or []:
        enrich_inventory_item(row)
    return snapshot


def enrich_equipment_snapshot(snapshot):
    if not isinstance(snapshot, dict):
        return snapshot
    for row in snapshot.get("items") or []:
        enrich_equipment_item(row)
    return snapshot
