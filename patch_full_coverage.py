"""Upgrade kaggle_video_annotator.ipynb for MAXIMUM RECALL: capture overhead signs, ceiling lights, beams, fixtures, and background objects."""
import json
import ast

NB_PATH = r'd:\video\notebooks\kaggle_video_annotator.ipynb'
nb = json.load(open(NB_PATH, encoding='utf-8'))

# =========================================================
# 1. Update Cell 4: Config thresholds, classes & vocabulary
# =========================================================
c4 = nb['cells'][4]
src4 = ''.join(c4['source'])

# Update GDINO thresholds & limits
src4 = src4.replace('GDINO_BOX_THRESH = 0.18', 'GDINO_BOX_THRESH = 0.15')
src4 = src4.replace('GDINO_TEXT_THRESH = 0.18', 'GDINO_TEXT_THRESH = 0.15')
src4 = src4.replace('MAX_ACTIVE_GDINO_CLASSES = 36', 'MAX_ACTIVE_GDINO_CLASSES = 48')
src4 = src4.replace('GDINO_CHUNK_SIZE = 12', 'GDINO_CHUNK_SIZE = 14')

# Update CORE_UNIVERSAL_CLASSES & OPEN_VOCAB_CLASSES
old_core = '''CORE_UNIVERSAL_CLASSES = [
    "person", "car", "motorcycle", "bicycle", "bus", "truck", "dog", "bag", "box", "sign"
]'''

new_core = '''CORE_UNIVERSAL_CLASSES = [
    "person", "cart", "car", "sign", "overhead sign", "box", "shelf", "ceiling light", "lamp", "beam"
]'''
assert old_core in src4, "old_core not found in Cell 4"
src4 = src4.replace(old_core, new_core)

old_vocab = '''OPEN_VOCAB_CLASSES = [
    "person", "car", "motorcycle", "scooter", "bicycle", "bus", "truck", "van",
    "traffic light", "road sign", "sign", "banner", "billboard", "shop", "display screen",
    "chair", "cup", "bottle", "kettle", "camera", "laptop", "phone", "handbag",
    "backpack", "umbrella", "potted plant", "vase", "door", "window", "helmet", "box", "pallet"
]'''

new_vocab = '''OPEN_VOCAB_CLASSES = [
    "person", "car", "motorcycle", "scooter", "bicycle", "bus", "truck", "van",
    "traffic light", "road sign", "sign", "overhead sign", "signboard", "banner", "billboard", "shop", "display screen",
    "ceiling light", "lamp", "spotlight", "light fixture", "hanging lantern", "chandelier",
    "ceiling beam", "beam", "pillar", "column", "ventilation duct",
    "display case", "shelf", "rack", "counter", "table", "chair",
    "shopping cart", "cart", "basket", "box", "carton", "pallet", "container",
    "cup", "bottle", "food item", "camera", "laptop", "phone", "handbag",
    "backpack", "umbrella", "potted plant", "vase", "door", "window", "helmet"
]'''
assert old_vocab in src4, "old_vocab not found in Cell 4"
src4 = src4.replace(old_vocab, new_vocab)

c4['source'] = src4.splitlines(True)
print("Cell 4 config updated.")

# =========================================================
# 2. Update Cell 8: Prompts, Filters, and Overhead Detections
# =========================================================
c8 = nb['cells'][8]
src8 = ''.join(c8['source'])

# Update IGNORE_SCENE_WORDS and ALWAYS_DROP_CLASSES (remove beam, post, rack, shelving)
old_ignore = '''IGNORE_SCENE_WORDS = {
    "road", "sky", "ground", "floor", "wall", "ceiling", "roof", "background",
    "street", "sidewalk", "pavement", "air", "room", "warehouse", "storage",
    "post", "beam", "strap", "base", "label", "rack", "shelving",
}
ALWAYS_DROP_CLASSES = {"roof", "ceiling", "floor", "wall", "ground", "sky", "road", "background", "air"}
GIANT_BACKGROUND_CLASSES = ALWAYS_DROP_CLASSES | {"table", "desk", "shelf", "rack", "counter", "warehouse", "building"}'''

new_ignore = '''IGNORE_SCENE_WORDS = {
    "road", "sky", "ground", "floor", "wall", "ceiling", "background",
    "street", "sidewalk", "pavement", "air", "room", "warehouse",
    "strap", "base", "label",
}
ALWAYS_DROP_CLASSES = {"floor", "wall", "ground", "sky", "road", "background", "air"}
GIANT_BACKGROUND_CLASSES = ALWAYS_DROP_CLASSES | {"warehouse", "building"}'''

assert old_ignore in src8, "old_ignore not found in Cell 8"
src8 = src8.replace(old_ignore, new_ignore)
print("Updated IGNORE_SCENE_WORDS and drop classes.")

# Update filter_valid_detections (allow large shelves/racks up to 0.88, lower min area to 64px)
old_filter = '''        elif cname in GIANT_BACKGROUND_CLASSES and area > (0.28 * frame_area):
            keep[idx] = False
        elif area > (max_area_frac * frame_area) or area < 144.0:
            keep[idx] = False'''

new_filter = '''        elif cname in GIANT_BACKGROUND_CLASSES and area > (0.65 * frame_area):
            keep[idx] = False
        elif area > (max_area_frac * frame_area) or area < 48.0:
            keep[idx] = False'''

assert old_filter in src8, "old_filter not found in Cell 8"
src8 = src8.replace(old_filter, new_filter)
print("Updated filter_valid_detections thresholds.")

# Update discover_scene_classes prompt (allow ceiling lights, overhead signs, lanterns, beams)
old_disc_prompt = '''    prompt = (
        "Analyze this video frame thoroughly and return valid JSON with two keys: "
        "'classes': array of 16 to 26 short singular lowercase nouns for EVERY distinct visible foreground object, "
        "person, vehicle, animal, machine, tool, box, pallet, container, food item, electronics, or shop sign "
        "(do NOT include sky, ground, road, wall, ceiling, roof, floor, background, rack, post, beam); "
        "'summary': 1 to 2 concise sentences describing what is happening in the scene, key objects/actions, and any visible text."
    )'''

new_disc_prompt = '''    prompt = (
        "Analyze this video frame thoroughly and extract EVERY visible object from top to bottom without missing anything! "
        "Return valid JSON with two keys: "
        "'classes': array of 28 to 44 short singular lowercase nouns for EVERY visible object — including overhead/ceiling items "
        "(overhead sign, signboard, ceiling light, lamp, spotlight, hanging lantern, ceiling beam, vent, duct), "
        "fixtures/shelves (shelf, rack, counter, display case, table, chair), containers/products (box, carton, pack, bottle, food item), "
        "and foreground entities (person, cart, bag, clothing). Do NOT include bare empty wall/floor/sky/ground surfaces; "
        "'summary': 1 to 2 concise sentences describing what is happening in the scene, key objects/actions, and all visible text or signage."
    )'''

assert old_disc_prompt in src8, "old_disc_prompt not found in Cell 8"
src8 = src8.replace(old_disc_prompt, new_disc_prompt)
print("Updated discover_scene_classes prompt.")

# Update run_gemini_rescue_boxes prompt (up to 35 objects, top to bottom)
old_rescue_prompt = '''    prompt = (
        "Detect up to 25 distinct foreground objects visible in this image — include big objects, close-ups, AND small items "
        "(people, vehicles, cameras, laptops, tools, utensils, bottles, cups, cartons, pallets, animals, food, signs). "
        "Do NOT include wall, ceiling, roof, floor, ground, sky, road, or large empty table surfaces. "
        "Return ONLY a JSON array of objects with keys 'box_2d' ([ymin, xmin, ymax, xmax] scaled 0 to 1000) and 'label' (1-3 words)."
    )'''

new_rescue_prompt = '''    prompt = (
        "Detect up to 35 distinct objects visible across the ENTIRE image from ceiling to floor — "
        "include overhead signs (with text), ceiling lights, spotlights, lamps, hanging decorations/lanterns, beams, "
        "shelves, display cases, cartons, boxes, products, people, shopping carts, and bags. "
        "Do NOT include bare empty wall/floor/sky surfaces. "
        "Return ONLY a JSON array of objects with keys 'box_2d' ([ymin, xmin, ymax, xmax] scaled 0 to 1000) and 'label' (1-3 words)."
    )'''

assert old_rescue_prompt in src8, "old_rescue_prompt not found in Cell 8"
src8 = src8.replace(old_rescue_prompt, new_rescue_prompt)
print("Updated run_gemini_rescue_boxes prompt.")

c8['source'] = src8.splitlines(True)

with open(NB_PATH, 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print("Notebook updated for MAXIMUM RECALL successfully!")
