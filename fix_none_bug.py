import json
import ast

nb_path = r'd:\video\notebooks\kaggle_video_annotator.ipynb'
with open(nb_path, encoding='utf-8') as f:
    nb = json.load(f)

c8_src = ''.join(nb['cells'][8]['source'])

# 1. Fix line 268: data.get( cls_name) -> data.get("label", cls_name)
c8_src = c8_src.replace('data.get( cls_name)', 'data.get("label", cls_name)')
c8_src = c8_src.replace('data.get(cls_name)', 'data.get("label", cls_name)')

# 2. Fix line 387: item.get( "object") -> item.get("label", "object")
c8_src = c8_src.replace('item.get( "object")', 'item.get("label", "object")')
c8_src = c8_src.replace('item.get("object")', 'item.get("label", "object")')

# 3. Fix canonicalize_cls_name to NEVER return "none"
old_canonicalize = '''def canonicalize_cls_name(label_text: str) -> str:
    clean = " ".join(str(label_text).lower().strip().split())
    return CLASS_ALIASES.get(clean, clean)'''

new_canonicalize = '''def canonicalize_cls_name(label_text: str) -> str:
    if label_text is None:
        return "object"
    clean = " ".join(str(label_text).lower().strip().split())
    if not clean or clean in ("none", "null", "undefined"):
        return "object"
    return CLASS_ALIASES.get(clean, clean)'''

if old_canonicalize in c8_src:
    c8_src = c8_src.replace(old_canonicalize, new_canonicalize)
    print('Fixed canonicalize_cls_name to filter None/null')

# 4. Fix clean_vlm_caption to NEVER return "None"
old_caption = '''def clean_vlm_caption(text: str) -> str:
    txt = " ".join(str(text).strip().split()).strip("\"'`")
    for _ in range(2):
        txt = CLEAN_PREFIX_RE.sub("", txt).strip()
    return txt.rstrip(".") or "object"'''

new_caption = '''def clean_vlm_caption(text: str, fallback: str = "object") -> str:
    if text is None:
        return fallback
    txt = " ".join(str(text).strip().split()).strip("\"'`")
    if not txt or txt.lower() in ("none", "null", "undefined"):
        return fallback
    for _ in range(2):
        txt = CLEAN_PREFIX_RE.sub("", txt).strip()
    res = txt.rstrip(".")
    if not res or res.lower() in ("none", "null", "undefined"):
        return fallback
    return res'''

if old_caption in c8_src:
    c8_src = c8_src.replace(old_caption, new_caption)
    print('Fixed clean_vlm_caption to filter None/null')

# 5. Fix label display string builder to strip any accidental "None"
old_disp_build = '''                    if is_person:
                        spd_label = "standing" if spd_smooth < 1.5 else ("walking" if spd_smooth < 8.0 else "moving")
                        spd_str = f"{spd_smooth / fps_val:.1f}h/s"
                        full_disp = f"#{tid_int} {trim_label(disp_lbl)} | {spd_label} {spd_str}"
                    elif is_movable and spd_smooth >= 1.5:
                        spd_str = f"{spd_smooth / fps_val:.1f}h/s"
                        full_disp = f"#{tid_int} {trim_label(disp_lbl)} | moving {spd_str}"
                    else:
                        full_disp = f"#{tid_int} {trim_label(disp_lbl)}"'''

new_disp_build = '''                    clean_disp = trim_label(disp_lbl)
                    for bad_word in ["none", "None", "null", "undefined"]:
                        if clean_disp.startswith(bad_word + " "):
                            clean_disp = clean_disp[len(bad_word) + 1:].strip()
                        elif clean_disp == bad_word:
                            clean_disp = cls_name
                    if not clean_disp or clean_disp.lower() in ("none", "null"):
                        clean_disp = cls_name

                    if is_person:
                        spd_label = "standing" if spd_smooth < 1.5 else ("walking" if spd_smooth < 8.0 else "moving")
                        spd_str = f"{spd_smooth / fps_val:.1f}h/s"
                        full_disp = f"#{tid_int} {clean_disp} | {spd_label} {spd_str}"
                    elif is_movable and spd_smooth >= 1.5:
                        spd_str = f"{spd_smooth / fps_val:.1f}h/s"
                        full_disp = f"#{tid_int} {clean_disp} | moving {spd_str}"
                    else:
                        full_disp = f"#{tid_int} {clean_disp}"'''

if old_disp_build in c8_src:
    c8_src = c8_src.replace(old_disp_build, new_disp_build)
    print('Fixed label display builder to clean out any bad None prefixes!')

ast.parse(c8_src)
nb['cells'][8]['source'] = [l + '\n' for l in c8_src.splitlines()]
print('AST parsing passed for Cell 8!')

with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print('SUCCESSFULLY FIXED THE NONE BUG AND SAVED NOTEBOOK!')
