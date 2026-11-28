import json
import ast

nb_path = r'd:\video\notebooks\kaggle_video_annotator.ipynb'
with open(nb_path, encoding='utf-8') as f:
    nb = json.load(f)

c8_src = ''.join(nb['cells'][8]['source'])

# Clean out any partial insert if present
if 'SIGN_OR_LOGO_CLASSES = {' in c8_src:
    idx = c8_src.find('SIGN_OR_LOGO_CLASSES = {')
    end_marker = 'return ""\n'
    end_idx = c8_src.find(end_marker, idx) + len(end_marker)
    c8_src = c8_src[:idx] + c8_src[end_idx:]

# Clean IGNORE_SCENE_WORDS and CLASS_FAMILY
c8_src = c8_src.replace('"crate": "box",', '')
c8_src = c8_src.replace('"label",', '')

ocr_func_code = '''
SIGN_OR_LOGO_CLASSES = {
    "sign", "signboard", "overhead sign", "banner", "poster", "billboard",
    "logo", "brand", "tag", "indicator", "board", "placard", "store name",
    "store sign", "shop sign", "advertisement", "price tag", "menu"
}
track_sign_text_cache: dict[int, str] = {}


def extract_sign_or_logo_text(crop_bgr: np.ndarray, max_chars: int = 26) -> str:
    """Extract actual readable text from a sign, logo, or board using EasyOCR / Gemini fallback."""
    if crop_bgr is None or crop_bgr.size == 0:
        return ""
    h, w = crop_bgr.shape[:2]
    if h < 12 or w < 12:
        return ""
    if "ocr_reader" in globals() and ocr_reader is not None:
        try:
            if h < 64:
                scale = 64.0 / float(h)
                crop_ocr = cv2.resize(crop_bgr, (max(16, int(w * scale)), 64), interpolation=cv2.INTER_CUBIC)
            else:
                crop_ocr = crop_bgr
            results = ocr_reader.readtext(crop_ocr, detail=0, paragraph=True)
            if results:
                raw_text = " ".join([str(r).strip() for r in results if str(r).strip()])
                cleaned = re.sub(r"[^\\w\\s\\-\\:\\.\\/]", "", raw_text).strip()
                if len(cleaned) >= 2:
                    return cleaned[:max_chars].strip()
        except Exception:
            pass
    if ACTIVE_GEMINI_KEY and max(h, w) >= 20:
        try:
            pil_crop = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
            txt = call_gemini_vision(
                pil_crop,
                "Read and return ONLY the exact text or brand name visible on this sign/logo (1 to 4 words). Return empty if no clear text.",
                max_tokens=24
            )
            cleaned = re.sub(r"[^\\w\\s\\-\\:\\.\\/]", "", txt).strip()
            if len(cleaned) >= 2:
                return cleaned[:max_chars].strip()
        except Exception:
            pass
    return ""
'''

target = '@torch.inference_mode()\ndef run_vlm_on_image'
if target in c8_src:
    c8_src = c8_src.replace(target, ocr_func_code.strip() + '\n\n\n' + target)
    print('Inserted extract_sign_or_logo_text before decorator')

# Update disp_lbl in tracking loop
old_lbl_logic = '''                        meta_entry = metadata_by_track.get(tid_int)
                        disp_lbl = meta_entry["label"] if meta_entry else f"{cls_name} {tid_int}"'''

new_lbl_logic = '''                        meta_entry = metadata_by_track.get(tid_int)
                        disp_lbl = meta_entry["label"] if meta_entry else f"{cls_name} {tid_int}"
                        # Exact text enrichment for signs, boards, and logos
                        is_sign_or_logo = any(s in cls_name.lower() for s in SIGN_OR_LOGO_CLASSES)
                        if is_sign_or_logo:
                            if tid_int not in track_sign_text_cache:
                                x1_c, y1_c, x2_c, y2_c = [int(v) for v in box]
                                x1_c, y1_c = max(0, x1_c), max(0, y1_c)
                                x2_c, y2_c = min(int(video_info.width), x2_c), min(int(video_info.height), y2_c)
                                if x2_c > x1_c + 12 and y2_c > y1_c + 12:
                                    crop_patch = frame[y1_c:y2_c, x1_c:x2_c]
                                    txt_found = extract_sign_or_logo_text(crop_patch)
                                    if txt_found:
                                        track_sign_text_cache[tid_int] = txt_found
                            if tid_int in track_sign_text_cache:
                                sign_txt = track_sign_text_cache[tid_int]
                                disp_lbl = f"{cls_name}: {sign_txt}" if len(sign_txt) <= 20 else sign_txt'''

if old_lbl_logic in c8_src and 'is_sign_or_logo' not in c8_src:
    c8_src = c8_src.replace(old_lbl_logic, new_lbl_logic)
    print('Updated disp_lbl logic in Cell 8!')

ast.parse(c8_src)
nb['cells'][8]['source'] = [l + '\n' for l in c8_src.splitlines()]
print('Cell 8 AST VERIFIED SUCCESSFULLY!')

with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print('ALL NOTEBOOK CELLS UPDATED AND SAVED!')
