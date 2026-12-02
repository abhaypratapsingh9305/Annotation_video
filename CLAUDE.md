# Project Instructions for Claude Code (`D:\video`)

## Video Verification & Correction Workflow (`outputs/` -> `correct/`)

When the user asks to check, verify, fix, or correct a video folder from `D:\video\outputs\<folder_name>` (even with a short message like `"Check & correct <folder>"`):

### 1. Strict Read-Only Protection for `D:\video\outputs\`
- **NEVER** edit, delete, rename, overwrite, or create any temporary files inside `D:\video\outputs\`.
- Only read from `D:\video\outputs\<folder_name>`. Keep every existing file inside `D:\video\outputs\` 100% untouched.

### 2. Never Load Giant `*_tracks.json` Files Raw into Context
- `*_tracks.json` files are typically 3–15 MB and will cause `Prompt is too long` errors if read directly.
- Use short Python scripts to query/summarize/edit `*_tracks.json` programmatically instead of opening the raw JSON text.
- You MAY read `*_metadata.json` directly (it is small) and inspect logs in `D:\video\logs\` or `kaggle-video-annotator.log` if present.

### 3. Visual Inspection via Claude Vision (Mandatory)
- Do **NOT** rely on naive hardcoded Python checks alone.
- Extract **6 to 10 evenly spaced keyframe images (`.jpg`)** from `*_output.mp4` (or `output.mp4`) — and corresponding frames from the original video if helpful — into a temporary directory outside `outputs/` (for example `D:\video\correct\_tmp_inspect\`).
- Open and **visually inspect those `.jpg` keyframes** using your own Vision (`Read` tool) to check:
  1. **Wrong labels / misclassifications:** e.g. `"None"`, wrong nouns (like `"car"` on a glass or `"beam"` on a shelf), wrong descriptors, or inanimate objects marked with `"| standing 0.0h/s"`.
  2. **Missed visible objects:** clearly visible objects, signs, fixtures, people, or items in the frames that have no detection box at all.
  3. **Visual quality:** box alignment, Electric Cyan (`#00E5FF`) for static background/fixtures vs vibrant palette colors for moving foreground entities, readable bold text, and no duplicate/cluttered overlapping boxes on the same object.

### 4. Fix & Save Exact 4 Files into `D:\video\correct\<same_folder_name>\`
- Create `D:\video\correct\<same_folder_name>\`.
- Determine `<stem>` from the folder's existing files (e.g. `<stem>_output.mp4`, or if named `output.mp4` like in `latest_run`, inspect `tracks.json["video"]` / match the source video in `D:\video\input_videos\` or `D:\video\input_videos\done\`).
- On **copies** of the JSONs and original video:
  1. Fix all incorrect class names, labels, `metadata` entries, and `static` vs `moving` assignments in `tracks.json` and `metadata.json`.
  2. Add boxes & labels for missed objects that you visually identified (propagate static boxes cleanly across frames with optical flow if the camera moves).
  3. Re-render the corrected annotated video from `*_original.mp4` (keeping pose keypoints if applicable, Electric Cyan `#00E5FF` for static boxes, vibrant colors for moving entities, readable font scale, bottom-left HUD, and bottom progress bar; encode with H.264 `libx264` + `yuv420p` + original audio).
- Save the **exact 4 files** inside `D:\video\correct\<same_folder_name>\` (applying all **Section 5** label accuracy, sentence-case, and English translation rules before saving):
  - `<stem>_original.mp4`
  - `<stem>_output.mp4`
  - `<stem>_tracks.json`
  - `<stem>_metadata.json`
- Delete temporary `.jpg` inspection folders (`D:\video\correct\_tmp_inspect\`) after finishing.

### 5. Label Content Accuracy, Sentence Case & English Language Rules
Apply these rules to all box labels rendered on `<stem>_output.mp4` and saved in `<stem>_tracks.json` and `<stem>_metadata.json`:
1. **Verify Written Content Accuracy:** Check every label, description, and readable sign/banner text shown in the video and JSONs against what actually appears in the frames. If anything is misspelled, incomplete, or inaccurate, correct it.
2. **Sentence Case Format (First Letter Capital):** Format every box label in clean **Sentence case** — capitalize the first letter of the first word of the label (for example: `#1 Person | Standing 0.0h/s`, `#25 Glass of water`, `#85 Overhead sign: Exit 4`), while keeping proper nouns/brand names properly capitalized.
3. **Translate Non-English Text to English:** If any label, sign, banner, or OCR/VLM text inside the video or JSON is in another language (e.g., Vietnamese, Chinese, Hindi, Arabic, etc.), translate it cleanly into accurate **English**.
4. **Keep English Text As-It-Is:** If text/labels are already in **English**, do not change the language or rewrite unnecessarily — keep English as English (only fixing spelling and applying Sentence case if needed).

### 6. Final Verification & Reporting
- Re-extract 2–3 frames from the newly saved `<stem>_output.mp4` inside `D:\video\correct\<same_folder_name>\` and visually verify that every fix and added object rendered cleanly (then delete temp check images).
- Reply in clear, simple **Hinglish/Hindi** listing:
  1. What mistakes you saw in the frames,
  2. What missed objects you added and what labels you fixed,
  3. Confirmation of the 4 saved files in `D:\video\correct\<same_folder_name>\` and that `D:\video\outputs\` remained completely untouched.
