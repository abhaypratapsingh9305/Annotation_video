# Video AI Annotator — Folder Structure

```text
D:\video\
├── README.md                              <- Yeh guide file
├── run_on_kaggle.py                       <- Main command jo sab auto chalata hai
├── input_videos\                          <- Apne normal videos yahan rakhein
│   ├── raw_source.mp4
│   └── done\                              <- Run hone ke baad purane input videos yahan move ho jaate hain
├── outputs\                               <- Har run ka alag timestamped folder banta hai (kabhi overwrite nahi hota)
│   └── <video_naam>_YYYYMMDD_HHMMSS\
│       ├── <video_naam>_original.mp4      <- Original video
│       ├── <video_naam>_output.mp4        <- AI boxes + labels wala final video
│       ├── <video_naam>_tracks.json       <- Har frame ke bounding boxes & track IDs
│       └── <video_naam>_metadata.json     <- Har track ID ka AI description & color details
├── notebooks\                             <- Kaggle GPU notebook code
│   └── kaggle_video_annotator.ipynb
├── config\                                <- Kaggle API key
│   └── kaggle.json
├── models\                                <- Local backup model weights (agar ho)
└── logs\                                  <- Kaggle run logs
```

---

## Naya Video Kaise Run Karein:

1. Apna normal video **`D:\video\input_videos\`** folder mein daal dein (jaise `shop.mp4`).
2. PowerShell / Terminal mein yeh command chalayein:

```powershell
cd D:\video
python run_on_kaggle.py shop.mp4
```

*(Run karte hi script aapse poochegi: `1) Kaggle GPU` ya `2) Apna Local CPU` — aap `1` ya `2` choose kar sakte hain! Agar seedha chalana ho toh `--mode gpu` ya `--mode cpu` bhi de sakte hain.)*

3. Complete hone par result **`D:\video\outputs\shop\`** ke andar save ho jayega!
