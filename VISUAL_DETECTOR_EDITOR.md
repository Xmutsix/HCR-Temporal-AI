# Visual Detector Editor

Launch the standalone Windows desktop editor:

    python main.py --vision-editor --no-dry-run

The editor previews live Android screenshots through ADB. Drag a rectangle
over the phone image to create a normalized region. Regions are stored in
config/vision_regions.json; reference image crops are stored in vision_templates/.

## Detector types

- image: OpenCV normalized template matching. Save a reference crop after
  selecting the region. Recommended for stable Start and Repeat buttons.
- embedding: image embedding similarity. Requires a local image-capable
  Sentence Transformers model configured as automation.embedding_model.
  Save a reference embedding after selecting the region. Cosine similarity is
  a similarity score, not a calibrated probability. The intended model folder
  is models/embeddinggemma-2; set automation.embedding_model to that local path.
  The editor does not download model weights automatically. Check the installed
  Transformers/Sentence Transformers compatibility before adding or upgrading
  optional packages; the EmbeddingGemma 2 image workflow requires a recent
  image-capable Sentence Transformers release.
- ocr: Tesseract reads only the selected crop. Enter expected text to check
  whether it is present. The binary match is not a calibrated confidence.

For OCR, automation.tesseract_cmd may point to
C:\Program Files\Tesseract-OCR\tesseract.exe. Set language per region after
installing the corresponding traineddata files (eng, rus, or rus+eng).

## Calibration

1. Open HCR2 on the phone and leave it at the garage.
2. Launch the editor and wait for the live preview.
3. Draw a tight rectangle around Start; choose image and save a reference.
4. Repeat for Repeat and terminal text.
5. For distance and coin values, choose OCR and draw tight numeric-only areas.
6. Use stable names for automation regions: garage_start, results_repeat,
   terminal_crash, terminal_fuel, results_distance and results_coins.
7. Test each region against several screens and tune thresholds before taps.

The first version uses ADB screenshots for preview, so refresh rate is limited
by screenshot transfer. Runtime integration should use the existing persistent
scrcpy stream to avoid adding screenshot latency during gameplay.

## Safety

The editor never taps the phone. It only previews, stores regions, captures
references, and tests detectors. Automatic UI actions must require repeated
positive detections, cooldowns and state-machine transitions.
