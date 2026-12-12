# SoilVision-AI (prototype)
Measures cracks in drying clay from photos and estimates volume from 3D scans.

## Run
    pip install -r requirements-dev.txt     # use a virtual environment
    python -m pytest -q
    streamlit run app.py
    python analyze.py data/images --width-mm 300

## Workflow
1. Photograph specimens from above, crop to the tray, name them S1_day01.jpg.
2. Run analyze.py (classical baseline, no training needed).
3. Hand-label masks into data/masks, then: python train.py --holdout S3
4. Compare on the held-out specimen: put only S3 images in a folder and run
   analyze.py with --truth data/masks, once without and once with --model unet.pt
5. 3D: reconstruct.sh (needs COLMAP), scale/level/crop in CloudCompare, then volume.py.

## Trained model
Run train_colab.ipynb in Google Colab (GPU). It pretrains on synthetic images, then fine-tunes
on your photos. Put the downloaded unet.pt in this folder and the app will use it.

## D-CRACKS
The published dataset is in data/dcracks. The app compares your results with it (Published data tab).
synth.py --from-dcracks builds training images on real crack patterns. It has no original photos,
so it cannot replace your own labelled photos.

## Limits
No trained model or soil dataset is included. Shadows and dark stones can be
detected as cracks. Results need checking against physical measurements.
Not included: shrinkage-curve fitting, moisture prediction, web database.
