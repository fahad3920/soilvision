# Data
- images/synth_0000..0199: 200 artificial pairs (Voronoi crack shapes). Not real soil.
- images/synth_dc_*: 300 artificial soil textures drawn under REAL crack patterns from D-CRACKS.
  Crack shapes are real; the soil is not. Pretraining only.
- dcracks/: the D-CRACKS dataset (Asadian, Vahedifard & Tang, 2026; https://doi.org/10.6084/m9.figshare.28441910).
  1,000 table rows, 962 derived crack-pattern images (no original photos). Cite it.
- records.csv, reference.csv: empty templates for your own measurements.
Real photos: add images/S1_day01.jpg with masks/S1_day01.png.
Regenerate: python synth.py --n 300 --from-dcracks
