# TrayCheck dataset

`trays.zip` contains 264 original synthetic grayscale PNG images at 240×240.
No external images or personal data were used. Dataset images and annotations
are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Credit the TrayCheck Lab Day 18 project when reusing them.

The archive includes `manifest.csv`. Each row records the image path, source,
split, nine binary labels, and the SHA-256 of the PNG. Labels run left to right
and top to bottom. A `1` marks a compartment containing one part.

| Split | Images | Sources |
| --- | ---: | --- |
| Train | 144 | slate, stone, graphite, silver, steel, ash |
| Val | 48 | cement, pewter |
| Test | 72 | dust, mist, charcoal |

From the repository root, run `python -m src.dataset` to regenerate the archive
and `python -m src.audit` to verify split membership, image hashes and label
format and generate contact sheets. Each source has its own random seed and
fixed surface brightness, lighting gradient and blur settings.
