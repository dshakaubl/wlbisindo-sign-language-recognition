# wlbisindo-sign-language-recognition

Code repository for word-level Indonesian Sign Language (BISINDO) recognition experiments on the WL-BISINDO dataset using pose-based (**SPOTER**, **Siformer**) and video-based (**MViTv2-S**) models.

> **Note:** Full paper details, experimental documentation, and citation information will be updated upon publication.

## Structure

- `configs/` — MMAction2 model configuration (`MViTv2-S`)
- `data/mmaction_ann/` & `data/csv_ssf/` — Split annotation lists and preprocessing metadata (no raw videos or keypoint CSVs)
- `docs/` — Configuration notes and training runbook
- `kaggle/` — Training notebook templates and helper scripts
- `scripts/` — Shell and Python helper scripts for training and verification
- `splits/` — Deterministic train/validation/test split definitions (`A`, `B1`–`B5`)
- `src/` — Keypoint extraction, preprocessing, training, and evaluation modules
- `tests/` — Unit tests

## Setup

Python 3.10+ is recommended:

```bash
python -m venv .venv
pip install -r requirements.txt
```

See `requirements-extract.txt`, `requirements-train.txt`, and `docs/server_runbook.md` for task-specific dependencies. If using Kaggle helper scripts, copy `.env.example` to `.env` and set your credentials.

## Dataset & Pretrained Weights

**Raw videos, extracted keypoints, and trained model weights are NOT included in this repository.**

To run the pipeline, obtain the external resources separately:
- **WL-BISINDO dataset & upstream pose models**: [https://github.com/AceKinnn/WL-BISINDO](https://github.com/AceKinnn/WL-BISINDO) (clone into `third_party/WL-BISINDO` and place videos under `data/raw_videos/`).
- **MMAction2 (`v1.2.0`)**: [https://github.com/open-mmlab/mmaction2](https://github.com/open-mmlab/mmaction2) (clone into `mmaction2/`; Kinetics-400 pretrained weights for MViTv2-S are downloaded automatically via config).

## Citation

*To be added upon publication.*

## License

Released under the [MIT License](LICENSE).
