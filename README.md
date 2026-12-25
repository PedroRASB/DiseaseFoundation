<h1 align="center">Disease Foundation</h1>

<h3 align="center">Learning Disease Detection and Segmentation from Radiology Reports</h3>

<div align="center">

<a href="https://twitter.com/bodymaps317">
    <img src="https://img.shields.io/twitter/follow/BodyMaps?style=social" alt="Follow on Twitter" />
</a><br/>


[![Models](https://img.shields.io/badge/🤗_Models-Hugging_Face-yellow)](https://huggingface.co/AbdomenAtlas/DiseaseFoundation)

**Subscribe us: https://groups.google.com/u/2/g/bodymaps**

</div>

<p align="center">
  <img src="documents/merlin_auc_113.png" width="100%" alt="Mean AUC for detecting 113 diseases on the Merlin test set"/>
</p>

<p align="center">
  <img src="documents/teaser.png" width="100%" alt="Disease Foundation overview"/>
</p>

> [!IMPORTANT]
> **Paper to be released soon!** The model weights are on [Hugging Face](https://huggingface.co/AbdomenAtlas/DiseaseFoundation).

## Disease Foundation

*Disease detection is one of the main reasons why patients undergo medical scans. Yet, most medical foundation vision-language models (VLMs) are not pretrained to detect diseases. Instead, they often learn to match entire medical images with entire radiology reports. This coarse alignment is particularly problematic in medical imaging, where a disease may occupy only a few words in a report and as little as 0.0001% of a 3D CT scan.*

Disease segmentation is a promising alternative to contrastive pretraining: it directly teaches disease detection while enforcing disease localization, improving interpretability and generalization. Segmentation has surpassed classification and VLMs in tasks such as cancer detection. However, **disease segmentation masks are scarce, while radiology reports are available at scale.**

Thus, we ask: **Can large-scale, report-supervised disease segmentation support the pretraining of medical foundation VLMs?**

We introduce **Disease Foundation**, a vision-language foundation model that learns to detect and segment diseases directly from radiology reports, without requiring disease segmentation masks. Our new loss functions transform disease descriptions into constraints on disease **presence, location, and extent**, enabling the model to align high-resolution, voxel-level 3D image features with diseases and their attributes.

Trained on **186K CT scans and radiology reports**, Disease Foundation surpassed medical foundation VLMs trained on about 8 to 12 times more data. Externally evaluated on 113 diseases, Disease Foundation establishes a new public state-of-the-art in open-vocabulary disease detection for abdominal CT.


## Highlights

- **186K CT scans and radiology reports** used for pretraining in the paper.
- Surpasses VLMs trained on **8 to 11 times more data** in disease detection.
- **No disease segmentation masks required for pretraining.**
- **High-resolution, 3D features aligned with language-aligment to diseases and their attributes.**
- **Detects** diseases, **segments** diseases, and supports **report generation**.

## State-of-the-art disease detection across 113 diseases

<p align="center">
  <img src="documents/merlin_radar_113.png" width="800" alt="Disease detection AUC across 113 diseases on the Merlin official test"/>
</p>

On the Merlin official test (4,990 CTs), Disease Foundation 
surpasses leading medical foundation VLMs in the detection of 113 diseases across 10 organs. It surpasses RADAR on 91/110 diseases (83%), RadFinder on 107/113 (95%), FlexiCT on
106/113 (94%), NV-Reason-CT on 112/113 (99%), Jolia on 109/113 (96%), Merlin on 113/113 (100%), and SPECTRE on
112/113 (99%). Disease Foundation achieves superior average disease detection AUC despite RADAR being trained on 8
times more data. These results highlight the effectiveness and data efficiency of report-supervised disease
segmentation as an alternative to contrastive pretraining. 


## Paper

<b>Disease Foundation</b> <br/>

[Pedro R. A. S. Bassi](https://scholar.google.com/citations?user=NftgL6gAAAAJ&hl=en), Szymon Płotka, [Wenxuan Li](https://scholar.google.com/citations?hl=en&user=tpNZM2YAAAAJ), Fabian Ozga, Ignacy Kolton, Timing Yang, Feng Wang, Arkadiusz Sitek, Ulas Bagci, Jiancheng Yang, [Kang Wang](https://radiology.ucsf.edu/people/kang-wang), [Yang Yang](https://scholar.google.com/citations?hl=en&user=6XsJUBIAAAAJ), [Alan L. Yuille](https://www.cs.jhu.edu/~ayuille/), [Zongwei Zhou](https://www.zongweiz.com/)* <br/>

*Johns Hopkins University, Harvard Medical School, Massachusetts General Hospital, Jagiellonian University, Northwestern University, ELLIS Institute Finland, University of California, San Francisco, Johns Hopkins Medicine* <br/>

[![Paper](https://img.shields.io/badge/Paper-arXiv-purple)](https://arxiv.org/pdf/2612.41372)
[![Models](https://img.shields.io/badge/🤗_Models-Hugging_Face-yellow)](https://huggingface.co/AbdomenAtlas/DiseaseFoundation)


## Installation

You need Linux, an NVIDIA GPU and Python 3.10.

```bash
git clone https://github.com/MrGiovanni/DiseaseFoundation && cd DiseaseFoundation
pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Download the model weights (`disease_foundation.pt`) and the prompt vectors (`prompt_bank.npz`) from
[Hugging Face](https://huggingface.co/AbdomenAtlas/DiseaseFoundation):

```bash
pip install -U huggingface_hub   # provides the hf command
hf download AbdomenAtlas/DiseaseFoundation --repo-type dataset --local-dir weights
```

## Quick start: your own CT

```bash
python infer.py --ckpt weights/disease_foundation.pt --bank weights/prompt_bank.npz --ct my_ct.nii.gz --out results/ \
  --ensemble --fits fits/disease_foundation_ensemble.json
```

The scores are in `results/my_ct/diseases.csv`, one row per organ region and disease. The `score` column is the
Disease Foundation score, as a logit.

- **Organ masks:** Disease Foundation first segments organs, then segments and detects the diseases they contain. If organ masks are already available, inference time is much faster. To use your own masks, add
  `--masks my_masks/`: a folder with one binary NIfTI per organ (for example `liver.nii.gz`, `kidney_left.nii.gz`).
- **Diseases scored:** the default disease list is `prompts/merlin_test.yaml`.

## Reproduce the Merlin official-test result

On the Merlin official test (4,990 CTs, 113 diseases, 10 organs), Disease Foundation reaches a mean AUROC of
**90**. One command reproduces it:

```bash
./reproduce.sh --weights weights/disease_foundation.pt --bank weights/prompt_bank.npz            # full official test
./reproduce.sh --weights weights/disease_foundation.pt --bank weights/prompt_bank.npz --subset   # quick check: 300 CTs
```

The script runs everything:
1. creates the Python environment;
2. downloads the Merlin test CTs and their organ masks;
3. runs Disease Foundation on every idle GPU;
4. prints the result.

| | Time | Disk | Expected |
|---|---|---|---|
| `--subset` (300 CTs) | about 1 h on 2 GPUs | about 40 GB | Disease Foundation: 91 ± 1 |
| Full official test (4,990 CTs) | about 5 h on 10 GPUs | about 0.6 TB | Disease Foundation: 90 ± 0.3 |

**Before you start:**
- Request access to the Merlin CTs on the
  [Stanford AIMI page](https://stanfordaimi.azurewebsites.net/datasets/60b9c7ff-877b-48ce-96c3-0194c8205c40).
- The script asks for your download URL once. Your typing is hidden, and the URL is never stored.

The organ masks come from [AbdomenAtlas/MerlinPlus](https://huggingface.co/datasets/AbdomenAtlas/MerlinPlus) and
need no login.

<details>
<summary><b>Script options, several GPUs or nodes, resuming</b></summary>

- `--work DIR`: where the environment, data, outputs and logs go (default `./work`).
- Without `--weights` and `--bank`, the script downloads both from Hugging Face into `--work`.
- `--gpus 0,1`: use these GPUs instead of every idle one. The number of CPU workers per GPU is chosen from the free RAM
  (about 20 GB + 7 GB per worker).
- **Resuming:** rerun the same command. Finished CTs are skipped.
- **Several nodes:** run the same command on each node, with `--shared DIR` on storage that every node can read and
  write. The first node downloads the data while the others wait; then all nodes share the CTs through `DIR`. The node
  that finishes last prints the result.

</details>

<details>
<summary><b>Running inference yourself: many CTs, options</b></summary>

```bash
# many CTs: a tab-separated list of  case_id  CT path  [mask folder]
python infer.py --ckpt weights/disease_foundation.pt --bank weights/prompt_bank.npz --list cases.tsv --out results/ \
  --ensemble --fits fits/disease_foundation_ensemble.json --workers 4

# AUROC against a label file (see "Scoring")
python score.py --pred results/ --labels labels.csv.gz --prompts prompts/merlin_test.yaml --variants score
```

- `--workers N`: CPU processes that load and crop the next CTs while the GPU works.
- `--claims FOLDER`: several processes or nodes share one case list; each CT runs once, and a rerun resumes.
- `--save_masks`, `--save_features`: also save per-prompt masks or the organ feature maps.
- `--prompts FILE`: your own disease list (see "Prompt file format").
- `--embed_model PATH`: a local Qwen3-Embedding-8B, used to encode new prompts that are missing from `prompt_bank.npz`.
- **Case ids:** use stable case ids, because the crop placement is seeded by them.

</details>

<details>
<summary><b>How it works</b></summary>

1. The CT is resampled to 1 mm and cropped around each organ (128³ voxels). Large organs are shown at a coarser
   spacing.
2. The backbone runs once per organ crop.
3. Every prompt of that organ then gets a voxel-level mask inside the organ region. A learned pooling layer turns the
   mask into one presence score per prompt.
4. A disease's final score combines its name, synonyms and related SNOMED / RadLex prompts with a small logistic
   regression: the prompt ensemble in `fits/disease_foundation_ensemble.json`. The ensemble was fitted on 6,474 CTs
   outside the Merlin test set.

</details>

<details>
<summary><b>Output files</b></summary>

`results/<case>/` holds:

| File | Content |
|---|---|
| `diseases.csv` | one row per region and disease; `score` is the Disease Foundation score (logit); the other columns are intermediate scores |
| `prompt_scores.csv` | the score of every prompt, per region |
| `crops.json` | the organ crops used, organ volumes and timings |
| `crop_logits.npz` | per-crop prompt scores |
| `masks/`, `features/` | only with `--save_masks` / `--save_features` |

</details>

<details>
<summary><b>Prompt file format</b></summary>

```yaml
liver:                                   # organ
  - code: SCTID:300331000                # disease id (merged diseases join codes with '+')
    name: liver lesion                   # the main prompt; required
    synonyms: [hepatic lesion, ...]      # optional
    snomed: ["300331000"]                # optional SNOMED CT concepts
    radlex: ["38782"]                    # optional RadLex concepts
    descendants:                         # optional: narrower SNOMED concepts and their prompts
      SCTID:93870000: ["name:hepatocellular carcinoma"]
```

Prompts are encoded with Qwen3-Embedding-8B. `prompt_bank.npz` holds the vectors of every prompt shipped here.

</details>

<details>
<summary><b>Evaluation labels: how they were built</b></summary>

`data/merlin_official_test_labels_prop.csv.gz` has one row per CT, organ region and disease code, with columns `case`
(the Merlin scan id), `organ`, `code` and `label` (1 or 0; absent means unknown). The labels come from the radiology
report of each test CT:

- **Past findings:** a finding described as past does not make a CT positive.
- **Parent diseases:** a finding also counts for its broader SNOMED parent diseases in the same organ, on the same side.
- **Negatives:** a CT is not a negative of a disease if it has a finding of the same kind, such as the same lesion
  type.
- **Diseases kept:** those with at least 20 positive CTs per side, with these exceptions.
  - Overly general diseases that only collect findings of other diseases are left out.
  - Near-duplicate diseases with the same positive CTs are reduced to one.
  - A finding coded in two ways for one organ forms one disease.
- **Prostate:** only male CTs count.

`data/official_test_cases.txt` lists the 4,990 test CTs, and `data/subset300.txt` the 300-CT quick-check subset.

**Data terms:** the labels derive from Merlin radiology reports. The Merlin data-use agreement and the MerlinPlus
licence apply (non-commercial research use).

</details>

<details>
<summary><b>Scoring protocol</b></summary>

`score.py` computes, for each organ region and disease, the AUROC over CTs with a known label. It then applies these
rules:
- an organ volume of at least 1 cm³;
- at least 20 positives;
- diseases with the same name merged;
- the left and right sides averaged.

The result averages diseases within each organ, then organs. It prints fractions, so 0.899 means 89.9.

</details>

## Citation

```
@misc{bassi2026diseasefoundation,
      title={Disease Foundation}, 
      author={Pedro R. A. S. Bassi and Szymon Płotka and Wenxuan Li and Fabian Ozga and Ignacy Kolton and Timing Yang and Feng Wang and Arkadiusz Sitek and Ulas Bagci and Jiancheng Yang and Kang Wang and Yang Yang and Alan L. Yuille and Zongwei Zhou},
      year={2026},
      eprint={2612.41372},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.41372}, 
}
```

## License

© The Johns Hopkins University. This work is licensed under
[CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/); see [LICENSE.txt](LICENSE.txt) (the same licence
as the Disease Foundation project). The Merlin CTs and the MerlinPlus masks are under their own terms; see "Data terms"
above.
