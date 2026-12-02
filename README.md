<h1 align="center">Disease Foundation</h1>

<h3 align="center">Learning Disease Detection and Segmentation from Radiology Reports</h3>

<div align="center">

<a href="https://twitter.com/bodymaps317">
    <img src="https://img.shields.io/twitter/follow/BodyMaps?style=social" alt="Follow on Twitter" />
</a><br/>

**Subscribe us: https://groups.google.com/u/2/g/bodymaps**

</div>

<p align="center">
  <img src="documents/teaser.png" width="100%" alt="Disease Foundation overview"/>
</p>

> [!IMPORTANT]
> **Paper and models to be released soon!**

## Disease Foundation

*Disease detection is one of the main reasons why patients undergo medical scans. Yet, most medical foundation vision-language models (VLMs) are not pretrained to detect diseases. Instead, they often learn to match entire medical images with entire radiology reports. This coarse alignment is particularly problematic in medical imaging, where a disease may occupy only a few words in a report and as little as 0.0001% of a 3D CT scan.*

Disease segmentation is a promising alternative to contrastive pretraining: it directly teaches disease detection while enforcing disease localization, improving interpretability and generalization. Segmentation has surpassed classification and VLMs in tasks such as cancer detection. However, **disease segmentation masks are scarce, while radiology reports are available at scale.**

Thus, we ask: **Can large-scale, report-supervised disease segmentation support the pretraining of medical foundation VLMs?**

We introduce **Disease Foundation**, a vision-language foundation model that learns to detect and segment diseases directly from radiology reports, without requiring disease segmentation masks. Our new loss functions transform disease descriptions into constraints on disease **presence, location, and extent**, enabling the model to align high-resolution, voxel-level 3D image features with diseases and their attributes.

Trained on **127K CT scans and radiology reports (42 million images)**, Disease Foundation surpassed medical foundation VLMs trained on 11 times more data. Externally evaluated on 94 diseases, Disease Foundation establishes a new public state-of-the-art in open-vocabulary disease detection for abdominal CT.

## Highlights

- **127,496 CT scans and radiology reports** used for pretraining.
- Surpasses VLMs trained on **11× more data** in disease detection.
- **+14 percentage points in disease detection AUC** over alternative VLMs trained on the same dataset.
- **No disease segmentation masks required for pretraining.**
- **High-resolution, 3D features aligned with diseases and their attributes.**
- **Detects** diseases, **segments** diseases, and supports **report generation**.

### State-of-the-art disease detection across 94 diseases

<p align="center">
  <img src="documents/radar.png" width="800" alt="Disease detection AUC across 94 diseases on TestVerse"/>
</p>

Disease Foundation surpasses leading medical foundation VLMs in the detection of 94 diseases across 10 organs. On external validation (TestVerse), Disease Foundation surpasses RADAR on 54/88 diseases (61%), Merlin on 78/94 (83%), and SPECTRE on 83/94 (88%). Disease Foundation achieves superior average disease detection AUC despite RADAR being trained on 11 times more data. These results highlight the effectiveness and data efficiency of report-supervised disease segmentation as an alternative to contrastive pretraining.

## Paper

<b>Disease Foundation</b> <br/>

[Pedro R. A. S. Bassi](https://scholar.google.com/citations?user=NftgL6gAAAAJ&hl=en), Szymon Płotka, [Wenxuan Li](https://scholar.google.com/citations?hl=en&user=tpNZM2YAAAAJ), Timing Yang, Fabian Ozga, Ignacy Kolton, Feng Wang, [Yang Yang](https://scholar.google.com/citations?hl=en&user=6XsJUBIAAAAJ), [Kang Wang](https://radiology.ucsf.edu/people/kang-wang), Arkadiusz Sitek, Jiancheng Yang, Ulas Bagci, [Alan L. Yuille](https://www.cs.jhu.edu/~ayuille/), [Zongwei Zhou](https://www.zongweiz.com/)* <br/>

*Johns Hopkins University, Harvard Medical School, Massachusetts General Hospital, Jagiellonian University, University of California San Francisco, ELLIS Institute Finland, Northwestern University, Johns Hopkins Medicine* <br/>

![Paper](https://img.shields.io/badge/Paper-Coming_Soon-purple)
![Models](https://img.shields.io/badge/🤗_Models-Coming_Soon-yellow)

## Stay Tuned

- [ ] Release paper
- [ ] Release pretrained model checkpoints

Subscribe to our [BodyMaps mailing list](https://groups.google.com/u/2/g/bodymaps) to receive updates.
