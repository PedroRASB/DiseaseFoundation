<h1 align="center">Disease Foundation</h1>

<h3 align="center">Learning Disease Detection and Segmentation from Radiology Reports</h3>

<div align="center">

<a href="https://twitter.com/bodymaps317">
    <img src="https://img.shields.io/twitter/follow/BodyMaps?style=social" alt="Follow on Twitter" />
</a><br/>

**Subscribe us: https://groups.google.com/u/2/g/bodymaps**

</div>

<!--
<p align="center">
  <img src="documents/disease_foundation.gif" width="800"/>
</p>
-->

> [!IMPORTANT]
> **Paper and models to be released soon!**

## Disease Foundation

*Disease detection is one of the main reasons why patients undergo medical scans. Yet, most medical foundation vision-language models (VLMs) are not pretrained to detect diseases. Instead, they often learn to match entire medical images with entire radiology reports. This coarse alignment is particularly problematic in medical imaging, where a disease may occupy only a few words in a report and as little as 0.0001% of a 3D CT scan.*

Disease segmentation is a promising alternative to contrastive pretraining: it directly teaches disease detection while enforcing disease localization, improving interpretability and generalization. Segmentation surpassed classification and VLMs in fields like cancer detection. However, disease segmentation masks are scarce, while radiology reports are available at scale.

Thus, we ask: **Can large-scale, report-supervised disease segmentation support the pretraining of medical foundation VLMs?**

We introduce **Disease Foundation**, a vision-language foundation model that learns to detect and segment diseases directly from radiology reports, without requiring disease segmentation masks. Our new loss functions transform disease descriptions into constraints on disease **presence, location, and extent**, enabling the model to align high-resolution, voxel-level 3D image features with diseases and their attributes.

Trained on **127K CT scans and radiology reports (42 million images)**, Disease Foundation surpassed medical foundation VLMs trained on over 11 times more data. Externally evaluated on 94 diseases, Disease Foundation establishes a new public state-of-the-art in open-vocabulary disease detection for abdominal CT.

<!--
<p align="center">
  <img src="documents/disease_foundation_overview.png" width="800"/>
</p>
-->

## Highlights

- **127,000 CT scans and radiology reports** used for pretraining.
- Surpasses VLMs trained on **11× more data** in disease detection.
- **No disease segmentation masks required for pretraining.**
- **High-resolution, 3D features aligned with language.**
- **Detects** diseases, **segments** diseases, and supports **report generation**.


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
