# Baseline and source decisions

Research checked on 2026-10-11. These are implementation choices and related work, not reproduced accuracy claims.

| Source | Relevance and treatment |
| --- | --- |
| [Big Broiler release and preprocessing](https://github.com/decide-ugent/big-broiler-dataset) | Released actions/postures, normalized boxes, 25 FPS, canonical TAS ID splits. Its follow-up benchmark is under review; do not invent unpublished baseline numbers. |
| [DINOv3 official code](https://github.com/facebookresearch/dinov3) | Recent visual representation baseline. Use frozen ViT-S/16 features for all primary heads; its small variant is a candidate, not a proven broiler optimum. |
| [DINOv2 official code](https://github.com/facebookresearch/dinov2) | Established small-feature reference to distinguish temporal gains from backbone changes. |
| [Lightweight SAM 3/DINOv3 livestock monitoring, 2026](https://arxiv.org/abs/2604.27128) | Related individual-livestock embeddings and edge compression work on pigs. Its task/device differs from continuous broiler TAS on Orin Nano; use as related work, not directly comparable accuracy. |
| [OnlineTAS, NeurIPS 2024](https://github.com/QingZhong1996/OnlineTAS) | Published online-TAS comparator. Its upstream reproduction is separate from the implemented controlled TCN/Transformer baselines; do not equate an online label with zero lookahead without auditing its feature pipeline. |
| [Boundary/segment regularization, CVPR Workshops 2026](https://openaccess.thecvf.com/content/CVPR2026W/SAUAFG/html/Mitsuoka_Combining_Boundary_Supervision_and_Segment-Level_Regularization_for_Fine-Grained_Action_Segmentation_CVPRW_2026_paper.html) | Recent architecture-independent loss direction. Primary experiments retain shared CE; auxiliary losses are not claimed reproduced here. |
| [Mamba-2](https://github.com/state-spaces/mamba) | Published SSD recurrence, short causal conv and selective parameters. Single-group PyTorch implementation plus optional upstream scan kernel, with parity gate. |
| [Gated DeltaNet](https://github.com/NVlabs/GatedDeltaNet), [FLA](https://github.com/fla-org/flash-linear-attention) | Gated matrix-state delta correction; reference step plus optional FLA training scan. This is the original Gated DeltaNet family from the plan, not an automatic migration to Gated DeltaNet-2. |
| [MambaMOT, ICASSP 2025](https://arxiv.org/abs/2403.10826), [author publications](https://hsiangwei0903.github.io/publications/) | Motion-prediction/association work, distinct from behavior segmentation. No verified released code repository was found; omitted from mandatory execution per project decision. |
| [ByteTrack](https://github.com/ifzhang/ByteTrack), [OC-SORT](https://github.com/noahcao/OC_SORT), [TrackEval](https://github.com/JonathonLuiten/TrackEval) | Fixed-detection comparison and standard MOT evaluation. Source code stays in ignored remote checkouts; revisions/detection hashes are recorded. |

“DINO” in the primary feature pipeline means self-supervised DINOv2/v3 image representations. Grounding DINO/DETR-style DINO detection is a different model/task and is not substituted into the temporal architecture comparison.

The selected lightweight deployment comparison is a separately trained MobileNetV3 feature-cache variant. Keeping a common encoder within each temporal experiment isolates sequence architecture. Comparing DINO versus MobileNet requires a separate representation ablation, not mixed features in a main table.

## Licensing and citation records

The Big Broiler README states that the dataset/preprocessing are AGPL-3.0 and requests citation of Cardoen et al., CV4Animals 2025. Preserve its actual license/citation when acquiring it. DINOv3 has its own model terms/access requirements; DINOv2 and timm/upstream tracking sources have their own licenses. The downloader records source/revision, and no third-party source, data or weights are vendored into this repository. Use the actual acquired version's license and BibTeX in the paper rather than assuming a uniform project license.

The temporal implementations are newly authored research modules informed by the published operators. They are deliberately explicit about grouping, normalization, feedforward blocks, reference-vs-optimized kernels and causal evaluation. They are not pretrained language-model reproductions or claims of exact reproduction of every original model training recipe.
