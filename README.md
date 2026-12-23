# IsoCal

**From short probes to full galleries: Length calibration and neighborhood refinement for gait recognition**

This repository provides the **first-pass IsoCal matcher and calibration scripts**
described in the manuscript. The optional second pass, **IsoCal+**, refines the
ranking using the local neighborhood and is not included in this release.

IsoCal matches a short probe to full-length gallery sequences without retraining
the gait encoder. Each enrollment stores the full embedding and two averages of
short-window embeddings. At query time, the probe length determines which
gallery prototypes to compare and how to calibrate the probe. No other probes
are needed.

The evaluation scripts cover fixed-length probes on CCPG, Gait3D and SUSTech1K.
The release includes a feature exporter, a low-memory scoring
path, an OpenGait silhouette adapter and synthetic tests. Datasets, pretrained
encoders, checkpoints, per-subject features and private manifests are not bundled.

## Quick start

Run these commands from the repository root in a Python environment. The
reference environment uses Python 3.9, PyTorch 2.0.1 and NumPy 1.23.5.

```sh
python -m pip install -r requirements.txt
python -m examples.demo
python -m unittest discover -s tests -v
```

The demo creates synthetic feature sequences in memory. It prints the target
gallery indices `[7, 3, 10]` and the nearest neighbors for all six matchers. It
does not download data or models. Add `--device cuda` to use a CUDA build of
PyTorch.

## Match frozen embeddings

```python
import torch
from isocal import Gallery, encode_anchors, probe_window, score

# encode(clip) returns a frozen [channels, parts] tensor.
def retrieve(enrollment_sequences, query, encode, length, upper):
    anchors = [encode_anchors(seq, encode) for seq in enrollment_sequences]
    gallery = Gallery(*(torch.stack(group) for group in zip(*anchors)))
    probe = encode(probe_window(query, length)).unsqueeze(0)
    distances = score(probe, gallery, length=length, upper=upper)
    return distances['isocal'][0].argsort()
```

In repeated use, build `gallery` once. `score` accepts arrays or tensors of
shape `[Q, D, P]` and three aligned `[G, D, P]` gallery anchors. It returns
six `[Q, G]` CPU tensors. Lower distances are better. Group probes by length;
each probe is normalized separately, including when scored in a batch.

| Output | Comparison |
| --- | --- |
| `euclidean`, `cosine` | Raw probe and full gallery, averaged over parts |
| `lct` | Length-conditioned moment transport to the full gallery |
| `jmgp` | Original probe and jointly matched gallery prototypes |
| `dual` | Equal fusion of LCT and JMGP, with uniform part weights |
| `isocal` | Dual-space distances with sharpness-guided part reliability (SPR) |

For cross-view protocols, `same_view` is a Boolean `[Q, G]` mask used **only
for SPR**. The evaluator separately excludes the diagonal when computing
cross-view rank-1. For Gait3D, leave the mask unset.

## Evaluate a dataset

See [feature preparation and protocols](docs/evaluation.md) for manifest fields,
encoder integration, cache layout, checkpoint settings and aggregation rules.
Use one cache per encoder and dataset. For example, starting from a trusted
TorchScript encoder and local NumPy sequences:

```sh
python -m isocal.evaluation.extract CCPG data/ccpg.csv checkpoints/encoder.pt cache/ccpg
python -m isocal.evaluation.run CCPG cache/ccpg --output runs/ccpg.json
```

For existing caches:

```sh
python -m isocal.evaluation.run Gait3D features/gait3d.npz --device cuda --output runs/gait3d.json
python -m isocal.evaluation.run SUSTech1K cache/sustech --device cuda --batch-size 32 --part-block 16 --output runs/sustech.json
```

`--batch-size` limits probes scored together on the device. `--query-block`
limits the number of rows retained in the host distance matrices. With 128 or
more parts, the default is to process 16 parts at a time. This path first
accumulates branch means over **all** parts, then recomputes blocks for fusion.
It trades computation for memory without changing the normalization domain.

## First-pass results reported in the manuscript

Percentages averaged across encoders and probe lengths (2, 4, 8, 16, 30 frames):

| Dataset | Metric | Encoders | Euclidean | Cosine | LCT | JMGP | Dual | IsoCal |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CCPG | Rank-1 | 8 | 40.49 | 49.81 | 52.40 | 50.71 | 52.29 | **52.48** |
| Gait3D | Rank-1 | 5 | 13.13 | 15.18 | 16.73 | 17.00 | 17.52 | **17.54** |
| Gait3D | mAP | 5 | 10.64 | 12.17 | 13.43 | 13.03 | 13.70 | **13.75** |
| SUSTech1K | Rank-1 | 5 | 31.06 | 42.44 | 44.20 | 43.29 | 44.26 | **44.50** |

Across the 90 dataset-encoder-length settings, IsoCal gains 2.41 percentage
points over cosine on average (87 wins) and 0.34 points over LCT (60 wins).
The effect of fusion varies by encoder. These are benchmark summaries, not
outputs of the synthetic example.

## Verification and scope

The reference scorer was checked against archived CCPG-Dev25 results for
GaitBase, GaitSet, GaitPart, BigGait and both BiggerGait variants. All 480
protocol-level rank-1 values agreed at two decimal places (six encoders, five
lengths, four protocols and four shared methods: Euclidean, cosine, Dual and
IsoCal). This check used existing embeddings. The table above was aggregated
from the original test reports, not a new extraction of all test sequences.

The release covers the main fixed-length protocol. The separate track
segmentation experiments, hardware timings and backbone training pipelines
are outside its scope. Obtain datasets and model assets from their providers
under the applicable access terms. Keep biometric data and derived features
out of version control.
