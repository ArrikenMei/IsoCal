# Feature preparation and evaluation

Use the official test partition for each dataset. Preserve the original sequence
order within a track. For CCPG and SUSTech1K, use the same inventory of aligned
RGB and silhouette sequences when comparing encoders. Do not mix development
and test rows in one cache.

## Frozen encoders

The matcher takes embeddings in `[D, P]` order, where `D` counts channels and
`P` counts parts. The paper uses 256 channels per part. Checkpoint descriptions
below identify the training source and iteration, not new training runs.

| Encoder | Input | Parts | Checkpoint | Evaluation |
| --- | --- | ---: | --- | --- |
| GaitBase | Silhouette | 16 | Gait3D DA, 60k | All three |
| GaitSet | Silhouette | 62 | CASIA-E, 60k | CCPG, Gait3D |
| GaitPart | Silhouette | 16 | CASIA-E, 120k | CCPG, Gait3D |
| DeepGaitV2 | Silhouette | 16 | CCPG, 60k | All three |
| SwinGait3D | Silhouette | 16 | CCPG, 20k | CCPG, Gait3D |
| BigGait | RGB | 16 | CCPG, 40k | CCPG, SUSTech1K |
| BiggerGait-Group | RGB | 192 | CCPG, 30k | CCPG, SUSTech1K |
| BiggerGait-Single | RGB | 384 | CCPG, 30k | CCPG, SUSTech1K |

Use the encoder's own preprocessing and frozen inference head. The example
below assumes `model` is an initialized, checkpoint-loaded OpenGait model.
The adapter accepts aligned `uint8` silhouettes `[T,64,64]` or `[T,1,64,64]`,
crops ten columns on each side, divides by 255 and reads the inference
embedding. For DeepGaitV2, select the pre-BN embedding (`use_emb2: false`).

```python
from examples.opengait_silhouette import silhouette_encoder
from isocal.evaluation.extract import export_cache

encode = silhouette_encoder(model, device='cuda')
export_cache('CCPG', 'data/ccpg.csv', 'cache/gaitbase', encode)
```

For RGB or a custom backbone, provide `encode(clip)` returning a `[D, P]`
PyTorch tensor. Apply any model-specific normalization inside this callback.
When splitting frame-wise feature extraction into chunks, reassemble frame
features before temporal pooling. Splitting a temporally coupled encoder can
change its output. The matcher itself never chunks the time dimension.

## Export from sequences

The exporter reads one time-first NumPy `.npy` array per CSV row. Paths are
relative to the manifest directory unless absolute. Keep manifests local. A
header and one example row per dataset format are shown below. Each real
manifest needs all gallery and probe groups.

CCPG and SUSTech1K:

```csv
id,path,type,view
example,tracks/example.npy,U1_D1,090_01
```

Gait3D:

```csv
id,path,is_probe
example,tracks/example.npy,0
```

Set `is_probe` to `1` for sequence keys in the official Gait3D `PROBE_SET`
and `0` otherwise. Match the key `identity-camera-sequence` exactly, including
leading zeros. Use only the test identities.

The CLI accepts a **trusted** TorchScript model with input `[1,T,...]` and
output `[1,D,P]`. It adds the batch axis but preserves the NumPy input dtype.
The model must support variable lengths and include its preprocessing. Use a
new directory for each export; partial exports have no `complete` marker.

```sh
python -m isocal.evaluation.extract Gait3D data/test.csv checkpoints/encoder.pt cache/test --device cuda --lengths 2 4
python -m isocal.evaluation.run Gait3D cache/test --device cuda --lengths 2 4 --output runs/test.json
```

Without `--lengths`, both commands use 2, 4, 8, 16 and 30 frames. A probe starts
at `max(0, floor((T-L)/2))`; short sequences repeat cyclically. For each short
gallery anchor, average the embeddings of up to eight windows. Round evenly
spaced starts between zero and `max(0, T-L)` to the nearest integer, using no
more windows than distinct starts.

## Existing features

Supply a NumPy `.npz` archive or an export directory containing individual
`.npy` files and a `complete` text file naming the dataset. All fields share
the same first axis. Use Unicode strings or integers for IDs and Unicode
strings for types and views. Object arrays and pickled data are not supported.

| Key | Shape | Meaning |
| --- | --- | --- |
| `ids` | `[N]` | Identity labels for scoring, not for calibration |
| `types`, `views` | `[N]` each | CCPG and SUSTech1K sequence labels |
| `is_probe` | `[N]` | Gait3D Boolean split |
| `full_embs` | `[N,D,P]` | Full-length gallery embedding |
| `win_mean_2`, `win_mean_8` | `[N,D,P]` each | Short gallery anchors |
| `probe_2`, `probe_4`, ... | `[N,D,P]` each | One probe array per requested length |

Rows unused by a role may be zero, but a CCPG track can have different roles
in different protocols. The exporter takes the union of active roles and
also records `seq_lens`. It stores embeddings with 128 or more parts in FP16
and others in FP32. Scoring uses FP32. For large caches, prefer a directory:
the evaluator can memory-map its arrays instead of unpacking full NPZ fields.

## Scoring conventions

The upper interpolation knot is fixed before retrieval: **89** frames for CCPG
(unlabeled test inventory), **95** for Gait3D and **87** for SUSTech1K (gallery
medians). For another inventory, pass `--upper` explicitly. Interpolate each
prototype in log length before computing the centroid and arithmetic mean of
centered L2 radii per part. The radius floor is `1e-5`.

Each Euclidean and centered cosine branch is divided by its own per-probe mean
over the entire gallery and all parts, floored at `1e-6`. SPR uses the sorted
Dual distances at indices `0`, `N//4`, `N//2` and `3*N//4` for each part. For
cross-view protocols, replace same-view distances with `1e9` before sorting,
keeping the original gallery size `N`. With exponent one, the unnormalized
weight is `(median - minimum) / max(IQR, 1e-6) + 0.001`. Normalize by the sum
over parts plus `1e-8`.

| CCPG protocol | Gallery types | Probe types |
| --- | --- | --- |
| CL | `U1_D1`, `U2_D2`, `U3_D3` | `U0_D0_BG`, `U0_D0` |
| UP | `U0_D3` | `U3_D3` |
| DN | `U1_D1` | `U1_D0` |
| BG | `U0_D0` | `U0_D0_BG` |

CCPG uses the view prefix before the first underscore. SUSTech1K uses the full
view label, `00-nm` as gallery and all other conditions as probes. For both,
rank separately within each gallery view. Average rank-1 over different gallery
views, then over probe views. Gait3D ranks the full gallery and skips probes
with no positive gallery entry when computing rank-1 and mAP.

## Read the report

`by_length["4"]["protocols"]["CL"]["isocal"]["R1"]` is the CCPG four-frame
CL percentage. `by_length["4"]["mean"]["isocal"]["R1"]` averages the four
protocol percentages. For Gait3D and SUSTech1K there is a single `Overall`
entry. Gait3D also returns `mAP`.

For each dataset, average the per-length means over all five lengths and then
over its encoders. For the pooled comparison, use one difference per
dataset-encoder-length combination: 40 from CCPG, 25 from Gait3D and 25 from
SUSTech1K. Do not average the three dataset means with equal weight or subtract
rounded table cells to reconstruct the pooled gain.
