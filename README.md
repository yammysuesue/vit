# Weed identification with DINOv2

**Individual project · PyTorch · 10 species · 98.77% after excluding exact cross-split duplicates**

How much can a plant classifier learn when the vision backbone stays frozen? I used Meta's pretrained DINOv2 ViT-B/14 to extract visual features and trained a multi-head attention pooling classifier.

```mermaid
flowchart LR
  A[Plant image] --> B[Frozen ViT-B/14]
  B --> C[Attention pooling]
  C --> D[Classification head]
  D --> E[10 species]
```

[Training script](train_dinov2_stage1.py) · [Inference notebook](infer_dinov2.ipynb) · [Test report](output_stage1/test_results.txt) · [Image-level predictions](predictions.csv)

## Checking the split

| Evaluation on saved predictions | Correct | Accuracy |
| --- | ---: | ---: |
| Original test directory | 162 / 164 | 98.78% |
| Excluding byte-identical images in train_val | 160 / 162 | 98.77% |

Of the 164 test images, `Goosegrass_Mod_81.jpg` and `Nutsedge_Mod_153.jpg` also appear under different names in the 3,579 training and validation files. Both were classified correctly. The second row rescores the archived predictions without retraining. Exact matching cannot rule out near duplicates or photos of the same plant.

Run `python audit_split.py` after checkout to [verify file hashes and rescore](audit_split.py) using only the Python standard library.

## Where the model struggled

Both errors in [predictions.csv](predictions.csv) were false positives for Palmer amaranth. The classifier found all 20 Palmer amaranth images, but only 20 of its 22 predictions for that species were correct. That gives **100% recall and 90.9% precision** for this class.

| True species | Predicted species | Model confidence |
| --- | --- | ---: |
| Sicklepod | Palmer amaranth | 56.48% |
| Spotted spurge | Palmer amaranth | 65.80% |

![The two test images classified as Palmer amaranth](error_analysis/misclassified_grid.png)

[Confusion matrix](confusion_matrix.csv) · [Error details](error_analysis/misclassification_details.csv)

The table follows the root predictions file and the saved test report. A [separate prediction export](output_stage1/test_predictions.csv) has the same overall accuracy but different errors. Use the root file to reproduce the class breakdown above.

## Experiment design

- **Split** — Training uses random resized crops, horizontal and vertical flips, and color jitter. Validation and test images use the same deterministic transform. The training script reserves 20% of `data/train_val` for stratified validation by default. The test images live in `data/test`.
- **Model** — Compare linear, multilayer perceptron and attention pooling heads while keeping the backbone frozen. Attention pooling is the default.
- **Evaluation** — Inspect the [training log](output_stage1/training_log.csv) and per-class results. With only 12–20 test images per class, one error can shift recall considerably. A useful next test would hold out entire collection sites.

![Training and validation curves](output_stage1/figures/training_curves.png)

## Run inference

Install Git LFS and a compatible PyTorch and torchvision pair for your hardware. From a fresh checkout:

```bash
git lfs install
git clone https://github.com/yammysuesue/vit.git
cd vit
git lfs pull
python -m pip install -r requirements.txt
python infer_dinov2.py --input data/test --has_labels --num_workers 0 --save_csv local_predictions.csv
```

The script uses [the saved classifier bundle](output_stage1/stage1_bundle.pth) and the ViT-B/14 weights in [weight/](weight/). For a single image, use `python infer_dinov2.py --input path/to/image.jpg`.

To train a new head in a separate output directory:

```bash
python train_dinov2_stage1.py --head attn_pool --seed 42 --save_dir local_run
```

The [DINOv2 source directory](dinov2/) contains the upstream code and license information.
