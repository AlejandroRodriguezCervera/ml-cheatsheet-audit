# Plan for the second exam: images, texts and tables with a million rows

Written and pushed on 24 December 2026, before running any model on these datasets. Code was timed with shuffled labels and
checked on made-up data (drawn shapes, invented phrases, a formula), so no result was seen.

The first exam (ten rules, 125 problems) is closed. Its grade does not change. This is a separate exam, with ten other
rules and its own grade.

## The rules

They are in [`rules.yaml`](src/chuleta/part2/rules.yaml), with the source of each one.

| | Rule | What is compared |
|---|---|---|
| 1 | For images, use a convolutional network | small net from scratch vs XGBoost on pixels, up to 4,000 images |
| 2 | With few images, use a pretrained network | frozen ResNet-18 + linear vs net from scratch, 100 and 500 images |
| 3 | With few images, use data augmentation | the same net with and without it, 100 and 500 images |
| 4 | For text, fine-tune a transformer | fine-tuned E5-small vs TF-IDF + logistic, 2,000 texts |
| 5 | With few texts, start with naive Bayes | naive Bayes vs logistic, 50 and 200 texts |
| 6 | With few texts, do not fine-tune | linear on frozen E5-small vs fine-tuning it, 50 and 200 texts |
| 7 | With millions of rows, neural networks win | neural net vs XGBoost, a million rows |
| 8 | More data beats a better algorithm | linear with a million rows vs XGBoost with ten thousand |
| 9 | More than 100,000 rows: linear model with SGD | SGD vs XGBoost, a million rows |
| 10 | LightGBM is faster than XGBoost | seconds for the same number and size of trees, a million rows |

The advice in rule 6 comes from a course on images. It is usually repeated for text, and that is how it is tested.

## The data

14 image collections, 14 text collections (four in Spanish) and 10 tables with more than a million rows. All of them, with
source and licence, are in [`data.yaml`](src/chuleta/part2/data.yaml). They were chosen by hand to cover different fields,
with an open licence and downloadable without an account. Fuel prices, Barcelona noise and Madrid contracts were also in the
first exam, with other rows or another question.

- Images: 6,500 at most from each collection, 32 x 32 pixels (64 x 64 if the original is larger). Pretrained networks see
  them at 224 x 224, which is what they were made for.
- Texts: 6,000 at most, without duplicates, three words or more. Networks read the first 128 word pieces; TF-IDF reads all.
- Images and texts keep the ten most frequent classes, without those under 1 %. Up to 2,000 images or 1,000 texts are kept
  for testing. Three repeats with small samples, two with large ones.
- Big tables: 1,000,000 rows to train and 100,000 to test, that never share a dealer, day, station, postcode or place. Two
  repeats. Categories with more than 30 values become the average target of the category, computed on other rows. Every
  model gets the same table.

## The models

- Classic models on images and texts choose their setting by cross-validation. XGBoost on pixels uses 300 trees and fixed
  settings, like the nets.
- The net from scratch has three residual blocks (480,000 weights) and at least 600 training steps.
- The transformer is multilingual E5-small. Fine-tuning takes 4 passes and at least 150 steps, with its table of word pieces
  fixed. DINOv2-small and a linear model on pixels are run as a reference and not judged.
- On big tables every family gets three settings and keeps the best one on a tenth of the training rows.
- Rule 10 runs alone on the machine, with 4 threads, three times: 300 trees of 255 leaves, 255 bins.

## How it is judged

- With the same `stats.py`: 2 % margin, 95 % bootstrap interval, one vote per dataset.
- Images and texts are scored with balanced accuracy; tables with ROC AUC or R². They are turned into a 0 to 1 scale where 0
  is not looking at the data and 1 is the best model of that dataset and size (for big tables, of any size).
- Rule 10 uses the logarithm of the ratio of times, so the 2 % margin is 2 % of time.
- A model that crashes scores like the baseline.
- The grade is the number of confirmed rules out of ten, whatever it is.

## Known limits

- There is no graphics card. Nets are small and images too, so this says nothing about training large networks. Rules 1, 3, 4
  and 7 could come out differently with more computing power.
- These are public collections. The pretrained networks may have seen some of them, above all Wikipedia. ResNet-18 learnt
  from ImageNet, which has cats and dogs like those in Oxford Pets.
- Ten to fourteen datasets per rule give wide intervals. A rule can end up unproven for that reason.
- Speed depends on the version and the processor: XGBoost 3.5, LightGBM 4.7 and four cores.
