# Reading the named-pickup training snapshot

The frozen X5 training set has 5,000 tables, two instructions per table, 68 possible target IDs, 10,000 demonstrations and 1,400,975 frames at 25 Hz. The 1,400 and 5,340 pools are nested prefixes in the [training roster](../../results/recipes/inventory.csv). Adding them to the 10K pool again duplicates data. Keep each table's trajectories in the same split.

The [38-entry file manifest](../../configs/x5-10k.sha256) pins the archived bytes. The X5 training snapshot is outside the code and weight releases. No dataset license or access is granted here. Use the following commands once you have an authorized source. The repository ID and commit are supplied by the dataset distributor. The optional downloader asks the Hub for the listed files only.

```bash
source common/env.sh
dataset="$BASE/datasets/X5-10k"
"$V/python" scripts/dataset/snapshot.py "$dataset" --repo "$X5_REPO" --revision "$X5_REVISION"
# Local files only
python3 scripts/dataset/snapshot.py "$dataset"
"$V/python" scripts/dataset/verify.py --dataset "$dataset" --full
```

The snapshot check uses Python 3.11. The numeric and video reader needs [the data dependencies](../../requirements/data.txt). The full check reads all numeric episodes and a selection of images. It can consume packed camera streams, with no need to expand the 30,000 video files. The original training snapshot has no standalone benchmark test split.

```bash
"$V/python" scripts/dataset/verify.py --dataset "$dataset" \
  --extra "$RUN/named9000/dataset2" --index-out "$BASE/outputs/joint.jsonl"
```

Add each certified new batch exactly once. Local task indices differ between batches. `JointX5` remaps tasks and `Pi05Frames` prevents a prediction window from crossing episode boundaries. Keep a new combined index outside the original dataset.
