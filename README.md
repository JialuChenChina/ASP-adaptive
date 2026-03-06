## Example Results
Typical output for node classification (Cora):
```
===== cora =====
knn graph exists
knn graph built
85.15 0.76
```
Where the first value is mean accuracy (%) and the second is std deviation.

Typical output for link prediction (Cora):
```
===== cora =====
knn graph exists
knn graph built
AUC 0.9807 AP 0.9732
```
Where AUC and AP are mean values over 10 runs.

## Notes
- For reproducibility, set SEED and K as per your experiment.
- All dependencies are listed in code/requirements.txt with exact versions.
# ASP-adaptive

## Installation
Install dependencies:
```bash
pip install -r code/requirements.txt
```

This repo is Pytorch implemention of “Unifying Attribute and Structure Preservation for Enhanced Graph Contrastive Learning”.

## Files
```
   .
    ├── code                           # Codes
    │   ├── eval.py                    # The toolkits for evaluation for node classification task.
    │   ├── evaluate.py                # The toolkits for evaluation for link prediction task.
    │   ├── model.py                   # Code for building up model.
    │   ├── run.sh                     # Reproduce the results reported in our paper.
    │   ├── train.py                   # Training process for node classification.
    │   ├── train_link.py              # Training process for link prediction.
    │   └── utils.py                   
    │
    ├── data                           # Datasets
    └── knn                            # Generated KNN graph
```
## Usage
**Command for node classification task on Cora dataset**
```bash
python train.py \
    --dataset=cora  \
    --SEED=0 \
    --K=1 \
    --lr_p=0.001 \
    --wd_p=0.0001 \
    --num_epochs=500 \
    --num_hidden=256 \
    --tau1=1.2 \
    --l1=1.0 \
    --metric='jaccard' \
    --optimizer='adam' \
    --drop_edge_rate=0.1 \
    --drop_kg_edge_rate=0.2
```

**Command for link prediction task on Cora dataset**
```bash
python train_link.py \
    --dataset=cora  \
    --SEED=0 \
    --K=100 \
    --lr_p=0.001 \
    --wd_p=0.0001 \
    --num_epochs=500 \
    --num_hidden=256 \
    --tau1=0.2 \
    --l1=1.0 \
    --metric='jaccard' \
    --optimizer='adam' \
    --drop_edge_rate=0.1 \
    --drop_kg_edge_rate=0.2 \
    --task='link'
```

    ## Results
    Node classification:
    Example output:
    ```
    ===== cora =====
    knn graph exists
    knn graph built
    85.15 0.76
    ```
    Mean accuracy (%) and std deviation.

    Link prediction:
    Example output:
    ```
    ===== cora =====
    knn graph exists
    knn graph built
    AUC 0.9807 AP 0.9732
    ```
    Mean AUC and AP over 10 runs.

    ## Notes
    - Set SEED and experiment parameters for reproducibility.
    - All dependencies are listed in code/requirements.txt with exact versions.
