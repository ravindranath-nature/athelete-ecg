# ECG-PCG Signal Classification using ResNet50

## Results

```bash

Model: ephnogram_resnet50_pytorch.pth
Test Samples: 87963
Overall Accuracy: 81.41%
AUC Score: 0.9867
Results saved in: ./output

Generated Files:
  - evaluation_results.png: Main visualization plots
  - roc_curves.png: ROC curves (if applicable)
  - evaluation_report_*.txt: Detailed text report
  - sample_predictions_*.csv: Per-sample results
  - class_summary_*.csv: Per-class summary


```

## Charts

![Restult Graphs](output/evaluation_results.png)

## To run our code

- Clone this repo

```bash
git clone https://github.com/ravindranath-nature/athelete-ecg.git

cd athelete-ecg
```

- Donwload the dataset from [here](https://physionet.org/content/ephnogram/1.0.0/)

- place the dataset in a folder named ephnogram in root of the project

- create a virtual environment

```
python -m venv .env

(windows)
.env\Scripts\Activate.ps1

(mac/linux)
source ./.env/Scripts/activate
```

- install packages

- To run using pytorch

```bash
python script_torch.py
```

- To run using tensorflow

```bash
python script_tsf.py
```

- Evaluation currently available only for pytorch models

```bash
python eveluation.py
```

## A jupyter notebook also available [here](notebook.ipynb)
