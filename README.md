# Titanic Survival Explorer

A small Streamlit app that displays a decision tree's prediction for hypothetical passenger settings. It uses a saved scikit-learn pipeline, including imputation and encoding. The model is cached with `st.cache_resource`.

## Run locally

Use Python 3.14 and install the pinned dependencies.

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

The included `model.joblib` was trained with `python train.py`. The script uses the included Seaborn Titanic data, an 80/20 stratified split and random_state=42. The held-out accuracy was 77.65%, MSE 0.2235, and confusion matrix [[101, 9], [31, 38]]. The majority baseline scored 61.45%.

## Deploy

On Streamlit Community Cloud, select this repository, branch `main`, and entrypoint `app.py`. Choose Python 3.14 in Advanced settings to match the training environment. No secrets are required.

## Limitations

This is an educational historical model trained on 891 passengers. A single test split is noisy, and relatives or ticket groups may appear in both splits. Leaf probabilities may be poorly calibrated. The interface accepts hypothetical values only and does not collect names or contact details. Load only trusted joblib files.

Data source: https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv

## Live app

https://titanic-survival-app-2tpcg7qptq6c2yvbufyugm.streamlit.app/

## Prediction screenshot

![Titanic prediction in Streamlit](prediction.jpg)
