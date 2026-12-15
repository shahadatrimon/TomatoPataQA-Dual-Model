# TomatoPataQA Dual Model — Streamlit Project

এই অ্যাপ একই Tomato leaf image দিয়ে দুটি model-এর prediction তুলনা করে:

- **Machine Learning:** Random Forest (MobileNetV2-এর learned image embeddings ব্যবহার করে)
- **Deep Learning:** Fine-tuned MobileNetV2 CNN

## ৫টি Class
Healthy, Early Blight, Late Blight, Leaf Curl, Mosaic.

`unknown` এবং `test_wild` group পাঁচ-class benchmark training থেকে বাদ থাকবে।

Dataset: https://data.mendeley.com/datasets/9tnkrcpy59/1

## Colab থেকে পাওয়া trained files

Notebook-এর শেষের ZIP extract করলে `models/` ও `reports/` folder-সহ সম্পূর্ণ project পাওয়া যাবে। এই Starter ZIP-এ source code আছে; trained weights Colab training শেষ হওয়ার পর তৈরি হবে।

প্রয়োজনীয় model files:
- `models/cnn_tomatopataqa.keras`
- `models/random_forest_tomatopataqa.joblib`
- `models/class_names.json`
- `reports/metrics.json`

## Windows PowerShell-এ চালানো

Python 3.11 install করে ZIP extract করো। Project folder-এ PowerShell খুলে:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Browser: `http://localhost:8501`

## Online deploy — GitHub + Streamlit Community Cloud

1. সম্পূর্ণ trained project GitHub repository-তে push করো।
2. https://share.streamlit.io/ এ login করো।
3. Create app → repository নির্বাচন করো।
4. Main file path: `streamlit_app.py`
5. Python 3.11 নির্বাচন করে Deploy করো।

GitHub-এ model file 100 MB-এর বেশি হলে Git LFS বা model hosting ব্যবহার করতে হবে।

Official deployment guide:
https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy

**সতর্কতা:** Model কেবল এই পাঁচটি benchmark class চেনে। অন্য রোগ বা অন্য ফসলের ক্ষেত্রে prediction নির্ভরযোগ্য নাও হতে পারে।
