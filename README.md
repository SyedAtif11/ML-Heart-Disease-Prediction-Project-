# Lab Assignment 03 — Heart Disease Predictor via WhatsApp
### Model: SVM (from mid-project) | Dataset: Heart Disease (heart.csv)
---

## Project Structure

```
lab3/
├── app.py               ← Flask webhook (Twilio receives WhatsApp messages here)
├── preprocessing.py     ← Parses & validates CSV input from user
├── train_and_save.py    ← Trains SVM (from mid-project), saves model.pkl + scaler.pkl
├── heart.csv            ← Dataset (303 rows, 13 features + target)
├── requirements.txt     ← Python dependencies
└── artifacts/
    ├── model.pkl        ← Saved SVM (from mid-project) classifier
    ├── scaler.pkl       ← Saved StandardScaler
    ├── confusion_matrix.png
    └── feature_importances.png
```

---

## Step-by-Step Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train & Save the Model
Place `heart.csv` in the `lab3/` folder, then run:
```bash
python train_and_save.py
```
This will:
- Train a baseline + tuned SVM (from mid-project)
- Print accuracy & classification report for both
- Save `artifacts/model.pkl` and `artifacts/scaler.pkl`
- Generate `confusion_matrix.png` and `feature_importances.png`

### 3. Start the Flask App
```bash
python app.py
```
Flask runs on `http://localhost:5000`

### 4. Expose via ngrok
In a **new terminal**:
```bash
ngrok http 5000
```
Copy the `https://xxxx.ngrok-free.app` URL.

### 5. Configure Twilio Sandbox
1. Go to [Twilio Console](https://console.twilio.com/)
2. Messaging → Try it Out → Send a WhatsApp Message
3. Join the sandbox: send `join <your-code>` to **+1 415 523 8886**
4. In Sandbox Settings → set **"When a message comes in"** webhook to:
   ```
   https://xxxx.ngrok-free.app/whatsapp
   ```
   Method: `HTTP POST`

### 6. Test on WhatsApp
Send a message to the Twilio sandbox number with 13 comma-separated values:

```
63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1
```

**Expected reply:**
```
🔴 Prediction: Heart Disease Detected
Class index  : 1
Confidence   : 87.50%

⚠️  This is an ML model output, not medical advice.
```

**For help / feature order, send:**
```
help
```

---

## Feature Order (must match training)

| # | Feature   | Description                          | Range      |
|---|-----------|--------------------------------------|------------|
| 1 | age       | Age in years                         | 29–77      |
| 2 | sex       | Sex (1=male, 0=female)               | 0 or 1     |
| 3 | cp        | Chest pain type                      | 0–3        |
| 4 | trestbps  | Resting blood pressure (mm Hg)       | 94–200     |
| 5 | chol      | Serum cholesterol (mg/dl)            | 126–564    |
| 6 | fbs       | Fasting blood sugar > 120 mg/dl      | 0 or 1     |
| 7 | restecg   | Resting ECG results                  | 0–2        |
| 8 | thalach   | Max heart rate achieved              | 71–202     |
| 9 | exang     | Exercise-induced angina              | 0 or 1     |
|10 | oldpeak   | ST depression induced by exercise    | 0.0–6.2    |
|11 | slope     | Slope of peak exercise ST segment    | 0–2        |
|12 | ca        | # major vessels (0–4) colored by fluoroscopy | 0–4 |
|13 | thal      | Thalassemia                          | 0–3        |

---

## Model Details

| Parameter         | Baseline RF     | Tuned RF              |
|-------------------|-----------------|-----------------------|
| n_estimators      | 100 (default)   | 200                   |
| max_depth         | None (default)  | 8                     |
| min_samples_split | 2 (default)     | 5                     |
| min_samples_leaf  | 1 (default)     | 2                     |
| max_features      | sqrt (default)  | sqrt                  |
| class_weight      | None            | balanced              |

---

## Error Handling

| User Input         | Bot Reply                                      |
|--------------------|------------------------------------------------|
| Wrong count        | `❌ Expected 13 values, got N.`               |
| Non-numeric value  | `❌ Value #X ('abc') is not a valid number.`  |
| `help` / `?`       | Feature order guide                            |
