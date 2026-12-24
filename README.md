# Model Compare Studio

A web dashboard that trains and compares 20 machine learning algorithms on any CSV or Excel table you upload. Nothing is hard-coded: the app reads the column names and types from each file.

- **Frontend:** HTML, CSS and JavaScript, with Plotly.js for the charts.
- **Backend:** Python FastAPI, with scikit-learn, XGBoost, LightGBM and CatBoost.

## Files

```
D:\ML_LAB
├── webapp/
│   ├── server.py              FastAPI backend (upload, suggestions, training jobs, downloads)
│   └── static/
│       ├── index.html         page layout (5 steps)
│       ├── css/styles.css     theme (light/dark), cards, animations, mobile layout
│       └── js/
│           ├── app.js         screens, live progress, results and charts
│           ├── charts.js      Plotly.js helpers (theme-aware colors, PNG download)
│           └── icons.js       built-in SVG icons
├── ml_core/                   machine learning code
│   ├── data.py                reading, cleaning and checking files; target and column suggestions
│   ├── preprocess.py          missing values, categories, dates and free text
│   ├── models.py              the 20 algorithms (classifier and regressor versions)
│   └── training.py            splitting, training, metrics, cross-validation, feature importance
└── requirements.txt           Python packages
```

## How to run it (Windows)

You need Python 3.11 or newer. Check with `python --version`.

1. **Open a terminal in the project folder.** In VS Code, use *Terminal → New Terminal*. Or open PowerShell and run:
   ```powershell
   cd D:\ML_LAB
   ```
2. **Create a virtual environment.** Do this once only. Skip it if the `.venv` folder already exists.
   ```powershell
   python -m venv .venv
   ```
3. **Activate it.** Do this every time you open a new terminal.
   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
   .\.venv\Scripts\Activate.ps1
   ```
   The prompt now starts with `(.venv)`. *(In Command Prompt use `.venv\Scripts\activate.bat`. On macOS or Linux use `source .venv/bin/activate`.)*
4. **Install the packages.** Do this once only. It takes a few minutes.
   ```powershell
   pip install -r requirements.txt
   ```
5. **Start the server.**
   ```powershell
   uvicorn webapp.server:app --port 8000
   ```
6. **Open http://localhost:8000** in your browser.
7. **To stop it,** press `Ctrl + C` in the terminal.

Next time, you only need steps 1, 3 and 5.

## Using the app

1. **Upload:** drag a CSV or Excel file onto the upload box, or click it to browse. If a workbook has several sheets, you choose one.
2. **Preview:** check the first rows, column types, missing values and the exploration charts.
3. **Setup:**
   - Choose the target (the column to predict) and the task type.
   - Optionally choose a date column and a group column.
   - Review the columns to remove. IDs and columns that seem to contain the answer are suggested and pre-selected.
   - Choose Quick or Full training, and tick the algorithms you want.
4. **Train:** watch the progress bar and each model's tile as it finishes.
5. **Results:**
   - The best model, with a plain-English explanation.
   - A sortable leaderboard.
   - Charts in tabs.
   - Downloads for the results CSV and the best model, plus a PNG for every chart (download icon on each chart card).

Use the moon or sun button at the top right to switch between light and dark mode.

## What the app does automatically

- Removes rows where the target is empty, plus fully empty rows and columns.
- Converts numbers stored as text, and text that looks like dates.
- **Missing numbers:** filled with the median, plus a "was missing" flag.
- **Categories:** one-hot encoded if they have 30 or fewer values, target encoded if more.
- **Free text:** turned into word scores (TF-IDF).
- **Dates:** split into year, month, day, weekday, hour and a trend number.
- **80/20 split:** by time if you choose a date column, by group if you choose a group column, otherwise random (stratified for classification). All preprocessing is learned from the training rows only.
- Scales features for the models that need it (linear models, KNN, SVM, MLP, SGD).
- On large data, slow models train on a sample and are labelled in the results:

  | Model | Sample size |
  |---|---|
  | SVM | 5,000 rows |
  | Stacking | 10,000 rows |
  | KNN, MLP | 20,000 rows |
  | Gradient Boosting, Voting | 30,000 rows |
  | AdaBoost | 50,000 rows |
  | CatBoost, Bagging | 100,000 rows |

- Warns you when classes are very unbalanced.
- If a model fails, shows the reason and carries on with the others.
- Uses `random_state=42` everywhere, so results repeat.

## Results

- **Classification:**
  - Accuracy, plus precision, recall and F1 as macro and weighted averages.
  - ROC-AUC and training time.
  - Ranked by macro F1.
  - A confusion matrix for every model (click one to enlarge it with counts and percentages).
  - Precision, recall and F1 for each class.
  - A grouped bar chart of the main metrics.
  - ROC and precision-recall curves.
- **Regression:**
  - MAE, RMSE, R² and training time, ranked by RMSE.
  - Actual vs predicted, residual and error distribution graphs for every model.
- **For every task:**
  - Training time and score-vs-time charts.
  - Cross-validation of the top 5 models.
  - Feature importance and a learning curve for the best model.

Uploaded data and results are kept in memory only (the last 5 of each). Restarting the server clears them. The app works offline, because Plotly.js is served from the installed `plotly` Python package.

## Using the downloaded model in Python

The `.joblib` file contains the full pipeline: preprocessing plus model. Load it from a script in this project folder, because it needs the `ml_core` package:

```python
import joblib
import pandas as pd

bundle = joblib.load("best_model_rf.joblib")
new_data = pd.read_csv("new_rows.csv")

X = new_data[bundle["input_columns"]]
pred = bundle["pipeline"].predict(X)

if bundle["task"] == "classification":
    pred = bundle["label_encoder"].inverse_transform(pred)   # back to the original class names
print(pred)
```

## Troubleshooting

- **`uvicorn` is not recognized:** the virtual environment is not active. Repeat step 3.
- **Activate.ps1 cannot be loaded because running scripts is disabled:** run the `Set-ExecutionPolicy -Scope Process ...` line from step 3 first. It only affects that terminal window.
- **Port 8000 is already in use:** start on another port, for example `uvicorn webapp.server:app --port 8001`, and open http://localhost:8001.
- **XGBoost, LightGBM or CatBoost fails to install:** the app still works. Those three algorithms show as unavailable, and the reason appears when you hover over them.
- **Training is slow:** use Quick mode, or untick Stacking, SVM (RBF), CatBoost and Gradient Boosting.
