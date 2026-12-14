# Ford & Volkswagen Used Car Price Predictor

An interactive Streamlit app for exploring UK used-car listings from Ford and Volkswagen (~33,000 cars) and predicting a car's resale price with a machine-learning model.

**[Live demo →](https://jaredf96-used-car-predictor.streamlit.app)**

The demo is hosted on Streamlit Community Cloud, which puts apps to sleep after 12 quiet hours — the first load after an idle period takes about 30 seconds to wake up.

## Features

- **Visualizations tab** — compare the two brands side by side: cars per model, average price by year, MPG by fuel type, transmission mix, and best models within a chosen price range, all filterable by dataset and price.
- **Predictions tab** — pick a model, transmission, fuel type, year, mileage, tax, MPG, and engine size, and get a predicted price from a trained random forest.

## Model

A scikit-learn `Pipeline` (StandardScaler + OneHotEncoder → `RandomForestRegressor(min_samples_leaf=5)`) trained on the combined, cleaned datasets. Evaluated on a held-out 20% test split:

- **Mean Absolute Error:** ~£986
- **R²:** 0.950

Data cleaning (shared by the app and the training notebook): strip stray whitespace from categorical values, drop rows with missing numeric fields, and drop rows with an engine size of 0 or an MPG of 5 or less. In these files an engine size of 0 marks an unknown size (all 66 such rows are petrol, diesel or hybrid cars with ordinary MPG), and the MPG rule removes a single reading of 0.3.

## Project structure

| File | Purpose |
|---|---|
| `app.py` | The Streamlit app |
| `Ford_and_Volkswagen_used_car_price_prediction.ipynb` | Trains and evaluates the model, saves it with joblib |
| `ford_and_Volkswagen_price_predictor.pkl` | Trained model (~12 MB, joblib-compressed) |
| `ford.csv`, `vw.csv` | Used-car listings (model, year, price, transmission, mileage, fuel type, tax, MPG, engine size) |

## Run it

```bash
python3 -m venv venv
venv/bin/pip install -r requirements.txt
venv/bin/streamlit run app.py
```

The model file is included, so no training is needed. To retrain, run the notebook — it regenerates `ford_and_Volkswagen_price_predictor.pkl` in place.
