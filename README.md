# Bayesian LSTM Weather Forecasting with PyTorch

![Python](https://img.shields.io/badge/Python-3.14.4%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-EE4C2C)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

A probabilistic deep learning pipeline built in **PyTorch** that forecasts daily mean temperatures (`TMK`) from historical **Deutscher Wetterdienst (DWD)** observations—outputting both point predictions and **calibrated 95% confidence intervals**.

![Forecast Chart](forecast_chart.png)

---

## Key Results

Evaluated on unseen test sequences from DWD historical climate records:

| Metric | Result | Target / Benchmark |
| :--- | :--- | :--- |
| **Test RMSE** | **2.19 °C** | Low daily forecast error |
| **95% Confidence Interval Coverage** | **95.9 %** | ~95.0 % (Well-calibrated uncertainty) |

---

## Why Bayesian Deep Learning?

Standard neural networks output a single deterministic number (e.g., *"Tomorrow will be 14.2°C"*) without indicating whether the forecast is certain or volatile. This project captures both types of uncertainty in pure PyTorch:

* **Epistemic Uncertainty (Model Uncertainty):** Achieved via **Monte Carlo (MC) Dropout**, keeping dropout layers active across 100 stochastic forward passes at inference time.
* **Aleatoric Uncertainty (Data Noise):** Achieved via a dual-head architecture predicting both the mean (μ) and log-variance ($\log \; \sigma^2$), trained with **Gaussian Negative Log-Likelihood (`GaussianNLLLoss`)**.

---

## Project Pipeline

1. **Automated DWD Data Ingestion & Cleaning:** Parses historical and recent daily climate summaries (`TMK`), sanitizes DWD missing-sensor flags (`-999`), and interpolates gaps to preserve daily sequence continuity.
2. **Preprocessing & Window Engineering:** Applies Z-score standardization (`StandardScaler`) and constructs sliding windows of past daily temperatures.
3. **Custom Sequence Inference:** Allows users to input any recent multi-day temperature sequence in the final notebook cell to generate next-day predictions with 95% error margins.
---

## Repository Structure

```text
├── forecast_chart.png                             # Test predictions with 95% confidence bands
├── tp_model.ipynb                                 # End-to-end Jupyter Notebook (data, training, evaluation, live inference)
├── produkt_klima_tag_19370101_20251231_05717.csv  # DWD-Data from a weatherstation located in Wuppertal
├── requirements.txt                               # Python dependencies
├── LICENSE                                        # MIT License
└── README.md                                      # Project documentation
```

---

## Quickstart

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Joey4W/Bayesian-LSTM-Weather-Forecasting-with-PyTorch.git
   cd Bayesian-LSTM-Weather-Forecasting-with-PyTorch
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the notebook:**
   Open `tp_model.ipynb` in Jupyter Notebook or VS Code and run all cells top-to-bottom.

---

## Data Attribution & License

* **Weather Data:** Provided by the [Deutscher Wetterdienst (DWD) Climate Data Center (CDC)](https://dwd.de).
* **License:** This project is licensed under the [MIT License](LICENSE).