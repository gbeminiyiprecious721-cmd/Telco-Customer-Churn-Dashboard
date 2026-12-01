# Telco Customer Churn Dashboard

**Which telecom customers are about to leave, and what would it cost?** A churn analysis of 7,043 customers: 26.5% churned, putting about **$139K of monthly revenue ($1.67M a year) at risk**. Customers on month-to-month contracts churn **15 times more often** than those on two-year contracts.

**[Open the live dashboard](https://telco-churn-precious-awolade.streamlit.app/)** · If the app is asleep, click "Yes, get this app back up!" and allow a minute or two. The AI assistant runs in rule-based demo mode on the live app.

![Executive overview with churn rate, revenue at risk and top churn drivers](docs/images/executive-overview.png)

## What the data shows

| Finding | Value |
|---|---|
| Overall churn rate | **26.54%** (1,869 of 7,043 customers) |
| Revenue at risk | **$139,131 a month** ($1,669,570 a year), the monthly charges of customers who churned |
| Month-to-month vs two-year contracts | 42.71% vs 2.83% churn |
| Highest-risk payment method | Electronic check, 45.29% |
| Highest-risk internet service | Fiber optic, 41.89% |
| Highest-risk tenure | First 12 months, 47.44% |

**Who to act on first:** new customers on month-to-month contracts paying by electronic check on fiber. A contract-upgrade or auto-pay offer aimed at that group targets the highest-churn segments in the data.

![Churn rate by contract, payment method, internet service and tenure](docs/images/business-analytics.png)

## Can churn be predicted?

Two models were compared on a stratified 20% held-out test set (1,407 customers, 374 of whom churned). Always predicting "no churn" would score 73.4% accuracy.

| Model | Accuracy | ROC-AUC | Churner precision | Churner recall |
|---|---|---|---|---|
| Logistic Regression | **79.8%** | **0.836** | **0.654** | **0.511** |
| Random Forest | 76.4% | 0.807 | 0.563 | 0.505 |

Logistic Regression is the better model on every measure here. It identifies about half of the customers who churn, and about two in three of the customers it flags do churn. Neither model has been tuned or set to a business cost threshold, so treat this as a baseline comparison, not a finished retention model. The Random Forest row is what the deployed app shows. Random Forest results shift slightly between runs and library versions (a local run gave 76.1%, 0.806 and churner recall 0.489), and Logistic Regression leads on every measure in both.

![Model comparison table with the recommendation banner](docs/images/ml-model-comparison.png)

![Random Forest feature importance and confusion matrix](docs/images/ml-feature-importance.png)

## Dashboard pages

| Page | What it answers |
|---|---|
| Executive Overview | How big is the churn problem, and what should we do first? KPI cards, revenue at risk, top retention recommendations. |
| Business Analytics | Which segments churn most: contract, payment method, internet service, tenure? Includes a tenure by contract heatmap. |
| Customer Behaviour | How do tenure and monthly charges differ for churned and retained customers? |
| Machine Learning | How do Logistic Regression and Random Forest compare? Metrics, confusion matrices, ROC curves, feature importance and coefficients. |
| AI Business Assistant | Summarise churn drivers, turn a plain-English question into a read-only DuckDB query, or explain one customer's risk. Uses Google Gemini when a key is set; otherwise a rule-based demo mode. |

| Customer Behaviour | AI Business Assistant |
|---|---|
| ![Tenure and monthly charges distributions](docs/images/customer-behaviour.png) | ![AI Business Assistant in demo mode](docs/images/ai-assistant.jpg) |

## Project structure

```
Telco-Customer-Churn-Dashboard/
├── app.py                          # Streamlit application
├── requirements.txt                # Python dependencies
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── docs/
│   └── images/                     # Screenshots used in this README
├── .streamlit/
│   └── config.toml                 # Theme
├── LICENSE
└── README.md
```

## Tech stack

| Technology | Purpose |
|---|---|
| Python 3.10+ | Core language |
| Streamlit | Web application |
| Plotly | Interactive charts |
| Pandas, NumPy | Data preparation |
| DuckDB | In-process SQL analytics (nine named queries) |
| Scikit-learn | Logistic Regression and Random Forest pipelines |
| Google Gemini | Optional AI insights and natural-language to SQL (`google-generativeai`) |

## Run it locally

```bash
git clone https://github.com/gbeminiyiprecious721-cmd/Telco-Customer-Churn-Dashboard.git
cd Telco-Customer-Churn-Dashboard
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`. The dataset is already in `data/`, so no download is needed.

### Optional: use Gemini in the AI assistant

The AI Business Assistant runs in rule-based demo mode by default. To try Gemini, create a key at [Google AI Studio](https://aistudio.google.com/app/apikey), run the app locally and paste the key into the **Google Gemini API Key** box at the top of the AI Business Assistant page. The key is read from that box only (not from an environment variable or a secrets file), (`google-generativeai` is already in `requirements.txt`). Only enter a key in a copy you run yourself, not in a public deployment.

## Dataset

| Property | Detail |
|---|---|
| Source | IBM Telco Customer Churn sample dataset, via [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) |
| Rows | 7,043 customers (11 with a blank `TotalCharges` are dropped before modelling) |
| Features | 21 columns: demographics, services, billing |
| Target | `Churn`, Yes or No |

The CSV is included in this repository so the app runs as is. Check the source's terms before reusing the data elsewhere.

## Limitations

- One dataset, one time period, one train/test split. There is no cross-validation or tuning.
- Churner recall is about 51%, so about half of the customers who leave are not flagged.
- The data shows association, not cause. A discount on contract upgrades is a hypothesis to test, not a proven fix.
- Revenue at risk is the monthly charges of customers who churned. It is revenue, not profit.

## Full report

A longer write-up of the method, models and recommendations: [project report (Zerve)](https://app.zerve.ai/report/4cf27dfd-b005-4965-ad4e-03d7f305fcba).

## License

MIT. See [LICENSE](LICENSE).

## Author

Gbeminiyi Precious A.
