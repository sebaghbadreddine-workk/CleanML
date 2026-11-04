import numpy as np
import pandas as pd

np.random.seed(42)
n = 1000

monthly_vals = np.random.exponential(scale=45, size=n) + 20
total_vals = np.random.exponential(scale=1200, size=n) + 100
discount_vals = np.random.uniform(0, 30, size=n)

monthly = [f"${v:,.2f}" if np.random.rand() > 0.08 else np.nan for v in monthly_vals]
total = [f" {v:,.1f} " if np.random.rand() > 0.05 else np.nan for v in total_vals]
discount = [f"{v:.1f}%" if np.random.rand() > 0.1 else np.nan for v in discount_vals]

df = pd.DataFrame({
    'customer_id': [f"CUST_{i:05d}" for i in range(n)],
    'age': np.random.choice([np.nan, 21, 35, 45, 58, 62, 70, 29, 33, 41], size=n),
    'monthly_charges': monthly,
    'total_spent': total,
    'tenure_months': np.random.randint(1, 72, size=n).astype(float),
    'contract_type': np.random.choice(['Month-to-month', 'One year', 'Two year'], size=n, p=[0.55, 0.25, 0.20]),
    'payment_method': np.random.choice(['Electronic check', 'Mailed check', 'Bank transfer', 'Credit card', np.nan], size=n, p=[0.3, 0.2, 0.2, 0.2, 0.1]),
    'credit_score': np.random.normal(loc=650, scale=100, size=n),
    'discount_rate': discount,
    'support_calls': np.random.poisson(lam=1.5, size=n),
    'churn': np.random.choice([0, 1], size=n, p=[0.74, 0.26])
})

df.to_csv('data/customer_churn_mixed.csv', index=False)
print('Generated data/customer_churn_mixed.csv successfully:')
print(df[['monthly_charges', 'total_spent', 'discount_rate']].head(4))

