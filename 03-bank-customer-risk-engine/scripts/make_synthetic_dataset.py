"""Regenerate the notebooks' synthetic customer/transaction data and labels on CPU.

Replays, without sentence-transformers, the seeded generators in
notebooks/01_Client_Embeddings.ipynb (customers, numpy legacy RNG seed 42),
02_Product_Embeddings.ipynb (transactions, Python random seed 42) and the
assign_label rule in 03_Risk_Decision_Model.ipynb. The output is one row per
transaction joined to its customer's fields, i.e. the same 500 labelled pairs
the embedding models were trained and evaluated on.

verify() checks the result against values printed in the committed notebook
outputs (class balance, first label rows, distinct customers), so drift in the
generators or library RNG behaviour is caught instead of silently producing a
different dataset.

Example:
    python scripts/make_synthetic_dataset.py --output data/synthetic_pairs_v1.csv
"""
import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd

EMPLOYMENT_TYPES = ['Employed', 'Self-employed', 'Retired', 'Unemployed']

PRODUCTS = [
    {'product_id': 'PROD_001', 'type': 'Personal Loan',     'min_amount': 1_000,    'max_amount': 50_000,   'min_term': 12,  'max_term': 84,  'base_rate': 8.5,  'collateral': False, 'risk_level': 'Medium'},
    {'product_id': 'PROD_002', 'type': 'Mortgage',          'min_amount': 50_000,   'max_amount': 800_000,  'min_term': 120, 'max_term': 360, 'base_rate': 4.2,  'collateral': True,  'risk_level': 'Low'},
    {'product_id': 'PROD_003', 'type': 'Car Loan',          'min_amount': 5_000,    'max_amount': 80_000,   'min_term': 24,  'max_term': 84,  'base_rate': 6.9,  'collateral': True,  'risk_level': 'Low'},
    {'product_id': 'PROD_004', 'type': 'Business Loan',     'min_amount': 10_000,   'max_amount': 500_000,  'min_term': 12,  'max_term': 120, 'base_rate': 7.5,  'collateral': True,  'risk_level': 'High'},
    {'product_id': 'PROD_005', 'type': 'Credit Card',       'min_amount': 500,      'max_amount': 30_000,   'min_term': 1,   'max_term': 1,   'base_rate': 19.9, 'collateral': False, 'risk_level': 'Medium'},
    {'product_id': 'PROD_006', 'type': 'Student Loan',      'min_amount': 1_000,    'max_amount': 60_000,   'min_term': 60,  'max_term': 120, 'base_rate': 5.5,  'collateral': False, 'risk_level': 'Medium'},
    {'product_id': 'PROD_007', 'type': 'Home Equity Loan',  'min_amount': 10_000,   'max_amount': 250_000,  'min_term': 60,  'max_term': 180, 'base_rate': 5.8,  'collateral': True,  'risk_level': 'Low'},
    {'product_id': 'PROD_008', 'type': 'Payday Loan',       'min_amount': 100,      'max_amount': 2_000,    'min_term': 1,   'max_term': 3,   'base_rate': 36.0, 'collateral': False, 'risk_level': 'Very High'},
    {'product_id': 'PROD_009', 'type': 'Overdraft',         'min_amount': 100,      'max_amount': 10_000,   'min_term': 1,   'max_term': 12,  'base_rate': 15.0, 'collateral': False, 'risk_level': 'Medium'},
    {'product_id': 'PROD_010', 'type': 'Investment Loan',   'min_amount': 5_000,    'max_amount': 200_000,  'min_term': 12,  'max_term': 60,  'base_rate': 9.0,  'collateral': True,  'risk_level': 'High'},
]

RISK_LEVELS = {'Low': 0, 'Medium': 1, 'High': 2, 'Very High': 3}

# Printed in the committed outputs of 03_Risk_Decision_Model.ipynb.
EXPECTED = {
    'n_rows': 500, 'approved': 167, 'rejected': 333, 'distinct_customers': 305,
    'first_rows': [  # client_idx, txn_idx, approved, default_prob, adj_rate
        (114, 0, 1, 0.189, 4.68), (279, 1, 0, 0.550, 10.62), (47, 2, 0, 0.750, 7.30),
        (287, 3, 0, 0.550, 10.81), (214, 4, 1, 0.161, 8.99),
    ],
}


def generate_customers(n=500):
    """notebooks/01_Client_Embeddings.ipynb, cell 4 (after np.random.seed(42))."""
    df = pd.DataFrame({
        'customer_id':       ['CUST_{:04d}'.format(i) for i in range(n)],
        'age':               np.random.randint(22, 70, n),
        'annual_income':     np.random.randint(20_000, 200_000, n),
        'credit_score':      np.random.randint(300, 850, n),
        'account_balance':   np.random.randint(500, 100_000, n),
        'num_credit_cards':  np.random.randint(0, 8, n),
        'employment_years':  np.random.randint(0, 40, n),
        'employment_type':   np.random.choice(EMPLOYMENT_TYPES, n),
        'num_prev_loans':    np.random.randint(0, 10, n),
        'previous_default':  np.random.choice([0, 0, 0, 1], n),
        'monthly_expenses':  np.random.randint(500, 8_000, n),
        'num_dependents':    np.random.randint(0, 5, n),
    })
    df['debt_to_income'] = (df['monthly_expenses'] * 12 / df['annual_income']).round(2)
    return df


def generate_transactions(n=500):
    """notebooks/02_Product_Embeddings.ipynb, cell 5 (after random.seed(42))."""
    rows = []
    for i in range(n):
        prod = random.choice(PRODUCTS)
        amount = random.randint(prod['min_amount'], prod['max_amount'])
        term = random.randint(prod['min_term'], prod['max_term'])
        rate = round(prod['base_rate'] + random.uniform(-1.0, 2.0), 2)
        rows.append({
            'transaction_id': 'TXN_{:04d}'.format(i),
            'customer_id':    'CUST_{:04d}'.format(random.randint(0, 499)),
            'product_id':     prod['product_id'],
            'product_type':   prod['type'],
            'amount':         amount,
            'term_months':    term,
            'interest_rate':  rate,
            'collateral':     prod['collateral'],
            'risk_level':     prod['risk_level'],
        })
    return pd.DataFrame(rows)


def assign_label(client_row, txn_row):
    """notebooks/03_Risk_Decision_Model.ipynb, cell 5 (unchanged rule)."""
    score = int(client_row['credit_score'])
    income = int(client_row['annual_income'])
    dti = float(client_row['debt_to_income'])
    default = int(client_row['previous_default'])
    amount = int(txn_row['amount'])
    rate = float(txn_row['interest_rate'])
    prod_risk = RISK_LEVELS.get(txn_row['risk_level'], 1)
    if score < 500:
        return 0, 0.75, rate + 4.0
    if default == 1 and score < 650:
        return 0, 0.60, rate + 3.0
    if dti > 0.6:
        return 0, 0.55, rate + 2.5
    if amount > income * 5:
        return 0, 0.50, rate + 2.0
    base_prob = max(0.01, (800 - score) / 800)
    default_prob = min(0.95, base_prob + prod_risk * 0.05 + dti * 0.1)
    adj_rate = rate + (800 - score) / 200 + prod_risk * 0.25
    return 1, round(default_prob, 3), round(adj_rate, 2)


def build():
    np.random.seed(42)
    customers = generate_customers(500)
    random.seed(42)
    transactions = generate_transactions(500)
    records = []
    for i, txn in transactions.iterrows():
        matches = customers.index[customers['customer_id'] == txn['customer_id']]
        if len(matches) == 0:  # never happens: every CUST id 0..499 exists
            raise AssertionError(f"Unknown customer {txn['customer_id']}")
        ci = int(matches[0])
        approved, default_prob, adj_rate = assign_label(customers.iloc[ci], txn)
        records.append({'client_idx': ci, 'txn_idx': i, 'approved': approved,
                        'default_prob': default_prob, 'adj_rate': adj_rate})
    labels = pd.DataFrame(records)
    pairs = (labels.join(transactions, on='txn_idx')
             .merge(customers, on='customer_id', how='left', validate='many_to_one'))
    return pairs


def verify(pairs):
    assert len(pairs) == EXPECTED['n_rows']
    assert int(pairs['approved'].sum()) == EXPECTED['approved']
    assert int((1 - pairs['approved']).sum()) == EXPECTED['rejected']
    assert pairs['customer_id'].nunique() == EXPECTED['distinct_customers']
    head = [(int(r.client_idx), int(r.txn_idx), int(r.approved), round(float(r.default_prob), 3),
             round(float(r.adj_rate), 2)) for r in pairs.head(5).itertuples()]
    assert head == EXPECTED['first_rows'], head
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, default=Path('data/synthetic_pairs_v1.csv'))
    args = parser.parse_args()
    pairs = build()
    verify(pairs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(args.output, index=False, lineterminator='\n')
    print(f'Wrote {len(pairs)} rows ({pairs["customer_id"].nunique()} customers) to {args.output}; '
          'matches committed notebook outputs')


if __name__ == '__main__':
    main()
