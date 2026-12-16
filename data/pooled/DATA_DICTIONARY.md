# Data dictionary

## transactions.csv.gz
| Column | Type | Meaning |
|---|---|---|
| split | text | train / validation / threshold / test (chronological within source) |
| source | text | paysim or momtsim |
| step | int | Source-native simulation step (1 step = 1 hour; clocks differ between sources) |
| hour_of_day | int | step mod 24 |
| txn_type | text | Harmonised type: CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER (MoMTSim DEPOSIT->CASH_IN, WITHDRAWAL->CASH_OUT) |
| source_txn_type | text | Original type name in the source |
| counterparty_type | text | Customer, Merchant_or_Agent, Bank (from recipient ID format) |
| amount | float | Transaction amount in the simulator's currency unit (not converted to SLE) |
| amount_band | text | Within-source quintile of amount, edges fitted on train rows (Q1_lowest..Q5_highest) |
| sender_balance_before / _after | float | Sender balance before / after the transaction |
| recipient_balance_before / _after | float | Recipient balance before / after the transaction |
| sender_prior_txn_count | int | Transactions by the same sender in earlier steps |
| sender_hours_since_last | int | Steps since the sender's previous earlier-step transaction (-1 = none) |
| sender_prior_mean_amount | float | Mean amount of the sender's earlier-step transactions (0 = none) |
| pair_prior_txn_count | int | Earlier-step transactions from this sender to this recipient |
| recipient_prior_txn_count | int | Earlier-step transactions received by the recipient |
| sender_token | text | Salted pseudonymous sender account token; not a model feature |
| is_fraud | int | 1 = fraud, 0 = legitimate (source label) |

Derived at training/prediction time (not stored): sender/recipient balance change, sender/recipient balance
error (before - amount - after), amount_to_sender_balance.

Feature sets: **pre_authorisation** = source, txn_type, counterparty_type, amount, hour_of_day,
sender_balance_before, amount_to_sender_balance. **post_transaction** = pre_authorisation + all after-balances,
recipient balances, changes and errors. The **_history** variants of both add the account-history columns above
plus amount_to_sender_prior_mean (amount / sender_prior_mean_amount, -1 when there is no history).

## simulated_demographics.csv.gz (SIMULATED, audit only)
| Column | Meaning |
|---|---|
| sender_token, source | Join keys |
| first_step | Step of the account's first observed transaction |
| transactions | Number of transactions by the account |
| first_balance_percentile | Within-source percentile of sender balance at first transaction (drives scenario B) |
| simA_sex / simA_residence / simA_income_band | Scenario A: independent draws (female 50.8%, rural 59.1%, income terciles) |
| simB_sex / simB_residence / simB_income_band | Scenario B: probabilities linked to first_balance_percentile (see manifest) |
| transfer_share_percentile | Within-source percentile of the account's share of TRANSFER transactions (drives scenario C) |
| simC_sex / simC_residence / simC_income_band | Scenario C: probabilities linked to transfer_share_percentile (see manifest) |
