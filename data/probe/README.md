# Probe set (author-written, NOT a real-world dataset)

`probe_messages.csv` holds 24 short messages (12 spam/scam, 12 legitimate) that the
project author wrote by hand to imitate SMS patterns that are common today but rare
in the 2011 training corpus: parcel-delivery and toll-payment smishing, account
phishing links, "Hi Mum" impersonation, one-time passwords, payment receipts and
ride-hailing notifications. Phone numbers, links and brands are illustrative only.

It is used only as a qualitative *temporal-drift probe* (Section 7 of the report).
It is far too small for reliable metrics and is never used for training or model selection.
