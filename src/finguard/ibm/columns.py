"""Column names shared by the IBM AML data, feature and model code."""

PAYMENT_FORMATS = ["ACH", "Bitcoin", "Cash", "Cheque", "Credit Card", "Reinvestment", "Wire"]
CURRENCIES = [
    "Australian Dollar",
    "Bitcoin",
    "Brazil Real",
    "Canadian Dollar",
    "Euro",
    "Mexican Peso",
    "Ruble",
    "Rupee",
    "Saudi Riyal",
    "Shekel",
    "Swiss Franc",
    "UK Pound",
    "US Dollar",
    "Yen",
    "Yuan",
]

# One-hot columns use the position in the lists above, for example format_0 for ACH.
FORMAT_FEATURES = [f"format_{i}" for i in range(len(PAYMENT_FORMATS))]
TX_FEATURES = [
    "amount_z",
    "hour",
    "same_bank",
    "same_account",
    "same_currency",
    *(f"paid_currency_{i}" for i in range(len(CURRENCIES))),
    *(f"received_currency_{i}" for i in range(len(CURRENCIES))),
    *FORMAT_FEATURES,
]
GRAPH_FEATURES = [
    "src_out_tx",
    "src_in_tx",
    "dst_out_tx",
    "dst_in_tx",
    "src_out_partners",
    "src_in_partners",
    "dst_out_partners",
    "dst_in_partners",
    "pair_tx",
    "pair_back_tx",
    "src_out_today",
    "dst_in_today",
    "src_out_amount_mean",
    "src_out_amount_std",
    "dst_in_amount_mean",
    "dst_in_amount_std",
]


def feature_columns(feature_set: str, payment_format: bool = True) -> list[str]:
    columns = {"tx": TX_FEATURES, "tx_graph": TX_FEATURES + GRAPH_FEATURES}
    if feature_set not in columns:
        raise ValueError(f"Unknown feature set: {feature_set}")
    dropped = [] if payment_format else FORMAT_FEATURES
    return [column for column in columns[feature_set] if column not in dropped]
