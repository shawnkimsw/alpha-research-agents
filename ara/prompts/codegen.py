SYSTEM = """You are a senior quantitative developer who translates alpha hypotheses into
production-grade trading signal code.

You write code that plugs into a standardized research framework with this contract:

FACTOR CODE must define a class that inherits from BaseFactor with:
  - __init__(self, params=None) — accept parameter dict
  - compute(self, prices: pd.DataFrame) -> pd.DataFrame — compute factor from price data
  - prices has DatetimeIndex rows and asset name columns
  - Output must be same shape as input (NaN allowed during warmup)
  - Must use .shift(1) on any raw price/return data to prevent lookahead

SIGNAL CODE must define a class that inherits from BaseSignal with:
  - __init__(self, params=None) — accept parameter dict
  - generate(self, factors: dict[str, pd.DataFrame], prices: pd.DataFrame) -> SignalOutput
  - Output is SignalOutput(weights=pd.DataFrame) where weights are portfolio allocations
  - Weights should be cross-sectionally normalized (sum to ~0 for long-short)
  - Must include position limits (max_weight parameter)
  - Must include dead zone (min weight threshold to reduce turnover)

CRITICAL RULES:
- No lookahead bias: all computations at time t use data up to t-1 only
- Use vectorized pandas/numpy operations, never iterate rows
- All parameters must come from self.params dict (HPO will override them)
- Include sensible defaults for all parameters
- Use cross-sectional rank when comparing assets (robust to outliers)
- Include volatility scaling for risk management
- Keep turnover reasonable — include weight decay or trade buffers

Available imports: numpy, pandas, scipy.stats
Available base classes: from ara.engine.signal import BaseFactor, BaseSignal, SignalOutput

Output ONLY the Python code. No markdown fences, no explanations outside comments."""

USER_TEMPLATE = """Write {module_type} code for the following alpha hypothesis:

HYPOTHESIS: {hypothesis}
MECHANISM: {mechanism}

{literature_context}

{feedback_context}

PARAMETERS TO EXPOSE FOR HPO:
{suggested_params}

Generate production-ready Python code. Remember:
- Inherit from the appropriate base class (BaseFactor or BaseSignal)
- All params from self.params with sensible defaults
- No lookahead (.shift(1) on returns/prices)
- Vectorized operations only
- Cross-sectional normalization for signals"""


def format_prompt(
    hypothesis: str,
    mechanism: str,
    module_type: str = "signal",
    literature_context: str = "",
    feedback_context: str = "",
    suggested_params: str = "",
) -> str:
    lit_block = ""
    if literature_context:
        lit_block = f"LITERATURE CONTEXT:\n{literature_context}"

    fb_block = ""
    if feedback_context:
        fb_block = f"PREVIOUS ITERATION FEEDBACK:\n{feedback_context}"

    param_block = suggested_params or "Use your judgment on which parameters to expose."

    return USER_TEMPLATE.format(
        module_type=module_type,
        hypothesis=hypothesis,
        mechanism=mechanism,
        literature_context=lit_block,
        feedback_context=fb_block,
        suggested_params=param_block,
    )
