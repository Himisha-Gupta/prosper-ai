from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class ExpenseItem(BaseModel):
    """
    Represents an individual financial transaction, receipt line item,
    or recurring monthly bill parsed from text or multimodal inputs.
    """

    # REQUIRED: High-level classification used for 50/30/20 budget calculations
    category: str = Field(
        description=(
            "Budget category such as Housing, Utilities, Groceries, Dining Out, "
            "Entertainment, Transportation, Subscriptions, or Healthcare."
        )
    )

    # REQUIRED: Numerical transaction value in primary currency units
    amount: float = Field(
        description="Monetary cost or transaction value of the expense item."
    )

    # OPTIONAL / DEFAULTED: Binary flag used for discretionary leak detection
    is_recurring: bool = Field(
        default=False,
        description=(
            "True if this represents a regular monthly subscription or fixed "
            "recurring bill, False otherwise."
        ),
    )

    # OPTIONAL / DEFAULTED: Freeform context or vendor name
    notes: Optional[str] = Field(
        default=None,
        description=(
            "Merchant name, item description, or invoice detail (e.g., 'Netflix', "
            "'Trader Joe\\'s groceries')."
        ),
    )


class PersonalFinanceState(BaseModel):
    """
    The top-level state representation of the user's financial profile. Serves as the structured output schema for the perception stage and the primary context object passed to the reasoning agent.
    """

    # OPTIONAL: User's take-home pay per month after taxes.
    monthly_net_income: Optional[float] = Field(
        default=None,
        description=(
            "The user's total net take-home pay per month after taxes. None if not "
            "stated or unidentifiable."
        ),
    )

    # REQUIRED / DEFAULTED: Currency standard
    currency: str = Field(
        default="USD",
        description="Currency code or symbol (e.g., USD, EUR, GBP). Defaults to USD.",
    )

    # OPTIONAL: Monthly savings goal target.
    savings_goal_monthly: Optional[float] = Field(
        default=None,
        description=(
            "Target amount of money the user aims to save each month. None if unspecified."
        ),
    )

    # OPTIONAL: Total non-mortgage liabilities.
    total_debt: Optional[float] = Field(
        default=None,
        description=(
            "Total outstanding debt balance mentioned by the user (credit cards, "
            "student loans, auto loans)."
        ),
    )

    # REQUIRED CONTAINER: Aggregated list of parsed ExpenseItem objects.
    expenses: List[ExpenseItem] = Field(
        default_factory=list,
        description=(
            "A structured list of all extracted purchases, receipts, bills, or "
            "monthly expense items. NEVER include Subtotal, Tax, or Total here."
        ),
    )

    #  RECEIPT METADATA & TOTALS
    merchant_name: Optional[str] = Field(
        default=None,
        description="Store, vendor, or merchant name identified from the receipt or invoice.",
    )
    transaction_date: Optional[str] = Field(
        default=None,
        description="Date of transaction in YYYY-MM-DD or readable string format if visible.",
    )
    receipt_subtotal: Optional[float] = Field(
        default=None,
        description="Receipt subtotal before tax. None if not applicable or not present.",
    )
    receipt_tax: Optional[float] = Field(
        default=None,
        description="Total sales tax or VAT amount. None if not applicable.",
    )
    receipt_total: Optional[float] = Field(
        default=None,
        description="Final grand total charged on the receipt/bill. None if not applicable.",
    )

    # OPTIONAL: Core goal guiding the reasoning agent's advice strategy.
    primary_financial_objective: Optional[str] = Field(
        default=None,
        description=(
            "The primary financial goal stated by the user, e.g., 'Emergency Fund', "
            "'Debt Paydown', 'Cutting Discretionary Spending'."
        ),
    )

    # MANDATORY ASSIGNMENT FIELD: High-priority ambiguity tracking buffer.
    unclear_fields: List[str] = Field(
        default_factory=list,
        description=(
            "List of field names or financial data points that were ambiguous, "
            "missing, contradictory, partially obscured in images, or extracted "
            "with low confidence."
        ),
    )




class PlanTask(BaseModel):
    """One task assigned by the planner."""

    task_id: str = Field(description="Unique task identifier, such as task_1.")

    description: str = Field(description="What the executor needs to do.")

    executor: Literal["perception", "financial_analysis", "research"] = Field(
        description="Executor responsible for completing the task."
    )

    depends_on: list[str] = Field(
        default_factory=list, description="Task IDs that must be completed first."
    )


class Plan(BaseModel):
    """The planner's list of decomposed tasks."""

    tasks: list[PlanTask] = Field(
        default_factory=list, description="Tasks needed to achieve the user's goal."
    )


class AppState(BaseModel):
    """Shared application state across the planner and executors."""

    goal: str = Field(description="The user's overall request.")

    plan: Plan = Field(
        default_factory=Plan, description="The shared plan created by the planner."
    )

    completed_tasks: list[str] = Field(
        default_factory=list, description="IDs of successfully completed tasks."
    )

    task_results: dict[str, str] = Field(
        default_factory=dict, description="Executor results, indexed by task ID."
    )

    financial_state: Optional[PersonalFinanceState] = Field(
        default=None, description="Structured financial data from perception."
    )

    final_output: Optional[str] = Field(
        default=None, description="The final response combining executor results."
    )

    memory_context: list[dict] = Field(default_factory=list)

    memory_actions: list[dict] = Field(default_factory=list)

    status: Literal["planning", "executing", "completed", "failed"] = "planning"


# Extend the existing application state without modifying AppState.
class ReflexionState(AppState):
    """Application state with a record of online evaluation."""

    reflexion_log: list[dict] = Field(
        default_factory=list,
        description="Candidates, evaluations, and corrective reflections.",
    )


# Require the evaluator to return predictable, validated fields.
class ReflexionEvaluation(BaseModel):
    """Evaluation of one financial-executor response."""

    score: int = Field(ge=0, le=10, description="Response quality score from 0 to 10.")
    passed: bool = Field(
        description="Whether the response meets the acceptance criteria."
    )
    explanation: str = Field(
        description="Brief justification for the score and verdict."
    )
    feedback: str = Field(
        description="Specific corrections, or 'No correction needed'."
    )


class OutputEvaluation(BaseModel):
    """Structured evaluation of the application's final response."""

    correctness: int = Field(
        ge=0, le=2, description="Accuracy of facts, calculations, and feasibility."
    )

    grounding: int = Field(
        ge=0, le=2, description="Uses supplied information without inventing facts."
    )

    uncertainty_handling: int = Field(
        ge=0, le=2, description="Handles missing, conflicting, or impossible inputs."
    )

    task_completion: int = Field(
        ge=0, le=2, description="Addresses the request appropriately and sufficiently."
    )

    clarity: int = Field(
        ge=0, le=2, description="Provides a clear, relevant, understandable response."
    )

    reasoning: str = Field(
        min_length=1,
        description="Brief justification identifying strengths and errors.",
    )

    @property
    def score(self) -> int:
        """Calculate the total locally to prevent inconsistent totals."""
        return (
            self.correctness
            + self.grounding
            + self.uncertainty_handling
            + self.task_completion
            + self.clarity
        )
