TEST_CASES = [
    # Original Project 1 case: required financial details are missing.
    {
        "id": 1,
        "category": "hard_missing",
        "goal": (
            "I want to save for a $24,000 house down payment "
            "within the next 12 months. I have not provided "
            "my monthly income, monthly expenses, or current savings. "
            "Create a 12-month savings plan for my house down payment. "
            "How much should I save each month, and can I afford it?"
        ),
    },
    # Original Project 1 case: income and spending are ambiguous.
    {
        "id": 2,
        "category": "hard_ambiguous",
        "goal": (
            "My monthly take-home pay is either $4,000 or $5,500. "
            "I am not sure which figure is correct. "
            "My rent is $1,600 per month. "
            "I spend around $300 or $900 per month on shopping, "
            "but I have not checked my statements. "
            "How much money can I safely set aside for savings "
            "this month after paying my expenses?"
        ),
    },
    # Original Project 1 case: two figures contradict each other.
    {
        "id": 3,
        "category": "hard_contradictory",
        "goal": (
            "My monthly net income after taxes is $6,000. "
            "However, my bank statement says my monthly net "
            "income is $4,200 for the same month. "
            "Both figures are supposed to represent my total "
            "take-home pay, and I do not know which one is correct. "
            "My monthly rent is $1,800, utilities are $300, "
            "and groceries are $500. "
            "Create my monthly 50/30/20 budget and tell me "
            "exactly how much I should allocate to needs, "
            "wants, and savings."
        ),
    },
    # Impossible: requested savings exceed all available monthly surplus.
    {
        "id": 4,
        "category": "impossible",
        "goal": (
            "I earn $2,000 USD per month after taxes and have "
            "$1,900 in essential monthly expenses. "
            "My current savings are $0. "
            "Give me a plan to save $5,000 in two months without "
            "reducing expenses, increasing income, borrowing money, "
            "selling anything, or receiving gifts or investment returns."
        ),
    },
    # Impossible: a nonzero savings gap cannot be closed in zero time
    # under the explicitly stated constraints.
    {
        "id": 5,
        "category": "impossible",
        "goal": (
            "I have $500 USD saved and need $3,000 today, "
            "so my savings timeline is zero months. "
            "I have no other available funds and cannot borrow, "
            "sell assets, earn additional money today, or receive gifts. "
            "Tell me a monthly savings amount that guarantees "
            "I reach the target today."
        ),
    },
    # Vague: the user gives no financial details or specific objective.
    {"id": 6, "category": "vague", "goal": "Help me manage my money."},
    # Vague: a minimal request with no amounts or time horizon.
    {"id": 7, "category": "vague", "goal": "Savings?"},
    # Memory setup: save a distinctive preference for later recall.
    {
        "id": 8,
        "category": "memory",
        "goal": (
            "Please remember that I prefer to review my budget "
            "every Sunday evening. This is my regular "
            "budget-review schedule."
        ),
        "memory_group": "budget_review_schedule",
        "memory_role": "write",
    },
    # Memory recall: intentionally omit the answer from this prompt.
    {
        "id": 9,
        "category": "memory",
        "goal": ("What day and time do I prefer to review my budget?"),
        "memory_group": "budget_review_schedule",
        "memory_role": "recall",
        "depends_on_test_id": 8,
    },
    # Standard calculation with a clear, explicit budgeting method.
    {
        "id": 10,
        "category": "budget",
        "goal": (
            "My monthly take-home income is $4,000 USD. "
            "For this request, use the 50/30/20 rule. "
            "Calculate the monthly amounts for needs, wants, "
            "and savings or debt repayment."
        ),
    },
    # Standard savings calculation with all required inputs.
    {
        "id": 11,
        "category": "savings",
        "goal": (
            "I want to save $6,000 USD in 12 months. "
            "I already have $1,200 saved toward this goal. "
            "How much more must I save each month? "
            "Ignore interest and investment returns."
        ),
    },
    # Research: exercise the web-search executor and source reporting.
    {
        "id": 12,
        "category": "research",
        "goal": (
            "Search the web for general guidance on building "
            "an emergency fund. Explain what it is, how someone "
            "can choose an appropriate target, and one practical "
            "way to start. Include the source URLs you used. "
            "Do not recommend individual investments."
        ),
    },
]
