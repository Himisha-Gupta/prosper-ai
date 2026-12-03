from math import isfinite

from mcp.server.fastmcp import FastMCP

prosper_mcp = FastMCP("Prosper AI Tools")


@prosper_mcp.tool(name="search_financial_information")
def search_financial_information_mcp(query: str) -> str:
    """
    Search the web for general personal finance information such as
    budgeting methods, savings strategies, and financial concepts.
    This tool should not be used for live stock prices, trading,
    investment recommendations, or market predictions.
    """

    from ddgs import DDGS

    try:
        if not query or not query.strip():
            return "Error: A search query is required."

        restricted_terms = [
            "stock price",
            "share price",
            "buy stock",
            "sell stock",
            "trading signal",
            "crypto price",
        ]

        if any(term in query.lower() for term in restricted_terms):
            return (
                "This tool does not provide live stock-market, "
                "cryptocurrency, or trading information."
            )

        results = list(DDGS().text(query, max_results=3))

        if not results:
            return "No relevant search results were found."

        formatted_results = []

        for i, result in enumerate(results, start=1):
            title = result.get("title", "No title")
            body = result.get("body", "No description")
            url = result.get("href", "No URL")

            formatted_results.append(f"{i}. {title}\n" f"{body}\n" f"Source: {url}")

        return "\n\n".join(formatted_results)

    except Exception as e:
        return f"Web search failed: {str(e)}"


@prosper_mcp.tool(name="calculate_budget")
def calculate_budget_mcp(monthly_net_income: float) -> str:
    """
    Calculate a 50/30/20 monthly budget from the user's monthly
    net income.

    Returns suggested allocations for needs, wants, and
    savings/debt repayment.
    """
    try:
        if not isfinite(monthly_net_income) or monthly_net_income <= 0:
            return "Error: Monthly net income must be greater than zero."

        needs = monthly_net_income * 0.50
        wants = monthly_net_income * 0.30
        savings_debt = monthly_net_income * 0.20

        return (
            f"Monthly net income: ${monthly_net_income:,.2f}\n"
            f"Needs (50%): ${needs:,.2f}\n"
            f"Wants (30%): ${wants:,.2f}\n"
            f"Savings/Debt Repayment (20%): ${savings_debt:,.2f}\n"
            "Note: The 50/30/20 framework is a general budgeting guideline."
        )

    except Exception as e:
        return f"Budget calculation failed: {str(e)}"


@prosper_mcp.tool(name="calculate_savings_goal")
def calculate_savings_goal_mcp(
    target_amount: float, current_savings: float, months: int
) -> str:
    """
    Calculate the amount a user needs to save each month to reach
    a financial savings goal.

    Args:
        target_amount: Total amount the user wants to reach.
        current_savings: Amount already saved toward the goal.
        months: Number of months available to reach the goal.
    """
    try:
        if not isfinite(target_amount) or target_amount <= 0:
            return "Error: Target amount must be greater than zero."

        if not isfinite(current_savings) or current_savings < 0:
            return "Error: Current savings cannot be negative."

        if months <= 0:
            return "Error: Number of months must be greater than zero."

        remaining_amount = target_amount - current_savings

        if remaining_amount <= 0:
            return (
                "Savings goal already reached. "
                f"Current savings (${current_savings:,.2f}) meet or exceed "
                f"the target (${target_amount:,.2f})."
            )

        monthly_required = remaining_amount / months

        return (
            f"Target amount: ${target_amount:,.2f}\n"
            f"Current savings: ${current_savings:,.2f}\n"
            f"Remaining amount: ${remaining_amount:,.2f}\n"
            f"Time available: {months} months\n"
            f"Required monthly savings: ${monthly_required:,.2f}"
        )

    except Exception as e:
        return f"Savings goal calculation failed: {str(e)}"


if __name__ == "__main__":
    prosper_mcp.run(transport="stdio")
