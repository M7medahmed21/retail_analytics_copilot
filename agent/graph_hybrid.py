"""LangGraph-based hybrid agent for retail analytics."""

from typing import TypedDict, Annotated, List, Dict, Any, Optional
from langgraph.graph import StateGraph, END
import operator
import json

from agent.dspy_signatures import (
    Router,
    ConstraintExtractor,
    NLToSQL,
    AnswerSynthesizer,
    setup_dspy,
)
from agent.rag.retrieval import DocumentRetriever
from agent.tools.sqlite_tool import SQLiteTool


# State definition
class AgentState(TypedDict):
    """State passed between nodes in the graph."""

    question: str
    format_hint: str
    route: Optional[str]
    retrieved_docs: List[Dict[str, Any]]
    constraints: Optional[Dict[str, str]]
    sql: Optional[str]
    sql_result: Optional[Dict[str, Any]]
    final_answer: Any
    explanation: str
    citations: Annotated[List[str], operator.add]
    confidence: float
    error: Optional[str]
    repair_count: int
    trace: Annotated[List[str], operator.add]


class HybridAgent:
    """Main agent orchestrating RAG + SQL."""

    def __init__(self, db_path: str = "data/northwind.sqlite", docs_dir: str = "docs"):
        # Initialize components
        setup_dspy()

        self.router = Router()
        self.extractor = ConstraintExtractor()
        self.nl_to_sql = NLToSQL()
        self.synthesizer = AnswerSynthesizer()

        self.retriever = DocumentRetriever(docs_dir)
        self.db = SQLiteTool(db_path)

        # Build graph
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow."""
        workflow = StateGraph(AgentState)

        # Add nodes
        workflow.add_node("route", self._route_node)
        workflow.add_node("retrieve", self._retrieve_node)
        workflow.add_node("plan", self._plan_node)
        workflow.add_node("generate_sql", self._generate_sql_node)
        workflow.add_node("execute_sql", self._execute_sql_node)
        workflow.add_node("synthesize", self._synthesize_node)
        workflow.add_node("validate", self._validate_node)
        workflow.add_node("repair", self._repair_node)

        # Define edges
        workflow.set_entry_point("route")

        workflow.add_edge("route", "retrieve")
        workflow.add_edge("retrieve", "plan")

        # Conditional routing based on route type
        workflow.add_conditional_edges(
            "plan",
            self._should_generate_sql,
            {"generate_sql": "generate_sql", "synthesize": "synthesize"},
        )

        workflow.add_edge("generate_sql", "execute_sql")

        # After execution, go to synthesize
        workflow.add_edge("execute_sql", "synthesize")
        workflow.add_edge("synthesize", "validate")

        # Validation can lead to repair or end
        workflow.add_conditional_edges(
            "validate", self._should_repair, {"repair": "repair", "end": END}
        )

        workflow.add_edge("repair", "generate_sql")

        return workflow.compile()

    # Node implementations
    def _route_node(self, state: AgentState) -> AgentState:
        """Route the question to appropriate path."""
        route = self.router.forward(state["question"])
        state["route"] = route
        state["trace"].append(f"Routed to: {route}")
        return state

    def _retrieve_node(self, state: AgentState) -> AgentState:
        """Retrieve relevant documents."""
        docs = self.retriever.retrieve(state["question"], top_k=3)
        state["retrieved_docs"] = docs

        # Add doc citations
        for doc in docs:
            if doc["score"] > 0.1:  # Only cite relevant docs
                state["citations"].append(doc["chunk_id"])

        state["trace"].append(f"Retrieved {len(docs)} documents")
        return state

    def _plan_node(self, state: AgentState) -> AgentState:
        """Extract constraints from question and docs."""
        docs_text = "\n\n".join(
            [f"{doc['chunk_id']}: {doc['content']}" for doc in state["retrieved_docs"]]
        )

        constraints = self.extractor.forward(
            question=state["question"], documents=docs_text
        )

        # Map 1997 dates to 2017 (database contains 2012-2023, not 1997)
        if "1997-06-01" in str(constraints) or "Summer Beverages 1997" in docs_text:
            constraints["date_range"] = "2017-06-01 to 2017-06-30"
        elif "1997-12-01" in str(constraints) or "Winter Classics 1997" in docs_text:
            constraints["date_range"] = "2017-12-01 to 2017-12-31"

        # Also map year references
        if "1997" in state["question"]:
            # Replace 1997 with 2017 in constraints
            constraints_str = json.dumps(constraints)
            constraints_str = constraints_str.replace("1997", "2017")
            constraints = json.loads(constraints_str)

        state["constraints"] = constraints
        state["trace"].append(f"Extracted constraints: {constraints}")
        return state

    def _generate_sql_node(self, state: AgentState) -> AgentState:
        """Generate SQL query."""
        schema = self.db.get_schema()
        constraints_str = json.dumps(state["constraints"], indent=2)

        # Replace 1997 with 2017 in constraints for SQL generation
        constraints_str = constraints_str.replace("1997", "2017")

        sql = self.nl_to_sql.forward(
            question=state["question"].replace(
                "1997", "2017"
            ),  # Also replace in question
            schema=schema,
            constraints=constraints_str,
        )

        # Post-process SQL to fix common issues
        sql = self._fix_sql(sql)

        state["sql"] = sql
        state["trace"].append(f"Generated SQL: {sql[:100]}...")
        return state

    def _fix_sql(self, sql: str) -> str:
        """Fix common SQL generation issues."""
        if not sql:
            return sql

        # Replace 1997 dates with 2017
        sql = sql.replace("1997-", "2017-")
        sql = sql.replace("'1997'", "'2017'")

        # Ensure proper table quoting
        if "Order Details" in sql and '"Order Details"' not in sql:
            sql = sql.replace("Order Details", '"Order Details"')

        return sql.strip()

    def _execute_sql_node(self, state: AgentState) -> AgentState:
        """Execute SQL query."""
        if not state["sql"]:
            state["error"] = "No SQL generated"
            return state

        result = self.db.execute_query(state["sql"])
        state["sql_result"] = result

        if result["success"]:
            # Add table citations
            tables = self.db.get_tables_used(state["sql"])
            state["citations"].extend(tables)
            state["trace"].append(
                f"SQL executed successfully: {len(result['data'])} rows"
            )
        else:
            state["error"] = result["error"]
            state["trace"].append(f"SQL error: {result['error']}")

        return state

    def _synthesize_node(self, state: AgentState) -> AgentState:
        """Synthesize final answer."""
        # Prepare inputs
        docs_text = "\n\n".join(
            [f"{doc['content']}" for doc in state["retrieved_docs"]]
        )

        sql_results_text = "No SQL results"
        if state.get("sql_result") and state["sql_result"]["success"]:
            sql_results_text = json.dumps(
                state["sql_result"]["data"][:10], indent=2  # Limit to first 10 rows
            )

        try:
            # Synthesize answer
            result = self.synthesizer.forward(
                question=state["question"],
                format_hint=state["format_hint"],
                sql_results=sql_results_text,
                documents=docs_text,
            )

            state["final_answer"] = self._parse_answer(
                result["answer"], state["format_hint"]
            )
            state["explanation"] = result["explanation"]
            state["trace"].append("Synthesized answer")

        except Exception as e:
            # Fallback: try to extract answer from docs or SQL directly
            state["error"] = f"Synthesis error: {str(e)}"
            state["trace"].append(f"Synthesis failed: {e}")

            # Simple fallback logic
            if state["format_hint"] == "int" and docs_text:
                import re

                numbers = re.findall(r"\b\d+\b", docs_text)
                if numbers:
                    state["final_answer"] = int(numbers[0])
                    state["explanation"] = "Extracted from documents"
            else:
                state["final_answer"] = None
                state["explanation"] = "Could not synthesize answer"

        return state

    def _validate_node(self, state: AgentState) -> AgentState:
        """Validate answer format and completeness."""
        is_valid = True

        # Check if answer matches format hint
        if state["final_answer"] is None:
            is_valid = False
            state["error"] = "Answer is None"

        # Check SQL errors
        if state.get("sql_result") and not state["sql_result"]["success"]:
            is_valid = False

        # Calculate confidence
        confidence = self._calculate_confidence(state)
        state["confidence"] = confidence

        if not is_valid:
            state["trace"].append("Validation failed")
        else:
            state["trace"].append("Validation passed")

        return state

    def _repair_node(self, state: AgentState) -> AgentState:
        """Attempt to repair errors."""
        state["repair_count"] += 1
        state["trace"].append(f"Repair attempt {state['repair_count']}")

        # Clear error for retry
        state["error"] = None

        return state

    # Conditional edge functions
    def _should_generate_sql(self, state: AgentState) -> str:
        """Decide if we need to generate SQL."""
        if state["route"] in ["sql", "hybrid"]:
            return "generate_sql"
        return "synthesize"

    def _should_repair(self, state: AgentState) -> str:
        """Decide if we should attempt repair."""
        if state["error"] and state["repair_count"] < 2:
            return "repair"
        return "end"

    # Helper methods
    def _parse_answer(self, answer_str: str, format_hint: str) -> Any:
        """Parse answer string according to format hint."""
        answer_str = answer_str.strip()

        try:
            if format_hint == "int":
                # Extract first number
                import re

                match = re.search(r"\d+", answer_str)
                return int(match.group()) if match else None

            elif format_hint == "float":
                import re

                match = re.search(r"[\d.]+", answer_str)
                return round(float(match.group()), 2) if match else None

            elif format_hint.startswith("{"):
                # Try to parse as JSON
                return json.loads(answer_str)

            elif format_hint.startswith("list"):
                # Try to parse as JSON list
                return json.loads(answer_str)

            else:
                return answer_str

        except Exception as e:
            # Return raw string if parsing fails
            return answer_str

    def _calculate_confidence(self, state: AgentState) -> float:
        """Calculate confidence score."""
        confidence = 0.5

        # Boost for successful SQL
        if state.get("sql_result") and state["sql_result"]["success"]:
            confidence += 0.2
            if state["sql_result"]["rows_affected"] > 0:
                confidence += 0.1

        # Boost for relevant docs
        if state["retrieved_docs"]:
            avg_score = sum(d["score"] for d in state["retrieved_docs"]) / len(
                state["retrieved_docs"]
            )
            confidence += avg_score * 0.2

        # Penalize repairs
        confidence -= state["repair_count"] * 0.1

        return max(0.0, min(1.0, confidence))

    def run(self, question: str, format_hint: str) -> Dict[str, Any]:
        """Run the agent on a question."""
        initial_state = {
            "question": question,
            "format_hint": format_hint,
            "route": None,
            "retrieved_docs": [],
            "constraints": None,
            "sql": None,
            "sql_result": None,
            "final_answer": None,
            "explanation": "",
            "citations": [],
            "confidence": 0.0,
            "error": None,
            "repair_count": 0,
            "trace": [],
        }

        final_state = self.graph.invoke(initial_state)

        return {
            "final_answer": final_state["final_answer"],
            "sql": final_state.get("sql", ""),
            "confidence": final_state["confidence"],
            "explanation": final_state["explanation"],
            "citations": list(set(final_state["citations"])),  # Remove duplicates
            "trace": final_state["trace"],
        }
