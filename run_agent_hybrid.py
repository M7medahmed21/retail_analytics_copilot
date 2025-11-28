"""Main entry point for the hybrid retail analytics agent."""

import click
import json
from pathlib import Path
from rich.console import Console
from rich.progress import track
from agent.graph_hybrid import HybridAgent

console = Console()


@click.command()
@click.option(
    "--batch",
    required=True,
    type=click.Path(exists=True),
    help="Path to JSONL file with questions",
)
@click.option(
    "--out", required=True, type=click.Path(), help="Path to output JSONL file"
)
def main(batch: str, out: str):
    """Run the hybrid retail analytics agent on a batch of questions."""

    console.print("[bold blue]Initializing Retail Analytics Copilot...[/bold blue]")

    # Initialize agent
    try:
        agent = HybridAgent()
        console.print("[green]✓[/green] Agent initialized successfully")
    except Exception as e:
        console.print(f"[red]✗[/red] Failed to initialize agent: {e}")
        return

    # Load questions
    questions = []
    with open(batch, "r") as f:
        for line in f:
            questions.append(json.loads(line))

    console.print(f"[blue]Loaded {len(questions)} questions[/blue]\n")

    # Process questions
    results = []

    for q in track(questions, description="Processing questions..."):
        question_id = q["id"]
        question_text = q["question"]
        format_hint = q["format_hint"]

        console.print(f"\n[cyan]Question {question_id}:[/cyan]")
        console.print(f"  {question_text}")

        try:
            # Run agent
            result = agent.run(question_text, format_hint)

            # Format output
            output = {
                "id": question_id,
                "final_answer": result["final_answer"],
                "sql": result["sql"] if result["sql"] else "",
                "confidence": round(result["confidence"], 2),
                "explanation": result["explanation"][:200],  # Limit explanation length
                "citations": result["citations"],
            }

            results.append(output)

            # Display result
            console.print(f"  [green]✓[/green] Answer: {result['final_answer']}")
            console.print(f"  Confidence: {result['confidence']:.2f}")
            console.print(f"  Citations: {', '.join(result['citations'][:3])}...")

            # Optionally show trace
            if console.is_terminal:
                console.print(f"  [dim]Trace: {' → '.join(result['trace'][:5])}[/dim]")

        except Exception as e:
            console.print(f"  [red]✗[/red] Error: {e}")

            # Add error result
            results.append(
                {
                    "id": question_id,
                    "final_answer": None,
                    "sql": "",
                    "confidence": 0.0,
                    "explanation": f"Error: {str(e)}",
                    "citations": [],
                }
            )

    # Write results
    with open(out, "w") as f:
        for result in results:
            f.write(json.dumps(result) + "\n")

    console.print(f"\n[bold green]✓ Results written to {out}[/bold green]")

    # Summary
    successful = sum(1 for r in results if r["final_answer"] is not None)
    console.print(f"\n[bold]Summary:[/bold]")
    console.print(f"  Total questions: {len(results)}")
    console.print(f"  Successful: {successful}")
    console.print(f"  Failed: {len(results) - successful}")


if __name__ == "__main__":
    main()
