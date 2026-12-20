import argparse, os, sys
from dotenv import load_dotenv
load_dotenv()

from agent import run_agent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out",   required=True)
    ap.add_argument("--max-steps", type=int, default=10)
    ap.add_argument("--task", default=None,
                    help="свободная формулировка задачи (по умолчанию — квантование model->out)")
    ap.add_argument("--llm", default=None,
                    help="OpenRouter model id (default: $AGENT_MODEL or nvidia/nemotron-nano-9b-v2:free)")
    args = ap.parse_args()

    if not os.path.isfile(args.model):
        sys.exit(f"[error] model not found: {os.path.abspath(args.model)}")
    if "OPENROUTER_API_KEY" not in os.environ:
        sys.exit("[error] OPENROUTER_API_KEY missing in .env")

    result = run_agent(args.model, args.out,
                       max_steps=args.max_steps, model=args.llm, task=args.task)
    print(f"[agent] summary: {result['summary']}")
    print(f"[agent] reflection: {result['reflection']}")
    print(f"[agent] trace: logs/agent_trace.jsonl")
    print(f"[agent] transcript: logs/agent_transcript.md")


if __name__ == "__main__":
    main()