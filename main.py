import argparse
import sys

from app.config import RETRIEVAL_MAX_DISTANCE
from app.gemini_service import analyze_message, generate_test_response
from app.knowledge_base import KnowledgeBase, prepare_retrieved_context
from app.schemas import KnowledgeCitation
from app.workflow import run_investigation


def main():
    parser = argparse.ArgumentParser(description="ScamShield AI command-line tools")
    parser.add_argument(
        "--prompt",
        default=None,
        help="The prompt to send to Gemini for testing the API connection.",
    )
    parser.add_argument(
        "--analyze",
        metavar="MESSAGE",
        help="Analyze a message for potential scam indicators.",
    )
    parser.add_argument(
        "--investigate",
        metavar="MESSAGE",
        help="Run the full multi-agent scam investigation workflow.",
    )
    parser.add_argument(
        "--knowledge",
        action="store_true",
        help="Retrieve supporting knowledge-base references before analysis.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Maximum number of knowledge chunks to retrieve (default: 5).",
    )
    parser.add_argument(
        "--max-distance",
        type=float,
        default=RETRIEVAL_MAX_DISTANCE,
        help="Maximum cosine distance for relevant chunks (default: 0.75; 0-2).",
    )
    parser.add_argument(
        "--source",
        action="append",
        help="Restrict knowledge retrieval to this source filename; may be repeated.",
    )
    parser.add_argument(
        "--ingest",
        metavar="PATH",
        help="Embed a .txt or .pdf document into the local knowledge base.",
    )
    args = parser.parse_args()

    if args.prompt is not None and (
        args.analyze is not None
        or args.investigate is not None
        or args.ingest is not None
    ):
        parser.error("--prompt cannot be combined with analysis or ingestion.")
    if args.analyze is not None and args.investigate is not None:
        parser.error("--analyze and --investigate cannot be used together.")
    if (args.analyze is not None or args.investigate is not None) and args.ingest is not None:
        parser.error("Analysis and ingestion cannot be used together.")
    if args.knowledge and args.analyze is None and args.investigate is None:
        parser.error("--knowledge requires --analyze or --investigate.")
    has_retrieval_options = (
        args.top_k != 5
        or args.max_distance != RETRIEVAL_MAX_DISTANCE
        or args.source
    )
    if has_retrieval_options and not args.knowledge:
        parser.error("--top-k, --max-distance, and --source require --knowledge.")

    try:
        if args.ingest is not None:
            knowledge_base = KnowledgeBase()
            try:
                count = knowledge_base.ingest_file(args.ingest)
            finally:
                knowledge_base.close()
            print(f"Added {count} chunks from {args.ingest} to the knowledge base.")
        elif args.analyze is not None:
            context = ""
            citation_metadata = {}
            if args.knowledge:
                knowledge_base = KnowledgeBase()
                try:
                    metadata_filter = None
                    if args.source:
                        metadata_filter = (
                            {"source": args.source[0]}
                            if len(args.source) == 1
                            else {"source": {"$in": args.source}}
                        )
                    references = knowledge_base.search(
                        args.analyze,
                        top_k=args.top_k,
                        metadata_filter=metadata_filter,
                        max_distance=args.max_distance,
                    )
                finally:
                    knowledge_base.close()
                context, included_references = prepare_retrieved_context(references)
                citation_metadata = {
                    reference.citation_id: KnowledgeCitation(
                        reference_id=reference.citation_id,
                        source=reference.source,
                        chunk_index=reference.chunk_index,
                        distance=reference.distance,
                    )
                    for reference in included_references
                }
            result = analyze_message(
                args.analyze,
                knowledge_context=context,
                citation_metadata=citation_metadata,
            )
            print(result.model_dump_json(indent=2))
        elif args.investigate is not None:
            metadata_filter = None
            if args.source:
                metadata_filter = (
                    {"source": args.source[0]}
                    if len(args.source) == 1
                    else {"source": {"$in": args.source}}
                )
            result = run_investigation(
                args.investigate,
                knowledge_enabled=args.knowledge,
                top_k=args.top_k,
                max_distance=args.max_distance,
                source_filter=metadata_filter,
            )
            print(result.model_dump_json(indent=2))
        else:
            prompt = args.prompt or "Reply with 'Gemini connection successful.'"
            response = generate_test_response(prompt)
            print("Gemini API connection successful.")
            print(f"Response: {response}")
    except Exception as exc:
        print(f"ScamShield AI failed: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
