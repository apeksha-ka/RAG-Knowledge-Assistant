import time
import json

from utils.rag_pipeline import answer_question


def evaluate_questions(evaluation_questions):
    """
    Run a basic project-level RAG evaluation.

    These metrics are useful for demos and regression checks. They are not a
    scientific proof of answer quality.
    """

    results = []
    retrieval_hits = 0
    grounded_answers = 0

    for item in evaluation_questions:
        question = item["question"]
        expected_source = item.get("expected_source")
        started_at = time.perf_counter()

        response = answer_question(
            question,
            messages=[],
            document_id=item.get("document_id"),
        )

        latency = time.perf_counter() - started_at
        source_labels = [
            source["label"]
            for source in response["sources"]
        ]
        source_document_ids = [
            source.get("document_id")
            for source in response["sources"]
        ]

        retrieval_relevant = (
            any(expected_source in label for label in source_labels)
            if expected_source
            else bool(source_labels)
        )
        source_correct = (
            item.get("expected_document_id") in source_document_ids
            if item.get("expected_document_id")
            else retrieval_relevant
        )

        if retrieval_relevant:
            retrieval_hits += 1

        answer_relevant = (
            response["answer"].strip()
            and "could not find" not in response["answer"].lower()
        )

        faithfulness = bool(response["sources"]) and answer_relevant

        if faithfulness:
            grounded_answers += 1

        results.append(
            {
                "question": question,
                "expected_source": expected_source,
                "retrieval_relevant": retrieval_relevant,
                "answer_relevant": answer_relevant,
                "faithfulness": faithfulness,
                "source_correct": source_correct,
                "latency_seconds": round(latency, 2),
                "sources": source_labels,
            }
        )

    total = len(evaluation_questions) or 1

    return {
        "retrieval_relevance": retrieval_hits / total,
        "answer_groundedness": grounded_answers / total,
        "results": results,
    }


def main():
    with open("evaluation_questions.json", "r", encoding="utf-8") as eval_file:
        evaluation_questions = json.load(eval_file)

    report = evaluate_questions(evaluation_questions)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
