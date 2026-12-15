"""Command-line interface for asking indexed documents a question."""

from rag.pipeline import NoRelevantContextError, get_rag_result


def main() -> None:
    query = input("Question: ").strip()
    if not query:
        print("Please enter a question.")
        return

    try:
        response = get_rag_result(query)
    except NoRelevantContextError:
        print("No results.")
        return
    except Exception as error:
        print(f"Unable to answer the question: {error}")
        return

    print(response.answer)


if __name__ == "__main__":
    main()
