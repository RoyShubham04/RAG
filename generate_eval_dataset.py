import ast
import json
import re
import hashlib
import argparse
from pathlib import Path
import pandas as pd
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from cache_manager import (
    generation_cache,
    create_fingerprint
)

# Preserve your existing Gemini API fallback.
from API_set import invoke_with_fallback

# =====================================================
# CONFIGURATION
# =====================================================

PDF_PATH = "docs/penguin.pdf"
OUTPUT_JSONL = "evaluation_dataset.jsonl"
OUTPUT_CSV = "evaluation_dataset.csv"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
QUESTIONS_PER_CHUNK = 3

# Change these versions when generation instructions
# or model configuration changes.

PROMPT_VERSION = "eval_generation_v1"
MODEL_CONFIG_VERSION = "gemini-3.5-flash-lite_temp0_v1"

# Update this if you change the Gemini model/settings.
GENERATION_MODEL = "gemini-3.5-flash-lite"

# =====================================================
# 1. LOAD PDF
# =====================================================

def load_pdf(pdf_path):
    if not Path(pdf_path).exists():
        raise FileNotFoundError(
            f"PDF not found: {pdf_path}"
        )
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    print(f"Loaded {len(documents)} PDF pages.")
    return documents

# =====================================================
# 2. SPLIT PDF INTO CHUNKS
# =====================================================

def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = splitter.split_documents(documents)

    # Remove empty chunks.
    chunks = [
        chunk for chunk in chunks
        if chunk.page_content.strip()
    ]
    print(f"Created {len(chunks)} chunks.")
    return chunks

# =====================================================
# 3. GENERATE CACHE KEY
# =====================================================

def generate_chunk_cache_key(
    chunk,
    prompt_version,
    model_config_version
):
    content = chunk.page_content.strip()
    page = chunk.metadata.get("page", 0)
    payload = {
        "content": content,
        "page": page,
        "prompt_version": prompt_version,
        "model_config_version": model_config_version
    }
    serialized = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False
    )
    return create_fingerprint(serialized)

# =====================================================
# 4. BUILD GEMINI PROMPT
# =====================================================

def build_generation_prompt(context):

    return f"""
You are an expert evaluation dataset generator
for a Retrieval-Augmented Generation (RAG) system.

Your task is to generate exactly
{QUESTIONS_PER_CHUNK} candidate questions and
their ground-truth answers.

IMPORTANT RULES:

1. Use ONLY the provided context.
2. Do not use external knowledge.
3. Every answer must be directly supported by
   the provided context.
4. Questions must be meaningful and answerable
   using the provided context.
5. Avoid questions whose answers require
   information outside the context.
6. Do not invent facts, numbers, names or dates.
7. Answers should be concise but sufficiently
   informative.
8. Do not repeat the same question in different
   wording.
9. Use double quotes for every JSON key and string.
10. Do not use Python dictionary syntax.
11. Do not include Markdown code fences.
12. Return a syntactically valid JSON object only.
Return ONLY valid JSON in this exact structure:

{{
    "samples": [
        {{
            "question": "Question here",
            "ground_truth": "Answer supported by context"
        }}
    ]
}}

CONTEXT:

{context}
"""

# =====================================================
# 5. PARSE GEMINI RESPONSE
# =====================================================

def parse_gemini_response(response):

    # Extract content from LangChain AIMessage.
    if hasattr(response, "content"):
        response = response.content

    # Handle Gemini's possible list-based content.
    if isinstance(response, list):
        text_parts = []

        for item in response:
            if isinstance(item, dict):
                text_parts.append(
                    item.get("text", str(item))
                )
            else:
                text_parts.append(str(item))

        response = "\n".join(text_parts)

    response = str(response).strip()

    # Remove Markdown code fences.
    response = re.sub(
        r"^```(?:json)?\s*",
        "",
        response,
        flags=re.IGNORECASE
    )

    response = re.sub(
        r"\s*```$",
        "",
        response
    )

    # Extract the JSON object if Gemini adds
    # explanatory text before or after it.
    start = response.find("{")
    end = response.rfind("}")

    if start == -1 or end == -1 or end < start:
        raise ValueError(
            f"No JSON object found. Response:\n{response}"
        )

    response = response[start:end + 1]

    # First attempt: standard JSON parsing.
    try:
        data = json.loads(response)

    except json.JSONDecodeError:

        # Second attempt: safely parse Python-style
        # dictionary syntax (for example, single quotes).
        try:
            data = ast.literal_eval(response)

        except (ValueError, SyntaxError) as error:

            raise ValueError(
                "Gemini returned an invalid JSON/Python "
                f"dictionary.\nRaw response:\n{response}"
            ) from error

    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object.")

    samples = data.get("samples")

    if not isinstance(samples, list):
        raise ValueError(
            "Missing or invalid 'samples' list."
        )

    cleaned_samples = []

    for sample in samples:

        if not isinstance(sample, dict):
            continue

        question = sample.get("question")
        answer = sample.get("ground_truth")

        if not isinstance(question, str):
            continue

        if not isinstance(answer, str):
            continue

        question = question.strip()
        answer = answer.strip()

        if not question or not answer:
            continue

        cleaned_samples.append({
            "question": question,
            "ground_truth": answer
        })

    return cleaned_samples[:QUESTIONS_PER_CHUNK]


# =====================================================
# 6. GENERATE QUESTIONS WITH CACHE
# =====================================================

def generate_for_chunk(
    chunk,
    document_fingerprint,
    pdf_path
):

    cache_key = generate_chunk_cache_key(
        chunk,
        PROMPT_VERSION,
        MODEL_CONFIG_VERSION
    )

    # First check SQLite cache.
    cached_result = generation_cache.get(cache_key)
    if cached_result is not None:
        print("Cache HIT - Reusing generated samples.")
        return cached_result["samples"]
    
    print("Cache MISS - Calling Gemini API.")

    context = chunk.page_content.strip()

    prompt = build_generation_prompt(context)

    # Use the existing API fallback function.
    response = invoke_with_fallback(prompt)

    samples = parse_gemini_response(response)

    if len(samples) < 2:
        raise ValueError(
            "Gemini generated fewer than 2 valid samples. "
            "This chunk needs regeneration or manual review."
        )

    page_number = (
        chunk.metadata.get("page", 0) + 1
    )

    results = []

    for sample in samples:

        record = {
            "question": sample["question"],
            "ground_truth": sample["ground_truth"],
            "ground_truth_context": context,
            "source": pdf_path,
            "page": page_number
        }

        results.append(record)

    # Save generated samples in SQLite.
    generation_cache.set(
        cache_key,
        {
            "document_fingerprint": document_fingerprint,
            "samples": results
        }
    )

    return results

# =====================================================
# 7. REMOVE DUPLICATE QUESTIONS
# =====================================================

def remove_duplicates(dataset):
    unique = {}

    for item in dataset:

        normalized_question = " ".join(
            item["question"].lower().split()
        )

        if normalized_question not in unique:
            unique[normalized_question] = item

    return list(unique.values())

# =====================================================
# 8. EXPORT DATASET
# =====================================================

def export_dataset(dataset):

    fields = [
        "question",
        "ground_truth",
        "ground_truth_context",
        "source",
        "page"
    ]

    # JSONL export.
    with open(
        OUTPUT_JSONL,
        "w",
        encoding="utf-8"
    ) as file:

        for item in dataset:

            record = {
                field: item[field]
                for field in fields
            }

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

    # CSV export.
    dataframe = pd.DataFrame(
        dataset,
        columns=fields
    )

    dataframe.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nDataset exported successfully.")

    print(f"JSONL: {OUTPUT_JSONL}")
    print(f"CSV: {OUTPUT_CSV}")


# =====================================================
# 9. MAIN PIPELINE
# =====================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore existing generation cache."
    )

    args = parser.parse_args()

    print("\nStarting evaluation dataset generation...\n")

    # Load PDF.
    documents = load_pdf(PDF_PATH)

    # Calculate full-document fingerprint.
    document_content = "\n".join(
        document.page_content
        for document in documents
    )

    document_fingerprint = create_fingerprint(
        document_content
    )

    print(
        "Document fingerprint:",
        document_fingerprint
    )

    # Split PDF.
    chunks = split_documents(documents)

    dataset = []

    # Process chunks.
    for index, chunk in enumerate(chunks, start=1):
        print(
            f"\nProcessing chunk {index}/{len(chunks)}"
        )
        if args.force:
            cache_key = generate_chunk_cache_key(
                chunk,
                PROMPT_VERSION,
                MODEL_CONFIG_VERSION
            )
            generation_cache.delete(cache_key)
        chunk_results = generate_for_chunk(
            chunk,
            document_fingerprint,
            PDF_PATH
        )
        dataset.extend(chunk_results)
    # Remove duplicates.
    dataset = remove_duplicates(dataset)
    print(
        f"\nUnique evaluation samples: {len(dataset)}"
    )
    # Export.
    export_dataset(dataset)
    print("\nGeneration completed.")
    print(
        "Generation cache entries:",
        generation_cache.count()
    )

if __name__ == "__main__":
    main()
