UNKNOWN_SOURCE = "Unknown"


def first_present(*values, default=UNKNOWN_SOURCE):
    for value in values:
        if value is None:
            continue

        cleaned_value = str(value).strip()

        if cleaned_value and cleaned_value != UNKNOWN_SOURCE:
            return cleaned_value

    return default


def normalize_chunk_metadata(metadata, fallback_id=None, fallback_index=1):
    normalized = dict(metadata or {})
    source = first_present(
        normalized.get("source"),
        normalized.get("file_name"),
        normalized.get("document_name"),
    )
    file_name = first_present(
        normalized.get("file_name"),
        normalized.get("document_name"),
        source,
    )
    document_name = first_present(
        normalized.get("document_name"),
        file_name,
        source,
    )
    chunk_index = normalized.get("chunk_index") or fallback_index
    chunk_id = first_present(
        normalized.get("chunk_id"),
        fallback_id,
        f"{document_name}_chunk_{chunk_index}",
    )

    normalized["source"] = source
    normalized["file_name"] = file_name
    normalized["document_name"] = document_name
    normalized["file_type"] = first_present(
        normalized.get("file_type"),
        default="txt",
    )
    normalized["chunk_id"] = chunk_id
    normalized["chunk_index"] = chunk_index

    if normalized.get("page_number") is None:
        normalized["page_number"] = ""

    return normalized
