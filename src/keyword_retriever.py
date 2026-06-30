def retrieve_chunks(chunks,query):
    results = []
    for chunk in chunks:
        if query.lower() in chunk.lower():
            results.append(chunk)
    return results
    