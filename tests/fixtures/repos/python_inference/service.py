import json
import requests
import httpx


async def fetch_all(urls: list[str]) -> list[dict[str, object]]:
    results = []
    client = httpx.Client()
    for url in urls:
        resp = requests.get(url)
        results.append(json.loads(resp.text))
    return results


def embed_batch_bad(embedder: object, texts: list[str]) -> list[object]:
    out = []
    for text in texts:
        out.append(embedder.embed_documents([text]))  # type: ignore[attr-defined]
    return out
