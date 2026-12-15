"""Offline checks for lazy clients and collection settings."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

import chromadb

from rag import ingestion


CONFIG = Path(__file__).resolve().parents[1] / "rag" / "config.py"


class LazyClients(unittest.TestCase):
    def test_import_is_lazy_and_concurrent_calls_reuse_clients(self):
        with patch("chromadb.PersistentClient") as chroma, \
                patch("langchain_google_genai.ChatGoogleGenerativeAI") as gemini:
            config = runpy.run_path(str(CONFIG))
            chroma.assert_not_called()
            gemini.assert_not_called()
            with ThreadPoolExecutor(max_workers=4) as executor:
                stores = list(executor.map(lambda _: config["get_vector_store"](), range(8)))
                models = list(executor.map(lambda _: config["get_gemini_model"](), range(8)))
            chroma.assert_called_once()
            gemini.assert_called_once()
            chroma.return_value.get_or_create_collection.assert_called_once_with(
                name=config["CHROMA_COLLECTION"]
            )
            self.assertTrue(all(store is stores[0] for store in stores))
            self.assertTrue(all(model is models[0] for model in models))

    def test_new_default_and_existing_collection_metrics_are_preserved(self):
        for existing_metric in (None, "cosine"):
            with self.subTest(existing_metric=existing_metric), tempfile.TemporaryDirectory() as directory:
                client = chromadb.PersistentClient(path=directory)
                try:
                    if existing_metric:
                        client.create_collection(
                            "financial_pdfs", metadata={"hnsw:space": existing_metric}
                        )
                    with patch("chromadb.PersistentClient", return_value=client):
                        config = runpy.run_path(str(CONFIG))
                        collection = config["get_vector_store"]()
                        self.assertEqual(
                            collection.configuration["hnsw"]["space"],
                            existing_metric or "l2",
                        )
                        self.assertIs(config["get_vector_store"](), collection)
                        with patch.object(ingestion, "CHROMA_DIR", Path(directory)), \
                                patch.object(ingestion, "get_chroma_client", config["get_chroma_client"]), \
                                patch.object(ingestion, "get_vector_store", config["get_vector_store"]):
                            ingestion.save_to_chroma([{
                                "id": "chunk", "text": "gold", "embedding": [1., 0.],
                                "metadata": {"file_path": "report.pdf"},
                            }], path=directory)
                        self.assertEqual(collection.count(), 1)
                        self.assertEqual(
                            collection.configuration["hnsw"]["space"],
                            existing_metric or "l2",
                        )
                finally:
                    client.close()
