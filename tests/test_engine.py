import unittest

from document_search.engine import Document, SearchEngine, cosine, tokenize


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.documents = [
            Document("python", "python functions loops"),
            Document("vision", "image pixels vision"),
            Document("ml", "machine learning models"),
        ]

    def test_tokenize(self):
        self.assertEqual(tokenize("Image-based NLP!"), ["image", "based", "nlp"])

    def test_cosine_identical(self):
        self.assertAlmostEqual(cosine({"a": 1}, {"a": 1}), 1.0)

    def test_search_ranks_matching_document(self):
        results = SearchEngine(self.documents).search("python loops", limit=2)
        self.assertEqual(results[0].document_id, "python")

    def test_empty_query(self):
        with self.assertRaises(ValueError):
            SearchEngine(self.documents).search(" ")

    def test_invalid_limit(self):
        with self.assertRaises(ValueError):
            SearchEngine(self.documents).search("python", 0)


if __name__ == "__main__":
    unittest.main()
