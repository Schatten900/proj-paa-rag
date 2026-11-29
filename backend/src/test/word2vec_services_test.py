import numpy as np
import pytest

from src.config.settings import settings
from src.services.rag.word2vec_services import Word2VecService, tokenize

CORPUS = [
    ["gato", "come", "peixe", "fresco"],
    ["cachorro", "come", "osso", "grande"],
] * 30        # min_count=5: cada palavra precisa aparecer pelo menos 5 vezes


@pytest.fixture
def model_path(tmp_path, monkeypatch):
    path = str(tmp_path / "w2v.kv")
    monkeypatch.setattr(settings, "W2V_DIM", 8)
    monkeypatch.setattr(settings, "W2V_MODEL_PATH", path)
    return path


@pytest.fixture
def service(model_path):
    service = Word2VecService()
    service.train(CORPUS)
    return service


def test_tokenize_lowercases_and_keeps_accented_words():
    assert tokenize("Fotossíntese: CO2, luz!") == ["fotossíntese", "co2", "luz"]


def test_train_saves_the_model_and_keeps_vectors_in_memory(service, model_path):
    import os

    assert os.path.exists(model_path)
    assert service.kv.vector_size == 8
    assert "gato" in service.kv.key_to_index


def test_train_can_keep_rare_words_for_a_small_local_corpus(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "W2V_DIM", 8)
    monkeypatch.setattr(settings, "W2V_MIN_COUNT", 1)
    monkeypatch.setattr(settings, "W2V_MODEL_PATH", str(tmp_path / "small.kv"))
    service = Word2VecService()

    service.train([["palavra_rara", "outra", "terceira"]])

    assert "palavra_rara" in service.kv.key_to_index


def test_mean_vector_has_the_configured_dimension(service):
    vector = service.embed_query("gato come peixe")

    assert isinstance(vector, list)
    assert len(vector) == 8
    assert all(isinstance(x, float) for x in vector)


def test_mean_vector_is_the_average_of_the_word_vectors(service):
    expected = np.mean([service.kv["gato"], service.kv["peixe"]], axis=0)

    assert np.allclose(service.embed_query("gato peixe"), expected, atol=1e-6)


def test_unknown_words_are_ignored_in_the_average(service):
    assert np.allclose(service.embed_query("gato peixe palavradesconhecida"),
                       service.embed_query("gato peixe"), atol=1e-6)


def test_text_without_known_words_returns_none(service):
    assert service.embed_query("zzz yyy xxx") is None
    assert service.embed_query("") is None


def test_embed_documents_returns_one_vector_or_none_per_text(service):
    vectors = service.embed_documents(["gato come", "zzz", "cachorro osso"])

    assert len(vectors) == 3
    assert vectors[1] is None
    assert len(vectors[0]) == len(vectors[2]) == 8


def test_a_new_service_loads_the_saved_model_on_first_use(service, model_path):
    fresh = Word2VecService()
    assert fresh.kv is None

    vector = fresh.embed_query("gato peixe")

    assert fresh.kv is not None                       # carregou do disco sozinho
    assert np.allclose(vector, service.embed_query("gato peixe"), atol=1e-6)