from conftest import EXAMPLE_MD
from req_validator.loader import load_document
from req_validator.quotes import QuoteIndex, norm


def idx():
    return QuoteIndex(load_document(EXAMPLE_MD))


def test_norm_spaces_and_quotes():
    assert norm("«Порог, ₸»  1 000") == norm('"порог, ₸" 1000')


def test_exact_quote_found():
    assert idx().find("Месяц определяется по дате совершения покупки в Алматы") is not None


def test_markdown_markup_ignored():
    assert idx().find("REST type | GET") is not None


def test_small_typo_tolerated():
    assert idx().find("Сервис передает push на отправку в течении минуты после получения события") is not None


def test_fabricated_quote_rejected():
    i = idx()
    assert i.find("Система должна работать быстро и удобно") is None
    assert i.find("Порог задаётся в долларах США от 10 до 100") is None


def test_ellipsis_quote():
    assert idx().find("Держатель активной карты KZT … По умолчанию уведомление выключено") is not None
