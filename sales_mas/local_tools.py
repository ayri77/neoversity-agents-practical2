"""Локальні інструменти агента: чисті функції без LangChain.

Модель обирає, які числа показати, а оформлює їх код: живий прогін показав, що, округлюючи сама,
модель помиляється (55 358 959.5 → «55 359 960»). В інструмент їх обгортає кожен фреймворк сам —
LangGraph тут, CrewAI на кроці 7, — тому LangChain у цьому модулі не імпортуємо.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal

# Одиниці стилю short: дільник, підпис і скільки знаків після коми показуємо.
_UNITS = (
    (1, "", 0),
    (1_000, " тис.", 1),
    (1_000_000, " млн", 1),
    (1_000_000_000, " млрд", 1),
)


def _round(number: Decimal, decimals: int) -> Decimal:
    """Округлити «половина вгору»: 2,5 → 3, а не 2, як у вбудованому round() («до парного»)."""
    return number.quantize(Decimal(10) ** -decimals, rounding=ROUND_HALF_UP)


def _to_text(number: Decimal, decimals: int) -> str:
    """Округлене число текстом: тисячі через пробіл, дріб через кому."""
    rounded = _round(number, decimals)
    # Decimal пам'ятає знак навіть у нуля: -0.4 → «-0». Нуль друкуємо без знака.
    if rounded == 0:
        rounded = abs(rounded)
    # Формат «,» ставить кому між тисячами; міняємо її на пробіл, і лише потім крапку — на кому.
    return f"{rounded:,}".replace(",", " ").replace(".", ",")


def _full(number: Decimal) -> str:
    return _to_text(number, 0)


def _percent(number: Decimal) -> str:
    return _to_text(number * 100, 1) + " %"


def _short(number: Decimal) -> str:
    """Найменша одиниця, у якій число, округлене так, як його покажемо, менше за 1000."""
    for divisor, unit, decimals in _UNITS:
        scaled = number / divisor
        # Точність перевірки — та сама, що й показу: 999,94 тис. до цілого — 1000, до десятих — 999,9.
        if abs(_round(scaled, decimals)) < 1000:
            break
    # Без break (більше за тисячу мільярдів) лишається остання одиниця — млрд.
    return _to_text(scaled, decimals) + unit


_STYLES = {"full": _full, "short": _short, "percent": _percent}


def format_numbers(values: list[float], style: str = "full") -> list[str]:
    """Оформити числа для відповіді: full — 55 358 960, short — 55,4 млн, percent — 12,5 %."""
    # Стиль перевіряємо до циклу: помилка в стилі — помилка виклику, навіть коли чисел немає.
    if style not in _STYLES:
        raise ValueError(f"Невідомий стиль {style!r}; є: {', '.join(_STYLES)}")
    format_one = _STYLES[style]
    # Decimal(str(v)), а не Decimal(v): 0.1245 у пам'яті — 0.12449999…, а str дає те, що бачила людина.
    return [format_one(Decimal(str(value))) for value in values]
