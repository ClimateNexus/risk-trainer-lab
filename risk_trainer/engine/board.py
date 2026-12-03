"""The map: territories, borders, continents and the card deck, loaded from JSON."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SYMBOLS = ("infantry", "cavalry", "artillery")


@dataclass(frozen=True)
class Board:
    name: str
    territories: tuple[str, ...]              # index = territory id
    continents: tuple[str, ...]               # index = continent id
    continent_of: tuple[int, ...]             # territory id -> continent id
    continent_bonus: tuple[int, ...]
    continent_members: tuple[tuple[int, ...], ...]
    neighbours: tuple[tuple[int, ...], ...]   # territory id -> adjacent ids
    card_symbol: tuple[int, ...]              # territory id -> 0 inf / 1 cav / 2 art
    wild_cards: int

    @property
    def n_territories(self) -> int:
        return len(self.territories)

    @property
    def n_cards(self) -> int:
        return len(self.territories) + self.wild_cards

    def tid(self, name: str) -> int:
        """Territory id from its name (case-insensitive)."""
        try:
            return self._index()[name.strip().lower()]
        except KeyError:
            raise KeyError(f"unknown territory {name!r}") from None

    def cid(self, name: str) -> int:
        """Continent id from its name (case-insensitive)."""
        for i, c in enumerate(self.continents):
            if c.lower() == name.strip().lower():
                return i
        raise KeyError(f"unknown continent {name!r}")

    def card_name(self, card: int) -> str:
        if card >= self.n_territories:
            return "Wild"
        return f"{self.territories[card]} ({SYMBOLS[self.card_symbol[card]]})"

    def _index(self) -> dict[str, int]:
        idx = self.__dict__.get("_idx")
        if idx is None:
            idx = {t.lower(): i for i, t in enumerate(self.territories)}
            object.__setattr__(self, "_idx", idx)
        return idx

    @classmethod
    def from_dict(cls, data: dict) -> "Board":
        territories: list[str] = []
        continent_of: list[int] = []
        members: list[tuple[int, ...]] = []
        for ci, cont in enumerate(data["continents"]):
            if not cont["territories"]:
                raise ValueError(f"continent {cont['name']!r} has no territories")
            ids = []
            for t in cont["territories"]:
                if t in territories:
                    raise ValueError(f"territory {t!r} is listed twice")
                ids.append(len(territories))
                territories.append(t)
                continent_of.append(ci)
            members.append(tuple(ids))
        index = {t: i for i, t in enumerate(territories)}

        adjacency = data["adjacency"]
        unknown = (set(adjacency) | {n for ns in adjacency.values() for n in ns}) - set(index)
        if unknown:
            raise ValueError(f"adjacency names unknown territories: {sorted(unknown)}")
        neighbours = []
        for t in territories:
            ns = adjacency.get(t, [])
            if t in ns or len(set(ns)) != len(ns):
                raise ValueError(f"bad neighbour list for {t!r}")
            for n in ns:
                if t not in adjacency.get(n, []):
                    raise ValueError(f"border {t!r} -> {n!r} is not listed both ways")
            neighbours.append(tuple(index[n] for n in ns))

        cards = data.get("cards", {})
        symbols = cards.get("symbols", {})
        card_symbol = []
        for i, t in enumerate(territories):
            # Maps without card data get an even spread of symbols.
            card_symbol.append(SYMBOLS.index(symbols[t]) if t in symbols else i % 3)

        return cls(
            name=data.get("name", "custom"),
            territories=tuple(territories),
            continents=tuple(c["name"] for c in data["continents"]),
            continent_of=tuple(continent_of),
            continent_bonus=tuple(int(c["bonus"]) for c in data["continents"]),
            continent_members=tuple(members),
            neighbours=tuple(neighbours),
            card_symbol=tuple(card_symbol),
            wild_cards=int(cards.get("wilds", 2)),
        )

    @classmethod
    def load(cls, path: str | Path) -> "Board":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    @classmethod
    def classic(cls) -> "Board":
        return cls.load(DATA_DIR / "classic_map.json")
