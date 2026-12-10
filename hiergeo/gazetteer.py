"""Optional gazetteer-extended place parser.

:class:`ExtendedPlaceParser` is a drop-in replacement for
:class:`hiergeo.routing.PlaceParser` (same ``parse`` / ``candidates`` interface,
same :class:`~hiergeo.routing.Route` result) for queries whose place is not
written as "<city>, <country>" with the corpus spelling. It is deterministic and
has no learned component. The benchmark numbers in the paper use
``PlaceParser``; this class is off by default everywhere.

Resolution order for one query:

1. The released parser. A city route is returned unchanged. A country found by
   the released parser is kept, and only the city slot in front of it is looked
   up again (alternate names, misspellings).
2. "the capital of <country>" / "<country>'s capital".
3. Exact gazetteer lookup of the place phrase (the text after the first
   " in / near / around / at ", split on commas): alternate-language names of
   countries and corpus cities, a corpus city without its country when the name
   is unique in the corpus, and first-level region names (routed to the
   country).
4. A demonym ("Angolan").
5. Fuzzy lookup of the same phrase: optimal-string-alignment distance of at
   most 1 edit (2 edits for names of 8+ characters; in the city slot of
   "<city>, <known country>": 1 edit from 3 characters, 2 from 5). Names shorter
   than 4 characters and ordinary English words are never fuzzy-matched.
   Corpus spellings are tried before alternate names.

Whenever a form or the nearest fuzzy match belongs to more than one entity the
parser abstains and the query is searched globally. A country without images in
the corpus also gives a global route, as in the released parser.

The thresholds above were selected on the development half of the
implicit-place queries and are fixed here.

The following checks keep the parser from over-reaching (``conservative=True``,
the default). ``conservative=False`` is the configuration without them; it runs
the demonym scan (step 4) before step 3, accepts a demonym anywhere in the
query and also fuzzy-matches region names.

- Acronyms stay case-sensitive, as in the released parser: "near us" and
  "in uk" name no country.
- A city without its country is routed only when the corpus city is the most
  populous GeoNames populated place with that primary or ASCII name ("Delhi"
  is an alternate name of Delingha, China, but names Delhi, India; "Saint
  Louis" and "St. Louis" are one name), when no place of that name in another
  country is at least half its size ("Palm Beach"), when the form is not an
  alternate name, in any language, of a larger city of 100,000 or more
  ("Москва" for Moscow, Idaho; the corpus spelling itself yields only to a
  city of 500,000 or more and ten times its size: "Londres"), and when the
  name is not also a country or a first-level region of another country
  ("Antigua", "Kochi").
- In "<city>, <region>" the region decides the country ("Toledo, Ohio"). When
  the corpus city of that name lies in another region of the country, the
  country shard is used ("Portland, Maine"; the corpus city is in Oregon).
  A city without its country in front of any other text is routed only when
  that text is the city's own first-level region or within fuzzy distance of
  a name of its own country ("Salem, MA", "Cairo, IL" and "Halifax, West
  Yorkshire" are not the corpus cities of that name).
- English words. An alternate name that is one ordinary English word, or a
  word-list entry under four letters, is not used by itself ("end", "pain",
  "island", "Sam"); behind a city of its country it still is ("Santiago,
  Chili"). A small corpus city named by one ordinary word, or by ordinary words
  ending in a facility or settlement noun, is not routed without its country
  ("Mission", "August", "Central Park", "Garden City"); a misspelling of its
  own country behind it is enough ("David, Panma"). Every other alternate name
  or corpus city found in the word list, and a region or country made of
  ordinary words, is routed only when typed with a capital letter and without
  an article ("in Aurora", "in Reunion"; not "in aurora", "at a reunion").
  Only a lower-case "a" / "an" is an article ("An Nhon" is a city). A
  one-word corpus city whose name is two ordinary words written together
  ("Greenwood", "Northfield") also needs its capital letter or its country.
- A short list of forms better known as something else is not routed without a
  country: given names ("David", "Maurice"), a nickname ("Indy"), a land-use
  term ("brownfield") and names shared with a small town or an island group
  ("Uman", "Orkney"). Region names
  made only of direction words are not used ("West Coast", "Far North"), and a
  region that is a given name needs its capital letter ("Miranda").
- A demonym is used in two positions only: directly before a land-cover
  category or settlement noun that ends a query without a place phrase
  ("Egyptian residential area", "Irish town"), and as "in a/an <demonym>
  city/town/village". A capitalised settlement word without an article makes it
  the name of a place ("Spanish Town"). It is skipped after a direction word or
  prefix ("Northern Irish town"), and a place phrase that is not resolved is never overridden by
  a demonym in front of it ("Indian restaurant in London"). "American" and
  "Central African" are not used; "French", "Polish" and "Afghan" need their
  capital letter.
- When the country name found by the released parser is only part of the place
  phrase, the whole phrase is looked up first: a region decides ("New Mexico",
  "Northern Ireland"), and the name of a place elsewhere abstains ("Jersey
  City", "New Guinea", "Niger State").
- A phrase that is exactly a country, a region, a GeoNames populated place of
  a corpus country, a city of 15,000 or more anywhere or an alternate name of
  a city of 500,000 or more is not a misspelling: in the city slot, "Shanghai, China" and "Georgia, United States"
  stay on the country shard instead of moving to a similarly spelt corpus city,
  and a free-standing place name is not fuzzy-matched ("Wien" is not Sweden,
  "Kitale" is not Italy). An alternate city name one edit from a country name
  is read as the country ("Tunisa").
- Alternate names shorter than 5 letters are matched exactly only, and a
  phrase that is a known name plus two more letters is not a misspelling of it
  ("Dominicana" is not "Dominica"). A misspelling that is as near to an English
  alternate name of another country abstains ("Holand": Poland or Holland).
- Alternate country names are not used, and not fuzzy-matched, when the
  released parser treats them as ambiguous ("Korea"), when they are one edit
  from the usual name of another country ("Nigera": Niger or Nigeria), or when
  they name a city of 15,000 or more or a first-level region in another
  country ("Salvador", "Columbia", "Fuji", "Papua", "Hesperia").

Data: ``resources/gazetteer.json.gz`` is derived from GeoNames (CC BY 4.0),
``resources/demonyms.json`` from mledoze/countries (ODbL 1.0) and
``resources/english_words.txt.gz`` from SCOWL; each file carries its own
attribution. They are built by ``scripts/build_gazetteer.py``.
"""

from __future__ import annotations

import gzip
import json
import re
import unicodedata
from collections import defaultdict
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

from .routing import COUNTRY_ACRONYMS, COUNTRY_ALIASES, GeoIndex, PlaceParser, Route, default_country_gazetteer

try:  # optional accelerator: pip install "hiergeo[fuzzy]"
    from rapidfuzz import process as _rf_process
    from rapidfuzz.distance import OSA as _rf_osa
except ImportError:  # pure-Python fallback below gives the same results
    _rf_process = None
    _rf_osa = None

# Fuzzy-matching thresholds (number of letters, spaces not counted).
MIN_LEN, LEN_TWO_EDITS = 4, 8  # free-standing place phrase
MIN_LEN_CITY_SLOT, LEN_TWO_EDITS_CITY_SLOT = 3, 5  # city slot of "<city>, <known country>"

_PUNCT = re.compile(r"[\-‐‑–—'’`.,]")
_SPACES = re.compile(r"\s+")
_PREPOSITION = re.compile(r"\s(?:in|near|around|at)\s", re.I)
_CAPITAL_OF = re.compile(r"\bcapital(?:\s+city)?\s+of\s+(.+)$", re.I)
_POSSESSIVE_CAPITAL = re.compile(r"^(?:the\s+)?(.+?)['’]s\s+capital(?:\s+city)?$", re.I)
_ARTICLE = re.compile(r"^(?:the|an?)\s+", re.I)
# conservative: a capitalised "A" / "An" is part of a name ("An Nhon", "A Coruna"), "The" is not ("The Gambia")
_ARTICLE_LOWER = re.compile(r"^(?:[Tt]he|THE|an?)\s+")
AMBIGUOUS_DEMONYMS = frozenset({"american", "central african"})  # a continent and a region, not one country
# Names the released parser leaves out as aliases because they can refer to more than one country.
AMBIGUOUS_COUNTRY_FORMS = frozenset({"america", "korea", "congo", "guinea", "guiana"})
MIN_LEN_ALT_FUZZY = 5  # alternate names with fewer letters are matched exactly only
# A demonym after one of these words is part of a longer name ("Northern Irish", "West Indian", "Anglo-Indian").
_BEFORE_DEMONYM = frozenset({
    "north", "south", "east", "west", "northern", "southern", "eastern", "western", "central", "latin", "new",
    "upper", "lower", "greater", "native", "american", "non", "anti", "pro", "pre", "post", "anglo", "afro", "indo",
    "sino", "franco",
})
_DEMONYM_SETTLEMENT = re.compile(r"^(?:an?\s+)?(.+?)\s+(?:city|town)$", re.I)
_DEMONYM_PLACE = re.compile(r"^((?:an?|the)\s+)?(.+?)\s+(city|cities|town|towns|village|villages)$", re.I)
_SETTLEMENT_NOUNS = frozenset({"city", "cities", "town", "towns", "village", "villages"})
_CATEGORY_NOUNS = (
    "agricultural area", "commercial area", "forest", "industrial area", "park", "residential area",
    "transportation infrastructure", "urban area", "vegetated area", "water body", "open lot",
    "agricultural", "commercial", "industrial", "residential", "transportation", "urban", "water",
)
# What may follow a demonym: the land-cover categories of the benchmark (singular or plural) or a settlement.
_DEMONYM_NOUNS = frozenset(_CATEGORY_NOUNS) | frozenset({
    "agricultural areas", "commercial areas", "forests", "forest area", "forest areas", "industrial areas", "parks",
    "residential areas", "urban areas", "vegetated areas", "water bodies", "open lots", "city", "cities", "town",
    "towns", "village", "villages",
})
# Demonyms that are also ordinary English words; they need their capital letter.
_WORD_DEMONYMS = frozenset({"afghan", "french", "polish"})
# "<country> State" is a region when another country has a first-level region of that name ("Niger State").
_REGION_WORDS = frozenset({"state", "province"})
_ADMIN_WORDS = frozenset({
    "province", "district", "region", "governorate", "oblast", "division", "department", "state", "parish",
    "county", "prefecture", "krai", "municipality", "voivodeship", "territory", "d c", "dc", "city",
    "metropolitan", "capital", "of", "federal", "autonomous",
})


def normalize(text: str) -> str:
    """Case-fold, strip accents and place-name punctuation, collapse whitespace."""
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return _SPACES.sub(" ", _PUNCT.sub(" ", text)).strip()


def osa_distance(a: str, b: str, max_distance: int) -> int:
    """Optimal string alignment distance (edits and adjacent transpositions); ``max_distance + 1`` if larger."""
    la, lb = len(a), len(b)
    if abs(la - lb) > max_distance:
        return max_distance + 1
    before: List[int] = []
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        ai = a[i - 1]
        for j in range(1, lb + 1):
            bj = b[j - 1]
            best = prev[j - 1] + (ai != bj)
            if prev[j] + 1 < best:
                best = prev[j] + 1
            if cur[j - 1] + 1 < best:
                best = cur[j - 1] + 1
            if i > 1 and j > 1 and ai == b[j - 2] and a[i - 2] == bj and before[j - 2] + 1 < best:
                best = before[j - 2] + 1
            cur[j] = best
        if min(cur) > max_distance and min(prev) > max_distance:
            return max_distance + 1
        before, prev = prev, cur
    return min(prev[lb], max_distance + 1)


class _Table:
    """Normalised surface form -> entities, with exact and fuzzy lookup."""

    def __init__(self) -> None:
        self.forms: Dict[str, Set] = defaultdict(set)
        self._keys: Optional[List[str]] = None
        self._by_length: Dict[int, List[str]] = {}
        self._cache: Dict[Tuple[str, int, int, bool], Tuple[Optional[object], Optional[int], bool]] = {}

    def add(self, form: str, entity) -> None:
        key = normalize(form)
        if key:
            self.forms[key].add(entity)

    def exact_all(self, text: str) -> Set:
        return self.forms.get(normalize(text), set())

    def exact(self, text: str):
        entities = self.exact_all(text)
        return next(iter(entities)) if len(entities) == 1 else None

    def _nearest(self, key: str, max_distance: int, min_key_letters: int = 0, no_extension: bool = False) -> Tuple[Optional[int], Set]:
        """Smallest distance within ``max_distance`` and every entity at that distance."""
        if self._keys is None:
            self._keys = list(self.forms)
            for k in self._keys:
                self._by_length.setdefault(len(k), []).append(k)
        if _rf_process is not None:
            hits = [(k, d) for k, d, _ in _rf_process.extract(
                key, self._keys, scorer=_rf_osa.distance, score_cutoff=max_distance, limit=None)]
        else:
            hits = []
            for length in range(len(key) - max_distance, len(key) + max_distance + 1):
                for k in self._by_length.get(length, ()):
                    d = osa_distance(key, k, max_distance)
                    if d <= max_distance:
                        hits.append((k, d))
        if min_key_letters:
            hits = [(k, d) for k, d in hits if len(k.replace(" ", "")) >= min_key_letters]
        if no_extension:  # "dominicana" is "dominica" plus two letters, not a misspelling of it ("perruu" is one)
            hits = [(k, d) for k, d in hits if not (d >= 2 and key.startswith(k) and set(key[len(k):]) != {k[-1]})]
        if not hits:
            return None, set()
        best = min(d for _, d in hits)
        return best, set().union(*(self.forms[k] for k, d in hits if d == best))

    def fuzzy(self, text: str, max_distance: int, min_key_letters: int = 0, no_extension: bool = False):
        """``(entity, distance, hit)``. ``entity`` is None when nothing is in range (``hit`` False) or on a tie (``hit`` True).

        ``min_key_letters`` ignores shorter names of the table; ``no_extension`` ignores a name that the text
        merely extends by two or more letters.
        """
        key = normalize(text)
        if max_distance <= 0 or not key or not self.forms:
            return None, None, False
        slot = (key, max_distance, min_key_letters, no_extension)
        if slot not in self._cache:
            if len(self._cache) > 100_000:
                self._cache.clear()
            best, entities = self._nearest(key, max_distance, min_key_letters, no_extension)
            self._cache[slot] = (
                (None, None, False) if best is None else (next(iter(entities)) if len(entities) == 1 else None, best, True)
            )
        return self._cache[slot]


def _open_resource(name: str, resource_dir: Optional[Path]):
    source = Path(resource_dir) / name if resource_dir is not None else resources.files("hiergeo.resources").joinpath(name)
    return source.open("rb")


@lru_cache(maxsize=4)
def load_gazetteer(resource_dir: Optional[Path] = None) -> dict:
    """The gazetteer resource, with the demonyms merged into the country entries."""
    with _open_resource("gazetteer.json.gz", resource_dir) as raw, gzip.open(raw, "rt", encoding="utf-8") as handle:
        data = json.load(handle)
    with _open_resource("demonyms.json", resource_dir) as raw:
        demonyms = json.loads(raw.read().decode("utf-8"))["demonyms"]
    for country, entry in data["countries"].items():
        entry["demonyms"] = demonyms.get(country, [])
    return data


@lru_cache(maxsize=4)
def load_english_words(resource_dir: Optional[Path] = None) -> FrozenSet[str]:
    with _open_resource("english_words.txt.gz", resource_dir) as raw, gzip.open(raw, "rt", encoding="utf-8") as handle:
        return frozenset(line.strip() for line in handle if line.strip() and not line.startswith("#"))


class ExtendedPlaceParser(PlaceParser):
    """Released parser followed by gazetteer and fuzzy lookup (see module docstring).

    The gazetteer only makes corpus places reachable: cities are restricted to
    those of ``geo_index``, and corpus countries or cities that the resource
    does not list keep their corpus name as the only form.

    ``fuzzy=False`` keeps only exact gazetteer lookups; ``conservative`` is
    described in the module docstring. ``demonym_rule`` and
    ``strip_admin_words`` enable two further rules for queries that are still
    unresolved; they are off by default and are not part of the evaluated
    configuration:

    - ``demonym_rule``: an unlisted demonym in "<X> city/town" or in front of a
      category noun is matched to the country whose name shares its stem
      ("Angolian town" -> Angola).
    - ``strip_admin_words``: generic administrative words are removed from the
      place phrase and the rest is looked up ("Luanda Province" -> Angola).
    """

    def __init__(
        self,
        geo_index: GeoIndex,
        gazetteer: Optional[Iterable[str]] = None,
        *,
        fuzzy: bool = True,
        conservative: bool = True,
        demonym_rule: bool = False,
        strip_admin_words: bool = False,
        resource_dir: Optional[str | Path] = None,
    ) -> None:
        names = set(gazetteer if gazetteer is not None else default_country_gazetteer())
        super().__init__(geo_index, names)
        self.fuzzy = fuzzy
        self.conservative = conservative
        self.demonym_rule = demonym_rule
        self.strip_admin_words = strip_admin_words
        resource_dir = Path(resource_dir) if resource_dir is not None else None
        data = load_gazetteer(resource_dir)
        self._words = load_english_words(resource_dir)
        self._same_country: Dict[str, str] = dict(data["same_country"])
        self._place_names: Dict[str, List[str]] = data.get("place_names", {})
        self._place_sets: Dict[str, FrozenSet[str]] = {}
        self._all_places: Optional[FrozenSet[str]] = None
        self._region_names = frozenset(data.get("region_names", ()))
        self._exonyms = data.get("exonyms", ())
        # Forms that are English words (conservative): not routed on, or only when capitalised.
        self._word_blocked = frozenset(data.get("word_names_blocked", ())) if conservative else frozenset()
        self._word_cased = frozenset(data.get("word_names_cased", ())) if conservative else frozenset()
        # Forms that are not routed on when conservative (see module docstring).
        self._shared_city_names = frozenset(data.get("shared_city_names", ())) if conservative else frozenset()
        self._confusable = (
            frozenset(data.get("confusable_country_names", ())) | AMBIGUOUS_COUNTRY_FORMS if conservative else frozenset())
        self._capital: Dict[str, str] = {c: v["capital"] for c, v in data["countries"].items() if v.get("capital")}
        self._article = _ARTICLE_LOWER if conservative else _ARTICLE
        # First-level region of each corpus city and the regions of the corpus countries by name (conservative).
        self._city_admin1: Dict[Tuple[str, str], str] = (
            {(v["country"], v["city"]): v["admin1"] for v in data["cities"] if v.get("admin1")} if conservative else {})
        self._admin1_names: Dict[str, List[str]] = data.get("admin1_names", {})

        self._country_any, self._country_canonical, self._country_alt = _Table(), _Table(), _Table()
        # Alternate names that are in the English word list ("Holland"), and alternate names that are not routed on
        # by themselves but still name their country behind one of its cities ("Santiago, Chili").
        self._country_english_alt, self._country_weak, self._country_rival = _Table(), _Table(), _Table()
        self._demonym, self._region, self._city_any = _Table(), _Table(), _Table()
        self._city_in: Dict[str, _Table] = defaultdict(_Table)
        self._city_in_canonical: Dict[str, _Table] = defaultdict(_Table)
        self._city_in_alt: Dict[str, _Table] = defaultdict(_Table)

        aliases = list(COUNTRY_ALIASES.items())
        if not conservative:  # otherwise acronyms stay case-sensitive (released parser): lower-case "us" is a pronoun
            aliases += list(COUNTRY_ACRONYMS.items())
        extra = sorted(c for c in names | set(geo_index.countries) if c not in data["countries"] and c not in self._same_country)
        for country in list(data["countries"]) + extra:
            entry = data["countries"].get(country, {})
            for name in [country] + [alias for alias, target in aliases if target == country]:
                self._country_any.add(name, country)
                self._country_canonical.add(name, country)
            for name in entry.get("alt", ()):
                if normalize(name) in self._confusable or normalize(name) in self._word_blocked:
                    self._country_weak.add(name, country)
                    if normalize(name) not in self._word_blocked and normalize(name) not in AMBIGUOUS_COUNTRY_FORMS:
                        self._country_rival.add(name, country)  # still a rival of a misspelling ("Holand")
                        if all(token in self._words for token in normalize(name).split()):
                            self._country_english_alt.add(name, country)
                    continue
                self._country_any.add(name, country)
                self._country_alt.add(name, country)
                if conservative and all(token in self._words for token in normalize(name).split()):
                    self._country_english_alt.add(name, country)
            for name in entry.get("demonyms", ()):
                if not (conservative and normalize(name) in AMBIGUOUS_DEMONYMS):
                    self._demonym.add(name, country)
        for alias, country in self._same_country.items():
            self._country_any.add(alias, country)
            self._country_canonical.add(alias, country)

        # Only cities of this corpus are routable; corpus cities missing from the resource keep their corpus name.
        listed = set()
        entries = []
        for v in data["cities"]:
            if v["city"] in geo_index.cities.get(v["country"], {}):
                listed.add((v["country"], v["city"]))
                entries.append((v["country"], v["city"], v["alt"]))
        entries += sorted((c, y, []) for c in geo_index.cities for y in geo_index.cities[c] if y and (c, y) not in listed)
        for country, city, alt in entries:
            pair = (country, city)
            for table in (self._city_any, self._city_in[country], self._city_in_canonical[country]):
                table.add(city, pair)
            for name in alt:
                if normalize(name) in self._word_blocked:
                    continue
                for table in (self._city_any, self._city_in[country], self._city_in_alt[country]):
                    table.add(name, pair)
        for region in data["regions"]:
            for name in region["names"]:
                if normalize(name) not in self._word_blocked:
                    self._region.add(name, region["country"])
        self._max_demonym_tokens = max((len(k.split()) for k in self._demonym.forms), default=1)
        self._country_names = [(k, c) for k, cs in self._country_canonical.forms.items() for c in sorted(cs)]

    # ------------------------------------------------------------------ lookups

    def _max_edits(self, text: str, city_slot: bool = False) -> int:
        if not self.fuzzy:
            return 0
        key = normalize(text)
        letters = len(key.replace(" ", ""))
        if city_slot:
            return 0 if letters < MIN_LEN_CITY_SLOT else (1 if letters < LEN_TWO_EDITS_CITY_SLOT else 2)
        if letters < MIN_LEN:
            return 0
        if key in self._confusable or (self.conservative and self._is_any_place(key)):
            return 0  # an ambiguous country name or the name of a real place is not a misspelling of another name
        if key in self._words or all(token in self._words for token in key.split()):
            return 0  # ordinary English words are never fuzzy-matched
        return 1 if letters < LEN_TWO_EDITS else 2

    def _tiered(self, canonical: _Table, alt: _Table, text: str, max_edits: int):
        """Canonical names first; a tie among canonical names abstains instead of falling through."""
        strict = self.conservative
        entity, distance, hit = canonical.fuzzy(text, max_edits, 0, strict)
        if hit:
            if strict and entity is not None and canonical is self._country_canonical:
                # an English name of another country that is as near: "Holand" is Holland, not Poland
                other, _, other_hit = self._country_english_alt.fuzzy(text, distance, MIN_LEN_ALT_FUZZY, strict)
                if other_hit and other != entity:
                    return None, distance
            return entity, distance
        entity, distance, _ = alt.fuzzy(text, max_edits, MIN_LEN_ALT_FUZZY if strict else 0, strict)
        if strict and entity is not None and alt is self._country_alt:
            # an alternate name that is not routed on by itself is still as near: "lania" is "Lanka" or "Dania"
            other, _, other_hit = self._country_rival.fuzzy(text, distance, MIN_LEN_ALT_FUZZY, strict)
            if other_hit and other != entity:
                return None, distance
        return entity, distance

    def _country(self, text: str) -> Optional[str]:
        country = self._country_any.exact(text)
        if country is None:
            country, _ = self._tiered(self._country_canonical, self._country_alt, text, self._max_edits(text))
        return country

    def _city(self, text: str, country: str):
        if country not in self._city_in:
            return None
        pair = self._city_in[country].exact(text)
        if pair is None and self.conservative and (
                self._is_other_place(text, country) or self._country_any.exact_all(text)
                or normalize(text) in self._region_names or self._region.exact_all(text)):
            return None  # a real place outside the corpus, a region or a country, not a misspelt corpus city
        if pair is None:
            pair, _ = self._tiered(self._city_in_canonical[country], self._city_in_alt[country], text, self._max_edits(text, True))
        return pair

    def _is_other_place(self, text: str, country: str) -> bool:
        if country not in self._place_sets:
            self._place_sets[country] = frozenset(self._place_names.get(country, ()))
        return normalize(text) in self._place_sets[country]

    def _is_any_place(self, key: str) -> bool:
        if self._all_places is None:
            self._all_places = (
                frozenset(name for names in self._place_names.values() for name in names) | self._region_names
                | frozenset(self._exonyms))
        return key in self._all_places

    def _contains_country_only(self, segment: str, country: str, country_names: Set[str]) -> bool:
        """A phrase with a country name in it that names a place elsewhere: a GeoNames place or region outside
        that country, "New <country>", or "<country> State" when that is a first-level region elsewhere."""
        key = normalize(segment)
        tokens = key.split()
        if tokens[:1] == ["new"] and " ".join(tokens[1:]) in country_names:
            return True
        if self._is_any_place(key) and not self._is_other_place(key, country):
            return True
        return len(tokens) > 1 and tokens[-1] in _REGION_WORDS and " ".join(tokens[:-1]) in self._region_names

    def _not_as_typed(self, segment: str) -> bool:
        """True when a place phrase without a country is an English word that is not routed on as typed.

        Blocked forms never are; the others need a capital letter and no article ("in Nice", not "in a nice").
        """
        bare = self._article.sub("", segment.strip())
        key = normalize(bare)
        if key in self._word_blocked:
            return True
        return key in self._word_cased and (bare != segment.strip() or not any(w[:1].isupper() for w in _PUNCT.sub(" ", bare).split()))

    def _countryless_city(self, segments: Iterable[str]):
        """``(pair, known)`` for a city written without its country.

        ``pair`` is None when the name belongs to several corpus cities or (``conservative``) to a more populous
        place elsewhere; ``known`` tells whether the name is a corpus city form at all.
        """
        known = False
        for segment in segments:
            if not self._city_any.exact_all(segment):
                continue
            known = True
            pair = self._city_any.exact(segment)
            if pair and normalize(segment) not in self._shared_city_names:
                return pair, True
        return None, known

    def _city_before_misspelt_country(self, city_text: str, country_text: str):
        """A corpus city form that is not routed by itself, followed by a misspelling of its own country
        ("David, Panma", "Central Park, United Stats"); None when the second phrase is a known place."""
        key = normalize(country_text)
        letters = len(key.replace(" ", ""))
        if not self.fuzzy or letters < MIN_LEN_CITY_SLOT or self._is_any_place(key):
            return None
        edits = 1 if letters < LEN_TWO_EDITS_CITY_SLOT else 2
        pairs = [p for p in self._city_any.exact_all(city_text) if osa_distance(key, normalize(p[0]), edits) <= edits]
        return pairs[0] if len(pairs) == 1 else None

    def _other_region(self, pair, text: str) -> Optional[Route]:
        """The route for "<city>, <region>" when the corpus city of that name lies in another region.

        The country shard when the region is in the city's country ("Portland, Maine": the corpus city is the one
        in Oregon), a global search otherwise; None when the region is the city's own or not a known region.
        """
        own = self._city_admin1.get(pair)
        codes = self._admin1_names.get(normalize(text))
        if not own or not codes or own in codes:
            return None
        if any(code.split(".")[0] == own.split(".")[0] for code in codes):
            return Route(scope="country", country=pair[0], mentioned_country=pair[0])
        return Route(scope="global")

    def _names_own_place(self, pair, text: str) -> bool:
        """True when ``text``, written behind a corpus city, is that city's first-level region or within fuzzy
        distance of a name of its country ("Portland, Oregon", "Rodino, Rusa"; not "Salem, MA")."""
        key = normalize(text)
        own = self._city_admin1.get(pair)
        if own and own in self._admin1_names.get(key, ()):
            return True
        if self._country_weak.exact_all(text) - {pair[0]}:
            return False  # an alternate name of another country ("Tripoli, Libano")
        letters = len(key.replace(" ", ""))
        if letters < MIN_LEN_CITY_SLOT:
            return False
        edits = (1 if letters < LEN_TWO_EDITS_CITY_SLOT else 2) if self.fuzzy else 0
        return any(pair[0] in countries and osa_distance(key, form, edits) <= edits
                   for form, countries in self._country_any.forms.items())

    def _exact_place(self, segments_raw: List[str], segments: List[str]) -> Optional[Route]:
        """Exact lookups of the place phrase, tried before the demonym scan (``conservative`` only)."""
        if not segments:
            return None
        if len(segments) >= 2:  # an alternate name that needs one of its country's cities in front of it
            c = self._country_weak.exact(segments[-1])
            pair = self._city_in[c].exact(segments[0]) if c in self.geo.cities else None
            if pair:
                return self._to_city(pair)
        if self._not_as_typed(segments_raw[-1]):
            return Route(scope="global")  # an ordinary word, not a place name
        if len(segments) >= 2:
            c = self._country_any.exact(segments[-1])
            if c is not None:
                return self._to_country(c, segments[0])
            c = self._region.exact(segments[-1])  # "<city>, <region>": the region decides the country
            if c is None:
                return None
            route = self._to_country(c, segments[0])
            if route.scope == "city":  # and the city must lie in that region
                return self._other_region((route.country, route.city), segments[-1]) or route
            return route
        variants = list(dict.fromkeys([segments_raw[0], segments[0]]))  # with and without a leading article
        for segment in variants:
            c = self._country_any.exact(segment)
            if c is not None:
                return self._to_country(c)
        pair, known = self._countryless_city(variants)
        if pair:
            if self.fuzzy and all(normalize(v) != normalize(pair[1]) for v in variants) and len(
                    normalize(segments[0]).replace(" ", "")) >= MIN_LEN:
                # an alternate city name one edit from a country name is read as the country ("Tunisa")
                c, _, hit = self._country_canonical.fuzzy(segments[0], 1, 0, True)
                if hit:
                    return self._to_country(c) if c is not None else Route(scope="global")
            return self._to_city(pair)
        for segment in variants:
            c = self._region.exact(segment)
            if c is not None:
                return self._to_country(c)
        return Route(scope="global") if known else None  # a known city name that is not routable: abstain

    def _demonym_country(self, text: str, tail: Optional[str] = None) -> Optional[str]:
        if not self.conservative:
            tokens = normalize(text).split()
            for n in range(min(self._max_demonym_tokens, len(tokens)), 0, -1):
                for i in range(len(tokens) - n + 1):
                    c = self._demonym.exact(" ".join(tokens[i:i + n]))
                    if c is not None:
                        return c
            return None
        if tail is not None:  # "... in a Japanese city": the place phrase is a demonym and a settlement word
            match = _DEMONYM_PLACE.match(tail)
            if not match or (normalize(match.group(2)) in _WORD_DEMONYMS and not match.group(2)[:1].isupper()):
                return None  # a place phrase that names something else is not overridden by a demonym before it
            if not match.group(1) and match.group(3)[:1].isupper():
                return None  # "Spanish Town" and "German Village" are names of places
            return self._demonym.exact(match.group(2))
        # no place phrase: the demonym must stand directly before a category or settlement noun that ends the query
        cased = [(raw, normalize(raw)) for raw in _PUNCT.sub(" ", text).split()]
        cased = [(raw, token) for raw, token in cased if token]
        tokens = [token for _, token in cased]
        for n in range(min(self._max_demonym_tokens, len(tokens) - 1), 0, -1):
            for i in range(len(tokens) - n):
                if " ".join(tokens[i + n:]) not in _DEMONYM_NOUNS:
                    continue
                c = self._demonym.exact(" ".join(tokens[i:i + n]))
                if c is None or (i > 0 and tokens[i - 1] in _BEFORE_DEMONYM):
                    continue
                if tokens[i] in _WORD_DEMONYMS and n == 1 and not cased[i][0][:1].isupper():
                    continue  # "polish" is a verb, "Polish" a demonym
                if tokens[-1] in _SETTLEMENT_NOUNS and len(tokens) == i + n + 1 and cased[-1][0][:1].isupper():
                    continue  # "Spanish Town" is the name of a place, "Spanish town" a description
                return c
        return None

    def _to_country(self, country: str, city_text: Optional[str] = None) -> Route:
        if country not in self.geo.cities:
            return Route(scope="global", mentioned_country=country)
        if city_text:
            pair = self._city(city_text, country)
            if pair:
                return Route(scope="city", country=pair[0], city=pair[1], mentioned_country=country)
        return Route(scope="country", country=country, mentioned_country=country)

    @staticmethod
    def _to_city(pair) -> Route:
        return Route(scope="city", country=pair[0], city=pair[1], mentioned_country=pair[0])

    # ------------------------------------------------------------------ resolution

    def _resolve(self, query: str) -> Tuple[Route, bool]:
        """``(route, decided)``; ``decided`` is False when no rule applied (global search)."""
        base = super().parse(query)
        if base.scope == "city":
            return base, True
        text = query.strip().rstrip(".").strip()
        prep = _PREPOSITION.search(text)
        tail = text[prep.end():].strip() if prep else text
        country = self._same_country.get(base.mentioned_country, base.mentioned_country)
        segments_raw = [s.strip() for s in tail.split(",") if s.strip()]
        segments = [s.strip() for s in self._article.sub("", tail).split(",") if s.strip()]

        capital = _CAPITAL_OF.search(tail) or _POSSESSIVE_CAPITAL.search(tail)
        if capital:
            c = country or self._country(capital.group(1))
            if c is not None:
                if c not in self.geo.cities:
                    return Route(scope="global", mentioned_country=c), True
                city = self._capital.get(c)
                if city and city in self.geo.cities[c]:
                    return self._to_city((c, city)), True
                return Route(scope="country", country=c, mentioned_country=c), True

        if country is not None:
            # The released parser matched a country name. If that name is only part of the last comma segment,
            # resolve the whole segment again ("Antigua Guatemala" is a city; "Paup New Guinea" is not Guinea).
            last = segments_raw[-1] if segments_raw else ""
            named = {normalize(country), normalize(base.mentioned_country)}
            if self.conservative:  # the matched surface itself, e.g. the acronym "USA"
                span = self.find_country(query)[1]
                named.add(normalize(query[span[0]:span[1]]))
            if last and normalize(last) not in named and self._country_any.exact(last) != country:
                if len(segments_raw) == 1 and country in self._city_in:
                    pair = self._city_in[country].exact(last)
                    if pair:
                        return self._to_city(pair), True
                # "Georgia, USA": the released parser takes the longest name; the acronym in the country slot decides
                other = COUNTRY_ACRONYMS.get(last) if self.conservative else None
                if other is None and self.conservative:
                    # the segment as a whole is a region or a city ("New Mexico", "Port of Spain"), or some other
                    # place that only contains the country name ("Jersey City", "New Guinea", "Niger State")
                    other = self._region.exact(last)
                    if other is None and len(segments_raw) == 1:
                        pair, _ = self._countryless_city([last])
                        if pair:
                            return self._to_city(pair), True
                    if other is None and self._contains_country_only(last, country, named):
                        return Route(scope="global"), True
                if other is None:
                    other = self._country(last)
                if other is not None:
                    country = other
            return self._to_country(country, segments[0] if len(segments) >= 2 else None), True

        if self.conservative:
            route = self._exact_place(segments_raw, segments)
            if route is not None:
                return route, True
        c = self._demonym_country(text, tail if prep else None)
        if c is not None:
            return self._to_country(c), True
        if not segments:
            return Route(scope="global"), False

        if len(segments) >= 2:
            c = self._country(segments[-1])
            if c is not None:
                return self._to_country(c, segments[0]), True
            if self.conservative:
                pair, _ = (None, False) if self._not_as_typed(segments_raw[0]) else self._countryless_city([segments_raw[0], segments[0]])
                elsewhere = self._city_any.exact_all(segments[-1])
                if pair and elsewhere and all(other[0] != pair[0] for other in elsewhere):
                    pair = None  # the last segment is a corpus city of another country
                other = self._other_region(pair, segments[-1]) if pair else None
                if other is not None:
                    return other, True  # "<city>, <region>" for a namesake of the corpus city in another region
                if pair and not self._names_own_place(pair, segments[-1]):
                    # the text behind the city is neither its region nor its country ("Salem, MA", "Cairo, IL")
                    return Route(scope="global"), True
                if pair is None and not elsewhere:
                    pair = self._city_before_misspelt_country(segments[0], segments[-1])
            else:
                pair = self._city_any.exact(segments_raw[0]) or self._city_any.exact(segments[0])
            if pair:  # a known, unique city in front of its region, a misspelling of its country or (not conservative) any text
                return self._to_city(pair), True
            return Route(scope="global"), False

        for segment in dict.fromkeys([segments_raw[0], segments[0]]):  # with and without a leading article
            c = self._country_any.exact(segment)
            if c is not None:
                return self._to_country(c), True
            pair = self._city_any.exact(segment)
            if pair:
                return self._to_city(pair), True
            if self._city_any.exact_all(segment):
                return Route(scope="global"), True  # city name shared by several corpus cities: abstain
            c = self._region.exact(segment)
            if c is not None:
                return self._to_country(c), True

        segment = segments[0]
        max_edits = self._max_edits(segment)
        candidates = []
        c, distance = self._tiered(self._country_canonical, self._country_alt, segment, max_edits)
        if c is not None:
            candidates.append((distance, 0, c))
        if not self.conservative:  # a free-standing phrase is not read as a misspelt region ("Pamana" is not Parana)
            c, distance, _ = self._region.fuzzy(segment, max_edits)
            if c is not None:
                candidates.append((distance, 1, c))
        if candidates:
            return self._to_country(min(candidates)[2]), True
        return Route(scope="global"), False

    def _demonym_by_stem(self, word: str) -> Optional[str]:
        word = normalize(word)
        if len(word) < 4:
            return None
        score: Dict[str, int] = defaultdict(int)
        for name, country in self._country_names:
            for token in [name] + [t for t in name.split() if len(t) >= 4]:
                shared = 0
                for a, b in zip(word, token):
                    if a != b:
                        break
                    shared += 1
                if shared >= 4 and shared >= len(token) - 2 and shared >= len(word) - 4:
                    score[country] = max(score[country], shared * 100 - abs(len(token) - shared))
        if not score:
            return None
        top = max(score.values())
        winners = [c for c, s in score.items() if s == top]
        return winners[0] if len(winners) == 1 else None

    def _resolve_optional(self, query: str) -> Optional[Route]:
        text = query.strip().rstrip(".").strip()
        prep = _PREPOSITION.search(text)
        tail = text[prep.end():].strip() if prep else text
        if self.demonym_rule:
            word = None
            if prep:
                match = _DEMONYM_SETTLEMENT.match(tail)
                word = match.group(1) if match else None
            else:
                key = normalize(text)
                for noun in _CATEGORY_NOUNS:
                    if key.endswith(" " + noun):
                        word = key[:-len(noun)].strip()
                        break
            if word:
                c = self._demonym_by_stem(word)
                if c is not None:
                    return self._to_country(c)
        if self.strip_admin_words and prep:
            segments = [s.strip() for s in _ARTICLE.sub("", tail).split(",") if s.strip()]
            if len(segments) == 1:
                tokens = normalize(segments[0]).split()
                core = [t for t in tokens if t not in _ADMIN_WORDS]
                if core and len(core) < len(tokens):
                    c = self._country_any.exact(" ".join(core))
                    if c is not None:
                        return self._to_country(c)
                    pair = self._city_any.exact(" ".join(core))
                    if pair:
                        return self._to_country(pair[0])  # a region named after a city: country shard
        return None

    def parse(self, query: str, use_city: bool = True) -> Route:
        route, decided = self._resolve(query)
        if not decided and (self.demonym_rule or self.strip_admin_words):
            route = self._resolve_optional(query) or route
        if not use_city and route.scope == "city":
            return Route(scope="country", country=route.country, mentioned_country=route.mentioned_country)
        return route
