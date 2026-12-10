#!/usr/bin/env python3
"""Build the gazetteer resources used by ``hiergeo.gazetteer.ExtendedPlaceParser``.

The resources shipped in ``hiergeo/resources/`` were built with this script; it
only needs to be re-run for a different corpus or a newer GeoNames dump.

Inputs (all public; download them into one directory, here ``gazetteer_src/``):

    https://download.geonames.org/export/dump/countryInfo.txt
    https://download.geonames.org/export/dump/admin1CodesASCII.txt
    https://download.geonames.org/export/dump/cities500.zip
    https://download.geonames.org/export/dump/alternateNamesV2.zip
    https://raw.githubusercontent.com/mledoze/countries/master/countries.json

    python scripts/build_gazetteer.py --sources gazetteer_src \
        --metadata data/hiergeo_metadata.csv \
        --queries data/bench/queries.jsonl --qrels data/bench/qrels.jsonl

Outputs (written to ``hiergeo/resources/``):

    gazetteer.json.gz       alternate names of the benchmark countries and corpus
                            cities, capitals, first-level regions, the names of all
                            populated places of the corpus countries, of all first-level
                            regions and of the cities of the world, and the lists of
                            forms that the default parser does not route on, or routes on
                            only when capitalised (GeoNames, CC BY 4.0)
    demonyms.json           English demonyms (mledoze/countries, ODbL 1.0)
    english_words.txt.gz    English word list that blocks fuzzy matching of ordinary
                            words (SCOWL, from the system dictionaries)

Only names of the benchmark countries, of the corpus cities and of the regions
that contain a corpus city are kept. A surface form is dropped when it could
refer to more than one of these entities, or when it collides with a category
name, so that every lookup is unambiguous by construction.
"""

from __future__ import annotations

import argparse
import collections
import csv
import gzip
import io
import json
import sys
import unicodedata
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hiergeo.benchmark import load_benchmark  # noqa: E402
from hiergeo.gazetteer import AMBIGUOUS_COUNTRY_FORMS, normalize, osa_distance  # noqa: E402
from hiergeo.routing import COUNTRY_ACRONYMS, COUNTRY_ALIASES, GeoIndex, default_country_gazetteer  # noqa: E402

GEONAMES_ATTRIBUTION = (
    "Place names from the GeoNames geographical database (https://www.geonames.org/), "
    "licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). "
    "Filtered and restructured; see scripts/build_gazetteer.py."
)
DEMONYM_ATTRIBUTION = (
    "English demonyms from mledoze/countries (https://github.com/mledoze/countries), "
    "made available under the Open Database License (ODbL) 1.0 "
    "(https://opendatacommons.org/licenses/odbl/1-0/). Filtered; see scripts/build_gazetteer.py."
)
WORDS_HEADER = """\
# English word list used to keep ordinary words from being fuzzy-matched to place names.
# Derived from SCOWL (Spell Checker Oriented Word Lists, http://wordlist.aspell.net/) as
# packaged in the Debian wamerican and wbritish word lists; lower-cased, accents and
# punctuation removed, entries with an apostrophe dropped. See scripts/build_gazetteer.py.
#
# Copyright 2000-2011 by Kevin Atkinson
#
# Permission to use, copy, modify, distribute and sell these word lists, the associated
# scripts, the output created from the scripts, and its documentation for any purpose is
# hereby granted without fee, provided that the above copyright notice appears in all
# copies and that both that copyright notice and this permission notice appear in
# supporting documentation. Kevin Atkinson makes no representations about the suitability
# of this array for any purpose. It is provided "as is" without express or implied warranty.
"""

# Benchmark country names that differ from the GeoNames / ISO short names.
MANUAL_ISO = {
    "Ivory Coast": "CI", "Côte d'Ivoire": "CI", "Democratic Republic of the Congo": "CD", "Congo": "CG",
    "Czech Republic": "CZ", "Palestine": "PS", "Myanmar": "MM", "Vatican City": "VA", "Timor-Leste": "TL",
    "Cabo Verde": "CV", "Micronesia": "FM", "São Tomé and Príncipe": "ST", "Eswatini": "SZ",
    "North Macedonia": "MK", "Curaçao": "CW", "Réunion": "RE", "Turkey": "TR", "Bahamas": "BS", "Gambia": "GM",
    "Kosovo": "XK", "South Korea": "KR", "North Korea": "KP", "Russia": "RU", "Laos": "LA", "Syria": "SY",
}
# alternateNames "languages" that are codes or links, not names.
PSEUDO_LANGUAGES = {
    "link", "wkdt", "post", "iata", "icao", "faac", "fr_1793", "abbr", "unlc", "phon", "piny", "tcid", "uicn",
    "ruian", "ifopt", "geoid", "nuts", "lauc",
}
BAD_CHARS = set(",()/;:،、·|[]\"")
# A corpus city form that is a name or an alternate name of a larger city of at least this size is not routed
# without its country ("Londres" is a village in Argentina and London in Spanish).
MIN_POP_NAMESAKE = 100_000
# The name of a city this large is never read as a misspelling of another name ("Kitale" is not Italy), and a
# country alternate name that is the name of a city this large in another country is not used ("Salvador",
# "Hesperia").
MIN_POP_PLACE = 15_000
# Alternate names of cities this large are never read as a misspelling of another name ("Wien"). The corpus
# spelling of a city yields to an alternate name of another city only when that city is this large and
# NAMESAKE_RATIO times its size ("Londres"; not "Bridgetown", an old name of Portland, Oregon).
MIN_POP_EXONYM = 500_000
NAMESAKE_RATIO = 10
# A corpus city whose name is an ordinary English word is routed without its country only above this size.
MIN_POP_WORD_CITY = 100_000
# A one-word corpus city name that is two ordinary words of at least this many letters written together
# ("Greenwood", "Northfield", "Pearland") is routed without its country only when typed with a capital letter.
MIN_LEN_COMPOUND_PART = 4
# Gazetteer forms that are better known as something else and are therefore not routed on without a country:
# a nickname of a city elsewhere, given names, towns below the size limits above whose name is an alternate
# country name, a name shared with islands that are not a populated place, and a land-use term.
OTHER_MEANINGS = frozenset({
    "indy", "maurice", "mauricio", "dominique", "domingo", "helene", "david", "mary", "mari", "thomas", "warren",
    "wayne", "stuart", "brandon", "winston", "uman", "ende", "orkney", "brownfield",
})
# First-level regions that are also given names: routed on only when typed with a capital letter.
GIVEN_NAME_REGIONS = frozenset({"diana", "miranda"})
# A region name made only of these words is not a place name by itself ("West Coast", "Far North", "National Capital");
# with an administrative word it is ("North Central Province").
GENERIC_REGION_WORDS = frozenset({
    "north", "south", "east", "west", "northern", "southern", "eastern", "western", "central", "centre", "center",
    "upper", "lower", "far", "middle", "inner", "outer", "coast", "coastal", "national", "capital", "federal",
})
# A small corpus city whose name is made of ordinary words and ends in one of these reads as a facility or a kind
# of settlement, not as that city ("Central Park", "Country Club", "Garden City", "Palm Beach").
FEATURE_NOUNS = frozenset({
    "park", "parks", "club", "city", "center", "centre", "garden", "gardens", "square", "plaza", "beach", "village",
    "town", "market", "station", "harbor", "harbour", "port", "airport", "campus", "estate", "estates", "mall",
})


def script_of(text: str) -> str:
    for ch in text:
        if ch.isalpha():
            return unicodedata.name(ch, "UNKNOWN").split()[0]
    return "NONE"


def clean(name: str):
    name = unicodedata.normalize("NFC", name).strip()
    if not name or any(ch in BAD_CHARS or ch.isdigit() for ch in name) or len(name) > 40:
        return None
    if len(name) < (3 if script_of(name) == "LATIN" else 2):
        return None
    return name


def fold_saint(key: str) -> str:
    """"st louis" and "saint louis" are one name."""
    return " ".join("saint" if token == "st" else token for token in key.split())


def read_geonames(src: Path, all_countries, pairs):
    """Collect the GeoNames records (and their alternate names) of the given countries and (country, city) pairs."""
    info = {}
    for line in open(src / "countryInfo.txt", encoding="utf-8"):
        if line.startswith("#") or not line.strip():
            continue
        f = line.rstrip("\n").split("\t")
        info[f[0]] = dict(name=f[4], capital=f[5], gid=int(f[16]) if f[16] else None)
    demonym_src = {c["cca2"]: c for c in json.load(open(src / "countries.json", encoding="utf-8"))}
    name2iso = {normalize(c["name"]): iso for iso, c in info.items()}
    for iso, c in demonym_src.items():
        if iso in info:
            name2iso.setdefault(normalize(c["name"]["common"]), iso)
    iso_of = {}
    for country in all_countries:
        iso = MANUAL_ISO.get(country) or name2iso.get(normalize(country))
        if iso is None or iso not in info:
            raise SystemExit(f"no ISO code for country {country!r}; add it to MANUAL_ISO")
        iso_of[country] = iso

    by_iso = collections.defaultdict(list)
    with zipfile.ZipFile(src / "cities500.zip") as z:
        for line in io.TextIOWrapper(z.open("cities500.txt"), encoding="utf-8"):
            f = line.rstrip("\n").split("\t")
            by_iso[f[8]].append(dict(gid=int(f[0]), name=f[1], ascii=f[2], alts=[a for a in f[3].split(",") if a],
                                     fcode=f[7], admin1=f[10], pop=int(f[14] or 0)))
    admin1 = {}
    admin1_name_count = collections.Counter()  # over all countries, to drop region names that are not unique
    for line in open(src / "admin1CodesASCII.txt", encoding="utf-8"):
        f = line.rstrip("\n").split("\t")
        admin1[f[0]] = dict(name=f[1], ascii=f[2], gid=int(f[3]))
        admin1_name_count[normalize(f[1])] += 1
        if normalize(f[2]) != normalize(f[1]):
            admin1_name_count[normalize(f[2])] += 1

    # corpus city -> GeoNames populated place of the same country (primary name first, then alternate names;
    # the most populous one on a tie)
    city_rec = {}
    for country, city in pairs:
        key = normalize(city)
        for names in (lambda r: [r["name"], r["ascii"]], lambda r: r["alts"]):
            cand = [r for r in by_iso.get(iso_of[country], []) if any(normalize(x) == key for x in names(r))]
            if cand:
                city_rec[(country, city)] = max(cand, key=lambda r: r["pop"])
                break
    city_admin1 = {p: admin1.get(f"{iso_of[p[0]]}.{r['admin1']}") for p, r in city_rec.items()}

    needed = {info[iso]["gid"] for iso in iso_of.values() if info[iso]["gid"]}
    needed |= {r["gid"] for r in city_rec.values()} | {a["gid"] for a in city_admin1.values() if a}
    alt = collections.defaultdict(list)
    with zipfile.ZipFile(src / "alternateNamesV2.zip") as z:
        for line in io.TextIOWrapper(z.open("alternateNamesV2.txt"), encoding="utf-8"):
            f = line.rstrip("\n").split("\t")
            gid = int(f[1])
            if gid not in needed:
                continue
            lang, name = f[2], f[3].strip()
            if lang in PSEUDO_LANGUAGES or not lang or not name:
                continue  # keep only names tagged with a language
            if len(f) > 7 and (f[6] == "1" or f[7] == "1"):
                continue  # colloquial or historic
            if len(lang) > 3 and "-" not in lang and "_" not in lang:
                continue
            alt[gid].append((name, lang))
    # an entry such as "Bosnian, Herzegovinian" holds two demonyms
    demonyms = {
        c: sorted({d.strip() for v in demonym_src.get(iso, {}).get("demonyms", {}).get("eng", {}).values()
                   for d in v.split(",") if d.strip()})
        for c, iso in iso_of.items()
    }
    # every GeoNames populated place of a corpus country: a query that names one of them exactly is not a typo
    place_names = {
        c: sorted({normalize(x) for r in by_iso.get(iso_of[c], []) for x in (r["name"], r["ascii"])} - {""})
        for c in sorted({country for country, _ in pairs})
    }
    # primary / ASCII name -> every GeoNames populated place of the world carrying it
    # and, for the cities of MIN_POP_NAMESAKE or more, every name including the alternate ones (any script)
    world_names = collections.defaultdict(list)
    world_alt_names = collections.defaultdict(list)
    exonyms = set()
    for iso, records in by_iso.items():
        for r in records:
            primary = {normalize(x) for x in (r["name"], r["ascii"])} - {""}
            for key in {fold_saint(x) for x in primary}:
                world_names[key].append((r["pop"], r["gid"], iso))
            if r["pop"] >= MIN_POP_NAMESAKE:
                for key in {fold_saint(normalize(x)) for x in r["alts"]} - {""}:
                    world_alt_names[key].append((r["pop"], r["gid"], iso))
            if r["pop"] >= MIN_POP_PLACE:
                exonyms |= primary
            if r["pop"] >= MIN_POP_EXONYM:
                exonyms |= {normalize(x) for x in r["alts"] if script_of(x) == "LATIN" and clean(x)}
    # names of the countries of the world and their parts ("Antigua and Barbuda"), and first-level regions by country
    world_countries = collections.defaultdict(set)
    for iso, c in info.items():
        key = normalize(c["name"])
        for part in [key] + key.split(" and "):
            world_countries[part].add(iso)
    region_isos = collections.defaultdict(set)
    for code, a in admin1.items():
        for key in {normalize(a["name"]), normalize(a["ascii"])} - {""}:
            region_isos[key].add(code.split(".")[0])
    # first-level regions of the corpus countries by name, and the region each corpus city lies in
    corpus_isos = {iso_of[country] for country, _ in pairs}
    admin1_names = collections.defaultdict(set)
    for code, a in admin1.items():
        if code.split(".")[0] in corpus_isos:
            english = [name for name, lang in alt.get(a["gid"], []) if lang == "en"]
            for key in {normalize(x) for x in [a["name"], a["ascii"]] + english} - {""}:
                admin1_names[key].add(code)
    city_admin1_code = {p: f"{iso_of[p[0]]}.{r['admin1']}" for p, r in city_rec.items() if city_admin1.get(p)}
    return dict(info=info, iso_of=iso_of, city_rec=city_rec, city_admin1=city_admin1, alt=alt, demonyms=demonyms,
                admin1_name_count=admin1_name_count, place_names=place_names, world_names=world_names,
                world_alt_names=world_alt_names, city_admin1_code=city_admin1_code,
                admin1_names={k: sorted(v) for k, v in sorted(admin1_names.items())},
                region_names=sorted(k for k in admin1_name_count if k), world_countries=world_countries,
                region_isos=region_isos, exonyms={k for k in exonyms if len(k.replace(" ", "")) >= 4})


def unique_forms(entities, alt_names):
    """entity -> {normalised form: most frequent surface}, and form -> set of entities carrying it."""
    forms, owner = {}, collections.defaultdict(set)
    for ent in entities:
        counts = collections.defaultdict(collections.Counter)
        for name in alt_names(ent):
            name = clean(name)
            if name is not None and normalize(name):
                counts[normalize(name)][name] += 1
        forms[ent] = {k: sorted(c.items(), key=lambda t: (-t[1], t[0]))[0][0] for k, c in counts.items()}
        for k in counts:
            owner[k].add(ent)
    return forms, owner


def shared_city_names(g, pairs, city_forms):
    """Forms of a corpus city that also name a more populous place, a country or a region elsewhere.

    A city written without its country is only routed when the corpus city is the most populous GeoNames
    populated place with that name ("Delhi" is an alternate name of Delingha, China, and the name of Delhi, India;
    "Saint-Louis" in Senegal is smaller than St. Louis in the United States), when no place of that name in
    another country is at least half its size ("Palm Beach"), when the form is not an alternate name, in any
    language, of a larger city of MIN_POP_NAMESAKE or more ("Москва" for Moscow, Idaho; for the corpus spelling
    itself, of a city of MIN_POP_EXONYM or more and NAMESAKE_RATIO times its size: "Londres"), and when the name
    is not that of another country ("Antigua") or of a first-level region of another country.
    """
    def elsewhere(form, rec, iso, corpus_spelling):
        key = fold_saint(form)
        own_gid, own_pop = (rec["gid"], rec["pop"]) if rec else (None, 0)
        for pop, gid, other_iso in g["world_names"].get(key, ()):
            if rec is None:
                if other_iso != iso:
                    return True
            elif gid != own_gid and (pop > own_pop or (other_iso != iso and 2 * pop >= own_pop)):
                return True
        for pop, gid, _ in g["world_alt_names"].get(key, ()):
            if gid == own_gid or pop <= own_pop:
                continue
            if not corpus_spelling or (pop >= MIN_POP_EXONYM and pop >= NAMESAKE_RATIO * own_pop):
                return True
        return False

    shared = set()
    for p in pairs:
        rec = g["city_rec"].get(p)
        iso = g["iso_of"][p[0]]
        for form in {normalize(p[1])} | set(city_forms[p]):
            if (g["world_countries"].get(form, {iso}) != {iso} or iso not in g["region_isos"].get(form, {iso})
                    or elsewhere(form, rec, iso, form == normalize(p[1]))):
                shared.add(form)
    return sorted(shared)


def confusable_country_forms(g, entities, country_forms, canonical):
    """Alternate country names that are ambiguous, one edit away from the usual name of another country, or the
    name of a city of MIN_POP_PLACE or more or of a first-level region in another country ("Salvador", "Columbia",
    "Fuji", "Papua", "Hesperia")."""
    by_length = collections.defaultdict(list)
    for key, country in canonical.items():
        by_length[len(key)].append((key, country))
    out = set()
    for c in entities:
        for form in country_forms[c]:
            if form in AMBIGUOUS_COUNTRY_FORMS:
                out.add(form)
                continue
            if any(pop >= MIN_POP_PLACE and iso != g["iso_of"][c] for pop, _, iso in g["world_names"].get(fold_saint(form), ())):
                out.add(form)
                continue
            if g["iso_of"][c] not in g["region_isos"].get(form, {g["iso_of"][c]}):
                out.add(form)  # a first-level region of another country ("Papua")
                continue
            for length in (len(form) - 1, len(form), len(form) + 1):
                if any(other != c and osa_distance(form, key, 1) <= 1 for key, other in by_length[length]):
                    out.add(form)
                    break
    return sorted(out)


def word_names(g, entities, pairs, country_forms, city_forms, regions, words, lower_words):
    """Gazetteer forms that are English words, split by how the default parser treats them without a country.

    ``blocked`` forms are not routed on: alternate names that are one ordinary (lower-case) English word ("end" is
    India in one language, "pain" Spain) or a word-list entry under four letters ("Sam"), small corpus cities
    named by one ordinary word ("Mission", "August") or by ordinary words that end in a FEATURE_NOUNS entry
    ("Central Park", "Country Club"), region names made of direction words ("West Coast") and the forms in
    OTHER_MEANINGS. ``cased`` forms are routed on only when typed with a capital
    letter and without an article: every other alternate name or corpus city in the word list ("Burma", "David",
    "Aurora", "Walnut Creek"), regions and countries named by ordinary words ("Falcon", "Reunion"), and one-word
    corpus cities that are two ordinary words written together ("Greenwood", "Northfield").
    """
    def kind(form):
        tokens = form.split()
        if all(t in lower_words for t in tokens):
            return "common"
        return "proper" if all(t in words for t in tokens) else None

    def is_compound(form):
        n = MIN_LEN_COMPOUND_PART
        return " " not in form and any(form[:i] in lower_words and form[i:] in lower_words for i in range(n, len(form) - n + 1))

    blocked, cased = set(), set()
    for form in {k for c in entities for k in country_forms[c]} | {k for p in pairs for k in city_forms[p]}:
        k = kind(form)
        if k and (len(form.replace(" ", "")) < 4 or (k == "common" and " " not in form)):
            blocked.add(form)
        elif k:
            cased.add(form)
    for region in regions:
        cased |= {normalize(n) for n in region["names"] if kind(normalize(n)) == "common" or normalize(n) in GIVEN_NAME_REGIONS}
        blocked |= {normalize(n) for n in region["names"] if all(t in GENERIC_REGION_WORDS for t in normalize(n).split())}
    cased |= {normalize(c) for c in entities if kind(normalize(c)) == "common"}
    for p in pairs:
        form, k = normalize(p[1]), kind(normalize(p[1]))
        pop = g["city_rec"][p]["pop"] if p in g["city_rec"] else 0
        if k == "common" and pop < MIN_POP_WORD_CITY and (" " not in form or form.split()[-1] in FEATURE_NOUNS):
            blocked.add(form)
        elif k or is_compound(form):
            cased.add(form)
    blocked |= OTHER_MEANINGS
    return sorted(blocked), sorted(cased - blocked)


def build(src: Path, geo: GeoIndex, category_names, words=(), lower_words=()):
    corpus_countries = sorted(geo.cities)
    pairs = sorted((country, city) for country in geo.cities for city in geo.cities[country])
    all_countries = sorted(set(default_country_gazetteer()) | set(corpus_countries))
    g = read_geonames(src, all_countries, pairs)
    iso_of, alt = g["iso_of"], g["alt"]

    # A benchmark name with the ISO code of a corpus country ("Côte d'Ivoire" / "Ivory Coast") becomes an alias.
    corpus_iso = {iso_of[c]: c for c in corpus_countries}
    entities = [c for c in all_countries if c in geo.cities or iso_of[c] not in corpus_iso]
    same_country = {c: corpus_iso[iso_of[c]] for c in all_countries if c not in entities}
    parser_known = {normalize(c) for c in all_countries} | {normalize(a) for a in COUNTRY_ALIASES} | {normalize(a) for a in COUNTRY_ACRONYMS}
    city_names = {normalize(city) for _, city in pairs}
    categories = {normalize(c) for c in category_names}
    all_demonyms = {normalize(d) for c in entities for d in g["demonyms"][c]}

    def country_alts(c):
        return [n for n, _ in alt.get(g["info"][iso_of[c]]["gid"], [])]

    def city_alts(p):
        return [n for n, _ in alt.get(g["city_rec"][p]["gid"], [])] if p in g["city_rec"] else []

    canonical = {normalize(c): same_country.get(c, c) for c in all_countries}
    canonical.update({normalize(a): same_country.get(t, t) for a, t in COUNTRY_ALIASES.items()})

    raw, owner = unique_forms(entities, country_alts)
    country_forms = {
        c: {k: s for k, s in raw[c].items()
            if k not in parser_known and k not in all_demonyms and len(owner[k]) == 1 and k not in city_names and k not in categories}
        for c in entities
    }
    country_form_set = parser_known | {k for c in entities for k in country_forms[c]}

    raw, owner = unique_forms(pairs, city_alts)
    city_forms = {
        p: {k: s for k, s in raw[p].items()
            if k != normalize(p[1]) and len(owner[k]) == 1 and k not in city_names
            and k not in country_form_set and k not in categories and k not in all_demonyms}
        for p in pairs
    }
    city_form_set = city_names | {k for p in pairs for k in city_forms[p]}

    demonym_count = collections.Counter(normalize(d) for c in entities for d in g["demonyms"][c])
    demonyms = {}
    for c in entities:
        keep = [d for d in g["demonyms"][c]
                if demonym_count[normalize(d)] == 1 and normalize(d) not in parser_known and normalize(d) not in city_form_set and len(d) >= 4]
        if keep:
            demonyms[c] = sorted(keep)

    capitals = {}
    for c in corpus_countries:
        cap = normalize(g["info"][iso_of[c]]["capital"])
        for p in pairs:
            rec = g["city_rec"].get(p)
            if p[0] == c and (normalize(p[1]) == cap or (rec and (normalize(rec["name"]) == cap or rec["fcode"] == "PPLC"))):
                capitals[c] = p[1]
                break

    taken = country_form_set | city_form_set | all_demonyms
    count = g["admin1_name_count"]
    regions = {}
    for p in pairs:
        a = g["city_admin1"].get(p)
        if not a or a["gid"] in regions:
            continue
        name = clean(a["name"])
        if name is None:
            continue
        k = normalize(name)
        if len(k) < 4 or count[k] != 1 or k in taken or k in categories:
            continue
        extra = {clean(a["ascii"])} | {clean(n) for n, lang in alt.get(a["gid"], []) if lang == "en"}
        extra = sorted(x for x in extra if x and normalize(x) != k and count[normalize(x)] <= 1 and normalize(x) not in taken)
        regions[a["gid"]] = dict(country=p[0], names=[name] + extra)

    gazetteer = dict(
        attribution=GEONAMES_ATTRIBUTION,
        license="CC BY 4.0",
        countries={c: dict(iso2=iso_of[c], alt=sorted(country_forms[c].values()), capital=capitals.get(c)) for c in entities},
        same_country=same_country,
        cities=[dict(country=p[0], city=p[1], alt=sorted(city_forms[p].values()),
                     **({"admin1": g["city_admin1_code"][p]} if p in g["city_admin1_code"] else {})) for p in pairs],
        regions=list(regions.values()),
        place_names=g["place_names"],
        region_names=g["region_names"],  # every first-level region of the world: never a misspelling of another name
        admin1_names=g["admin1_names"],  # region name -> codes, to compare with the "admin1" code of a corpus city
        shared_city_names=shared_city_names(g, pairs, city_forms),
        confusable_country_names=confusable_country_forms(g, entities, country_forms, canonical),
    )
    known = country_form_set | city_form_set | set(g["region_names"]) | {n for v in g["place_names"].values() for n in v}
    # names of the cities of the world and alternate names of the large ones: never a misspelling of another name
    gazetteer["exonyms"] = sorted(g["exonyms"] - known)
    gazetteer["word_names_blocked"], gazetteer["word_names_cased"] = word_names(
        g, entities, pairs, country_forms, city_forms, list(regions.values()), set(words), set(lower_words))
    stats = dict(
        countries=len(entities), corpus_countries=len(corpus_countries), cities=len(pairs),
        cities_matched=len(g["city_rec"]), country_forms=sum(len(v) for v in country_forms.values()),
        city_forms=sum(len(v) for v in city_forms.values()), demonym_countries=len(demonyms),
        capitals=len(capitals), regions=len(regions), place_names=sum(len(v) for v in g["place_names"].values()),
        shared_city_names=len(gazetteer["shared_city_names"]),
        confusable_country_names=len(gazetteer["confusable_country_names"]), exonyms=len(gazetteer["exonyms"]),
        word_names_blocked=len(gazetteer["word_names_blocked"]), word_names_cased=len(gazetteer["word_names_cased"]),
    )
    return gazetteer, dict(attribution=DEMONYM_ATTRIBUTION, license="ODbL-1.0", demonyms=demonyms), stats


def load_words(paths, lower_case_only=False):
    """The word list; with ``lower_case_only`` only the entries written in lower case (no proper nouns)."""
    words = set()
    for path in paths:
        with open(path, encoding="utf-8", errors="ignore") as handle:
            words |= {normalize(line.strip()) for line in handle
                      if line.strip() and "'" not in line and not (lower_case_only and line != line.lower())}
    words.discard("")
    return sorted(words)


def write_gzip(path: Path, text: str) -> None:
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as handle:  # reproducible bytes
        handle.write(text.encode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", required=True, help="directory with the GeoNames dumps and countries.json")
    ap.add_argument("--metadata", default="data/hiergeo_metadata.csv")
    ap.add_argument("--queries", default="data/bench/queries.jsonl")
    ap.add_argument("--qrels", default="data/bench/qrels.jsonl")
    ap.add_argument("--wordlists", nargs="*", default=["/usr/share/dict/american-english", "/usr/share/dict/british-english"])
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "hiergeo" / "resources"))
    args = ap.parse_args()

    csv.field_size_limit(10 ** 9)
    geo = GeoIndex.from_metadata_csv(args.metadata)
    queries, qrels = load_benchmark(args.queries, args.qrels)
    generic = {str(q["query_category_generic"]).strip() for q in queries if qrels[q["query_id"]]["has_positive"]}
    category_names = generic | ({str(q["category_raw"]).strip() for q in queries} - generic)

    words = load_words(args.wordlists)
    gazetteer, demonyms, stats = build(Path(args.sources), geo, category_names, words, load_words(args.wordlists, True))
    out = Path(args.out)
    write_gzip(out / "gazetteer.json.gz", json.dumps(gazetteer, ensure_ascii=False, separators=(",", ":")))
    (out / "demonyms.json").write_text(json.dumps(demonyms, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")
    write_gzip(out / "english_words.txt.gz", WORDS_HEADER + "\n".join(words) + "\n")
    stats["words"] = len(words)
    for name in ("gazetteer.json.gz", "demonyms.json", "english_words.txt.gz"):
        stats[name] = f"{(out / name).stat().st_size / 1024:.0f} KiB"
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
