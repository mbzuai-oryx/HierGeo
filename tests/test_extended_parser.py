import os
import random
from pathlib import Path

import numpy as np
import pytest

from hiergeo.gazetteer import ExtendedPlaceParser, load_english_words, load_gazetteer, normalize, osa_distance
from hiergeo.routing import GeoIndex, PlaceParser, Route

# Corpus (country, city) pairs taken from the released corpus; Kenya and France are deliberately absent.
ROWS = [
    ("Angola", "Luena"), ("Germany", "Abensberg"), ("India", "Cochin"), ("India", "Raipur"),
    ("Egypt", "Cairo"), ("Egypt", "Luxor"), ("Egypt", "Halwan"), ("Ivory Coast", "Abidjan"),
    ("Japan", "Gojo"), ("China", "Guangzhou"), ("China", "Jianghai"), ("Costa Rica", "San Jose"),
    ("Peru", "San Jose"), ("United States", "Selma"), ("Brazil", "Jatai"), ("Papua New Guinea", "Port Moresby"),
    ("Guatemala", "Antigua Guatemala"),
]


def make_geo() -> GeoIndex:
    geo = GeoIndex()
    for image_id, (country, city) in enumerate(ROWS):
        geo.cities.setdefault(country, {}).setdefault(city, []).append(image_id)
        geo.num_images += 1
    return geo


@pytest.fixture(scope="module")
def geo():
    return make_geo()


@pytest.fixture(scope="module")
def base(geo):
    return PlaceParser(geo)


@pytest.fixture(scope="module")
def parser(geo):
    return ExtendedPlaceParser(geo)


def route(parser, query, **kwargs):
    r = parser.parse(query, **kwargs)
    return (r.scope, r.country, r.city)


# ---------------------------------------------------------------- implicit place names


@pytest.mark.parametrize(
    "query,expected",
    [
        ("Parks in Deutschland", ("country", "Germany", None)),
        ("Industrial in Allemagne", ("country", "Germany", None)),
        ("Parks in Brasil", ("country", "Brazil", None)),
        ("Residential in 日本", ("country", "Japan", None)),
        ("Residential in Египет", ("country", "Egypt", None)),
        ("Park in Kochi, India", ("city", "India", "Cochin")),
        ("Urban in Louxor, Egypt", ("city", "Egypt", "Luxor")),
        ("Urban in Louxor, Égypte", ("city", "Egypt", "Luxor")),
        ("Urban in Helwan", ("city", "Egypt", "Halwan")),
    ],
)
def test_alternate_language_names(parser, query, expected):
    assert route(parser, query) == expected


@pytest.mark.parametrize(
    "query,expected",
    [
        ("Parks in Germny", ("country", "Germany", None)),
        ("Industrial in Deutchland", ("country", "Germany", None)),
        ("Urban in Lunea, Angola", ("city", "Angola", "Luena")),
        ("Residential in Abidjna, Ivory Coast", ("city", "Ivory Coast", "Abidjan")),
        ("Port in Port Moresby, Paup New Guinea", ("city", "Papua New Guinea", "Port Moresby")),
    ],
)
def test_misspellings(parser, query, expected):
    assert route(parser, query) == expected


@pytest.mark.parametrize(
    "query,country",
    [
        ("Commercial in a German city", "Germany"),
        ("Egyptian residential area", "Egypt"),
        ("Industrial in an Angolan town", "Angola"),
    ],
)
def test_demonyms(parser, query, country):
    assert route(parser, query) == ("country", country, None)


@pytest.mark.parametrize(
    "query,expected",
    [
        ("Residential in Cairo", ("city", "Egypt", "Cairo")),
        ("Residential near Luena", ("city", "Angola", "Luena")),
        ("Urban in Antigua Guatemala", ("city", "Guatemala", "Antigua Guatemala")),
    ],
)
def test_city_without_country(parser, query, expected):
    assert route(parser, query) == expected


@pytest.mark.parametrize(
    "query,country",
    [
        ("Forest in Bavaria", "Germany"),
        ("Find solar farms in Texas", "United States"),
        ("Water in Moxico Province", "Angola"),
    ],
)
def test_first_level_regions_route_to_their_country(parser, query, country):
    assert route(parser, query) == ("country", country, None)


def test_capitals(parser):
    assert route(parser, "Water in the capital of Egypt") == ("city", "Egypt", "Cairo")
    assert route(parser, "Water in Egypt's capital") == ("city", "Egypt", "Cairo")
    assert route(parser, "Water in the capital city of Ägypten") == ("city", "Egypt", "Cairo")
    # the capital of Germany is not a corpus city: fall back to the country shard
    assert route(parser, "Water in the capital of Germany") == ("country", "Germany", None)


def test_city_routing_can_be_disabled(parser):
    assert route(parser, "Park in Kochi, India", use_city=False) == ("country", "India", None)
    assert route(parser, "Residential in Cairo", use_city=False) == ("country", "Egypt", None)


def test_same_country_under_two_names(parser, base):
    # the benchmark writes "Côte d'Ivoire", the corpus "Ivory Coast"
    assert base.parse("Urban in Abidjan, Côte d'Ivoire").scope == "global"
    assert route(parser, "Urban in Abidjan, Côte d'Ivoire") == ("city", "Ivory Coast", "Abidjan")


# ---------------------------------------------------------------- abstention


@pytest.mark.parametrize(
    "query",
    [
        "Urban in San Jose",  # a corpus city of two countries
        "Residential in Springfield",  # not a corpus place
        "Residential in Atlantis",
        "Parks in Kenia",  # alternate name of a country without images
        "Parks in Kenya",
        "Kenyan residential area",
        "Show dense residential areas in Paris",
        "Find ports near Dubai",
        "Urban in Gujo",  # one edit from a 4-letter city: free-standing city names are not fuzzy-matched
        "Find industrial ports in Asia",
        "Show airports in Africa",
        "Find a Mediterranean-style resort near water",
        "Show European-style town squares",
        "Find a Middle Eastern garden with a pool",
        "Find solar farms in South America",
        "Show coastal settlements in North America",
        "Find airports with red rooftops",
        "Show industrial zones near a river",
        "Retrieve a park with a circular pond",
        "Find an Asian-style garden with a pool and lawn",
        "show us farms",
        "",
    ],
)
def test_ambiguous_unknown_and_no_place_queries_abstain(parser, query):
    assert parser.parse(query).scope == "global"
    assert parser.candidates(parser.parse(query)) is None


def test_ambiguous_city_is_resolved_by_its_country(parser):
    assert route(parser, "Urban in San Jose, Peru") == ("city", "Peru", "San Jose")
    assert route(parser, "Urban in San Jose, Costa Rica") == ("city", "Costa Rica", "San Jose")


def test_absent_country_is_reported(parser):
    r = parser.parse("Parks in Kenia")
    assert r == Route(scope="global", mentioned_country="Kenya")


def test_tie_between_two_nearest_names_abstains(geo):
    geo2 = make_geo()
    geo2.cities["Egypt"]["Luxer"] = [99]  # "Luxar" is one edit from both Luxor and Luxer
    geo2.num_images += 1
    assert route(ExtendedPlaceParser(geo2), "Urban in Luxar, Egypt") == ("country", "Egypt", None)
    assert route(ExtendedPlaceParser(geo), "Urban in Luxar, Egypt") == ("city", "Egypt", "Luxor")


def test_real_place_outside_the_corpus_is_not_treated_as_a_misspelling(geo, parser):
    # Shanghai and Tokyo are not corpus cities; the country shard is the right route
    assert route(parser, "Residential in Shanghai, China") == ("country", "China", None)
    assert route(parser, "Residential in Tokyo, Japan") == ("country", "Japan", None)
    loose = ExtendedPlaceParser(geo, conservative=False)
    assert route(loose, "Residential in Shanghai, China") == ("city", "China", "Jianghai")
    assert route(loose, "Residential in Tokyo, Japan") == ("city", "Japan", "Gojo")


@pytest.mark.parametrize(
    "query",
    ["Show American-style suburban blocks", "Retrieve Latin American colonial plazas", "Find a Japanese-style garden with a pond",
     "German style houses"],
)
def test_styles_and_ambiguous_demonyms_abstain(geo, parser, query):
    assert parser.parse(query).scope == "global"
    assert ExtendedPlaceParser(geo, conservative=False).parse(query).scope == "country"


def test_fuzzy_matching_can_be_disabled(geo):
    exact = ExtendedPlaceParser(geo, fuzzy=False)
    assert route(exact, "Parks in Germny") == ("global", None, None)
    assert route(exact, "Urban in Lunea, Angola") == ("country", "Angola", None)
    assert route(exact, "Parks in Deutschland") == ("country", "Germany", None)


def test_optional_rules_are_off_by_default(geo, parser):
    extra = ExtendedPlaceParser(geo, demonym_rule=True, strip_admin_words=True)
    for query, country in [
        ("Angolian residential area", "Angola"),
        ("Industrial in a Germanic town", "Germany"),
        ("Urban in Cairo Governorate", "Egypt"),
        ("Urban in Luena Province", "Angola"),
    ]:
        assert route(parser, query) == ("global", None, None)
        assert route(extra, query) == ("country", country, None)
    assert route(extra, "Find airports with red rooftops") == ("global", None, None)
    assert route(extra, "Urban in San Jose Province") == ("global", None, None)


# ---------------------------------------------------------------- free-form queries that must not be over-read

# A second corpus with the places that the checks below are about.
ROWS_WIDE = ROWS + [
    ("China", "Delingha"), ("Spain", "Toledo"), ("United States", "George"), ("Oman", "Muscat"),
    ("Dominica", "Roseau"), ("Dominican Republic", "Santo Domingo"), ("Canada", "Vancouver"), ("Ireland", "Dublin"),
    ("Poland", "Krakow"), ("United Kingdom", "Leeds"), ("South Korea", "Busan"), ("Niger", "Niamey"),
    ("Nigeria", "Lagos"), ("Pakistan", "Hyderabad"), ("Chile", "Santiago"), ("France", "Lyon"), ("Spain", "Madrid"),
]


@pytest.fixture(scope="module")
def wide_geo():
    geo = GeoIndex()
    for image_id, (country, city) in enumerate(ROWS_WIDE):
        geo.cities.setdefault(country, {}).setdefault(city, []).append(image_id)
        geo.num_images += 1
    return geo


@pytest.fixture(scope="module")
def wide(wide_geo):
    return ExtendedPlaceParser(wide_geo)


@pytest.fixture(scope="module")
def wide_loose(wide_geo):
    return ExtendedPlaceParser(wide_geo, conservative=False)


@pytest.mark.parametrize("query", ["Parks near us", "show us farms", "What is around us", "Fields in uk", "parks at uae"])
def test_lower_case_acronyms_are_not_countries(wide, base, query):
    assert route(wide, query) == ("global", None, None)
    assert base.parse(query).scope == "global"


def test_lower_case_acronym_check_is_what_blocks_the_pronoun(wide_loose):
    assert route(wide_loose, "Parks near us") == ("country", "United States", None)


@pytest.mark.parametrize(
    "query,country",
    [("Parks in the US", "United States"), ("UK farms", "United Kingdom"), ("Parks in the U.S.", "United States"),
     ("farms in the USA", "United States")],
)
def test_upper_case_acronyms_still_route(wide, query, country):
    assert route(wide, query) == ("country", country, None)


@pytest.mark.parametrize(
    "query",
    [
        "Parks in Delhi",  # an alternate name of Delingha, China, and the name of Delhi, India
        "Parks in Hyderabad",  # the corpus city is in Pakistan, the larger Hyderabad in India
        "Parks in Toledo",  # Toledo, Ohio is larger than the corpus city in Spain
    ],
)
def test_city_without_country_needs_to_be_the_largest_place_of_that_name(wide, wide_loose, query):
    assert route(wide, query) == ("global", None, None)
    assert wide_loose.parse(query).scope == "city"


def test_city_without_country_still_routes_when_it_is_the_largest(wide):
    assert route(wide, "Parks in Santiago") == ("city", "Chile", "Santiago")
    assert route(wide, "Parks in Busan") == ("city", "South Korea", "Busan")
    assert route(wide, "Parks in Hyderabad, Pakistan") == ("city", "Pakistan", "Hyderabad")
    assert route(wide, "Parks in Toledo, Spain") == ("city", "Spain", "Toledo")


def test_region_after_a_city_decides_the_country(wide, wide_loose):
    assert route(wide, "Parks in Toledo, Ohio") == ("country", "United States", None)
    assert route(wide, "Parks in Delhi, New York") == ("country", "United States", None)
    assert route(wide, "Parks in Paris, Texas") == ("country", "United States", None)
    assert route(wide_loose, "Parks in Toledo, Ohio") == ("city", "Spain", "Toledo")
    assert route(wide_loose, "Parks in Delhi, New York") == ("city", "China", "Delingha")


@pytest.mark.parametrize(
    "query",
    [
        "Indian Ocean coast",
        "Parks in Indian Ocean islands",
        "West Indian islands",
        "Water in the Irish Sea",
        "polish factory",
        "Polish the car in a garage",
        "nice french fries",
        "Northern Irish town",
        "Parks in Northern Irish town",
        "Parks in Spanish Harlem",
        "Parks in German East Africa",
        "Anglo-Irish estate",
    ],
)
def test_demonym_inside_a_longer_name_or_phrase_abstains(wide, query):
    assert route(wide, query) == ("global", None, None)


@pytest.mark.parametrize(
    "query,country",
    [
        ("Polish industrial area", "Poland"),
        ("Industrial in an Irish town", "Ireland"),
        ("open lot in a Spanish city", "Spain"),
        ("Irish agricultural area", "Ireland"),
        ("South Korean forests", "South Korea"),
        ("Irish town", "Ireland"),
        # letter case does not matter, except for the demonyms that are English words
        ("irish residential area", "Ireland"),
        ("Irish Residential Area", "Ireland"),
        ("IRISH RESIDENTIAL AREA", "Ireland"),
        ("Parks in a spanish city", "Spain"),
        ("French forest", "France"),
    ],
)
def test_demonym_before_a_category_or_settlement_noun_routes(wide, query, country):
    assert route(wide, query) == ("country", country, None)


def test_place_phrase_is_looked_up_before_demonyms(wide, wide_loose):
    assert route(wide, "Parks in British Columbia") == ("country", "Canada", None)
    assert route(wide_loose, "Parks in British Columbia") == ("country", "United Kingdom", None)


@pytest.mark.parametrize("query", ["Parks in Georgia, USA", "Parks in Georgia, US", "Parks in Georgia, United States"])
def test_region_or_country_name_in_the_city_slot_is_not_a_misspelt_city(wide, wide_loose, query):
    assert route(wide, query) == ("country", "United States", None)
    assert route(wide_loose, query) == ("city", "United States", "George")


def test_short_alternate_names_are_not_fuzzy_matched(wide, wide_loose):
    assert route(wide, "Parks in Roma") == ("global", None, None)
    assert route(wide_loose, "Parks in Roma") == ("country", "Oman", None)
    assert route(wide, "Parks in Oman") == ("country", "Oman", None)


def test_name_plus_two_letters_is_not_a_misspelling(wide, wide_loose):
    assert route(wide, "Parks in Dominicana") != ("country", "Dominica", None)
    assert route(wide_loose, "Parks in Dominicana") == ("country", "Dominica", None)
    assert route(wide, "Parks in Dominica") == ("country", "Dominica", None)
    # a repeated last letter is still a misspelling
    assert route(wide, "Parks in Germanyyy") == ("country", "Germany", None)
    assert route(wide, "Urban in Luenaaa, Angola") == ("city", "Angola", "Luena")


@pytest.mark.parametrize("query", ["Parks in Korea", "Parks in Nigera", "Parks in America"])
def test_ambiguous_country_names_abstain(wide, query):
    assert route(wide, query) == ("global", None, None)


def test_real_place_name_is_not_a_misspelt_country(wide, wide_loose):
    # Angol is a city in Chile and Styria a state of Austria; neither is in this corpus
    assert route(wide, "Parks in Angol") == ("global", None, None)
    assert route(wide, "Parks in Styria") == ("global", None, None)
    assert route(wide_loose, "Parks in Angol") == ("country", "Angola", None)
    assert route(wide, "Parks in Angolla") == ("country", "Angola", None)


def test_demonym_entries_hold_one_demonym_each():
    countries = load_gazetteer()["countries"]
    assert all("," not in d for entry in countries.values() for d in entry["demonyms"])
    assert "Bosnian" in countries["Bosnia and Herzegovina"]["demonyms"]
    assert "Herzegovinian" in countries["Bosnia and Herzegovina"]["demonyms"]


def test_split_demonym_names_its_country(wide):
    assert wide.parse("Bosnian residential area") == Route(scope="global", mentioned_country="Bosnia and Herzegovina")


# ---------------------------------------------------------------- English words, idioms and names of other places

ROWS_WORDS = ROWS_WIDE + [
    ("United States", "Mission"), ("United States", "August"), ("United States", "Clay"), ("Canada", "Terrace"),
    ("United States", "Aurora"), ("United States", "Walnut Creek"), ("Panama", "David"), ("Turkmenistan", "Mary"),
    ("Senegal", "Saint-Louis"), ("El Salvador", "San Salvador"), ("Bolivia", "Sucre"), ("Iceland", "Reykjavik"),
    ("Mexico", "Tijuana"), ("Jersey", "Saint Helier"), ("Fiji", "Suva"), ("Colombia", "Bogota"),
    ("Sweden", "Stockholm"), ("Réunion", "Saint-Denis"), ("Myanmar", "Yangon"), ("Venezuela", "Coro"),
    ("Guinea", "Conakry"), ("Italy", "Milan"), ("Mexico", "Chihuahua"), ("Serbia", "Belgrade"),
    ("Ecuador", "Quito"), ("Guyana", "Georgetown"), ("French Guiana", "Cayenne"), ("Taiwan", "Taipei"),
    ("Russia", "Kazan"), ("Greece", "Patras"), ("Turkey", "Bursa"), ("Denmark", "Odense"), ("Georgia", "Batumi"),
    ("Central African Republic", "Bangui"),
]


@pytest.fixture(scope="module")
def words_geo():
    geo = GeoIndex()
    for image_id, (country, city) in enumerate(ROWS_WORDS):
        geo.cities.setdefault(country, {}).setdefault(city, []).append(image_id)
        geo.num_images += 1
    return geo


@pytest.fixture(scope="module")
def words(words_geo):
    return ExtendedPlaceParser(words_geo)


@pytest.fixture(scope="module")
def words_loose(words_geo):
    return ExtendedPlaceParser(words_geo, conservative=False)


@pytest.mark.parametrize(
    "query",
    [
        # alternate country names that are ordinary words
        "Road at the end", "Person in pain", "Boats around an island", "Parks in island", "Photo in sepia",
        "Jacket in suede", "Road in sin", "Clouds in shine", "House near the pole", "Forest at the equator",
        "Kitchen in chili", "Lab in gene", "Road in grit", "Friends at sam", "Parks in Sad",
        "Family at a reunion", "Parks in reunion", "Birds around falcon",
        # corpus cities that are ordinary words or given names
        "Parks in august", "Parks in August", "Church at the mission", "Parks in Mission", "Buildings in clay",
        "Houses in a terrace", "Garden at the terrace", "Statue near david", "Photo around mary", "Sky in aurora",
        "parks in walnut creek", "Buildings in clay, brick",
    ],
)
def test_english_words_are_not_place_names(words, words_loose, base, query):
    assert route(words, query) == ("global", None, None)
    assert words_loose.parse(query).scope != "global"
    assert base.parse(query).scope == "global"


@pytest.mark.parametrize(
    "query,expected",
    [
        ("Sky in Aurora", ("city", "United States", "Aurora")),
        ("Statue near David, Panama", ("city", "Panama", "David")),
        ("Parks in Walnut Creek, United States", ("city", "United States", "Walnut Creek")),
        ("Parks in Reunion", ("country", "Réunion", None)),
        ("Birds around Falcon", ("country", "Venezuela", None)),
        ("Parks in Burma", ("country", "Myanmar", None)),
        ("open lot in l-Arġentina", ("global", None, None)),  # Argentina is not in this corpus
        # with the country the word is a city again, and a blocked alternate name still names its country
        ("Parks in Mission, United States", ("city", "United States", "Mission")),
        ("Parks in August, USA", ("city", "United States", "August")),
        ("Industrial in Santiago, Chili", ("city", "Chile", "Santiago")),
        ("Parks in San Salvador, Salvador", ("city", "El Salvador", "San Salvador")),
    ],
)
def test_capitalised_word_names_and_names_with_a_country_route(words, query, expected):
    assert route(words, query) == expected


def test_lower_case_alternate_name_in_the_word_list_abstains(words, words_loose):
    assert route(words, "parks in burma") == ("global", None, None)
    assert route(words_loose, "parks in burma") == ("country", "Myanmar", None)
    assert route(words, "parks in deutschland") == ("country", "Germany", None)  # not an English word


@pytest.mark.parametrize(
    "query",
    [
        # an unresolved place phrase is not overridden by a demonym in front of it
        "Indian restaurant in London", "Italian restaurant in London", "French restaurant in Tokyo",
        "Chinese garden in Nairobi", "Mexican restaurant in Chicago", "Chinese restaurant in Paris",
        "German shepherd in a yard", "Egyptian park near a river",
        # idioms and styles: the demonym is not followed by a category or settlement noun
        "Indian reservation", "French fries stand", "French windows on a house", "French quarter",
        "Russian doll shop", "Japanese maple trees", "Japanese garden", "Irish pub", "Turkish bath",
        "Danish pastry factory", "Spanish moss forest", "Georgian architecture", "Georgian houses",
        "Greek revival mansion", "Chinese restaurant", "Polish factory", "Brazilian rainforest",
        # a region, not one country; and demonyms that are English words need their capital letter
        "Central African forest", "french forest", "polish park", "Parks in a polish city",
    ],
)
def test_demonym_idioms_and_demonyms_before_another_place_abstain(words, words_loose, query):
    assert route(words, query) == ("global", None, None)
    assert words_loose.parse(query).scope == "country"


def test_resolved_place_phrase_wins_over_a_demonym(words):
    assert route(words, "Mexican restaurant in Texas") == ("country", "United States", None)
    assert route(words, "Japanese garden in Santiago") == ("city", "Chile", "Santiago")
    assert route(words, "Chinese garden in Vancouver") == ("city", "Canada", "Vancouver")


@pytest.mark.parametrize(
    "query",
    [
        "Parks in Wien",  # Vienna, one edit from an alternate name of Sweden
        "Parks in Salvador",  # Salvador, Brazil; an alternate name of El Salvador
        "Parks in Columbia",  # Columbia, South Carolina; an alternate name of Colombia
        "Parks in Fuji", "Mountain near Fuji",  # a Japanese city; an alternate name of Fiji
        "Parks in Guiana",  # Guyana or French Guiana
        "Parks in Papua",  # an Indonesian province; an alternate name of Papua New Guinea
        "Parks in Formosa",  # a city and province of Argentina; an alternate name of Taiwan
    ],
)
def test_country_alternate_names_that_name_another_place_abstain(words, words_loose, query):
    assert route(words, query) == ("global", None, None)
    assert words_loose.parse(query).scope == "country"


@pytest.mark.parametrize(
    "query",
    [
        "Parks in Saint Louis", "Parks in Saint-Louis", "Parks in St. Louis",  # St. Louis, United States is larger
        "Parks in Antigua",  # Antigua and Barbuda
        "Parks in Kochi",  # a prefecture of Japan
        "Parks in Sucre",  # a state of Venezuela and a department of Colombia
    ],
)
def test_city_name_shared_with_a_larger_city_a_country_or_a_region_abstains(parser, words, query):
    assert route(words, query) == ("global", None, None)
    assert route(parser, query) == ("global", None, None)


def test_shared_city_names_route_with_their_country(parser, words):
    assert route(words, "Parks in Saint-Louis, Senegal") == ("city", "Senegal", "Saint-Louis")
    assert route(words, "Parks in Sucre, Bolivia") == ("city", "Bolivia", "Sucre")
    assert route(parser, "Parks in Kochi, India") == ("city", "India", "Cochin")
    assert route(parser, "Parks in Antigua, Guatemala") == ("city", "Guatemala", "Antigua Guatemala")


@pytest.mark.parametrize(
    "query,expected,released",
    [
        ("Parks in New Mexico", ("country", "United States", None), "Mexico"),
        ("Parks in Albuquerque, New Mexico", ("country", "United States", None), "Mexico"),
        ("Parks in New Jersey", ("country", "United States", None), "Jersey"),
        ("Parks in Newark, New Jersey", ("country", "United States", None), "Jersey"),
        ("Parks in Northern Ireland", ("country", "United Kingdom", None), "Ireland"),
        ("Parks in Jersey City", ("global", None, None), "Jersey"),
        ("Parks in Niger State", ("global", None, None), "Niger"),
        ("Parks in New Guinea", ("global", None, None), "Guinea"),
        ("Parks in New Britain", ("global", None, None), "United Kingdom"),
    ],
)
def test_place_phrase_that_only_contains_a_country_name(words, words_loose, base, query, expected, released):
    assert route(words, query) == expected
    assert route(words_loose, query) == ("country", released, None)


@pytest.mark.parametrize(
    "query,expected",
    [
        ("Parks in Mexico", ("country", "Mexico", None)),
        ("Parks in Chihuahua, Mexico", ("city", "Mexico", "Chihuahua")),
        ("Parks in Papua New Guinea", ("country", "Papua New Guinea", None)),
        ("Urban in Antigua Guatemala", ("city", "Guatemala", "Antigua Guatemala")),
        ("Parks in Niger", ("country", "Niger", None)),
        ("Parks in Jersey", ("country", "Jersey", None)),
    ],
)
def test_country_names_still_route(words, base, query, expected):
    assert route(words, query) == expected


@pytest.mark.parametrize("query", ["Parks in Holand", "Parks in Pamana"])
def test_misspelling_as_near_to_another_name_abstains(words, words_loose, query):
    # Holland is as near as Poland; Parana is a state of Brazil, and region names are not fuzzy-matched
    assert route(words, query) == ("global", None, None)
    assert words_loose.parse(query).scope == "country"


def test_word_name_lists_are_in_the_resource():
    data = load_gazetteer()
    blocked, cased = set(data["word_names_blocked"]), set(data["word_names_cased"])
    assert {"end", "pain", "island", "sam", "mission", "august"} <= blocked
    assert {"aurora", "reunion", "burma", "falcon", "diana", "miranda"} <= cased
    assert {"central park", "country club", "garden city", "west coast", "far north", "indy", "david", "orkney"} <= blocked
    assert {"walnut creek", "mountain view", "north central province"} <= cased
    assert not blocked & cased
    assert {"salvador", "columbia", "fuji", "guiana"} <= set(data["confusable_country_names"])
    assert {"saint louis", "antigua", "kochi", "londres", "москва", "palm beach", "cordova"} <= set(data["shared_city_names"])
    assert {"bridgetown", "little rock"}.isdisjoint(data["shared_city_names"])
    assert {"wien", "kitale"} <= set(data["exonyms"])
    assert "US.OR" in data["admin1_names"]["oregon"]
    assert {c["admin1"] for c in data["cities"] if (c["country"], c["city"]) == ("United States", "Portland")} == {"US.OR"}


# ---------------------------------------------------------------- namesakes, nicknames and regions

ROWS_NAMESAKES = ROWS_WORDS + [
    ("Argentina", "Londres"), ("United States", "Moscow"), ("United States", "Melbourne"), ("Spain", "Valencia"),
    ("Venezuela", "Merida"), ("United States", "Cordova"), ("Brazil", "Loanda"), ("Puerto Rico", "San Antonio"),
    ("United States", "Central Park"), ("United States", "Country Club"), ("United States", "Garden City"),
    ("United States", "Little Rock"), ("Australia", "Palm Beach"), ("South Africa", "Orkney"),
    ("Barbados", "Bridgetown"), ("United States", "Portland"), ("United States", "Rochester"),
    ("Tunisia", "Tunis"), ("Mauritius", "Port Louis"), ("Madagascar", "Antananarivo"), ("Cameroon", "Douala"),
    ("Ukraine", "Kyiv"), ("Indonesia", "Jakarta"), ("Ghana", "Accra"), ("Morocco", "Rabat"), ("Jamaica", "Kingston"),
    ("Vietnam", "Hanoi"), ("Sri Lanka", "Anuradhapura"),
]


@pytest.fixture(scope="module")
def namesakes_geo():
    geo = GeoIndex()
    for image_id, (country, city) in enumerate(ROWS_NAMESAKES):
        geo.cities.setdefault(country, {}).setdefault(city, []).append(image_id)
        geo.num_images += 1
    return geo


@pytest.fixture(scope="module")
def namesakes(namesakes_geo):
    return ExtendedPlaceParser(namesakes_geo)


@pytest.fixture(scope="module")
def namesakes_loose(namesakes_geo):
    return ExtendedPlaceParser(namesakes_geo, conservative=False)


@pytest.mark.parametrize(
    "query,loose",
    [
        # an alternate-language name of a much larger city is not the small corpus city of that spelling
        ("Parks in Londres", ("city", "Argentina", "Londres")),
        ("parks in londres", ("city", "Argentina", "Londres")),
        ("Parks in Москва", ("city", "United States", "Moscow")),
        ("Parks in Мельбурн", ("city", "United States", "Melbourne")),
        ("Parks in Valensia", ("city", "Spain", "Valencia")),
        ("Parks in Мерида", ("city", "Venezuela", "Merida")),
        ("Parks in Hajderabad", ("city", "Pakistan", "Hyderabad")),
        ("Parks in Сан Антонио", ("city", "Puerto Rico", "San Antonio")),
        ("Parks in Cordova", ("city", "United States", "Cordova")),
        ("Parks in Loanda", ("city", "Brazil", "Loanda")),
    ],
)
def test_alternate_name_of_a_larger_city_elsewhere_abstains(namesakes, namesakes_loose, base, query, loose):
    assert route(namesakes, query) == ("global", None, None)
    assert route(namesakes_loose, query) == loose
    assert route(base, query) == ("global", None, None)


def test_namesake_cities_route_with_their_country_and_corpus_spellings_are_kept(namesakes):
    assert route(namesakes, "Parks in Londres, Argentina") == ("city", "Argentina", "Londres")
    assert route(namesakes, "Parks in Moscow, United States") == ("city", "United States", "Moscow")
    assert route(namesakes, "Parks in Moscow, Idaho") == ("city", "United States", "Moscow")
    # "Bridgetown" is an old name of Portland, Oregon, which is not ten times the size of the capital of Barbados
    assert route(namesakes, "Parks in Bridgetown") == ("city", "Barbados", "Bridgetown")


@pytest.mark.parametrize(
    "query,loose",
    [
        ("Lake in Central Park", ("city", "United States", "Central Park")),
        ("Parks in Central Park", ("city", "United States", "Central Park")),
        ("Central Park", ("city", "United States", "Central Park")),
        ("Central park", ("city", "United States", "Central Park")),
        ("Golf course at Country Club", ("city", "United States", "Country Club")),
        ("Parks in Garden City", ("city", "United States", "Garden City")),
        # a place of the same name and of comparable size in another country; islands that are no populated place
        ("Homes in Palm Beach", ("city", "Australia", "Palm Beach")),
        ("Parks in Orkney", ("city", "South Africa", "Orkney")),
        # given names
        ("Statue near David", ("city", "Panama", "David")),
        ("Photo around Mary", ("city", "Turkmenistan", "Mary")),
    ],
)
def test_small_city_named_by_ordinary_words_or_shared_with_a_better_known_place_abstains(namesakes, namesakes_loose, query, loose):
    assert route(namesakes, query) == ("global", None, None)
    assert route(namesakes_loose, query) == loose


def test_large_city_named_by_ordinary_words_and_small_city_with_its_country_route(namesakes):
    assert route(namesakes, "Parks in Little Rock") == ("city", "United States", "Little Rock")
    # ordinary words that do not end in a facility or settlement noun: a place name when capitalised
    assert route(namesakes, "Parks in Walnut Creek") == ("city", "United States", "Walnut Creek")
    assert route(namesakes, "parks in walnut creek") == ("global", None, None)
    assert route(namesakes, "parks in little rock") == ("global", None, None)
    assert route(namesakes, "Lake in Central Park, United States") == ("city", "United States", "Central Park")
    assert route(namesakes, "Homes in Palm Beach, Australia") == ("city", "Australia", "Palm Beach")
    assert route(namesakes, "Parks in Orkney, South Africa") == ("city", "South Africa", "Orkney")


@pytest.mark.parametrize(
    "query,loose",
    [
        ("Parks in Indy", "India"),  # nickname of Indianapolis
        ("Parks near Maurice", "Mauritius"),
        ("Parks near Dominique", "Dominica"),
        ("Parks in Uman", "Oman"),  # a city in Ukraine
        ("Parks in Ende", "India"),  # a city in Indonesia
    ],
)
def test_country_alternate_name_with_another_meaning_abstains(namesakes, namesakes_loose, query, loose):
    assert route(namesakes, query) == ("global", None, None)
    assert route(namesakes_loose, query) == ("country", loose, None)


@pytest.mark.parametrize("query", ["Parks in Kitale", "Parks in Busia", "Parks in Narok", "Parks in Ganta", "Parks in Kakata"])
def test_city_outside_the_corpus_countries_is_not_a_misspelt_country(namesakes, namesakes_loose, query):
    assert route(namesakes, query) == ("global", None, None)
    assert namesakes_loose.parse(query).scope == "country"


def test_region_after_a_city_must_be_the_region_of_the_corpus_city(namesakes, namesakes_loose):
    assert route(namesakes, "Parks in Portland, Oregon") == ("city", "United States", "Portland")
    assert route(namesakes, "Parks in Portland, Maine") == ("country", "United States", None)
    assert route(namesakes_loose, "Parks in Portland, Maine") == ("city", "United States", "Portland")
    assert route(namesakes, "Parks in Rochester, New York") == ("city", "United States", "Rochester")
    assert route(namesakes, "Parks in Rochester, Minnesota") == ("country", "United States", None)
    assert route(namesakes, "Parks in Portland, Victoria") == ("global", None, None)  # a state of Australia
    assert route(namesakes, "Parks in Portland, United States") == ("city", "United States", "Portland")


def test_blocked_city_name_before_a_misspelling_of_its_country_routes(namesakes, namesakes_loose):
    for parser in (namesakes, namesakes_loose):
        assert route(parser, "Statue near David, Panma") == ("city", "Panama", "David")
        assert route(parser, "Lake in Central Park, United Stats") == ("city", "United States", "Central Park")
    # a region or another place after the name is not a misspelt country
    assert route(namesakes, "Lake in Central Park, New York") == ("country", "United States", None)
    assert route(namesakes, "Statue near David, Florence") == ("global", None, None)


ROWS_COMMA = ROWS_NAMESAKES + [
    ("India", "Salem"), ("New Zealand", "Dunedin"), ("Canada", "Halifax"), ("United States", "Kensington"),
    ("United States", "Pasadena"), ("United States", "Brownfield"), ("United States", "Greenwood"),
    ("United States", "Northfield"), ("United States", "Pearland"), ("Russia", "Rodino"),
]


@pytest.fixture(scope="module")
def comma_geo():
    geo = GeoIndex()
    for image_id, (country, city) in enumerate(ROWS_COMMA):
        geo.cities.setdefault(country, {}).setdefault(city, []).append(image_id)
        geo.num_images += 1
    return geo


@pytest.fixture(scope="module")
def comma(comma_geo):
    return ExtendedPlaceParser(comma_geo)


@pytest.fixture(scope="module")
def comma_loose(comma_geo):
    return ExtendedPlaceParser(comma_geo, conservative=False)


@pytest.mark.parametrize(
    "query,loose",
    [
        # a state code, a county or a city behind the name: not the corpus city of that name
        ("Parks in Salem, MA", ("city", "India", "Salem")),
        ("Salem, OR", ("city", "India", "Salem")),
        ("Cairo, IL", ("city", "Egypt", "Cairo")),
        ("Dunedin, FL", ("city", "New Zealand", "Dunedin")),
        ("Halifax, West Yorkshire", ("city", "Canada", "Halifax")),
        ("Kensington, London", ("city", "United States", "Kensington")),
        ("Portland, ME", ("city", "United States", "Portland")),
        ("Pasadena, CA", ("city", "United States", "Pasadena")),
        ("Rochester, MN", ("city", "United States", "Rochester")),
    ],
)
def test_city_before_text_that_is_not_its_region_or_country_abstains(comma, comma_loose, query, loose):
    assert route(comma, query) == ("global", None, None)
    assert route(comma_loose, query) == loose


def test_city_before_its_region_or_its_country_routes(comma):
    assert route(comma, "Parks in Portland, Oregon") == ("city", "United States", "Portland")
    assert route(comma, "Parks in Rochester, New York") == ("city", "United States", "Rochester")
    assert route(comma, "Parks in Portland, United States") == ("city", "United States", "Portland")
    assert route(comma, "Parks in Portland, Unted States") == ("city", "United States", "Portland")
    assert route(comma, "Parks in Salem, India") == ("city", "India", "Salem")
    assert route(comma, "Parks in Salem, Indai") == ("city", "India", "Salem")
    assert route(comma, "Parks in Cairo, Egypt") == ("city", "Egypt", "Cairo")
    assert route(comma, "Parks in Rodino, Rusa") == ("city", "Russia", "Rodino")
    assert route(comma, "Parks in Salem") == ("city", "India", "Salem")


@pytest.mark.parametrize("city", ["Greenwood", "Northfield", "Pearland"])
def test_city_named_by_two_words_written_together_needs_its_capital_or_its_country(comma, comma_loose, city):
    expected = ("city", "United States", city)
    assert route(comma, f"Parks in {city}") == expected
    assert route(comma, f"parks in {city.lower()}") == ("global", None, None)
    assert route(comma, city.lower()) == ("global", None, None)
    assert route(comma, f"parks in {city.lower()}, United States") == expected
    assert route(comma_loose, f"parks in {city.lower()}") == expected


@pytest.mark.parametrize("query", ["brownfield", "Brownfield", "Parks in Brownfield", "Industrial in brownfield"])
def test_land_use_term_is_not_a_city_without_its_country(comma, comma_loose, query):
    assert route(comma, query) == ("global", None, None)
    assert route(comma_loose, query) == ("city", "United States", "Brownfield")
    assert route(comma, "Parks in Brownfield, United States") == ("city", "United States", "Brownfield")


def test_country_alternate_name_shared_with_a_city_elsewhere_abstains(comma, comma_loose):
    # Hesperia is an old name of Spain and a city of 90,000 in California
    assert route(comma, "Parks in Hesperia") == ("global", None, None)
    assert route(comma_loose, "Parks in Hesperia") == ("country", "Spain", None)
    assert route(comma, "Parks in Espana") == ("country", "Spain", None)
    data = load_gazetteer()
    assert {"hesperia", "luban", "nijar"} <= set(data["confusable_country_names"])
    assert "brownfield" in data["word_names_blocked"]
    assert {"greenwood", "northfield", "pearland"} <= set(data["word_names_cased"])


def test_region_name_with_an_administrative_word_routes(namesakes):
    assert route(namesakes, "Parks in North Central Province") == ("country", "Sri Lanka", None)
    assert route(namesakes, "parks in the north central province") == ("global", None, None)


@pytest.mark.parametrize("query", ["Parks in West Coast", "Parks in Far North", "Parks in South West", "Parks in National Capital"])
def test_region_names_made_of_direction_words_abstain(namesakes, namesakes_loose, query):
    assert route(namesakes, query) == ("global", None, None)
    assert namesakes_loose.parse(query).scope == "country"


def test_region_that_is_a_given_name_needs_its_capital_letter(namesakes, namesakes_loose):
    assert route(namesakes, "Parks in Miranda") == ("country", "Venezuela", None)
    assert route(namesakes, "parks near miranda") == ("global", None, None)
    assert route(namesakes, "parks near diana") == ("global", None, None)
    assert route(namesakes_loose, "parks near diana") == ("country", "Madagascar", None)


@pytest.mark.parametrize("query", ["Parks in Spanish Town", "Parks in German Village", "Parks in Irish Town", "Spanish Town"])
def test_capitalised_demonym_and_settlement_word_is_a_place_name(namesakes, namesakes_loose, query):
    assert route(namesakes, query) == ("global", None, None)
    assert namesakes_loose.parse(query).scope == "country"


def test_demonym_before_a_lower_case_settlement_word_or_after_an_article_routes(namesakes):
    assert route(namesakes, "Spanish town") == ("country", "Spain", None)
    assert route(namesakes, "Parks in an Irish town") == ("country", "Ireland", None)
    assert route(namesakes, "Parks in a German Village") == ("country", "Germany", None)
    assert route(namesakes, "Egyptian Residential Area") == ("country", "Egypt", None)


def test_capitalised_article_is_part_of_the_name(namesakes, namesakes_loose):
    # "An Nhon" is a city in Vietnam; without "An", "Nhon" is one edit from "Nihon"
    assert route(namesakes, "Parks in An Nhon") == ("global", None, None)
    assert route(namesakes_loose, "Parks in An Nhon") == ("country", "Japan", None)
    assert route(namesakes, "Parks in the Dominican Republic") == ("country", "Dominican Republic", None)
    assert route(namesakes, "Parks in The Deutschland") == ("country", "Germany", None)


def test_city_alternate_name_one_edit_from_a_country_is_the_country(namesakes, namesakes_loose):
    assert route(namesakes, "Parks in Tunisa") == ("country", "Tunisia", None)
    assert route(namesakes_loose, "Parks in Tunisa") == ("city", "Tunisia", "Tunis")
    assert route(namesakes, "Parks in Tunis") == ("city", "Tunisia", "Tunis")


# ---------------------------------------------------------------- identity with the released parser

EXPLICIT = [
    "Residential in Luena, Angola",
    "Industrial in Angola",
    "Urban in Cairo, Egypt",
    "Port in Port Moresby, Papua New Guinea",
    "Urban in San Jose, Peru",
    "Urban in Porto Alegre, Brazil",
    "farms in the USA",
    "farms in the U.S.",
    "Forest in Equatorial Guinea",
    "Water in Niger",
    "Parks in Kenya",
    "Find airports with red rooftops in Brazil",
    "Show farms in the United States",
    "Urban in Selma, United States",
    "Residential in Antigua Guatemala, Guatemala",
]


@pytest.mark.parametrize("query", EXPLICIT)
@pytest.mark.parametrize("use_city", [True, False])
def test_identical_to_released_parser_on_explicit_queries(parser, base, query, use_city):
    assert parser.parse(query, use_city=use_city) == base.parse(query, use_city=use_city)
    assert parser.candidates(parser.parse(query)) == base.candidates(base.parse(query))


def test_identical_to_released_parser_on_the_benchmark():
    """All scored benchmark queries get the same route; needs the corpus metadata and benchmark files."""
    data = Path(os.environ.get("HIERGEO_DATA", Path(__file__).resolve().parents[1] / "data"))
    files = [data / "hiergeo_metadata.csv", data / "bench" / "queries.jsonl", data / "bench" / "qrels.jsonl"]
    if not all(f.exists() for f in files):
        pytest.skip("benchmark files not found (set HIERGEO_DATA to the data directory)")
    from hiergeo.benchmark import load_benchmark

    geo = GeoIndex.from_metadata_csv(files[0])
    queries, qrels = load_benchmark(files[1], files[2])
    base, extended = PlaceParser(geo), ExtendedPlaceParser(geo)
    scored = [q["query_text"] for q in queries if qrels[q["query_id"]]["has_positive"]]
    assert len(scored) == 4454
    for use_city in (True, False):
        assert [extended.parse(q, use_city=use_city) for q in scored] == [base.parse(q, use_city=use_city) for q in scored]
    # country-level routes differ only where the benchmark and the corpus spell the same country differently
    changed = {q["country"] for q in queries if extended.parse(q["query_text"], use_city=False) != base.parse(q["query_text"], use_city=False)}
    assert changed <= {"Côte d'Ivoire"}


# ---------------------------------------------------------------- building blocks


def test_normalize():
    assert normalize("  Côte d’Ivoire ") == "cote d ivoire"
    assert normalize("Baden-Württemberg") == "baden wurttemberg"
    assert normalize("U.S.A.") == "u s a"


@pytest.mark.parametrize(
    "a,b,distance",
    [("", "", 0), ("abc", "abc", 0), ("kitten", "sitting", 3), ("ca", "ac", 1), ("ca", "abc", 3), ("germny", "germany", 1),
     ("abcdef", "badcfe", 3), ("a", "", 1)],
)
def test_osa_distance(a, b, distance):
    assert osa_distance(a, b, 10) == distance
    assert osa_distance(b, a, 10) == distance
    assert osa_distance(a, b, distance) == distance
    if distance:
        assert osa_distance(a, b, distance - 1) == distance


def test_osa_distance_matches_rapidfuzz():
    osa = pytest.importorskip("rapidfuzz.distance").OSA
    rng = random.Random(0)
    for _ in range(3000):
        a = "".join(rng.choice("abcd ") for _ in range(rng.randint(0, 9)))
        b = "".join(rng.choice("abcd ") for _ in range(rng.randint(0, 9)))
        for cutoff in (1, 2, 12):
            assert osa_distance(a, b, cutoff) == min(osa.distance(a, b), cutoff + 1)


def test_resources_carry_their_attribution():
    assert "GeoNames" in load_gazetteer()["attribution"] and "CC BY 4.0" in load_gazetteer()["attribution"]
    assert "germany" in load_english_words() or "house" in load_english_words()
    from importlib import resources
    import json

    demonyms = json.loads(resources.files("hiergeo.resources").joinpath("demonyms.json").read_text(encoding="utf-8"))
    assert "ODbL" in demonyms["attribution"]


def test_index_uses_the_released_parser_unless_asked():
    from hiergeo.retrieval import ShardedImageIndex

    geo = make_geo()
    embeddings = np.eye(geo.num_images, dtype=np.float32)
    assert type(ShardedImageIndex(embeddings, geo, device="cpu").parser) is PlaceParser
    index = ShardedImageIndex(embeddings, geo, device="cpu", extended_parser=True)
    assert isinstance(index.parser, ExtendedPlaceParser)
    assert index.route("Parks in Deutschland").country == "Germany"
    assert index.route("Parks in Deutschland", mode="global").scope == "global"
    assert index.route("Urban in Helwan", mode="country") == Route(scope="country", country="Egypt", mentioned_country="Egypt")
    result = index.search_vector(embeddings[5], index.route("Urban in Louxor, Egypt"), top_k=3)
    assert result.image_ids == [5] and result.num_candidates == 1
