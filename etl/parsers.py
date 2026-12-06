# Name:         Mauricio Gonzalez
# Class:        CS 7050 Data Warehouse and Mining
# Term:         Fall 2026
# Instructor:   Ferosh Jacob
# Assignment:   Final Project - the parsers for the dirty fields
#
# How I clean the dirty fields:
# - Rather than relying on a language model, I cleaned these fields using hand-written rules, because they follow formats that can be listed and counted.
# - Each parser takes one raw value and returns a dict. A value it can't read comes back as None along with the reason why, so nothing is guessed.
# - est_price becomes a currency, an amount and a weight in grams. The conversion into USD happens later in SQL, using the review year's average rate from etl/fx_rates_annual.csv.
# - agtron is split into its whole-bean and ground readings, coffee_origin into region, country and continent, and roaster_location into city, state and country.
# - review_date is only a month and a year, like "January 2023", so it becomes the first day of that month.
# - Duplicate roaster spellings are merged using the manual lookup list in etl/roaster_name_map.csv, and the keys in section 9 only find the candidates for it.

import re
import unicodedata
from datetime import date


# 1. SHARED HELPERS

def fold(text):
    # Lower case, with the accents removed and curly quotes made straight, so that "Nariño" and "Narino" match
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return text.lower().strip()


def is_blank(value):
    # Empty, NaN, or the text NA or N/A, which is how the archive writes a missing value
    return value is None or (isinstance(value, float) and value != value) or str(value).strip().lower() in ("", "na", "n/a")


# 2. EST_PRICE

GRAMS_PER_OUNCE = 28.349523125 # The international avoirdupois ounce, which is exact by definition
GRAMS_PER_POUND = 453.59237 # The international avoirdupois pound, which is exact by definition

# The currency marks in the order they're tried, with the longest first so that "NTD $" is read before "$"
CURRENCY_MARKS = [
    ("price: $", "USD"), ("usd $", "USD"), ("us $", "USD"),
    ("ntd $", "TWD"), ("ntd$", "TWD"), ("twd $", "TWD"), ("$nt$", "TWD"), ("$nt", "TWD"), ("nt $", "TWD"), ("nt$", "TWD"), ("nt ", "TWD"),
    ("cad $", "CAD"), ("hkd $", "HKD"), ("hk $", "HKD"), ("rmb $", "CNY"), ("cny $", "CNY"), ("rmb", "CNY"),
    ("thb $", "THB"), ("thb", "THB"), ("krw $", "KRW"), ("krw$", "KRW"), ("krw", "KRW"),
    ("aud $", "AUD"), ("aed $", "AED"), ("idr $", "IDR"), ("gtq", "GTQ"), ("rm", "MYR"),
    ("£", "GBP"), ("€", "EUR"), ("e ", "EUR"), ("¥", "YEN_SIGN"), ("#", "USD"), ("$", "USD"),
]
# The currency words that come after the amount, like "9.9 Euros/225 grams" or "500 pesos/200 grams"
CURRENCY_WORDS = {"euros": "EUR", "euro": "EUR", "pesos": "MXN", "lak": "LAK", "usd": "USD", "cad": "CAD", "twd": "TWD",
                  "ntd": "TWD", "hkd": "HKD", "rmb": "CNY", "cny": "CNY", "aud": "AUD", "gbp": "GBP", "eur": "EUR",
                  "jpy": "JPY", "krw": "KRW", "thb": "THB"}

NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
                "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirty": 30}

NO_PRICE_TEXT = ("not available", "not disclosed", "na (available", "see website", "see review")
NA_TEXT = ("na", "n/a")


def read_number(text):
    # A comma before exactly three digits means thousands, like "1,050" and "2,420", while "12,50" would be a decimal comma.
    text = text.strip()
    if re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", text):
        return float(text.replace(",", ""))
    if re.fullmatch(r"\d+,\d{1,2}", text):
        return float(text.replace(",", "."))
    return float(text)


def unit_to_grams(unit_text):
    # This returns the grams and a reason, where the grams are None when the package isn't a weight of coffee.
    u = fold(unit_text)
    u = re.split(r"[;(]", u)[0].strip().rstrip(".*").strip() # Drop endings like "(10.6 oz.)" and "; $X/Y", since the first figure is the one quoted
    if u in ("pound", "lb", "lb."):
        return GRAMS_PER_POUND, None
    if u in ("can", "sachet") or u.startswith("sachet"):
        return None, "not a weight (can or sachet)"
    count = 1.0
    m = re.match(r"^([a-z]+) (.*)$", u) # Reads a unit like "five 18-gram single-serve packets"
    if m and m.group(1) in NUMBER_WORDS:
        count, u = float(NUMBER_WORDS[m.group(1)]), m.group(2)
    m = re.match(r"^(\d+) (\d.*)$", u) # Reads a unit like "8 18-gram pouches" or "2 12-ounce cans"
    if m:
        count, u = float(m.group(1)), m.group(2)
    m = re.match(r"^(\d+(?:\.\d+)?)\s*[- ]?\s*([a-z][a-z.\-' ]*)$", u)
    if not m:
        if re.search(r"\b(packets|pouches)\b", u):
            return None, "counted in packets, no weight"
        return None, "unit not read"
    qty, word = float(m.group(1)), m.group(2).strip().rstrip(".")
    first = word.split()[0].split("-")[0].rstrip(".")
    if "instant" in word:
        return None, "instant coffee, not comparable to beans"
    if "fluid" in word or first in ("ml", "ml.") or re.search(r"\b(can|cans|bottle|bottles|flask|concentrate)\b", word):
        return None, "liquid, not a weight of beans"
    if re.search(r"\b(capsul[a-z]*|k-cups?|pods?|cups?|vue-packs|discs|sticks)\b", word) and first not in ("gram", "grams", "g"):
        return None, "counted in capsules or pods, no weight"
    if re.search(r"\b(packets|pouches)\b", word) and first not in ("gram", "grams", "g"):
        return None, "counted in packets, no weight"
    if first == "oz" or first.startswith(("oun", "onc")):
        grams = qty * GRAMS_PER_OUNCE
    elif first in ("gram", "grams", "g", "g.", "gr"):
        grams = qty
    elif first in ("kilo", "kilogram", "kg", "kilograms"):
        grams = qty * 1000
    elif first in ("pound", "pounds", "lb", "lbs"):
        grams = qty * GRAMS_PER_POUND
    else:
        return None, "unit not read"
    return grams * count, None


def parse_price(raw, roaster_country=None):
    """Read an est_price value.

    This returns the currency, the amount, the grams and price_per_100g_local, along with a reason when the value can't be read.
    The ¥ sign is yen for a roaster in Japan and yuan for any other, so the roaster's country is passed in as well.
    """
    out = {"currency": None, "amount": None, "grams": None, "price_per_100g_local": None, "reason": None}
    if is_blank(raw):
        out["reason"] = "missing"
        return out
    text = str(raw).strip()
    low = fold(text)
    if low in NA_TEXT or low.startswith(NO_PRICE_TEXT):
        out["reason"] = "no price given"
        return out
    # Some values carry two prices, like "$18.00/12 ounces; $40.00/2 pounds", and the first one is the price quoted.
    first = re.split(r";", text)[0].strip()
    first = re.sub(r"\s+for\s+", "/", first) # Reads a price like "£6.50 for 250g"
    m = re.match(r"^(?P<cur>[^\d]*?)\s*(?P<num>\d[\d,]*(?:\.\d+)?)\s*(?P<word>[A-Za-z]+)?\s*/\s*(?P<unit>.+)$", first)
    if not m:
        out["reason"] = "no amount/unit pattern"
        return out
    cur_text = fold(m.group("cur"))
    currency = None
    word = (m.group("word") or "").lower()
    if word in CURRENCY_WORDS: # "$35,000 LAK/250 grams" is in kip, so the word after the amount is used rather than the $ sign
        currency = CURRENCY_WORDS[word]
    elif cur_text == "":
        currency = "USD" if roaster_country in (None, "United States") else None
    else:
        for mark, code in CURRENCY_MARKS:
            if cur_text == mark.strip() or cur_text.startswith(mark):
                currency = code
                break
    if currency == "YEN_SIGN":
        currency = "JPY" if roaster_country == "Japan" else "CNY"
    if currency is None:
        out["reason"] = "currency not read"
        return out
    amount = read_number(m.group("num"))
    unit = m.group("unit")
    if re.fullmatch(r"\s*\$?[\d.]+\s*", unit): # A value like "$24.00/$30.00" has no unit at all
        out.update(currency=currency, amount=amount, reason="unit not read")
        return out
    grams, why = unit_to_grams(unit)
    out.update(currency=currency, amount=amount, grams=grams)
    if grams is None or grams <= 0:
        out["reason"] = why or "unit not read"
        return out
    out["price_per_100g_local"] = round(amount / grams * 100, 4)
    return out


# 3. AGTRON

AGTRON_MIN, AGTRON_MAX = 0, 150 # A reading has to be above 0 and at most 150, since 0 is how the archive marks a coffee that wasn't measured.


def parse_agtron(raw):
    """Split a value like "58/72" into its two readings, where either one can be blank or NA on its own."""
    out = {"agtron_bean": None, "agtron_ground": None, "reason": None}
    if is_blank(raw):
        out["reason"] = "missing"
        return out
    parts = str(raw).strip().split("/")
    if len(parts) != 2:
        out["reason"] = "not a pair"
        return out
    values = []
    for p in parts:
        p = p.strip()
        if re.fullmatch(r"\d+(\.\d+)?", p) and AGTRON_MIN < float(p) <= AGTRON_MAX:
            values.append(float(p))
        else:
            values.append(None)
    out["agtron_bean"], out["agtron_ground"] = values
    if values == [None, None]:
        out["reason"] = "no reading"
    return out


# 4. COFFEE_ORIGIN

# The country names as they're written in the archive, in lower case and without accents, each mapped to one conformed name
COUNTRY_ALIASES = {
    "ethiopia": "Ethiopia", "colombia": "Colombia", "kenya": "Kenya", "guatemala": "Guatemala",
    "costa rica": "Costa Rica", "panama": "Panama", "el salvador": "El Salvador", "brazil": "Brazil",
    "rwanda": "Rwanda", "nicaragua": "Nicaragua", "honduras": "Honduras", "mexico": "Mexico", "peru": "Peru",
    "burundi": "Burundi", "papua new guinea": "Papua New Guinea", "png": "Papua New Guinea", "bolivia": "Bolivia",
    "ecuador": "Ecuador", "indonesia": "Indonesia", "sumatra": "Indonesia", "java": "Indonesia", "sulawesi": "Indonesia",
    "bali": "Indonesia", "flores": "Indonesia", "timor": "East Timor", "east timor": "East Timor", "timor-leste": "East Timor",
    "hawaii": "United States", "hawai'i": "United States", "kona": "United States", "maui": "United States", "kauai": "United States",
    "taiwan": "Taiwan", "yemen": "Yemen", "thailand": "Thailand", "democratic republic of the congo": "DR Congo",
    "dr congo": "DR Congo", "congo": "DR Congo", "tanzania": "Tanzania", "india": "India", "jamaica": "Jamaica",
    "haiti": "Haiti", "philippines": "Philippines", "dominican republic": "Dominican Republic", "zambia": "Zambia",
    "china": "China", "yunnan": "China", "uganda": "Uganda", "zimbabwe": "Zimbabwe", "puerto rico": "Puerto Rico",
    "vietnam": "Vietnam", "viet nam": "Vietnam", "laos": "Laos", "myanmar": "Myanmar", "burma": "Myanmar",
    "malawi": "Malawi", "cameroon": "Cameroon", "venezuela": "Venezuela", "australia": "Australia", "nepal": "Nepal",
    "galapagos": "Ecuador", "cuba": "Cuba", "sri lanka": "Sri Lanka", "malaysia": "Malaysia", "japan": "Japan",
    "south africa": "South Africa", "madagascar": "Madagascar", "mozambique": "Mozambique", "st. helena": "Saint Helena",
    "saint helena": "Saint Helena", "jamaica blue mountain": "Jamaica", "nepal himalaya": "Nepal", "togo": "Togo",
    "ivory coast": "Ivory Coast", "cote d'ivoire": "Ivory Coast", "guinea": "Guinea", "sierra leone": "Sierra Leone",
    "liberia": "Liberia", "angola": "Angola", "kauai island": "United States", "papua": "Indonesia",
    # Growing regions that are written without their country
    "kilimanjaro": "Tanzania", "mt. meru": "Tanzania", "minas gerais": "Brazil", "sao paulo": "Brazil",
    "yirgacheffe": "Ethiopia", "sidamo": "Ethiopia", "gedeo": "Ethiopia", "huehuetenango": "Guatemala",
    "hawaiian islands": "United States", "california": "United States", "usa": "United States",
}

# The continent of each conformed country, which is the level above country in the origin hierarchy
CONTINENT = {
    "Ethiopia": "Africa", "Kenya": "Africa", "Rwanda": "Africa", "Burundi": "Africa", "Tanzania": "Africa",
    "DR Congo": "Africa", "Uganda": "Africa", "Zambia": "Africa", "Zimbabwe": "Africa", "Malawi": "Africa",
    "Cameroon": "Africa", "South Africa": "Africa", "Madagascar": "Africa", "Mozambique": "Africa", "Togo": "Africa",
    "Ivory Coast": "Africa", "Guinea": "Africa", "Sierra Leone": "Africa", "Liberia": "Africa", "Angola": "Africa",
    "Saint Helena": "Africa",
    "Colombia": "South America", "Brazil": "South America", "Peru": "South America", "Bolivia": "South America",
    "Ecuador": "South America", "Venezuela": "South America",
    "Guatemala": "Central America", "Costa Rica": "Central America", "Panama": "Central America",
    "El Salvador": "Central America", "Nicaragua": "Central America", "Honduras": "Central America",
    "Mexico": "North America", "United States": "North America",
    "Jamaica": "Caribbean", "Haiti": "Caribbean", "Dominican Republic": "Caribbean", "Puerto Rico": "Caribbean", "Cuba": "Caribbean",
    "Indonesia": "Asia-Pacific", "Papua New Guinea": "Asia-Pacific", "East Timor": "Asia-Pacific", "Taiwan": "Asia-Pacific",
    "Thailand": "Asia-Pacific", "India": "Asia-Pacific", "Philippines": "Asia-Pacific", "China": "Asia-Pacific",
    "Vietnam": "Asia-Pacific", "Laos": "Asia-Pacific", "Myanmar": "Asia-Pacific", "Australia": "Asia-Pacific",
    "Nepal": "Asia-Pacific", "Sri Lanka": "Asia-Pacific", "Malaysia": "Asia-Pacific", "Japan": "Asia-Pacific",
    "Yemen": "Middle East",
}

# Places that are a region on their own, so that "Northern Sumatra, Indonesia" gets the region Sumatra
REGION_FROM_COUNTRY_WORD = {"sumatra": "Sumatra", "java": "Java", "sulawesi": "Sulawesi", "bali": "Bali", "flores": "Flores",
                            "papua": "Papua", "hawaii": "Hawaii", "hawai'i": "Hawaii", "kona": "Kona", "yunnan": "Yunnan",
                            "maui": "Maui", "kauai": "Kauai", "kauai island": "Kauai", "galapagos": "Galapagos",
                            "kilimanjaro": "Kilimanjaro", "mt. meru": "Meru", "minas gerais": "Minas Gerais", "sao paulo": "Sao Paulo",
                            "yirgacheffe": "Yirgacheffe", "sidamo": "Sidamo", "gedeo": "Gedeo", "huehuetenango": "Huehuetenango",
                            "hawaiian islands": "Hawaii", "california": "California"}

# World regions, for origins like "East Africa" or "Central and South America" that don't name a country
WORLD_REGIONS = {"central and south america": "Multiple", "south and central america": "Multiple", "africa": "Africa", "south america": "South America", "central america": "Central America",
                 "latin america": "Multiple", "americas": "Multiple", "asia": "Asia-Pacific", "pacific": "Asia-Pacific",
                 "indo-pacific": "Asia-Pacific"}

NOT_DISCLOSED = re.compile(r"^(not disclosed|undisclosed|not specified|blend|various|proprietary|unknown|n/?a)\b")
DIRECTION = re.compile(r"\b(far |central |south |north |east |west )?(north|south|east|west|central|northern|southern|eastern|western|"
                       r"north-central|south-central|east-central|west-central|northwestern|northeastern|southwestern|"
                       r"southeastern|northwest|northeast|southwest|southeast|central northwest|highlands?|upper|lower)\b", re.I)
ADMIN_WORDS = re.compile(r"\s+(growing\s+)?(region|district|department|province|county|zone|state|area|municipality|valley)s?\b.*$", re.I)

# Different spellings of the same growing region, in lower case and without accents, each mapped to one name
REGION_ALIASES = {
    "narino": "Narino", "valle de cauca": "Valle del Cauca", "valle del cauca": "Valle del Cauca", "sidama": "Sidamo",
    "sidamo": "Sidamo", "yirgachefffe": "Yirgacheffe", "yirgacheffe": "Yirgacheffe", "yirgachefe": "Yirgacheffe",
    "north kona": "Kona", "south kona": "Kona", "kona": "Kona", "ka'u": "Ka'u", "kau": "Ka'u", "guji": "Guji",
    "big island of hawaii": "Hawaii", "big island of hawai'i": "Hawaii", '"big island" of hawaii': "Hawaii",
    '"big island" of hawai\'i': "Hawaii", "carnavi": "Caranavi", "waghi": "Wahgi", "haraaz": "Haraz", "vera cruz": "Veracruz",
    "blue mountains": "Blue Mountain", "mt. kilimanjaro": "Kilimanjaro", "slopes of mt. kilimanjaro": "Kilimanjaro",
    "probably the mt. kilimanjaro": "Kilimanjaro",
}


def find_countries(text):
    """Find every conformed country named in a piece of text, in the order they appear."""
    t = " " + fold(text).replace('"', " ") + " "
    hits = []
    for alias in sorted(COUNTRY_ALIASES, key=len, reverse=True):
        for m in re.finditer(r"(?<![a-z])" + re.escape(alias) + r"(?![a-z])", t):
            hits.append((m.start(), alias))
            t = t[:m.start()] + " " * len(alias) + t[m.end():] # This way "papua new guinea" isn't found again as "papua"
    hits.sort()
    found = []
    for _, alias in hits:
        country = COUNTRY_ALIASES[alias]
        if country not in found:
            found.append(country)
    return found, [alias for _, alias in hits]


def clean_region(segment):
    """Turn one comma segment into a region name, or None if it's only a direction like "southern"."""
    s = re.sub(r"\(.*?\)", "", segment) # Takes out anything in parentheses, so "Sidamo (also Sidama)" becomes "Sidamo"
    s = s.replace('"', "").replace("“", "").replace("”", "").strip(" .")
    s = ADMIN_WORDS.sub("", s).strip(" .")
    key = fold(s)
    if key in REGION_ALIASES:
        return REGION_ALIASES[key]
    s = DIRECTION.sub("", s).strip(" .-")
    s = re.sub(r"^(of|the|corner of the|corner of)\s+", "", s, flags=re.I).strip()
    key = fold(s)
    if key in REGION_ALIASES:
        return REGION_ALIASES[key]
    if key in REGION_FROM_COUNTRY_WORD:
        return REGION_FROM_COUNTRY_WORD[key]
    if not s or key in COUNTRY_ALIASES or len(s) < 3:
        return None
    s = "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch)).replace("\u2019", "'")
    return " ".join(w if w.isupper() else w[:1].upper() + w[1:] for w in s.split())


def pick_region_segment(segments):
    # Use the growing region if one is named, then a department, province or state, and then the first segment
    for pattern in (r"growing (region|district|area)", r"\b(department|province|state|county|zone|region|district)\b"):
        for seg in segments:
            if re.search(pattern, seg, re.I):
                region = clean_region(seg)
                if region:
                    return region
    for seg in segments:
        region = clean_region(seg)
        if region:
            return region
    return None


def parse_origin(raw):
    """Split coffee_origin into its origin_type, region, country and continent.

    The origin_type is single (one country), blend (two or more countries), not_disclosed or unknown.
    """
    out = {"origin_type": "unknown", "region": None, "country": None, "continent": None, "reason": None}
    if is_blank(raw):
        out["reason"] = "missing"
        return out
    text = str(raw).strip()
    low = fold(text).strip(' ."')
    if NOT_DISCLOSED.match(low):
        out["origin_type"] = "not_disclosed"
        out["reason"] = "not disclosed"
        return out
    head = re.split(r"(?<!Mt)(?<!St)\.\s+(?=[A-Z])", text)[0] # Keeps only "Colombia" from "Colombia. All coffee of the Arabica species"
    countries, aliases = find_countries(head)
    if not countries:
        # A blend that's only named by its world region, like "East Africa" or "Central and South America"
        low_head = fold(head)
        continents = []
        for word in sorted(WORLD_REGIONS, key=len, reverse=True):
            if re.search(r"(?<![a-z-])" + re.escape(word) + r"(?![a-z])", low_head):
                continents.append(WORLD_REGIONS[word])
                low_head = low_head.replace(word, " ")
        if continents:
            continents = set(continents)
            out.update(origin_type="blend", country="Blend", continent=continents.pop() if len(continents) == 1 else "Multiple")
            return out
        out["reason"] = "no country named"
        return out
    if len(countries) > 1:
        continents = {CONTINENT.get(c, "Unknown") for c in countries}
        out.update(origin_type="blend", country="Blend", continent=continents.pop() if len(continents) == 1 else "Multiple")
        return out
    country = countries[0]
    out.update(origin_type="single", country=country, continent=CONTINENT.get(country, "Unknown"))
    segments = [s for s in head.split(",") if s.strip()]
    # Segments that only name the country, like "southern Ethiopia", don't count as a region of their own
    region_segments = []
    for seg in segments:
        seg_countries, seg_aliases = find_countries(seg)
        if seg_countries and all(a not in REGION_FROM_COUNTRY_WORD for a in seg_aliases):
            continue
        region_segments.append(seg)
    region = pick_region_segment(region_segments)
    if region is None:
        for alias in aliases: # Turns "Northern Sumatra, Indonesia" into Sumatra
            if alias in REGION_FROM_COUNTRY_WORD:
                region = REGION_FROM_COUNTRY_WORD[alias]
                break
    out["region"] = region
    return out


# 5. ROASTER_LOCATION

US_STATES = {
    "alabama": "Alabama", "alaska": "Alaska", "arizona": "Arizona", "arkansas": "Arkansas", "california": "California",
    "colorado": "Colorado", "connecticut": "Connecticut", "delaware": "Delaware", "florida": "Florida", "georgia": "Georgia",
    "hawaii": "Hawaii", "hawai'i": "Hawaii", "idaho": "Idaho", "illinois": "Illinois", "indiana": "Indiana", "iowa": "Iowa",
    "kansas": "Kansas", "kentucky": "Kentucky", "louisiana": "Louisiana", "maine": "Maine", "maryland": "Maryland",
    "massachusetts": "Massachusetts", "michigan": "Michigan", "minnesota": "Minnesota", "mississippi": "Mississippi",
    "missouri": "Missouri", "montana": "Montana", "nebraska": "Nebraska", "nevada": "Nevada", "new hampshire": "New Hampshire",
    "new jersey": "New Jersey", "new mexico": "New Mexico", "new york": "New York", "north carolina": "North Carolina",
    "north dakota": "North Dakota", "ohio": "Ohio", "oklahoma": "Oklahoma", "oregon": "Oregon", "pennsylvania": "Pennsylvania",
    "rhode island": "Rhode Island", "south carolina": "South Carolina", "south dakota": "South Dakota", "tennessee": "Tennessee",
    "texas": "Texas", "utah": "Utah", "vermont": "Vermont", "virginia": "Virginia", "washington": "Washington",
    "west virginia": "West Virginia", "wisconsin": "Wisconsin", "wyoming": "Wyoming",
    "d.c": "District of Columbia", "dc": "District of Columbia", "d.c.": "District of Columbia", "district of columbia": "District of Columbia",
    # Abbreviations and typos that show up in the archive
    "ca": "California", "ny": "New York", "il": "Illinois", "calfornia": "California", "californiaa": "California",
    "washingto": "Washington", "sacr": "California", "kona": "Hawaii", "minnesota": "Minnesota",
}
# Cities that the archive writes with no state after them
US_CITY_ONLY = {"los angeles": ("Los Angeles", "California"), "new orleans": ("New Orleans", "Louisiana"),
                "kona": ("Kona", "Hawaii")}
CANADA_PROVINCES = {"british columbia": "British Columbia", "british colombia": "British Columbia", "ontario": "Ontario",
                    "quebec": "Quebec", "alberta": "Alberta", "manitoba": "Manitoba", "nova scotia": "Nova Scotia",
                    "saskatchewan": "Saskatchewan", "new brunswick": "New Brunswick"}
UK_NATIONS = {"england": "England", "scotland": "Scotland", "wales": "Wales", "northern ireland": "Northern Ireland"}
ROASTER_COUNTRIES = {
    "usa": "United States", "united states": "United States", "u.s.a.": "United States", "canada": "Canada",
    "taiwan": "Taiwan", "china": "China", "hong kong": "Hong Kong", "guatemala": "Guatemala", "thailand": "Thailand",
    "italy": "Italy", "south korea": "South Korea", "korea": "South Korea", "japan": "Japan", "australia": "Australia",
    "el salvador": "El Salvador", "kenya": "Kenya", "colombia": "Colombia", "mexico": "Mexico", "costa rica": "Costa Rica",
    "switzerland": "Switzerland", "jamaica": "Jamaica", "brazil": "Brazil", "united kingdom": "United Kingdom",
    "uk": "United Kingdom", "russia": "Russia", "india": "India", "germany": "Germany", "malaysia": "Malaysia",
    "united arab emirates": "United Arab Emirates", "uae": "United Arab Emirates", "puerto rico": "Puerto Rico",
    "the netherlands": "Netherlands", "netherlands": "Netherlands", "dominican republic": "Dominican Republic",
    "honduras": "Honduras", "indonesia": "Indonesia", "slovak republic": "Slovakia", "slovakia": "Slovakia",
    "sweden": "Sweden", "peru": "Peru", "laos": "Laos", "belgium": "Belgium", "austria": "Austria", "uganda": "Uganda",
    "rwanda": "Rwanda", "democratic republic of the congo": "DR Congo", "bolivia": "Bolivia", "france": "France",
    "zimbabwe": "Zimbabwe", "yemen": "Yemen", "panama": "Panama", "haiti": "Haiti", "ethiopia": "Ethiopia",
    "nicaragua": "Nicaragua", "singapore": "Singapore", "philippines": "Philippines", "vietnam": "Vietnam",
    "new zealand": "New Zealand", "ireland": "Ireland", "norway": "Norway", "denmark": "Denmark", "spain": "Spain",
    "burundi": "Burundi", "tanzania": "Tanzania", "papua new guinea": "Papua New Guinea", "ecuador": "Ecuador",
    "macau": "Macau", "czech republic": "Czech Republic", "poland": "Poland", "israel": "Israel", "lebanon": "Lebanon",
}


def title_case(text):
    return " ".join(w[:1].upper() + w[1:] for w in text.split())


def classify_place(token):
    """Find what one comma segment of roaster_location is, which can be ('state', name, country), ('country', name) or None."""
    key = fold(token).strip(" .")
    if key in US_STATES:
        return ("state", US_STATES[key], "United States")
    if key in CANADA_PROVINCES:
        return ("state", CANADA_PROVINCES[key], "Canada")
    if key in UK_NATIONS:
        return ("state", UK_NATIONS[key], "United Kingdom")
    if key in ROASTER_COUNTRIES:
        return ("country", ROASTER_COUNTRIES[key], ROASTER_COUNTRIES[key])
    return None


def parse_roaster_location(raw):
    """Split roaster_location into its city, state (or province, or UK nation) and country."""
    out = {"city": None, "state": None, "country": None, "reason": None}
    if is_blank(raw):
        out["reason"] = "missing"
        return out
    text = str(raw).strip().strip(".")
    text = re.sub(r"(\w)\.\s+(\w)", r"\1, \2", text) # Reads a location like "Peoria. Illinois"
    parts = [p.strip() for p in text.split(",") if p.strip()]
    # For a location with no comma, like "Scottsdale Arizona", split off the known state at the end
    if len(parts) >= 1 and classify_place(parts[-1]) is None:
        for state_key in sorted(US_STATES, key=len, reverse=True):
            if len(state_key) > 3 and fold(parts[-1]).endswith(" " + state_key):
                head = parts[-1][: len(parts[-1]) - len(state_key)].strip()
                parts = parts[:-1] + [head, parts[-1][len(head):].strip()]
                break
    places = [classify_place(p) for p in parts]
    # Work from the end, since the last segment is either the country or a state, province or nation
    country = state = None
    rest = list(parts)
    if places and places[-1] is not None:
        kind, name, ctry = places[-1]
        country = ctry
        if kind == "state":
            state = name
        rest = rest[:-1]
        if kind == "country" and rest:
            prev = classify_place(rest[-1])
            if prev and prev[0] == "state" and prev[2] == country:
                state = prev[1]
                rest = rest[:-1]
            elif country not in ("United States", "Canada", "United Kingdom") and len(rest) >= 2:
                state = title_case(rest[-1]) # Turns "Kota Kinabalu, Sabah, Malaysia" into the state Sabah
                rest = rest[:-1]
    elif len(parts) == 1 and fold(parts[0]) in US_CITY_ONLY:
        city, state = US_CITY_ONLY[fold(parts[0])]
        out.update(city=city, state=state, country="United States")
        return out
    if country is None:
        # A country named somewhere in the text, like "Belgium, distributed by Sara Lee" or "Roasted and packed in Colombia"
        low = fold(text)
        for key in sorted(ROASTER_COUNTRIES, key=len, reverse=True):
            if len(key) > 3 and re.search(r"(?<![a-z])" + re.escape(key) + r"(?![a-z])", low):
                out["country"] = ROASTER_COUNTRIES[key]
                return out
        out["reason"] = "no country or state found"
        return out
    if rest:
        city = rest[0]
        if re.search(r"\b(distributed|roasted|grower|process|packed)\b", city, re.I):
            city = None
        out["city"] = city
    out["state"], out["country"] = state, country
    return out


# 6. FORMAT SHAPES FOR THE PROFILE

def price_shape(raw):
    """Turn the digits into 9 and the words longer than one letter into A, so that "$18.00/12 ounces" reads "$9.9/9 A"."""
    if is_blank(raw):
        return "(empty)"
    s = re.sub(r"[A-Za-z]{2,}", "A", str(raw))
    return re.sub(r"\d+", "9", s)


def agtron_shape(raw):
    if is_blank(raw):
        return "(empty)"
    s = re.sub(r"\d+(\.\d+)?", lambda m: "9.9" if m.group(1) else "9", str(raw))
    return re.sub(r"[A-Za-z]+", "A", s)


def origin_shape(raw):
    """Give each comma segment a type, like Country, Direction Country or Region, so that the formats can be counted."""
    if is_blank(raw):
        return "(empty)"
    text = str(raw).strip()
    if NOT_DISCLOSED.match(fold(text).strip(' ."')):
        return "Not disclosed"
    if ";" in text:
        return f"List of {len([p for p in text.split(';') if p.strip()])} places (A; B ...)"
    out = []
    for seg in [s for s in text.split(",") if s.strip()]:
        key = fold(seg).strip(' ."')
        countries, _ = find_countries(seg)
        if key in COUNTRY_ALIASES and COUNTRY_ALIASES[key] == (countries[0] if countries else None) and key not in REGION_FROM_COUNTRY_WORD:
            out.append("Country")
        elif countries and DIRECTION.search(seg) and fold(DIRECTION.sub("", seg)).strip(' ."-') in COUNTRY_ALIASES:
            out.append("Direction Country")
        elif any(fold(seg).strip(' ."').endswith(w) or (" " + w + " ") in fold(seg) for w in WORLD_REGIONS):
            out.append("World region")
        elif re.search(r"growing (region|district|area)", seg, re.I):
            out.append("Growing region")
        elif re.search(r"\b(department|province|state|county|zone|region|district)\b", seg, re.I):
            out.append("Admin area")
        else:
            out.append("Place")
    return ", ".join(out)


def location_shape(raw):
    if is_blank(raw):
        return "(empty)"
    out = []
    for seg in [s for s in str(raw).split(",") if s.strip()]:
        kind = classify_place(seg)
        if kind is None:
            out.append("City/other")
        elif kind[0] == "country":
            out.append("Country")
        elif kind[2] == "United States":
            out.append("US state")
        elif kind[2] == "Canada":
            out.append("Province")
        else:
            out.append("UK nation")
    return ", ".join(out)


# 7. REVIEW_DATE

MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                       "september", "october", "november", "december"], start=1)}


def parse_review_date(raw):
    """Turn "January 2023" into date(2023, 1, 1), since the archive only gives the month and the year."""
    if is_blank(raw):
        return None
    m = re.fullmatch(r"\s*([A-Za-z]+)\.?\s+(\d{4})\s*", str(raw))
    if not m or m.group(1).lower() not in MONTHS:
        return None
    return date(int(m.group(2)), MONTHS[m.group(1).lower()], 1)


# 8. SCORES

def parse_score(raw):
    """Read a numeric score, where "NR" (not rated) and blank values become None."""
    if is_blank(raw):
        return None
    m = re.search(r"(\d+(?:\.\d+)?)\s*$", str(raw).strip()) # Turns "Flavor in milk: 7" into 7
    return float(m.group(1)) if m else None


# 9. ROASTER NAMES
# A roaster written in two ways is still one roaster. The keys below only find the candidates, and a pair gets merged only when
# etl/roaster_name_map.csv says so, after I've looked at it. There's no similarity score and no threshold.

# Words that a roaster's name can end in without naming a different business, such as "Coffee", "Roasters", "Co." or "& Teas"
ROASTER_SUFFIX_WORDS = {"and", "cafe", "co", "coffee", "coffees", "company", "corp", "corporation", "inc", "limited",
                        "llc", "ltd", "roaster", "roasters", "roastery", "roasting", "tea", "teas"}


def roaster_spelling_key(name, possessive=False):
    """Remove the differences in case, accents, apostrophes, & against "and", punctuation and spacing, so "Café Grumpy" becomes "cafe grumpy".

    A name with an apostrophe-s can be read in two ways, so it has two keys. By default only the apostrophe is removed ("Hill's" becomes
    "hills", which matches "Hills Bros."). With possessive=True the whole 's is removed ("Simon Hsieh's" becomes "simon hsieh").
    """
    text = fold(name).replace("&", " and ")
    if possessive:
        text = re.sub(r"['`]s\b", "", text)
    text = re.sub(r"['`]", "", text)
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


def roaster_suffix_key(name, possessive=False):
    """Take a leading "the" and the suffix words at the end off the spelling key, so "The Curve Coffee Roasting Co." becomes "curve"."""
    words = roaster_spelling_key(name, possessive).split()
    if len(words) > 1 and words[0] == "the":
        words = words[1:]
    while len(words) > 1 and words[-1] in ROASTER_SUFFIX_WORDS:
        words = words[:-1]
    return " ".join(words)


def roaster_keys(name):
    """Give both readings of the suffix key. Two names are candidates for being one roaster if they share either of them."""
    return {roaster_suffix_key(name), roaster_suffix_key(name, possessive=True)}


def clean_roaster_spacing(name):
    """Clean up the spacing only, meaning the leading, trailing and doubled spaces. A blank name becomes None."""
    return None if is_blank(name) else " ".join(str(name).split())


def conform_roaster(name, name_map):
    """Give the conformed name for a raw roaster name, or the name itself if the lookup list doesn't merge it."""
    name = clean_roaster_spacing(name)
    return None if name is None else name_map.get(name, name)
