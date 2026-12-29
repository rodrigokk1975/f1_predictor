"""Normalização canônica de circuitos, equipes (linhagem), pilotos e status de corrida."""

from __future__ import annotations

import re
import unicodedata

from f1predict.config import FinishCategory

# Mapeamento de aliases / nomes de localidade para o circuit_id canônico (padrão Jolpica-F1)
# Garante que circuitos distintos no mesmo país (ex.: Monza vs Imola; Austin vs Miami vs Vegas)
# nunca sejam confundidos.
CIRCUIT_ALIAS_MAP: dict[str, str] = {
    # Itália
    "monza": "monza",
    "autodromo nazionale di monza": "monza",
    "italian grand prix": "monza",
    "imola": "imola",
    "autodromo enzo e dino ferrari": "imola",
    "emilia romagna grand prix": "imola",
    "mugello": "mugello",
    "tuscan grand prix": "mugello",
    # EUA
    "americas": "americas",
    "cota": "americas",
    "austin": "americas",
    "circuit of the americas": "americas",
    "united states grand prix": "americas",
    "miami": "miami",
    "miami international autodrome": "miami",
    "miami grand prix": "miami",
    "vegas": "vegas",
    "las vegas": "vegas",
    "las vegas strip street circuit": "vegas",
    "las vegas grand prix": "vegas",
    # Bahrein (distinguindo layout tradicional vs Sakhir Outer 2020)
    "bahrain": "bahrain",
    "sakhir": "bahrain",
    "bahrain international circuit": "bahrain",
    "bahrain grand prix": "bahrain",
    "bahrain_outer": "bahrain_outer",
    "sakhir grand prix": "bahrain_outer",
    # Brasil
    "interlagos": "interlagos",
    "sao paulo": "interlagos",
    "autodromo jose carlos pace": "interlagos",
    "brazilian grand prix": "interlagos",
    "sao paulo grand prix": "interlagos",
    # Europa clássica e moderna
    "albert_park": "albert_park",
    "melbourne": "albert_park",
    "albert park": "albert_park",
    "australian grand prix": "albert_park",
    "jeddah": "jeddah",
    "jeddah corniche circuit": "jeddah",
    "saudi arabian grand prix": "jeddah",
    "suzuka": "suzuka",
    "suzuka circuit": "suzuka",
    "japanese grand prix": "suzuka",
    "shanghai": "shanghai",
    "shanghai international circuit": "shanghai",
    "chinese grand prix": "shanghai",
    "monaco": "monaco",
    "monte carlo": "monaco",
    "circuit de monaco": "monaco",
    "monaco grand prix": "monaco",
    "catalunya": "catalunya",
    "barcelona": "catalunya",
    "montmelo": "catalunya",
    "circuit de barcelona-catalunya": "catalunya",
    "spanish grand prix": "catalunya",
    "madring": "madring",
    "madrid": "madring",
    "villeneuve": "villeneuve",
    "montreal": "villeneuve",
    "circuit gilles villeneuve": "villeneuve",
    "canadian grand prix": "villeneuve",
    "red_bull_ring": "red_bull_ring",
    "spielberg": "red_bull_ring",
    "austrian grand prix": "red_bull_ring",
    "styrian grand prix": "red_bull_ring",
    "silverstone": "silverstone",
    "silverstone circuit": "silverstone",
    "british grand prix": "silverstone",
    "70th anniversary grand prix": "silverstone",
    "hungaroring": "hungaroring",
    "budapest": "hungaroring",
    "hungarian grand prix": "hungaroring",
    "spa": "spa",
    "spa-francorchamps": "spa",
    "circuit de spa-francorchamps": "spa",
    "belgian grand prix": "spa",
    "zandvoort": "zandvoort",
    "circuit park zandvoort": "zandvoort",
    "dutch grand prix": "zandvoort",
    "baku": "baku",
    "baku city circuit": "baku",
    "azerbaijan grand prix": "baku",
    "marina_bay": "marina_bay",
    "singapore": "marina_bay",
    "marina bay street circuit": "marina_bay",
    "singapore grand prix": "marina_bay",
    "rodriguez": "rodriguez",
    "mexico city": "rodriguez",
    "autodromo hermanos rodriguez": "rodriguez",
    "mexican grand prix": "rodriguez",
    "mexico city grand prix": "rodriguez",
    "losail": "losail",
    "lusail": "losail",
    "lusail international circuit": "losail",
    "qatar grand prix": "losail",
    "yas_marina": "yas_marina",
    "yas island": "yas_marina",
    "abu dhabi": "yas_marina",
    "yas marina circuit": "yas_marina",
    "abu dhabi grand prix": "yas_marina",
    # Outros circuitos recentes / históricos
    "ricard": "ricard",
    "le castellet": "ricard",
    "paul ricard": "ricard",
    "french grand prix": "ricard",
    "sochi": "sochi",
    "sochi autodrom": "sochi",
    "russian grand prix": "sochi",
    "portimao": "portimao",
    "algarve": "portimao",
    "portuguese grand prix": "portimao",
    "istanbul": "istanbul",
    "istanbul park": "istanbul",
    "turkish grand prix": "istanbul",
    "nurburgring": "nurburgring",
    "eifel grand prix": "nurburgring",
    "hockenheimring": "hockenheimring",
    "hockenheim": "hockenheimring",
    "german grand prix": "hockenheimring",
    "sepang": "sepang",
    "kuala lumpur": "sepang",
    "malaysian grand prix": "sepang",
}

# Tipo físico do circuito (atributo estático conhecido antes da corrida)
CIRCUIT_TRACK_TYPE: dict[str, str] = {
    "monaco": "street",
    "baku": "street",
    "marina_bay": "street",
    "jeddah": "street",
    "vegas": "street",
    "miami": "hybrid",
    "albert_park": "hybrid",
    "villeneuve": "hybrid",
    "madring": "hybrid",
    "monza": "permanent",
    "imola": "permanent",
    "spa": "permanent",
    "silverstone": "permanent",
    "suzuka": "permanent",
    "interlagos": "permanent",
    "catalunya": "permanent",
    "red_bull_ring": "permanent",
    "hungaroring": "permanent",
    "zandvoort": "permanent",
    "americas": "permanent",
    "rodriguez": "permanent",
    "losail": "permanent",
    "yas_marina": "permanent",
    "bahrain": "permanent",
    "bahrain_outer": "permanent",
    "shanghai": "permanent",
    "ricard": "permanent",
    "sochi": "hybrid",
    "portimao": "permanent",
    "istanbul": "permanent",
    "nurburgring": "permanent",
    "hockenheimring": "permanent",
    "mugello": "permanent",
    "sepang": "permanent",
}

# Mapeamento de nomes/IDs de construtores para (constructor_id canônico, lineage_id de franquia)
CONSTRUCTOR_ALIAS_TO_ID: dict[str, str] = {
    "red_bull": "red_bull",
    "red bull": "red_bull",
    "red bull racing": "red_bull",
    "oracle red bull racing": "red_bull",
    "ferrari": "ferrari",
    "scuderia ferrari": "ferrari",
    "scuderia ferrari hp": "ferrari",
    "mercedes": "mercedes",
    "mercedes-amg petronas": "mercedes",
    "mercedes-amg petronas f1 team": "mercedes",
    "mclaren": "mclaren",
    "mclaren f1 team": "mclaren",
    "aston_martin": "aston_martin",
    "aston martin": "aston_martin",
    "aston martin aramco": "aston_martin",
    "racing_point": "racing_point",
    "racing point": "racing_point",
    "force_india": "force_india",
    "force india": "force_india",
    "alpine": "alpine",
    "alpine f1 team": "alpine",
    "bwt alpine f1 team": "alpine",
    "renault": "renault",
    "lotus_f1": "lotus_f1",
    "lotus": "lotus_f1",
    "williams": "williams",
    "williams racing": "williams",
    "rb": "rb",
    "rb f1 team": "rb",
    "racing bulls": "rb",
    "visa cash app rb": "rb",
    "visa cash app racing bulls": "rb",
    "alphatauri": "alphatauri",
    "alpha tauri": "alphatauri",
    "scuderia alphatauri": "alphatauri",
    "toro_rosso": "toro_rosso",
    "toro rosso": "toro_rosso",
    "scuderia toro rosso": "toro_rosso",
    "haas": "haas",
    "haas f1 team": "haas",
    "moneygram haas f1 team": "haas",
    "sauber": "sauber",
    "kick sauber": "sauber",
    "stake f1 team kick sauber": "sauber",
    "alfa": "alfa",
    "alfa romeo": "alfa",
    "alfa romeo racing": "alfa",
    "audi": "audi",
    "audi f1 team": "audi",
    "cadillac": "cadillac",
    "cadillac f1 team": "cadillac",
    "manor": "manor",
    "marussia": "marussia",
    "caterham": "caterham",
}

CONSTRUCTOR_LINEAGE_MAP: dict[str, str] = {
    "red_bull": "milton_keynes",
    "ferrari": "maranello",
    "mercedes": "brackley",
    "mclaren": "woking",
    "aston_martin": "silverstone_factory",
    "racing_point": "silverstone_factory",
    "force_india": "silverstone_factory",
    "alpine": "enstone",
    "renault": "enstone",
    "lotus_f1": "enstone",
    "williams": "grove",
    "rb": "faenza",
    "alphatauri": "faenza",
    "toro_rosso": "faenza",
    "haas": "kannapolis",
    "sauber": "hinwil",
    "alfa": "hinwil",
    "audi": "hinwil",
    "cadillac": "cadillac_entry",
    "manor": "banbury",
    "marussia": "banbury",
    "caterham": "leafield",
}

# Mapeamento de códigos 3-letras comuns para driver_id Jolpica quando só o código é conhecido
COMMON_DRIVER_CODE_TO_ID: dict[str, str] = {
    "VER": "max_verstappen",
    "HAM": "hamilton",
    "LEC": "leclerc",
    "NOR": "norris",
    "PIA": "piastri",
    "RUS": "russell",
    "SAI": "sainz",
    "ALO": "alonso",
    "STR": "stroll",
    "GAS": "gasly",
    "OCO": "ocon",
    "ALB": "albon",
    "TSU": "tsunoda",
    "HUL": "hulkenberg",
    "MAG": "kevin_magnussen",
    "PER": "perez",
    "BOT": "bottas",
    "ZHO": "zhou",
    "RIC": "ricciardo",
    "LAW": "lawson",
    "BEA": "bearman",
    "COL": "colapinto",
    "ANT": "antonelli",
    "DOO": "doohan",
    "HAD": "hadjar",
    "BOR": "bortoleto",
    "LIN": "lindblad",
    "SAR": "sargeant",
    "DEV": "de_vries",
    "LAT": "latifi",
    "MSC": "mick_schumacher",
    "VET": "vettel",
    "RAI": "raikkonen",
    "GIO": "giovinazzi",
    "MAZ": "mazepin",
    "KVY": "kvyat",
    "GRO": "grosjean",
}


def _slug_text(text: str) -> str:
    """Normaliza string removendo acentos, pontuação redundante e convertendo para minúsculas."""
    normalized = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")
    normalized = normalized.strip().lower()
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized


def canonicalize_circuit_id(
    circuit_id: str | None = None,
    *,
    circuit_name: str | None = None,
    location: str | None = None,
    event_name: str | None = None,
    year: int | None = None,
) -> str:
    """Retorna o `circuit_id` canônico evitando colisões entre circuitos diferentes.

    Regras importantes:
    - Prioriza o `circuit_id` da Jolpica-F1 quando fornecido.
    - Distingue explicitamente o Sakhir GP 2020 (`bahrain_outer`) do GP do Bahrein (`bahrain`).
    - Nunca agrupa dois circuitos distintos apenas pelo país ou nome genérico do GP.
    """
    event_norm = _slug_text(event_name) if event_name else ""
    if year == 2020 and "sakhir" in event_norm:
        return "bahrain_outer"

    for candidate in (circuit_id, circuit_name, location, event_name):
        if not candidate:
            continue
        cleaned = _slug_text(candidate)
        if cleaned in CIRCUIT_ALIAS_MAP:
            resolved = CIRCUIT_ALIAS_MAP[cleaned]
            if resolved == "bahrain" and year == 2020 and "sakhir" in event_norm:
                return "bahrain_outer"
            return resolved
        underscored = cleaned.replace(" ", "_").replace("-", "_")
        if underscored in CIRCUIT_ALIAS_MAP:
            return CIRCUIT_ALIAS_MAP[underscored]

    # Fallback determinístico e seguro baseado no identificador mais específico disponível
    fallback_source = circuit_id or circuit_name or location or event_name or "unknown_circuit"
    slug = re.sub(r"[^a-z0-9]+", "_", _slug_text(fallback_source)).strip("_")
    return slug or "unknown_circuit"


def get_circuit_track_type(circuit_id: str) -> str:
    """Retorna o tipo estático do circuito (`street`, `hybrid`, `permanent` ou `unknown`)."""
    return CIRCUIT_TRACK_TYPE.get(circuit_id, "unknown")


def canonicalize_constructor(
    constructor_id: str | None = None,
    team_name: str | None = None,
) -> tuple[str, str]:
    """Retorna `(constructor_id, constructor_lineage_id)` canônicos."""
    for candidate in (constructor_id, team_name):
        if not candidate:
            continue
        cleaned = _slug_text(candidate)
        if cleaned in CONSTRUCTOR_ALIAS_TO_ID:
            cid = CONSTRUCTOR_ALIAS_TO_ID[cleaned]
            return cid, CONSTRUCTOR_LINEAGE_MAP.get(cid, cid)
        underscored = cleaned.replace(" ", "_").replace("-", "_")
        if underscored in CONSTRUCTOR_ALIAS_TO_ID:
            cid = CONSTRUCTOR_ALIAS_TO_ID[underscored]
            return cid, CONSTRUCTOR_LINEAGE_MAP.get(cid, cid)

    raw = constructor_id or team_name or "unknown_team"
    cid = re.sub(r"[^a-z0-9]+", "_", _slug_text(raw)).strip("_") or "unknown_team"
    return cid, CONSTRUCTOR_LINEAGE_MAP.get(cid, cid)


def canonicalize_driver_id(
    driver_id: str | None = None,
    driver_code: str | None = None,
    driver_name: str | None = None,
) -> str:
    """Normaliza o identificador único de piloto."""
    if driver_id and str(driver_id).strip():
        return re.sub(r"[^a-z0-9_]+", "_", _slug_text(driver_id)).strip("_")
    if driver_code:
        code = str(driver_code).strip().upper()
        if code in COMMON_DRIVER_CODE_TO_ID:
            return COMMON_DRIVER_CODE_TO_ID[code]
    if driver_name and str(driver_name).strip():
        parts = _slug_text(driver_name).split()
        if len(parts) >= 2:
            return re.sub(r"[^a-z0-9_]+", "_", parts[-1]).strip("_")
        return re.sub(r"[^a-z0-9_]+", "_", parts[0]).strip("_")
    return "unknown_driver"


_MECHANICAL_KEYWORDS = (
    "engine",
    "gearbox",
    "hydraulics",
    "hydraulic",
    "electrical",
    "power unit",
    "brake",
    "brakes",
    "suspension",
    "transmission",
    "overheating",
    "oil",
    "water",
    "fuel",
    "turbo",
    "ers",
    "battery",
    "exhaust",
    "clutch",
    "cooling",
    "mechanical",
    "drivetrain",
    "steering",
    "throttle",
    "wheel nut",
    "differential",
    "vibrations",
    "radiator",
    "electronics",
    "driveshaft",
    "puncture",
    "tyre",
    "tire",
)

_INCIDENT_KEYWORDS = (
    "accident",
    "collision",
    "spun off",
    "crash",
    "damage",
    "debris",
    "barrier",
    "off track",
)


def classify_finish_status(status: str | None) -> FinishCategory:
    """Classifica o status textual da FIA/Jolpica em categoria estruturada."""
    if not status or not str(status).strip():
        return FinishCategory.UNKNOWN

    text = _slug_text(status)
    if text == "finished":
        return FinishCategory.FINISHED
    if text.startswith("+") and "lap" in text:
        return FinishCategory.LAPPED
    if "lapped" in text:
        return FinishCategory.LAPPED
    if "disqualified" in text or text == "dsq":
        return FinishCategory.DSQ
    if (
        "did not start" in text
        or text in {"dns", "wd", "withdrew", "did not qualify", "dnq", "excluded", "not classified"}
        and "did not finish" not in text
    ):
        if text == "not classified":
            return FinishCategory.DNF_OTHER
        return FinishCategory.DNS
    if any(kw in text for kw in _INCIDENT_KEYWORDS):
        return FinishCategory.DNF_INCIDENT
    if any(kw in text for kw in _MECHANICAL_KEYWORDS):
        return FinishCategory.DNF_MECHANICAL
    if "retired" in text or "dnf" in text or "illness" in text:
        return FinishCategory.DNF_OTHER
    return FinishCategory.DNF_OTHER
