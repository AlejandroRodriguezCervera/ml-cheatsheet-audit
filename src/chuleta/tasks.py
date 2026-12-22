"""The tabular benchmark: every function turns raw open data into one prediction problem.

Rules: features must be known before the target, identifiers and personal names are dropped,
and rows that belong together (people in the same crash) share a ``__group__``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .sources import RAW, ROOT, keys, number, read

MAX_ROWS = 12_000
OUT = ROOT / "data" / "benchmark" / "tabular"
MONTHS = dict(
    zip(
        [
            "enero",
            "febrero",
            "marzo",
            "abril",
            "mayo",
            "junio",
            "julio",
            "agosto",
            "septiembre",
            "octubre",
            "noviembre",
            "diciembre",
        ],
        range(1, 13),
        strict=True,
    )
)


@dataclass(frozen=True)
class Spec:
    name: str
    kind: str  # "clf" or "reg"
    question: str
    source: str
    build: Callable[[], pd.DataFrame]


SPECS: dict[str, Spec] = {}


def task(kind: str, question: str, source: str):
    def wrap(fn):
        SPECS[fn.__name__] = Spec(fn.__name__, kind, question, source, fn)
        return fn

    return wrap


def clean(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().str.lower().replace("", pd.NA)


def hour(series: pd.Series) -> pd.Series:
    parts = series.astype("string").str.extract(r"(\d{1,2})[:.](\d{2})").astype(float)
    return parts[0] + parts[1] / 60


def date(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series.astype("string").str[:10], dayfirst=True, errors="coerce", format="mixed")


def calendar(dates: pd.Series) -> dict[str, pd.Series]:
    return {"month": dates.dt.month, "weekday": dates.dt.dayofweek}


def frame(target, group=None, **features) -> pd.DataFrame:
    df = pd.DataFrame(features)
    df["target"] = target
    if group is not None:
        df["__group__"] = group
    return df


# ---------------------------------------------------------------- traffic and safety


def _crashes() -> pd.DataFrame:
    return pd.concat([read("accidentes_2025"), read("accidentes_2026")], ignore_index=True)


def _crash_features(d: pd.DataFrame) -> dict[str, pd.Series]:
    return dict(
        hour=hour(d["hora"]),
        **calendar(date(d["fecha"])),
        district=clean(d["distrito"]),
        crash=clean(d["tipo_accidente"]),
        weather=clean(d["estado_meteorológico"]),
        vehicle=clean(d["tipo_vehiculo"]),
        role=clean(d["tipo_persona"]),
        age=clean(d["rango_edad"]),
        sex=clean(d["sexo"]),
        x=number(d["coordenada_x_utm"]),
        y=number(d["coordenada_y_utm"]),
    )


@task("clf", "Will this person end up in hospital after the crash?", "Policía Municipal, crashes 2025-26")
def crash_hospital():
    d = _crashes()
    d = d[d["cod_lesividad"].notna()]
    return frame(number(d["cod_lesividad"]).isin([1, 2, 3, 4]).astype(int), d["num_expediente"], **_crash_features(d))


@task("clf", "Did the driver test positive for alcohol?", "Policía Municipal, crashes 2025-26")
def crash_alcohol():
    d = _crashes()
    d = d[(clean(d["tipo_persona"]) == "conductor") & d["positiva_alcohol"].isin(["S", "N"])]
    return frame((d["positiva_alcohol"] == "S").astype(int), d["num_expediente"], **_crash_features(d))


@task("clf", "Was anyone hurt in this M-30 ring road incident?", "Calle 30, incidents 2021-25")
def m30_injuries():
    parts = [read(k) for k in keys("m30_") if k >= "m30_2021"]
    d = pd.concat(parts, ignore_index=True)
    hurt = sum(number(d[c]).fillna(0) for c in ("heridos leves", "heridos graves", "victimas mortales"))
    dates = date(d["fecha"])
    return frame(
        (hurt > 0).astype(int),
        hour=hour(d["hora"].astype("string").str.replace("1899-12-30", "")),
        **calendar(dates),
        level=clean(d["ubicacion"]),
        road=clean(d["carretera"]),
        axis=clean(d["eje"]),
        road_type=clean(d["tipo via"]),
        crash=clean(d["tipo accidente"]),
        collision=clean(d["tipo colision"]),
        vehicles=number(d["vehiculos implicados"]),
        motorbikes=number(d["motocicletas implicadas"]),
        trucks=number(d["pesados implicados"]),
        surface=clean(d["estado del firme"]),
        traffic=clean(d["circulacion"]),
    )


@task("clf", "Is this traffic fine a minor one?", "Traffic fines, February 2026")
def fine_minor():
    d = read("multas")
    return frame(
        (clean(d["CALIFICACION"]) == "leve").astype(int),
        hour=hour(d["HORA"]),
        issuer=clean(d["DENUNCIANTE"]),
        x=number(d["COORDENADA-X"]),
        y=number(d["COORDENADA-Y"]),
        street=clean(d["LUGAR"]).str.extract(r"^([^,]+)")[0],
    )


@task("clf", "Which kind of incident is this police call about?", "Police control room, November 2026")
def police_call_type():
    d = read("emisora")
    kind = clean(d.iloc[:, 6])
    top = kind.value_counts().index[:6]
    d, kind = d[kind.isin(top)], kind[kind.isin(top)]
    dates = pd.to_datetime(d["Día de creación"], errors="coerce")
    return frame(
        kind, hour=number(d["Hora de creación"]), weekday=dates.dt.dayofweek,
        district=clean(d["Distrito"]), neighbourhood=clean(d["Barrio"]), origin=clean(d["Origen"]),
    )  # fmt: skip


def _samur():
    d = pd.concat([read("samur_2025"), read("samur_2026")], ignore_index=True)
    start, arrival = hour(d["Hora Solicitud"]), hour(d["Hora Intervención"])
    minutes = ((arrival - start) % 24) * 60
    return d, start, minutes


@task("clf", "Will the ambulance take the patient to hospital?", "SAMUR ambulance calls 2025-26")
def ambulance_transfer():
    d, start, minutes = _samur()
    ok = minutes.notna()
    return frame(
        d["Hospital"].notna().astype(int), hour=start, minutes=minutes.clip(upper=120),
        month=clean(d["Mes"]).map(MONTHS), code=clean(d["Código"]), district=clean(d["Distrito"]),
    )[ok]  # fmt: skip


@task("reg", "How many minutes until the ambulance arrives?", "SAMUR ambulance calls 2025-26")
def ambulance_minutes():
    d, start, minutes = _samur()
    ok = minutes.between(0, 60)
    return frame(
        minutes, hour=start, month=clean(d["Mes"]).map(MONTHS), code=clean(d["Código"]),
        district=clean(d["Distrito"]),
    )[ok]  # fmt: skip


@task("reg", "How many people pass this sensor in an hour?", "Pedestrian counters 2024")
def pedestrian_flow():
    d = read("peatones_2024")
    dates = date(d["fecha"])
    return frame(
        np.log1p(number(d["peatones"])), hour=number(d["hora"].str.split(":").str[0]), **calendar(dates),
        day=dates.dt.day, sensor=clean(d["identificador"]), kind=clean(d["observaciones_direccion"]),
    )  # fmt: skip


# ---------------------------------------------------------------- business and permits


@task("clf", "Is this shop open or closed down?", "Census of commercial premises, December 2026")
def shop_open():
    d = read("locales")
    d = d[clean(d["desc_situacion_local"]).isin(["abierto", "cerrado"])]
    return frame(
        (clean(d["desc_situacion_local"]) == "abierto").astype(int),
        district=clean(d["desc_distrito_local"]), neighbourhood=clean(d["desc_barrio_local"]),
        x=number(d["coordenada_x_local"]), y=number(d["coordenada_y_local"]),
        access=clean(d["desc_tipo_acceso_local"]), street_type=clean(d["clase_vial_edificio"]),
        street_number=number(d["num_edificio"]), mall=clean(d["desc_tipo_agrup"]),
        floor=clean(d["id_planta_agrupado"]), postcode=clean(d["cod_postal"]),
    )  # fmt: skip


@task("clf", "Is this bar terrace open all year or only in season?", "Terrace licences, December 2026")
def terrace_season():
    d = read("terrazas")
    ref = pd.to_datetime(d["Fecha_confir_ult_decreto_resol"], errors="coerce")
    return frame(
        (clean(d["desc_periodo_terraza"]) == "estacional").astype(int),
        district=clean(d["desc_distrito_local"]), neighbourhood=clean(d["desc_barrio_local"]),
        x=number(d["coordenada_x_local"]), y=number(d["coordenada_y_local"]),
        street_type=clean(d["clase_vial_edificio"]), place=clean(d["desc_ubicacion_terraza"]),
        year=ref.dt.year, status=clean(d["desc_situacion_terraza"]),
    )  # fmt: skip


def _contracts():
    d = pd.concat([read(k) for k in keys("contratos_")], ignore_index=True)
    text = d["OBJETO DEL CONTRATO"].astype("string")
    return d, dict(
        body=clean(d["CENTRO - SECCION"]), kind=clean(d["TIPO DE CONTRATO"]),
        invited=number(d["N. DE INVITACIONES CURSADAS"]), bidders=number(d["N. LICITADORES PARTICIPANTES"]),
        term=number(d["PLAZO"]), text_length=text.str.len(),
        **calendar(date(d["FECHA DE ADJUDICACION"])),
    )  # fmt: skip


@task("clf", "Did a small company win this contract?", "Minor public contracts 2023-26")
def contract_sme():
    d, features = _contracts()
    sme = clean(d["PYME"])
    ok = sme.isin(["si", "sí", "no"])
    amount = np.log1p(number(d["IMPORTE LICITACION IVA INC."]))
    return frame(sme.isin(["si", "sí"]).astype(int), amount=amount, **features)[ok]


@task("reg", "How much was this contract awarded for?", "Minor public contracts 2023-26")
def contract_amount():
    d, features = _contracts()
    return frame(np.log1p(number(d["IMPORTE ADJUDICACION IVA INC."])), **features)


@task("clf", "Was this food inspection scheduled or triggered?", "Food safety inspections 2025")
def inspection_scheduled():
    d = read("inspecciones")
    return frame(
        (clean(d["MOTIVO"]) == "programada").astype(int), **calendar(date(d["FECHA DE LA INSPECCIÓN"])),
        district=clean(d["DISTRITO"]), activity=clean(d["EPÍGRAFE DE ACTIVIDAD"]),
        street_type=clean(d["DIRECCIÓN"]).str.split().str[0],
    )  # fmt: skip


def _long_date(series: pd.Series) -> pd.Series:
    p = series.astype("string").str.extract(r"(\d{1,2}) de (\w+) de (\d{4})")
    return pd.to_datetime(
        dict(year=p[2].astype(float), month=p[1].map(MONTHS), day=p[0].astype(float)), errors="coerce"
    )


@task("reg", "How many days will the building permit take?", "Building permits 2023-26")
def permit_days():
    d = read("licencias")
    start, end = _long_date(d["FECHA_ALTA"]), _long_date(d["FECHA_FIRMA_RESOLUCION"])
    return frame(
        np.log1p((end - start).dt.days.clip(lower=0)), kind=clean(d["TIPO"]), body=clean(d["ORGANO_COMPETENTE"]),
        zoning=clean(d["NORMA_ZONAL"]), heritage=clean(d["NIVEL_PROTECCION"]),
        applicant=clean(d["PERSONA_INTERESADA"]), **calendar(start), street_type=clean(d["VIA"]),
    )  # fmt: skip


@task("clf", "Is this loading bay parked in line or in battery?", "Loading bays, November 2026")
def loading_bay_layout():
    d = read("carga")
    return frame(
        (clean(d["Línea / Batería"]) == "batería").astype(int), x=number(d["Gis_X"]), y=number(d["Gis_Y"]),
        district=clean(d["Distrito"]).str.replace(r"^\d+\s*", "", regex=True), kind=clean(d["Tipo de Reserva"]),
        spaces=number(d["Número de Plazas"]), length=number(d["Longitud Reserva"]),
        year=date(d["Fecha de Alta"]).dt.year,
    )  # fmt: skip


@task("reg", "How long will this delivery van stay parked?", "Loading bay tickets")
def delivery_minutes():
    d = read("tiques")
    start = pd.to_datetime(d["fecha_hora_inicio"], errors="coerce")
    minutes = (pd.to_datetime(d["fecha_hora_fin"], errors="coerce") - start).dt.total_seconds() / 60
    ok = minutes.between(0, 240)
    return frame(
        minutes, hour=start.dt.hour, weekday=start.dt.dayofweek, label=clean(d["distintivo"]),
        industry=clean(d["clasificacion_industria"]), tare=number(d["tara"]),
        max_mass=number(d["masa_maxima_autorizada"]), year=number(d["anio_registro"]),
        fuel=clean(d["propulsion"]), length=number(d["longitud_declarada"]), spaces=number(d["plazas"]),
        zone=d["codigo_reserva"].astype("string").str[:4],
    )[ok]  # fmt: skip


@task("reg", "What is the wholesale price of this product?", "Mercamadrid 2025-26")
def wholesale_price():
    d = pd.concat([read("mercamadrid_2025"), read("mercamadrid_2026")], ignore_index=True)
    code = clean(d["Código Variedad"])
    price = number(d["Precio Más Frecuente"])
    return frame(
        np.log(price.where(price > 0)), family=code.str[:2], product=code.str.slice(3, 5), variety=code,
        origin=clean(d["Descripción Origen"]), kilos=np.log1p(number(d["Kilos"])),
        month=number(d["Fecha Desde"].str[4:6]), year=number(d["Fecha Desde"].str[:4]),
    )  # fmt: skip


@task("reg", "How long does a taxi stay in service?", "Taxi fleet, November 2026")
def taxi_years():
    d = read("taxi")
    start = date(d["Fecha inicio de prestación del servicio de taxi"])
    end = date(d["Fecha baja vehículo en el servicio de taxi"])
    first = date(d["Fecha Matriculación"])
    return frame(
        (end - start).dt.days / 365.25, make=clean(d["Marca"]), model=clean(d["Modelo"]),
        label=clean(d["Clasificación medioambiental"]), fuel=clean(d["Combustible"]), power=number(d["Potencia"]),
        seats=number(d["Número de Plazas"]), start_year=start.dt.year, age_at_start=(start - first).dt.days / 365.25,
        accessible=clean(d["Eurotaxi"]),
    )  # fmt: skip


# ---------------------------------------------------------------- public services and money


@task("clf", "Will this citizen complaint take more than a week?", "Avisa Madrid 2025")
def complaint_slow():
    d = read("avisos", 400_000)
    received, solved = date(d["FECHA_DE_RECEPCION"]), date(d["FECHA_RESOLUCION"])
    days = (solved - received).dt.days
    return frame(
        (days > 7).astype(int), hour=hour(d["HORA_DE_RECEPCION"]), **calendar(received),
        kind=clean(d["TIPO_INCIDENCIA"]), channel=clean(d["CANAL_DE_ENTRADA"]),
        category=clean(d["CATEGORIA_NIVEL1"]), subcategory=clean(d["CATEGORIA_NIVEL2"]),
        district=clean(d["DISTRITO"]), neighbourhood=clean(d["BARRIO"]),
        x=number(d["COORDENADA_REAL_X"]), y=number(d["COORDENADA_REAL_Y"]),
    )[days.notna() & (days >= 0)]  # fmt: skip


@task("clf", "Did this citizen project get past the first cut?", "Participatory budgets 2016-26")
def citizen_project():
    d = read("participativos")
    return frame(
        (number(d["CÓDIGO DE ESTADO"]) == 4).astype(int), year=number(d["AÑO"]),
        area=clean(d["ÁMBITO DE ACTUACIÓN"]), cost=np.log1p(number(d["COSTE"])),
        body=clean(d["ASUME INVERSIÓN"]), title_length=d["TÍTULO DEL PROYECTO"].astype("string").str.len(),
    )  # fmt: skip


@task("reg", "How much does this council job pay?", "Council job catalogue, September 2026")
def council_salary():
    d = read("rpt")
    pay = number(d["C.E/Retrib"])
    return frame(
        np.log(pay.where(pay > 1000)), level=number(d["Nivel complemento de destino"]),
        body=clean(d["Área de gobierno/JM distrito/Org.aut."]), post=clean(d["Denominación de puesto"]),
        provision=clean(d["Forma de provisión"]), kind=clean(d["Tipo de puesto"]),
        origin=clean(d["Administración de procedencia"]), grade=clean(d["Grupo"]), scale=clean(d["Código de Escala"]),
        subscale=clean(d["Código de Subescala"]), speciality=clean(d["Código de categoría/especialidad"]),
        shift=clean(d["Observaciones"]), remote=clean(d["Teletrabajo"]),
    )  # fmt: skip


@task("reg", "How big is this social aid payment?", "Social aid 2025-26")
def social_aid_amount():
    d = pd.concat([read(k) for k in keys("ayudas_")], ignore_index=True)
    text = clean(d["title"])
    return frame(
        np.log1p(number(d["importe"])), district=clean(d["area_title"]),
        programme=clean(d["aplicacion_presupuestaria_title"]), gender=clean(d["naturaleza_juridica_title"]),
        # Only a coarse concept: the free text can carry initials and file numbers of the people helped.
        concept=text.str.extract(r"\b(tf ?\d|comedor|alojamiento|alimentos|necesidades|nnbb|familia|menor)")[0]
        .str.replace(" ", "").fillna("other"),
        text_length=text.str.len(),
        **calendar(date(d["fecha_adjudicacion"])),
    )  # fmt: skip


@task("reg", "How big is this grant?", "Grants since 2019")
def grant_amount():
    d = read("subvenciones", 120_000)
    amount = number(d["importe"])
    awarded = pd.to_datetime(d["fecha_adjudicacion"], errors="coerce")
    return frame(
        np.log1p(amount.where(amount > 0)), area=clean(d["area_title"]), line=clean(d["linea_financiacion_title"]),
        budget=clean(d["aplicacion_presupuestaria_title"]), direct=clean(d["nominativa"]),
        procedure=clean(d["tipo_procedimiento"]), legal=clean(d["naturaleza_juridica_title"]),
        year=awarded.dt.year, month=awarded.dt.month,
    )  # fmt: skip


@task("reg", "How much energy will this public building use?", "Energy in council buildings since 2020")
def building_energy():
    d = read("energia_edif")
    d = d[(d["UNIDADES"] == "kWh")]
    return frame(
        np.log1p(number(d["CONSUMO"]).clip(lower=0)), year=number(d["AÑO"]), month=number(d["MES"]),
        building_type=clean(d["TIPOEDIFICIO"]), building=clean(d["EDIFICIO"]), district=clean(d["DISTRITO"]),
        lon=number(d["LONGITUD"]), lat=number(d["LATITUD"]), source=clean(d["TIPO"]), group=clean(d["GRUPO"]),
    )  # fmt: skip


@task("reg", "How many tonnes of rubbish will arrive this month?", "Valdemingómez waste plant since 2020")
def waste_tonnes():
    d = read("residuos")
    return frame(
        np.log1p(number(d["peso (t)"]).clip(lower=0)), year=number(d["año"]), month=number(d["mes"]),
        centre=clean(d["centro"]), plant=clean(d["planta"]), fraction=clean(d["tipo_fraccion"]),
        service=clean(d["tipo_servicio"]), origin=clean(d["origen"]), district=clean(d["distrito"]),
    )  # fmt: skip


@task("reg", "How full will this sports class be?", "Council sports classes 2025-26")
def class_occupancy():
    d = read("deportes_cerradas")
    offered, taken = number(d["Nº Plazas Ofertadas"]), number(d["Nº Plazas Ocupadas"])
    return frame(
        (taken / offered.where(offered > 0)).clip(0, 1.5), month=number(d["Mes"]), activity=clean(d["Actividad"]),
        age_group=clean(d["Categoría"]), district=clean(d["Distrito"]), centre=clean(d["Centro deportivo"]),
        offered=offered, name=clean(d["Clase"]).str.split().str[0],
    )  # fmt: skip


@task("reg", "How many buses run on this line at this hour?", "EMT bus supply, March 2025")
def buses_running():
    d = read("emt_oferta")
    dates = pd.to_datetime(d["FECHASER"], errors="coerce")
    return frame(
        number(d["NumCCReal"]), line=clean(d["Linea"]), day_type=clean(d["TIPODIAMO"]),
        slot=number(d["CodFranja"]), weekday=dates.dt.dayofweek,
    )  # fmt: skip


@task("reg", "How many firefighter call-outs in this district and month?", "Fire brigade 2018-26")
def fire_callouts():
    parts = [read(k) for k in keys("bomberos_")]
    d = pd.concat(parts, ignore_index=True)
    year = d.filter(regex="^A.O$").bfill(axis=1).iloc[:, 0]
    kinds = [c for c in d.columns if c.startswith(("FUEGOS", "DA", "SALV", "INCID", "SALIDAS", "SERVICIOS"))]
    total = sum(number(d[c]).fillna(0) for c in kinds)
    return frame(
        total, year=number(year), month=clean(d["MES"]).map(MONTHS), district=clean(d["DISTRITO"])
    )[clean(d["MES"]).isin(MONTHS)]  # fmt: skip


# ---------------------------------------------------------------- city, nature, sport


@task("clf", "Which of the ten most common species is this tree?", "Trees in parks 2026")
def tree_species():
    d = read("arboles", 300_000)
    kind = clean(d["ESPECIE"])
    top = kind.value_counts().index[:10]
    ok = kind.isin(top)
    return frame(
        kind, x=number(d["X"]), y=number(d["Y"]), district=clean(d["NBRE_DISTRITO"]),
        neighbourhood=clean(d["NBRE_BARRIO"]), girth=number(d["PERIMETRO"]), height=number(d["ALTURA_TOTAL"]),
    )[ok]  # fmt: skip


@task("reg", "How tall is this tree?", "Trees in parks 2026")
def tree_height():
    d = read("arboles", 300_000)
    height = number(d["ALTURA_TOTAL"])
    return frame(
        height.where(height.between(0.1, 45)), x=number(d["X"]), y=number(d["Y"]), species=clean(d["ESPECIE"]),
        district=clean(d["NBRE_DISTRITO"]), neighbourhood=clean(d["NBRE_BARRIO"]), girth=number(d["PERIMETRO"]),
    )  # fmt: skip


@task("clf", "Did this rose win a prize?", "Rose garden catalogue 2026")
def rose_prize():
    d = read("rosas")
    d = d[d.iloc[:, 1].notna()]
    breeder = clean(d["OBTENTOR"])
    return frame(
        d["PREMIO"].notna().astype(int), collection=clean(d["COLECCIÓN"]), breeder=breeder,
        kind=clean(d["TIPO"]), country=clean(d["PAIS"]), known_year=d["AÑO OBT"].notna().astype(int),
        year=number(d["AÑO OBT"].astype("string").str.extract(r"(\d{4})")[0]),
        breeder_size=breeder.map(breeder.value_counts()),
    )  # fmt: skip


@task("clf", "How child-friendly is this school playground (I, II or III)?", "School playgrounds")
def playground_grade():
    d = read("patios")
    area = d["SUPERFICIE PATIO (m²)"].astype("string").str.replace(".", "", regex=False)
    total = area.str.findall(r"\d+(?:,\d+)?").map(
        lambda v: sum(float(i.replace(",", ".")) for i in v) if isinstance(v, list) else np.nan
    )
    has = lambda c, w: d[c].astype("string").str.lower().str.contains(w, na=False).astype(int)  # noqa: E731
    return frame(
        clean(d["CATEGORÍA PATIO"]), district=clean(d["DISTRITO"]),
        area=total.astype(float),
        yards=number(d["Nº PATIOS"].astype("string").str.extract(r"(\d+)")[0]),
        shade=has("SOMBRA", "si"), goals=has("MOBILIARIO", "porter"), benches=has("MOBILIARIO", "banco"),
        lights=has("SERVICIOS Alumbrado, fuentes", "alumbrado"),
        fountains=has("SERVICIOS Alumbrado, fuentes", "fuente"),
        x=number(d["COORDENADA-X"]), y=number(d["COORDENADA-Y"]),
        accessible=has("ACCESIBILIDAD2", "si"), street=has("ACCESO DIRECTO DESDE LA CALLE", "si"),
    )  # fmt: skip


@task("clf", "Will the home team win?", "Council sports leagues 2024-25")
def home_win():
    d = read("partidos_2024")
    d = d[d["Estado"] == "F"].copy()
    d["when"] = pd.to_datetime(d["Fecha"], errors="coerce")
    d["diff"] = number(d["Resultado1"]) - number(d["Resultado2"])
    d = d.sort_values("when", kind="stable")
    long = pd.concat(
        [
            pd.DataFrame(
                dict(match=d.index, team=d["Codigo_equipo1"], side="home", won=(d["diff"] > 0), when=d["when"])
            ),
            pd.DataFrame(
                dict(match=d.index, team=d["Codigo_equipo2"], side="away", won=(d["diff"] < 0), when=d["when"])
            ),
        ]
    ).sort_values("when", kind="stable")
    grouped = long.groupby("team")["won"]
    long["played"] = grouped.cumcount()
    long["wins"] = grouped.cumsum() - long["won"]
    # Two games on one day would leak a result: use the state at the start of the day.
    first = long.groupby(["team", "when"])[["played", "wins"]].transform("min")
    long["rate"] = first["wins"] / first["played"].where(first["played"] > 0)
    wide = long.pivot(index="match", columns="side", values="rate").reindex(d.index)
    return frame(
        (d["diff"] > 0).astype(int), sport=clean(d["Nombre_deporte"]), category=clean(d["Nombre_categoria"]),
        round=number(d["Jornada"]), hour=hour(d["Hora"]), district=clean(d["Distrito"]), sex=clean(d["Sexo_grupo"]),
        home_rate=wide["home"], away_rate=wide["away"],
    )[wide.notna().any(axis=1)]  # fmt: skip


@task("reg", "What does the average household earn in this neighbourhood?", "Neighbourhood indicators 2026")
def neighbourhood_income():
    d = read("indicadores")
    d = d[d["cod_barrio"].notna()]
    d = d[d["Periodo panel"] == d["Periodo panel"].max()]
    name = clean(d["indicador_completo"])
    wide = pd.DataFrame(dict(b=d["cod_barrio"], n=name, v=number(d["valor_indicador"]))).pivot_table(
        index="b", columns="n", values="v"
    )
    wide = wide.loc[:, wide.notna().mean() > 0.8]
    target = np.log(wide["renta neta media anual de los hogares (urban audit)"])
    features = wide.drop(columns=[c for c in wide.columns if "renta" in c]).copy()
    features.columns = [f"i{i:03d}" for i in range(features.shape[1])]
    return features.assign(target=target).reset_index(drop=True)


@task("reg", "How much NO2 will there be, given the weather?", "Air quality and weather 2019-26")
def no2_weather():
    def daily(prefix: str) -> pd.DataFrame:
        d = pd.concat([read(k) for k in keys(prefix)], ignore_index=True)
        d = d[number(d["ANO"]) >= 2019]
        long = d.melt(["ESTACION", "MAGNITUD", "ANO", "MES"], [f"D{i:02d}" for i in range(1, 32)], "day", "value")
        long["when"] = pd.to_datetime(
            dict(year=number(long["ANO"]), month=number(long["MES"]), day=number(long["day"].str[1:])), errors="coerce"
        )
        long["value"] = number(long["value"])
        return long[long["when"].notna()].assign(station=number(long["ESTACION"]), magnitude=number(long["MAGNITUD"]))

    air = daily("aire_")
    air = air[(air["magnitude"] == 8) & (air["value"] > 0)].drop_duplicates(["when", "station"])
    met = daily("meteo_").groupby(["when", "magnitude"])["value"].mean().unstack()
    met.columns = [f"m{int(c)}" for c in met.columns]
    met = met.loc[:, met.notna().mean() > 0.5]
    out = air[["when", "station", "value"]].merge(met.reset_index(), on="when")
    # Same-day weather is shared by all stations, so whole days go to one side of the split.
    extra = dict(month=out["when"].dt.month, weekday=out["when"].dt.dayofweek, year=out["when"].dt.year)
    return out.drop(columns=["when", "value"]).assign(
        **extra, station="s" + out["station"].astype(int).astype(str), target=np.log(out["value"]),
        __group__=out["when"].astype(str),
    )  # fmt: skip


# ---------------------------------------------------------------- surveys


@task("clf", "Does this person say their health is good?", "Madrid health survey 2021")
def health_2021():
    d = read("salud2021")
    answer = number(d["B1"])
    ok = answer.between(1, 5)
    drop = ["ID_CONTACTO", "B1", "G0_OT", "B2"]
    x = d.drop(columns=drop).apply(number)
    x = x.loc[:, x.notna().mean() > 0.5]
    return x.assign(target=(answer <= 2).astype(int))[ok]


@task("clf", "Does this person say their health is good?", "Madrid health survey 2017")
def health_2017():
    d = read("salud")
    answer = clean(d["B1"])
    ok = answer.isin(["muy bueno", "bueno", "regular", "malo", "muy malo"])
    x = pd.DataFrame({c: clean(d[c]) for c in d.columns if c != "B1" and 2 <= d[c].nunique() <= 25})
    x["age"] = number(d["EDAD_C"])
    return x.assign(target=answer.isin(["muy bueno", "bueno"]).astype(int))[ok]


@task("reg", "How satisfied is this resident with council services?", "Quality of life survey 2025")
def city_satisfaction():
    d = read("calidad_vida")
    score = number(d.filter(like="(P18*").iloc[:, 0])
    ok = score.between(0, 10)
    skip = ("estudio", "Fecha", "Hora", "Número", "Ponder", "Unnamed", "(P18", "(P19", "(P17", "P4_Total", "(P24")
    x = pd.DataFrame({c: number(d[c]) for c in d.columns if not c.startswith(skip)})
    x = x.loc[:, x.notna().mean() > 0.6]
    x = x.mask(x >= 97)
    x.columns = [f"q{i:03d}" for i in range(x.shape[1])]
    return x.assign(target=score)[ok]


@task("clf", "Will this patient give the ambulance crew full marks?", "SAMUR patient survey 2024")
def patient_satisfied():
    d = read("samur_pac_2024")
    score = number(d.filter(regex=r"^11_").iloc[:, 0])
    ok = score.between(1, 10)
    return frame(
        (score == 10).astype(int), device=clean(d["device_type"]), outcome=clean(d.filter(regex=r"^3_").iloc[:, 0]),
        later_care=clean(d.filter(regex=r"^4_").iloc[:, 0]), arrival=number(d.filter(regex=r"^6_").iloc[:, 0]),
        in_ambulance=clean(d.filter(regex=r"^8_").iloc[:, 0]), comfort=number(d.filter(regex=r"^9_").iloc[:, 0]),
        state_before=number(d.filter(regex=r"^10_").iloc[:, 0]), sex=clean(d.filter(regex=r"^17_").iloc[:, 0]),
        age=number(d.filter(regex=r"^18_").iloc[:, 0]).where(lambda v: v < 110),
    )[ok]  # fmt: skip


@task("clf", "Was the caller fully satisfied with the 010 helpline?", "010 helpline survey 2024")
def helpline_satisfied():
    d = read("tel010_2024")
    score = number(d.filter(regex=r"^P6-").iloc[:, 0])
    ok = score.between(0, 10)
    x = pd.DataFrame({c: number(d[c]) for c in d.columns if not c.startswith(("OID", "Inicio", "P6-", "P7"))})
    x = x.loc[:, (x.notna().mean() > 0.7) & (x.nunique() > 1)]
    x.columns = [f"q{i:03d}" for i in range(x.shape[1])]
    return x.assign(target=(score == 10).astype(int))[ok]


@task("clf", "Is this citizen happy with the appointment system?", "Appointment survey 2023")
def appointment_happy():
    d = read("cita_2023")
    score = number(d.filter(regex=r"^P\.3 ").iloc[:, 0])
    ok = score.between(0, 10)
    pick = d[
        [
            c
            for c in d.columns
            if c.startswith(("P.4", "P.5", "P.6", "P.7", "P.9", "P.11", "P.14", "P.15", "P.16", "P.10"))
        ]
    ]
    x = pick.apply(clean)
    x.columns = [f"q{i:02d}" for i in range(x.shape[1])]
    return x.assign(target=(score >= 8).astype(int))[ok]


# ---------------------------------------------------------------- materialise


def materialise(name: str) -> pd.DataFrame:
    """Build a task, cap its size and store it so that nobody needs the 1.2 GB of raw files."""
    spec = SPECS[name]
    df = spec.build().replace([np.inf, -np.inf], np.nan)
    df = df[df["target"].notna()]
    if len(df) > MAX_ROWS:
        df = df.sample(MAX_ROWS, random_state=0)
    df = df.reset_index(drop=True)
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]) and c != "target":
            df[c] = df[c].astype("float32")
        elif c != "target":
            df[c] = df[c].astype("string").astype("object").where(df[c].notna(), None)
    keep = [c for c in df.columns if c in ("target", "__group__") or df[c].nunique() > 1]
    df = df[keep]
    if "__group__" in df:
        df["__group__"] = pd.factorize(df["__group__"])[0]  # no police report numbers in the release
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / f"{name}.parquet", index=False, compression="zstd")
    return df


def load(name: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray | None]:
    df = pd.read_parquet(OUT / f"{name}.parquet")
    group = df.pop("__group__").to_numpy() if "__group__" in df else None
    y = df.pop("target")
    y = pd.factorize(y, sort=True)[0] if SPECS[name].kind == "clf" else y.to_numpy(float)
    return df, y, group


def raw_available() -> bool:
    return RAW.exists() and any(RAW.glob("*.csv"))
