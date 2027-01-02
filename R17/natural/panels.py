"""Construct fixed six-row panels. Rows, answers, prompts and SQL traces stay local."""

import json, re
from collections import Counter, defaultdict
from hashlib import sha256
from checks import dbopen, training, screen, align, schema, pool, sample, unique, sql
from sources import LOCAL, HERE, locked_file, sha

specs = """flight_1 flight flno aid aircraft aid name|flight number|aircraft ID|aircraft name|411
store_1 artists name id albums artist_id title|artist name|artist ID|album title|569
chinook_1 Album Title ArtistId Artist ArtistId Name|album title|artist ID|artist name|823
cre_Drama_Workshop_Groups Stores Store_Name Marketing_Region_Code Marketing_Regions Marketing_Region_Code Marketing_Region_Name|store name|region code|marketing region name|5124
cre_Drama_Workshop_Groups Addresses City_Town Address_ID Drama_Workshop_Groups Address_ID Store_Name|city|address ID|drama workshop group name|5150
products_gen_characteristics Products product_name color_code Ref_Colors color_code color_description|product name|color code|color description|5544
cre_Theme_park Photos Name Tourist_Attraction_ID Tourist_Attractions Tourist_Attraction_ID Name|photo name|attraction ID|tourist attraction name|5917
city_record city City City_ID temperature City_ID Jan|city|city ID|January temperature|6278
baseball_1 park park_name park_id home_game park_id attendance|park name|park ID|home game attendance
college_2 course title course_id section course_id room_number|course title|course ID|room number
college_3 Course CName Instructor Faculty FacID Room|course name|instructor ID|instructor's room number
company_office buildings name id Office_locations building_id move_in_year|building name|building ID|move-in year
county_public_safety city Name County_ID county_public_safety County_ID Population|city|county ID|county population
csu_1 Campuses Campus Id csu_fees Campus CampusFee|campus name|campus ID|campus fee
culture_company culture_company Company_name movie_id movie movie_id Gross_worldwide|company name|movie ID|worldwide movie gross
document_management Document_Sections section_code document_code Documents document_code access_count|section code|document code|document access count
flight_4 routes rid dst_apid airports apid elevation|route ID|destination airport ID|destination airport elevation
formula_1 constructors name constructorId results constructorId laps|constructor name|constructor ID|number of laps
game_1 Student LName StuID SportsInfo StuID GamesPlayed|student surname|student ID|number of games played
products_for_hire Payments payment_date booking_id Bookings booking_id count_hired|payment timestamp|booking ID|number of items hired
protein_institute Institution Team building_id building building_id Floors|team name|building ID|number of floors
railway train Train_Num Railway_ID railway Railway_ID Built|train number|railway ID|railway construction year
riding_club club Start_year Club_ID match_result Club_ID Points|club start year|club ID|match points
school_finance endowment donator_name School_id School School_id Enrollment|donor name|school ID|school enrollment
ship_mission mission Code Ship_ID ship Ship_ID Tonnage|mission code|ship ID|ship tonnage
soccer_1 Team team_long_name team_api_id Team_Attributes team_api_id buildUpPlaySpeed|team name|team ID|build-up play speed
swimming event Name Stadium_ID stadium ID Capacity|event name|stadium ID|stadium capacity
game_injury game Date stadium_id stadium id Average_Attendance|game date|stadium ID|average stadium attendance
manufactory_1 Products Name Manufacturer Manufacturers Code Revenue|product name|manufacturer code|manufacturer revenue
mountain_photos photos name mountain_id mountain id Height|photo name|mountain ID|mountain height
program_share channel Name Channel_ID broadcast_share Channel_ID Share_in_percent|channel name|channel ID|audience share in percent
school_player school_details Nickname School_ID school School_ID Founded|school nickname|school ID|school founding year
sports_competition club name Club_ID club_rank Club_ID Total|club name|club ID|medal total
book_2 book Title Book_ID publication Book_ID Publication_Date|book title|book ID|publication date
college_1 DEPARTMENT DEPT_NAME EMP_NUM EMPLOYEE EMP_NUM EMP_LNAME|department name|employee number|employee surname
customer_deliveries Delivery_Route_Locations location_name route_id Delivery_Routes route_id route_name|location name|route ID|delivery route name
decoration_competition member Name Member_ID round Member_ID Decoration_Theme|member name|member ID|decoration theme
flight_company flight Vehicle_Flight_number airport_id airport id IATA|flight number|airport ID|airport IATA code
hr_1 jobs JOB_TITLE JOB_ID job_history JOB_ID START_DATE|job title|job ID|job start date
music_1 song song_name f_id files f_id duration|song name|file ID|file duration
music_4 volume Issue_Date Volume_ID music_festival Volume Music_Festival|issue date|volume ID|music festival name
race_track race Name Track_ID track Track_ID Location|race name|track ID|track location
sakila_1 city city country_id country country_id country|city|country ID|country name
wine_1 wine Name Appelation appellations Appelation County|wine name|appellation|county
baseball_1 team name team_id manager team_id w|team name|team ID|manager's win count
college_2 instructor name ID teaches ID year|instructor name|instructor ID|teaching year
csu_1 Campuses Campus Id csu_fees Campus CampusFee|campus name|campus ID|campus fee
flight_4 routes rid src_apid airports apid elevation|route ID|origin airport ID|origin airport elevation"""


def cluster(d):
    return "album_catalogue" if d in ("store_1", "chinook_1") else d


def check_catalogue():
    # These two training databases contain the same artist and album records.
    with dbopen("store_1") as a, dbopen("chinook_1") as b:
        for x, y in [
            ("select id,name from artists", "select ArtistId,Name from Artist"),
            (
                "select id,title,artist_id from albums",
                "select AlbumId,Title,ArtistId from Album",
            ),
        ]:
            u = set(a.execute(x))
            v = set(b.execute(y))
            assert len(u & v) > 0.95 * max(len(u), len(v))


def priority(code, row):
    return sha256(
        ("R17-Spider-v1|" + code + "|" + json.dumps(row, ensure_ascii=True)).encode()
    ).digest()


def main():
    manifest = json.loads((HERE / "source_manifest.json").read_text(encoding="utf-8"))
    for n, d in manifest.items():
        assert sha((LOCAL / (n + ".json")).read_bytes()) == d["train_sha256"]
        assert {x["db_id"] for x in training(n)} == set(
            d["sqlite_sha256"]
        ) or n == "BIRD"
        for db, h in d["sqlite_sha256"].items():
            assert sha((LOCAL / (db + ".sqlite")).read_bytes()) == h
    check_catalogue()
    ct, eligible = screen("Spider")
    bc, _ = screen("BIRD")
    anchors = {i: (d, s, r) for i, d, s, r in eligible}
    queries = training("Spider")
    panels = []
    logs = []
    counts = Counter()
    used = defaultdict(set)
    cross_rows = set()
    for i, line in enumerate(specs.splitlines()):
        fields, ef, kf, vf, *anchor = line.split("|")
        d, *spec = fields.split()
        spec = tuple(spec)
        l, e, b, r, k, v = spec
        assert d in manifest["Spider"]["sqlite_sha256"]
        pid = f"S{i+1:03d}"
        cl = cluster(d)
        with dbopen(d) as c:
            cols, fks = schema(c)
            assert spec == align(cols, spec)
            assert tuple(s.lower() for s in [l, b, r, k]) in fks and e != b and k != v
            rows = pool(c, spec)
            first = []
            extra = {}
            if anchor:
                oi = int(anchor[0])
                db, s, target = anchors[oi]
                assert db == d and s == spec and target in rows
                assert str(target[0]).lower() in queries[oi]["question"].lower()
                first = [target]
                extra = {"orig_question": queries[oi]["question"], "orig_index": i % 3}

            def footprints(row):
                ent, link, val = map(lambda x: str(x).lower(), row)
                if cl == "album_catalogue":
                    album, artist = (val, ent) if d == "store_1" else (ent, val)
                    return {("artist", link), ("album", album), ("name", artist)}
                return {(l.lower(), e.lower(), ent), (r.lower(), k.lower(), link)}

            rows = [x for x in rows if not (footprints(x) & used[cl])]
            ordered = sorted(rows, key=lambda row: priority(pid, row))
            block = sample(first + ordered)
            if len(block) != 6:
                raise RuntimeError(pid)
            if first:
                block.insert(extra["orig_index"], block.pop(0))
                assert block[extra["orig_index"]] == first[0]
            for row in block:
                assert row == unique(c, spec, row[0])
                # Exact text values shown to the participant must also query the same records.
                assert row == unique(c, spec, str(row[0]))
                assert c.execute(sql(spec)[2], (str(row[1]),)).fetchall() == [(row[2],)]
                assert not footprints(row) & used[cl]
                used[cl].update(footprints(row))
                assert tuple(map(str, row)) not in cross_rows
                cross_rows.add(tuple(map(str, row)))
            entities, links, values = [list(map(str, vec)) for vec in zip(*block)]
            assert len({x.lower() for x in entities + links + values}) == 18
            panels.append(
                dict(
                    id=pid,
                    db=d,
                    cluster=cl,
                    source="adapted_with_original" if first else "adapted",
                    entity_field=ef,
                    link_field=kf,
                    value_field=vf,
                    entities=entities,
                    links=links,
                    values=values,
                    **extra,
                )
            )
            logs.append(
                dict(
                    id=pid,
                    schema=list(spec),
                    eligible_after_previous=len(rows),
                    original_train_row=int(anchor[0]) if first else None,
                    join=sql(spec)[0],
                )
            )
            counts[d] += 1
    assert (
        len(panels) == 48
        and max(counts.values()) <= 2
        and len({p["id"] for p in panels}) == len(panels)
    )
    payload = "".join(
        json.dumps(p, ensure_ascii=True, sort_keys=True) + "\n" for p in panels
    ).encode()
    locked_file(LOCAL / "panels.jsonl", payload)
    if (LOCAL / "sql_evidence.json").exists():
        assert (
            json.loads((LOCAL / "sql_evidence.json").read_text(encoding="utf8")) == logs
        )
    else:
        locked_file(
            LOCAL / "sql_evidence.json", (json.dumps(logs, indent=2) + "\n").encode()
        )
    out = dict(
        Spider_train=ct,
        BIRD_train_syntax_only=bc,
        constructed=dict(
            n_panels=len(panels),
            n_databases=len(counts),
            n_clusters=len({p["cluster"] for p in panels}),
            n_unique_checked_chains=len(cross_rows),
            database_panel_counts=dict(Counter(counts.values())),
            n_anchors=sum("orig_question" in p for p in panels),
            n_integer_strings=sum(
                all(re.fullmatch(r"-?\d+", v) for v in p["values"]) for p in panels
            ),
            n_numeric_strings=sum(
                all(re.fullmatch(r"-?\d+(?:\.\d+)?", v) for v in p["values"])
                for p in panels
            ),
            max_answer_characters=max(len(v) for p in panels for v in p["values"]),
            panels_sha256=sha(payload),
        ),
    )
    print(json.dumps(out, indent=2))
    assert json.loads(json.dumps(out)) == json.loads(
        (HERE / "coverage.json").read_text(encoding="utf-8")
    )


if __name__ == "__main__":
    main()
