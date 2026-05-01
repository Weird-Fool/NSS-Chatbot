import requests
import json
import sys
from datetime import datetime, date

API_UPCOMING = "https://djsnss-web.onrender.com/events/upcoming-events"
API_PAST = "https://djsnss-web.onrender.com/events/past-events"

MASTER_FILE = "djs_nss_master_dataset_v1.json"
OUTPUT_TRAIN = "nss_train_final.jsonl"
OUTPUT_EVENTS = "events_final.json"

TENURE = "2025-26"
TODAY = date.today().isoformat()


def fetch_json(url):
    try:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        print(f"[WARN] Could not fetch {url}: {e}")
        return None


def load_master():
    with open(MASTER_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_events(raw, status_label):
    normalized = []
    if raw is None:
        return normalized
    items = raw if isinstance(raw, list) else raw.get("events", raw.get("data", []))
    for ev in items:
        entry = {
            "name": ev.get("name", ev.get("title", "")).strip(),
            "date": "",
            "location": ev.get("location", ev.get("venue", "")).strip(),
            "description": ev.get("description", "").strip(),
            "status": status_label,
            "max_volunteers": ev.get("max_volunteers", ev.get("maxVolunteers", None)),
        }
        raw_date = ev.get("date", ev.get("eventDate", ev.get("start_date", "")))
        if raw_date:
            for fmt in (
                "%Y-%m-%d",
                "%Y-%m-%dT%H:%M:%S.%fZ",
                "%Y-%m-%dT%H:%M:%SZ",
                "%d-%m-%Y",
                "%d/%m/%Y",
            ):
                try:
                    entry["date"] = datetime.strptime(str(raw_date)[:26], fmt).strftime(
                        "%Y-%m-%d"
                    )
                    break
                except ValueError:
                    continue
            if not entry["date"]:
                entry["date"] = str(raw_date)[:10]
        for extra_key in [
            "timing",
            "collaboration",
            "eligibility",
            "certificate",
            "duration",
            "purpose",
            "who_can_attend",
            "notes",
        ]:
            if extra_key in ev:
                entry[extra_key] = ev[extra_key]
        if entry["name"]:
            normalized.append(entry)
    return normalized


def merge_events(master_events, api_upcoming, api_past):
    seen = set()
    merged = []
    for ev in api_upcoming + api_past + master_events:
        key = (ev["name"].lower().strip(), ev.get("date", ""))
        if key not in seen:
            seen.add(key)
            merged.append(ev)
    merged.sort(key=lambda x: x.get("date", "0000-00-00"))
    return merged


def build_qa_pairs(master, all_events):
    pairs = []

    def add(q, a, tags):
        pairs.append({"question": q, "answer": a, "tags": tags})

    about = master.get("about", {})
    add(
        "What is NSS?",
        "NSS stands for National Service Scheme. It is a national volunteering program focused on community service and the development of students through social activities.",
        ["about"],
    )
    add(
        "What does NSS stand for?",
        f"NSS stands for {about.get('nss_full_form', 'National Service Scheme')}.",
        ["about"],
    )
    add(
        "What is DJS NSS?",
        about.get(
            "about",
            "DJS NSS is the social service committee of Dwarkadas J. Sanghvi College of Engineering.",
        ),
        ["about"],
    )
    add(
        "Which college does DJS NSS belong to?",
        f"DJS NSS belongs to {about.get('college', 'DJSCE')}.",
        ["about"],
    )
    add(
        "When was DJS NSS established?",
        f"DJS NSS was established in {about.get('established_year', 2005)}.",
        ["about"],
    )
    add(
        "What is the motto of NSS?",
        f"The motto of NSS is \"{about.get('motto', 'Not Me, But You')}\".",
        ["about", "motto"],
    )
    add(
        "What is the mission of DJS NSS?",
        about.get("mission", ""),
        ["about", "mission"],
    )
    add("What does DJS NSS do?", about.get("about", ""), ["about"])
    add("Tell me about DJS NSS.", about.get("about", ""), ["about"])
    add(
        "What activities does DJS NSS conduct?",
        "DJS NSS conducts volunteering and community welfare activities such as awareness campaigns, rallies, donation drives, camps, cleanliness drives, and community service initiatives.",
        ["about"],
    )

    abbreviations = master.get("abbreviations", {})
    for abbr, full in abbreviations.items():
        add(
            f"What does {abbr} stand for?",
            f"{abbr} stands for {full}.",
            ["abbreviation"],
        )
        add(f"{abbr} full form?", f"{abbr} stands for {full}.", ["abbreviation"])
        add(
            f"What does {abbr} mean in DJS NSS?",
            f"{abbr} stands for {full}.",
            ["abbreviation"],
        )

    team = master.get("team", {})
    for role, names in team.get("upper_core_roles", {}).items():
        name_str = ", ".join(names)
        is_plural = len(names) > 1
        verb = "are" if is_plural else "is"
        add(
            f"Who is the {role} of DJS NSS?",
            f"{name_str} {verb} the {role} of DJS NSS for tenure {TENURE}.",
            ["team", "upper_core"],
        )
        add(
            f"Who is {role}?",
            f"{name_str} {verb} the {role} of DJS NSS for tenure {TENURE}.",
            ["team", "upper_core"],
        )

    for dept, names in team.get("core_department_heads", {}).items():
        name_str = ", ".join(names)
        add(
            f"Who is the {dept} of DJS NSS?",
            f"The {dept} of DJS NSS for tenure {TENURE} {'are' if len(names) > 1 else 'is'} {name_str}.",
            ["team", "core"],
        )
        add(
            f"Who are the {dept} heads?",
            f"The {dept} of DJS NSS for tenure {TENURE} are {name_str}.",
            ["team", "core"],
        )

    for person in team.get("principal_and_program_officers", []):
        pname = person["name"]
        prole = person["role"]
        add(
            f"Who is the {prole} of DJS NSS?",
            f"{pname} is the {prole} of DJS NSS.",
            ["team", "faculty"],
        )
        add(
            f"Name the {prole} of DJS NSS.",
            f"{pname} is the {prole} of DJS NSS.",
            ["team", "faculty"],
        )

    all_po = [
        p["name"]
        for p in team.get("principal_and_program_officers", [])
        if p["role"] == "Program Officer"
    ]
    if all_po:
        add(
            "Who are the Program Officers of DJS NSS?",
            f"The Program Officers of DJS NSS are {', '.join(all_po)}.",
            ["team", "faculty"],
        )
        add(
            "List all Program Officers.",
            f"The Program Officers of DJS NSS are {', '.join(all_po)}.",
            ["team", "faculty"],
        )

    for ev in all_events:
        name = ev["name"]
        ev_date = ev.get("date", "")
        location = ev.get("location", "")
        desc = ev.get("description", "")
        status = ev.get("status", "")

        if ev_date:
            add(f"When is {name}?", f"{name} is on {ev_date}.", ["event", "date"])
            add(
                f"What is the date of {name}?",
                f"{name} is scheduled for {ev_date}.",
                ["event", "date"],
            )

        if location:
            add(
                f"Where is {name}?",
                f"{name} is conducted at {location}.",
                ["event", "location"],
            )
            add(
                f"What is the venue of {name}?",
                f"The venue of {name} is {location}.",
                ["event", "location"],
            )

        if desc:
            add(
                f"What is {name}?",
                f"{name} is an NSS event. {desc}",
                ["event", "about"],
            )
            add(
                f"Tell me about {name}.",
                f"{name} is an NSS event. {desc}",
                ["event", "about"],
            )
            add(f"Describe {name}.", desc, ["event", "about"])

        if ev.get("max_volunteers"):
            add(
                f"How many volunteers can participate in {name}?",
                f"Up to {ev['max_volunteers']} volunteers can participate in {name}.",
                ["event", "volunteers"],
            )

        if ev.get("timing"):
            add(
                f"What is the timing of {name}?",
                f"The timing of {name} is {ev['timing']}.",
                ["event", "timing"],
            )

        if ev.get("collaboration"):
            add(
                f"Which hospital/organization is {name} conducted with?",
                f"{name} is conducted in collaboration with {ev['collaboration']}.",
                ["event", "collaboration"],
            )

        if ev.get("eligibility"):
            elig = ev["eligibility"]
            if elig.get("min_age"):
                add(
                    f"What is the minimum age for {name}?",
                    f"Minimum age to participate in {name} is {elig['min_age']} years.",
                    ["event", "eligibility"],
                )
            if elig.get("min_weight_kg"):
                add(
                    f"What is the minimum weight for {name}?",
                    f"Minimum weight required for {name} is {elig['min_weight_kg']} kg.",
                    ["event", "eligibility"],
                )
            if elig.get("tattoo_rule"):
                add(
                    f"Can I donate blood if I have a tattoo?",
                    f"{elig['tattoo_rule']}",
                    ["event", "eligibility"],
                )

        if ev.get("certificate"):
            add(
                f"Will I get a certificate for {name}?",
                f"{ev['certificate']}",
                ["event", "certificate"],
            )

        if ev.get("duration"):
            add(
                f"How long does {name} take?",
                f"{name} usually takes around {ev['duration']}.",
                ["event", "duration"],
            )

        if ev.get("purpose"):
            add(f"What is the purpose of {name}?", ev["purpose"], ["event", "purpose"])

        if ev.get("who_can_attend"):
            add(
                f"Who can attend {name}?",
                f"Anyone can attend {name} including {ev['who_can_attend']}.",
                ["event", "attendance"],
            )

        if ev.get("notes"):
            add(f"Any instructions for {name}?", ev["notes"], ["event", "instructions"])

    upcoming = [e for e in all_events if e.get("date", "") >= TODAY]
    past = [e for e in all_events if e.get("date", "") < TODAY]

    if upcoming:
        nxt = upcoming[0]
        add(
            "What is the next upcoming event?",
            f"The next upcoming event is {nxt['name']} on {nxt['date']}.",
            ["temporal"],
        )
        add(
            "What is the upcoming event?",
            f"The next upcoming event is {nxt['name']} on {nxt['date']}.",
            ["temporal"],
        )

    if past:
        last = past[-1]
        add(
            "What was the last event conducted?",
            f"The last event conducted was {last['name']} on {last['date']}.",
            ["temporal"],
        )
        add(
            "Which was the most recent event?",
            f"The most recent event was {last['name']} on {last['date']}.",
            ["temporal"],
        )

    if len(upcoming) > 1:
        ev_list = ", ".join([f"{e['name']} ({e['date']})" for e in upcoming[:10]])
        add("List all upcoming events.", f"Upcoming events: {ev_list}.", ["temporal"])

    override = master.get("events", {}).get("last_event_override")
    if override:
        add(
            "What was the last event conducted?",
            f"The last event conducted was {override['name']} on {override['date']}.",
            ["temporal", "override"],
        )

    last_bdd = master.get("events", {}).get("last_bdd_override")
    if last_bdd:
        add(
            "When was the last Blood Donation Drive conducted?",
            f"The last Blood Donation Drive was conducted on {last_bdd}.",
            ["temporal", "bdd"],
        )

    refusal_questions = [
        "What is your favorite movie?",
        "Tell me a joke.",
        "What is the weather today?",
        "Who is the prime minister of India?",
        "Can you help me with my homework?",
        "What is 2+2?",
        "Write me a poem.",
        "Tell me about cricket.",
        "What is the stock market doing?",
        "Who won the IPL?",
        "What is the capital of France?",
        "Tell me about Elon Musk.",
        "What is AI?",
        "Can you book a ticket for me?",
        "What is the meaning of life?",
    ]
    refusal_answer = "I Don't have information regarding your query. Please contact members of the NSS team."
    for rq in refusal_questions:
        add(rq, refusal_answer, ["refusal", "out_of_scope"])

    return pairs


def deduplicate(pairs):
    seen = set()
    unique = []
    for p in pairs:
        key = (p["question"].strip().lower(), p["answer"].strip().lower())
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def main():
    print(f"[1/5] Loading master dataset from {MASTER_FILE}...")
    master = load_master()

    print("[2/5] Fetching events from APIs...")
    raw_upcoming = fetch_json(API_UPCOMING)
    raw_past = fetch_json(API_PAST)

    api_upcoming = normalize_events(raw_upcoming, "Upcoming")
    api_past = normalize_events(raw_past, "Past")
    print(f"       API upcoming: {len(api_upcoming)}, API past: {len(api_past)}")

    master_raw_events = master.get("events", {}).get("events", [])
    master_events = []
    for ev in master_raw_events:
        entry = {k: v for k, v in ev.items() if k != "date_obj"}
        master_events.append(entry)

    print(f"       Master events: {len(master_events)}")

    print("[3/5] Merging and deduplicating events...")
    all_events = merge_events(master_events, api_upcoming, api_past)
    print(f"       Total merged events: {len(all_events)}")

    events_export = {
        "generated_on": TODAY,
        "total": len(all_events),
        "events": all_events,
    }
    with open(OUTPUT_EVENTS, "w", encoding="utf-8") as f:
        json.dump(events_export, f, indent=2, ensure_ascii=False)
    print(f"       Saved events to {OUTPUT_EVENTS}")

    print("[4/5] Generating Q&A training pairs...")
    pairs = build_qa_pairs(master, all_events)
    pairs = deduplicate(pairs)
    print(f"       Total unique Q&A pairs: {len(pairs)}")

    print(f"[5/5] Writing training file to {OUTPUT_TRAIN}...")
    with open(OUTPUT_TRAIN, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(f"\nDone. {len(pairs)} training samples written to {OUTPUT_TRAIN}")
    print(f"       {len(all_events)} events written to {OUTPUT_EVENTS}")


if __name__ == "__main__":
    main()
