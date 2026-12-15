"""Generate the SkillScope benchmark: a skill catalog plus labeled single-turn and multi-turn eval sets.

Everything is synthetic and seeded, so the data is reproducible:  python scripts/gen_data.py
"""
import json
import random
from pathlib import Path

SEED = 7
OUT = Path(__file__).resolve().parent.parent / "data"

# ---------------------------------------------------------------------------
# Slot pools used to fill query templates
# ---------------------------------------------------------------------------
POOLS = {
    "city": ["Seattle", "Austin", "Boston", "Denver", "Chicago", "Miami", "Paris", "Tokyo", "London", "Mumbai"],
    "day": ["today", "tomorrow", "Saturday", "Monday", "this weekend"],
    "person": ["Priya", "Marcus", "Elena", "Dev", "Hannah", "Omar", "Grace"],
    "minutes": ["5", "10", "15", "25", "45"],
    "time": ["7am", "6:30am", "9pm", "noon", "8:15pm"],
    "song": ["Clair de Lune", "Bohemian Rhapsody", "Blinding Lights", "Hey Jude", "Levitating"],
    "artist": ["Taylor Swift", "Miles Davis", "Coldplay", "Daft Punk", "Adele"],
    "product": ["running shoes", "a standing desk", "noise cancelling headphones", "a yoga mat", "a coffee grinder"],
    "budget": ["50", "100", "200", "300"],
    "cuisine": ["thai", "italian", "ramen", "vegan", "mexican"],
    "place": ["the airport", "Central Park", "the nearest pharmacy", "downtown", "the train station"],
    "ticker": ["GOOGL", "AAPL", "NVDA", "MSFT", "TSLA"],
    "currency_pair": [("USD", "EUR"), ("USD", "INR"), ("GBP", "USD"), ("EUR", "JPY")],
    "amount": ["20", "150", "1000", "75"],
    "word": ["serendipity", "ephemeral", "quixotic", "laconic"],
    "lang": ["Spanish", "French", "Japanese", "Hindi", "German"],
    "phrase": ["where is the train station", "thank you very much", "I am allergic to peanuts"],
    "room": ["living room", "bedroom", "kitchen", "office"],
    "temp": ["68", "70", "72", "65"],
    "flight_no": ["UA 248", "DL 1092", "AA 77", "B6 615"],
    "topic": ["climate tech", "the NBA playoffs", "AI chips", "electric cars"],
    "note": ["buy milk and eggs", "call the dentist", "renew passport", "pick up dry cleaning"],
    "doc": ["Q3 roadmap", "trip itinerary", "resume draft", "team offsite plan"],
    "pkg": ["1Z999AA10123456784", "9400111899223456789012"],
    "app": ["Spotify", "Maps", "Gmail", "Calendar"],
    "recipe_dish": ["butter chicken", "banana bread", "pad thai", "shakshuka"],
    "duration_days": ["3", "5", "7"],
}


def P(type_, desc, required=True, enum=None):
    d = {"type": type_, "description": desc, "_required": required}
    if enum:
        d["enum"] = enum
    return d


# Each core skill: name, domain, description, params, templates.
# A template is (text, args) where {slot} names come from POOLS; args map param -> "{slot}" or a literal.
# "lex" templates deliberately avoid the description's words (a lexical gap that keyword search struggles with).
CORE = [
    ("get_weather_forecast", "weather", "Get the weather forecast for a city on a given day.",
     {"city": P("string", "City name"), "day": P("string", "Day to forecast", required=False)},
     [("what's the weather in {city} {day}", {"city": "{city}", "day": "{day}"}),
      ("will I need an umbrella in {city} {day}?", {"city": "{city}", "day": "{day}"}),
      ("how hot is it going to get in {city} {day}", {"city": "{city}", "day": "{day}"})]),
    ("get_air_quality", "weather", "Get the current air quality index (AQI) and pollution level for a city.",
     {"city": P("string", "City name")},
     [("what's the AQI in {city} right now", {"city": "{city}"}),
      ("is it safe to go for a run outside in {city} with the smoke?", {"city": "{city}"})]),
    ("get_sunrise_sunset", "weather", "Get sunrise and sunset times for a city.",
     {"city": P("string", "City name"), "day": P("string", "Date", required=False)},
     [("when does the sun go down in {city} {day}", {"city": "{city}", "day": "{day}"}),
      ("sunrise time in {city}", {"city": "{city}"})]),
    ("create_calendar_event", "calendar", "Create a calendar event with a title, day and time.",
     {"title": P("string", "Event title"), "day": P("string", "Day"), "time": P("string", "Start time")},
     [("put lunch with {person} on my calendar {day} at {time}", {"title": "lunch with {person}", "day": "{day}", "time": "{time}"}),
      ("schedule a dentist appointment {day} at {time}", {"title": "dentist appointment", "day": "{day}", "time": "{time}"}),
      ("block {day} at {time} for gym", {"title": "gym", "day": "{day}", "time": "{time}"})]),
    ("list_calendar_events", "calendar", "List the events on the user's calendar for a day.",
     {"day": P("string", "Day")},
     [("what's on my calendar {day}", {"day": "{day}"}),
      ("am I free {day}?", {"day": "{day}"}),
      ("what meetings do I have {day}", {"day": "{day}"})]),
    ("find_meeting_time", "calendar", "Find a free time slot to meet with another person.",
     {"person": P("string", "Person to meet"), "day": P("string", "Preferred day", required=False)},
     [("when can I grab 30 minutes with {person} {day}", {"person": "{person}", "day": "{day}"}),
      ("find a slot to meet {person}", {"person": "{person}"})]),
    ("set_alarm", "clock", "Set an alarm for a specific time.",
     {"time": P("string", "Alarm time")},
     [("wake me up at {time}", {"time": "{time}"}),
      ("set an alarm for {time}", {"time": "{time}"})]),
    ("set_timer", "clock", "Start a countdown timer for a number of minutes.",
     {"minutes": P("integer", "Timer length in minutes")},
     [("set a timer for {minutes} minutes", {"minutes": "{minutes}"}),
      ("remind me in {minutes} minutes that the pasta is done", {"minutes": "{minutes}"}),
      ("start a {minutes} minute countdown", {"minutes": "{minutes}"})]),
    ("set_reminder", "clock", "Create a reminder with a message at a time or day.",
     {"message": P("string", "What to remind about"), "day": P("string", "Day", required=False), "time": P("string", "Time", required=False)},
     [("remind me to {note} {day}", {"message": "{note}", "day": "{day}"}),
      ("don't let me forget to {note} at {time}", {"message": "{note}", "time": "{time}"})]),
    ("send_email", "email", "Send an email to a contact with a subject and body.",
     {"to": P("string", "Recipient"), "subject": P("string", "Subject", required=False), "body": P("string", "Message body")},
     [("email {person} saying I'll be late to the standup", {"to": "{person}", "body": "I'll be late to the standup"}),
      ("shoot {person} a note that the deck is ready", {"to": "{person}", "body": "the deck is ready"})]),
    ("search_email", "email", "Search the user's inbox for emails matching a query or sender.",
     {"query": P("string", "Search text or sender")},
     [("find the email from {person} about the offsite", {"query": "{person} offsite"}),
      ("did {person} ever reply to me?", {"query": "{person}"})]),
    ("send_text_message", "messaging", "Send an SMS text message to a contact.",
     {"to": P("string", "Recipient"), "body": P("string", "Message")},
     [("text {person} that I'm on my way", {"to": "{person}", "body": "I'm on my way"}),
      ("tell {person} I'll call them back, by text", {"to": "{person}", "body": "I'll call them back"})]),
    ("call_contact", "messaging", "Start a phone call with a contact.",
     {"to": P("string", "Contact to call")},
     [("call {person}", {"to": "{person}"}),
      ("ring {person} for me", {"to": "{person}"})]),
    ("get_directions", "maps", "Get driving, walking or transit directions to a destination.",
     {"destination": P("string", "Destination"), "mode": P("string", "Travel mode", required=False, enum=["driving", "walking", "transit"])},
     [("how do I get to {place}", {"destination": "{place}"}),
      ("walking route to {place}", {"destination": "{place}", "mode": "walking"}),
      ("fastest way to {place} by train", {"destination": "{place}", "mode": "transit"})]),
    ("get_travel_time", "maps", "Estimate how long it takes to travel to a destination right now, including traffic.",
     {"destination": P("string", "Destination")},
     [("how long will it take me to reach {place} with traffic", {"destination": "{place}"}),
      ("ETA to {place}?", {"destination": "{place}"})]),
    ("find_restaurants", "local", "Search for nearby restaurants by cuisine.",
     {"cuisine": P("string", "Type of food"), "city": P("string", "City", required=False)},
     [("good {cuisine} places near me", {"cuisine": "{cuisine}"}),
      ("where can I get {cuisine} food in {city}", {"cuisine": "{cuisine}", "city": "{city}"}),
      ("I'm starving and want {cuisine}", {"cuisine": "{cuisine}"})]),
    ("book_restaurant_table", "local", "Reserve a table at a restaurant for a party size and time.",
     {"restaurant": P("string", "Restaurant or cuisine"), "party_size": P("integer", "Number of people"), "time": P("string", "Reservation time")},
     [("book a table for 4 at a {cuisine} place at {time}", {"restaurant": "{cuisine}", "party_size": 4, "time": "{time}"}),
      ("get me a reservation for two, {cuisine}, {time}", {"restaurant": "{cuisine}", "party_size": 2, "time": "{time}"})]),
    ("search_products", "shopping", "Search for products to buy, optionally under a maximum price.",
     {"query": P("string", "Product search text"), "max_price": P("number", "Maximum price in USD", required=False)},
     [("find {product} under ${budget}", {"query": "{product}", "max_price": "{budget}"}),
      ("I need to buy {product}", {"query": "{product}"}),
      ("cheapest {product} you can find", {"query": "{product}"})]),
    ("track_package", "shopping", "Track the delivery status of a package by tracking number.",
     {"tracking_number": P("string", "Tracking number")},
     [("where is my package {pkg}", {"tracking_number": "{pkg}"}),
      ("when will {pkg} arrive", {"tracking_number": "{pkg}"})]),
    ("compare_prices", "shopping", "Compare prices for a product across stores.",
     {"query": P("string", "Product")},
     [("which store has the best price on {product}", {"query": "{product}"}),
      ("compare prices for {product}", {"query": "{product}"})]),
    ("play_song", "music", "Play a specific song.",
     {"song": P("string", "Song title")},
     [("play {song}", {"song": "{song}"}),
      ("put on {song}", {"song": "{song}"})]),
    ("play_artist", "music", "Play music by an artist.",
     {"artist": P("string", "Artist name")},
     [("play some {artist}", {"artist": "{artist}"}),
      ("I want to listen to {artist}", {"artist": "{artist}"})]),
    ("identify_song", "music", "Identify the song currently playing nearby.",
     {},
     [("what song is this", {}),
      ("who sings this track that's playing", {})]),
    ("get_stock_quote", "finance", "Get the latest stock price for a ticker symbol.",
     {"ticker": P("string", "Ticker symbol")},
     [("how is {ticker} doing today", {"ticker": "{ticker}"}),
      ("{ticker} share price", {"ticker": "{ticker}"})]),
    ("convert_currency", "finance", "Convert an amount from one currency to another.",
     {"amount": P("number", "Amount"), "from_currency": P("string", "Source currency"), "to_currency": P("string", "Target currency")},
     [("convert {amount} {from_cur} to {to_cur}", {"amount": "{amount}", "from_currency": "{from_cur}", "to_currency": "{to_cur}"}),
      ("how much is {amount} {from_cur} in {to_cur}", {"amount": "{amount}", "from_currency": "{from_cur}", "to_currency": "{to_cur}"})]),
    ("split_bill", "finance", "Split a bill amount evenly between a number of people, with optional tip.",
     {"amount": P("number", "Total bill"), "people": P("integer", "Number of people")},
     [("split ${amount} between 3 people", {"amount": "{amount}", "people": 3}),
      ("we owe ${amount} total and there are 4 of us, what's each share", {"amount": "{amount}", "people": 4})]),
    ("translate_text", "language", "Translate text into a target language.",
     {"text": P("string", "Text to translate"), "target_language": P("string", "Target language")},
     [("how do you say '{phrase}' in {lang}", {"text": "{phrase}", "target_language": "{lang}"}),
      ("translate '{phrase}' to {lang}", {"text": "{phrase}", "target_language": "{lang}"})]),
    ("define_word", "language", "Look up the dictionary definition of a word.",
     {"word": P("string", "Word")},
     [("what does {word} mean", {"word": "{word}"}),
      ("define {word}", {"word": "{word}"})]),
    ("set_thermostat", "smart_home", "Set the thermostat to a target temperature in Fahrenheit.",
     {"temperature": P("number", "Target temperature (F)")},
     [("set the heat to {temp}", {"temperature": "{temp}"}),
      ("it's freezing, bump it up to {temp} degrees", {"temperature": "{temp}"})]),
    ("control_lights", "smart_home", "Turn lights on or off in a room.",
     {"room": P("string", "Room"), "state": P("string", "on or off", enum=["on", "off"])},
     [("turn off the {room} lights", {"room": "{room}", "state": "off"}),
      ("lights on in the {room}", {"room": "{room}", "state": "on"}),
      ("it's too dark in the {room}", {"room": "{room}", "state": "on"})]),
    ("lock_door", "smart_home", "Lock the smart door lock.",
     {},
     [("lock the front door", {}),
      ("did I leave the house unlocked? lock it", {})]),
    ("check_flight_status", "travel", "Check the status of a flight by flight number.",
     {"flight_number": P("string", "Flight number")},
     [("is {flight_no} on time", {"flight_number": "{flight_no}"}),
      ("has {flight_no} landed yet", {"flight_number": "{flight_no}"})]),
    ("search_hotels", "travel", "Search hotels in a city for a number of nights.",
     {"city": P("string", "City"), "nights": P("integer", "Number of nights", required=False)},
     [("find me a hotel in {city} for {duration_days} nights", {"city": "{city}", "nights": "{duration_days}"}),
      ("somewhere to stay in {city}", {"city": "{city}"})]),
    ("plan_trip_itinerary", "travel", "Draft a day-by-day trip itinerary for a destination.",
     {"city": P("string", "Destination"), "days": P("integer", "Trip length in days")},
     [("plan a {duration_days} day trip to {city}", {"city": "{city}", "days": "{duration_days}"}),
      ("what should I do with {duration_days} days in {city}", {"city": "{city}", "days": "{duration_days}"})]),
    ("create_note", "productivity", "Save a quick note.",
     {"text": P("string", "Note content")},
     [("make a note: {note}", {"text": "{note}"}),
      ("jot down {note}", {"text": "{note}"})]),
    ("add_todo", "productivity", "Add an item to the user's to-do list.",
     {"item": P("string", "Task")},
     [("add {note} to my to-do list", {"item": "{note}"}),
      ("put {note} on my tasks", {"item": "{note}"})]),
    ("search_documents", "productivity", "Search the user's documents in Drive by title or content.",
     {"query": P("string", "Search text")},
     [("open my {doc}", {"query": "{doc}"}),
      ("find the doc called {doc}", {"query": "{doc}"})]),
    ("summarize_document", "productivity", "Summarize the contents of one of the user's documents.",
     {"query": P("string", "Document to summarize")},
     [("give me the tl;dr of the {doc}", {"query": "{doc}"}),
      ("summarize my {doc}", {"query": "{doc}"})]),
    ("get_news", "news", "Get the latest news headlines on a topic.",
     {"topic": P("string", "Topic")},
     [("what's happening with {topic}", {"topic": "{topic}"}),
      ("latest headlines on {topic}", {"topic": "{topic}"})]),
    ("find_recipe", "cooking", "Find a recipe for a dish.",
     {"dish": P("string", "Dish name")},
     [("how do I make {recipe_dish}", {"dish": "{recipe_dish}"}),
      ("recipe for {recipe_dish}", {"dish": "{recipe_dish}"})]),
    ("open_app", "device", "Open an app on the user's device.",
     {"app": P("string", "App name")},
     [("open {app}", {"app": "{app}"}),
      ("launch {app}", {"app": "{app}"})]),
    ("take_screenshot", "device", "Take a screenshot of the current screen.",
     {},
     [("take a screenshot", {}),
      ("grab what's on my screen", {})]),
]

# Distractor skills: plausible, overlapping capabilities with no eval queries of their own.
# They grow the catalog for the scaling experiment and create near-miss confusions.
DISTRACTORS = [
    ("get_pollen_count", "weather", "Get the pollen and allergy forecast for a city."),
    ("get_weather_alerts", "weather", "List active severe weather warnings for a region."),
    ("get_uv_index", "weather", "Get the UV index for a city."),
    ("delete_calendar_event", "calendar", "Delete an existing calendar event."),
    ("reschedule_calendar_event", "calendar", "Move an existing calendar event to a new time."),
    ("share_calendar", "calendar", "Share the user's calendar with another person."),
    ("list_alarms", "clock", "List all alarms that are currently set."),
    ("cancel_timer", "clock", "Cancel a running countdown timer."),
    ("start_stopwatch", "clock", "Start a stopwatch."),
    ("get_world_clock", "clock", "Get the current time in another city."),
    ("draft_email", "email", "Draft an email reply without sending it."),
    ("archive_email", "email", "Archive emails matching a query."),
    ("unsubscribe_mailing_list", "email", "Unsubscribe from a mailing list sender."),
    ("send_group_message", "messaging", "Send a message to a group chat."),
    ("start_video_call", "messaging", "Start a video call with a contact."),
    ("read_messages", "messaging", "Read the user's unread text messages aloud."),
    ("find_parking", "maps", "Find parking garages near a destination."),
    ("find_gas_station", "maps", "Find the nearest gas or EV charging station."),
    ("save_place", "maps", "Save a place to the user's favorites."),
    ("share_location", "maps", "Share the user's live location with a contact."),
    ("order_food_delivery", "local", "Order food delivery from a restaurant."),
    ("get_restaurant_menu", "local", "Show the menu for a restaurant."),
    ("find_coffee_shop", "local", "Find coffee shops nearby."),
    ("add_to_cart", "shopping", "Add a product to the shopping cart."),
    ("checkout_cart", "shopping", "Purchase the items in the shopping cart."),
    ("return_order", "shopping", "Start a return for a previous order."),
    ("set_price_alert", "shopping", "Get notified when a product drops below a price."),
    ("create_playlist", "music", "Create a new music playlist."),
    ("skip_track", "music", "Skip to the next song."),
    ("get_song_lyrics", "music", "Show lyrics for a song."),
    ("play_podcast", "music", "Play a podcast episode."),
    ("get_portfolio_summary", "finance", "Summarize the user's investment portfolio."),
    ("get_crypto_price", "finance", "Get the current price of a cryptocurrency."),
    ("pay_bill", "finance", "Pay a utility or credit card bill."),
    ("send_money", "finance", "Send money to a contact."),
    ("detect_language", "language", "Detect which language a piece of text is written in."),
    ("find_synonyms", "language", "Find synonyms for a word."),
    ("check_grammar", "language", "Check text for grammar and spelling mistakes."),
    ("set_fan_speed", "smart_home", "Set the speed of a smart fan."),
    ("start_robot_vacuum", "smart_home", "Start the robot vacuum cleaner."),
    ("view_doorbell_camera", "smart_home", "Show the doorbell camera feed."),
    ("book_flight", "travel", "Search and book a flight between two cities."),
    ("check_in_flight", "travel", "Check in for an upcoming flight."),
    ("get_visa_requirements", "travel", "Look up visa requirements for a destination country."),
    ("book_rental_car", "travel", "Reserve a rental car."),
    ("create_spreadsheet", "productivity", "Create a new spreadsheet."),
    ("share_document", "productivity", "Share a document with a collaborator."),
    ("complete_todo", "productivity", "Mark a to-do item as done."),
    ("list_todos", "productivity", "List the items on the user's to-do list."),
    ("get_sports_scores", "news", "Get live sports scores for a team."),
    ("get_trending_topics", "news", "Show trending topics right now."),
    ("convert_units", "cooking", "Convert cooking measurements between units."),
    ("plan_weekly_meals", "cooking", "Create a weekly meal plan."),
    ("adjust_volume", "device", "Change the device volume."),
    ("toggle_wifi", "device", "Turn Wi-Fi on or off."),
    ("check_battery", "device", "Show the device battery level."),
    ("get_step_count", "health", "Get today's step count from the fitness tracker."),
    ("log_water_intake", "health", "Log glasses of water the user drank."),
    ("start_workout", "health", "Start tracking a workout session."),
    ("get_sleep_summary", "health", "Summarize last night's sleep."),
]

NEGATIVES = [
    "what's the capital of Australia", "write me a haiku about autumn", "explain recursion like I'm five",
    "who wrote Pride and Prejudice", "tell me a joke", "what's 17 times 23", "how are you today",
    "give me tips for a job interview", "what is the difference between a virus and bacteria",
    "brainstorm names for a pet hamster", "why is the sky blue", "summarize the plot of Hamlet",
    "help me write a toast for my sister's wedding", "what's a good name for a book club",
    "how many planets are in the solar system", "is a tomato a fruit", "thanks, that's all",
    "what does a product manager do", "write a limerick about coffee", "explain how vaccines train the immune system",
    "what's the meaning of life", "rewrite this sentence to sound more formal: gonna be late",
    "pros and cons of remote work", "how does a transformer neural network work", "recommend a good sci-fi novel",
    "what year did the Berlin Wall fall", "convert this to passive voice: the dog chased the ball",
    "give me a motivational quote", "what's the plural of cactus", "how do airplanes stay in the air",
    # near-miss negatives: on-topic for a skill domain, but answerable without calling any skill
    "what causes thunderstorms", "what is a stock split", "how does a thermostat work",
    "why do flights get delayed so often", "what's the history of sushi", "how do noise cancelling headphones work",
    "is it better to text or call when breaking bad news", "what makes a good playlist for running",
    "how do currency exchange rates get set", "what is the etymology of the word alarm",
    "tips for packing light for a trip", "how do smart locks work",
    "how do I write a polite follow-up email", "what is a good morning routine",
]

# Multi-turn: the first turn lacks a required argument; the assistant asks; the user supplies it.
MULTI = [
    ("set_timer", "set a timer", "How long should the timer be?", "make it {minutes} minutes", {"minutes": "{minutes}"}),
    ("get_weather_forecast", "what's the weather going to be like", "Which city?", "{city}", {"city": "{city}"}),
    ("send_text_message", "text {person} for me", "What should the message say?", "say I'm running 10 minutes late",
     {"to": "{person}", "body": "I'm running 10 minutes late"}),
    ("translate_text", "can you translate something for me", "Sure, what text and into which language?",
     "'{phrase}' into {lang}", {"text": "{phrase}", "target_language": "{lang}"}),
    ("set_alarm", "I need an alarm", "What time should I set it for?", "{time} please", {"time": "{time}"}),
    ("find_restaurants", "I'm hungry, find me somewhere to eat", "What kind of food are you in the mood for?",
     "{cuisine}", {"cuisine": "{cuisine}"}),
    ("track_package", "where's my order", "Do you have the tracking number?", "it's {pkg}", {"tracking_number": "{pkg}"}),
    ("convert_currency", "convert some money for me", "How much, and from which currency to which?",
     "{amount} {from_cur} to {to_cur}", {"amount": "{amount}", "from_currency": "{from_cur}", "to_currency": "{to_cur}"}),
    ("create_calendar_event", "add something to my calendar", "What's the event, and when?",
     "coffee with {person} {day} at {time}", {"title": "coffee with {person}", "day": "{day}", "time": "{time}"}),
    ("set_thermostat", "change the thermostat", "What temperature would you like?", "{temp}", {"temperature": "{temp}"}),
    ("get_directions", "I need directions", "Where are you headed?", "{place}", {"destination": "{place}"}),
    ("play_artist", "play something", "Any artist in mind?", "{artist}", {"artist": "{artist}"}),
]


def schema_of(params):
    props, req = {}, []
    for k, v in params.items():
        v = dict(v)
        if v.pop("_required"):
            req.append(k)
        props[k] = v
    return {"type": "object", "properties": props, "required": req, "additionalProperties": False}


def fill(text, args, rng):
    slots = {}
    pair = rng.choice(POOLS["currency_pair"])
    slots["from_cur"], slots["to_cur"] = pair
    for k, pool in POOLS.items():
        if k != "currency_pair":
            slots[k] = rng.choice(pool)
    out_args = {}
    for k, v in args.items():
        out_args[k] = v.format(**slots) if isinstance(v, str) else v
    return text.format(**slots), out_args


def coerce(args, schema):
    out = {}
    for k, v in args.items():
        t = schema["properties"][k]["type"]
        if t == "integer":
            v = int(v)
        elif t == "number":
            v = float(v)
        out[k] = v
    return out


def main():
    rng = random.Random(SEED)
    skills = []
    for name, domain, desc, params, _ in CORE:
        skills.append({"name": name, "domain": domain, "description": desc, "parameters": schema_of(params), "core": True})
    for name, domain, desc in DISTRACTORS:
        skills.append({"name": name, "domain": domain, "description": desc,
                       "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": True},
                       "core": False})
    by_name = {s["name"]: s for s in skills}

    single = []
    for name, _, _, _, templates in CORE:
        schema = by_name[name]["parameters"]
        for ti, (tpl, args) in enumerate(templates):
            for rep in range(4):  # 4 fills per template
                q, a = fill(tpl, args, rng)
                single.append({"query": q, "gold_skill": name, "gold_args": coerce(a, schema), "template_id": f"{name}#{ti}"})
    for q in NEGATIVES:
        single.append({"query": q, "gold_skill": None, "gold_args": {}, "template_id": "negative"})

    # de-duplicate identical queries, then assign ids and a template-level dev/test split
    seen, uniq = set(), []
    for ex in single:
        if ex["query"].lower() not in seen:
            seen.add(ex["query"].lower())
            uniq.append(ex)
    tids = sorted({e["template_id"] for e in uniq if e["template_id"] != "negative"})
    rng.shuffle(tids)
    dev_t = set(tids[: len(tids) // 3])
    neg_i = 0
    for i, ex in enumerate(uniq):
        ex["id"] = f"s{i:04d}"
        if ex["template_id"] == "negative":
            ex["split"] = "dev" if neg_i % 3 == 0 else "test"
            neg_i += 1
        else:
            ex["split"] = "dev" if ex["template_id"] in dev_t else "test"

    multi = []
    for name, t1, a1, t2, args in MULTI:
        schema = by_name[name]["parameters"]
        for rep in range(4):
            state = random.Random(rng.random())
            slots_text = t1 + " ||| " + t2
            filled, fa = fill(slots_text, args, state)
            u1, u2 = filled.split(" ||| ")
            multi.append({"turns": [{"role": "user", "text": u1}, {"role": "assistant", "text": a1}, {"role": "user", "text": u2}],
                          "gold_skill": name, "gold_args": coerce(fa, schema)})
    seen, mu = set(), []
    for ex in multi:
        key = json.dumps(ex["turns"])
        if key not in seen:
            seen.add(key)
            mu.append(ex)
    for i, ex in enumerate(mu):
        ex["id"] = f"m{i:04d}"

    OUT.mkdir(exist_ok=True)
    (OUT / "skills.json").write_text(json.dumps(skills, indent=1))
    with open(OUT / "eval_single.jsonl", "w") as f:
        for ex in uniq:
            f.write(json.dumps(ex) + "\n")
    with open(OUT / "eval_multi.jsonl", "w") as f:
        for ex in mu:
            f.write(json.dumps(ex) + "\n")
    n_pos = sum(e["gold_skill"] is not None for e in uniq)
    print(f"skills={len(skills)} (core={len(CORE)}, distractors={len(DISTRACTORS)})  "
          f"single={len(uniq)} (positives={n_pos}, negatives={len(uniq) - n_pos}, "
          f"dev={sum(e['split'] == 'dev' for e in uniq)}, test={sum(e['split'] == 'test' for e in uniq)})  multi={len(mu)}")


if __name__ == "__main__":
    main()
